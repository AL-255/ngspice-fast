/*
 * Dual-instantiated fissioned 6x128-bit SoA BSIM4 micro-stages template.
 * Included twice by bsim4_soa12_arm64.h:
 *   - B4S_MIXED_PP == 0: same BSIM4ApplePParam *pp across all lanes (vdupq_n_f64)
 *   - B4S_MIXED_PP == 1: fmask super-group with per-lane pp_arr[2*k], pp_arr[2*k+1]
 *
 * Every stage is __attribute__((noinline)) and composed of short branch-free
 * for (int k = 0; k < nv; k++) loops (<= 12 live NEON regs -> 0 Q-spills),
 * letting Cortex-X925's 384-entry ROB stream 6-12 independent float64x2_t vectors
 * across all 6 unified FP/FMA pipes, fdiv.2d/fsqrt.2d, and SVE FEXPA.
 */

#if B4S_MIXED_PP
#define B4S_FN(name)       name##_sg
#define B4S_PP_ARGS        const BSIM4ApplePParam * restrict pp, const BSIM4ApplePParam * const * restrict pp_arr
#define B4S_PP_PASS        pp, pp_arr
#define B4S_PP(fld, k)     ((b4s_vd){ pp_arr[2*(k)]->fld, pp_arr[2*(k)+1]->fld })
#define B4S_PP2(expr, k)   ((b4s_vd){ (pp_arr[2*(k)]->expr), (pp_arr[2*(k)+1]->expr) })
#else
#define B4S_FN(name)       name##_same
#define B4S_PP_ARGS        const BSIM4ApplePParam * restrict pp
#define B4S_PP_PASS        pp
#define B4S_PP(fld, k)     vdupq_n_f64(pp->fld)
#define B4S_PP2(expr, k)   vdupq_n_f64(pp->expr)
#endif

/* ========================================================================= */
/* Stage 1A: Bias swap, Vbseff, Phis, sqrtPhis, Xdep, sqrtXdep               */
/* ========================================================================= */
__attribute__((noinline))
static void
B4S_FN(b4s_s1a_vbseff_xdep)(B4S_PP_ARGS, BSIM4Soa24 * restrict s, int nv)
{
    const b4s_vd z0 = b4s_set1(0.0);
    const b4s_vd one = b4s_set1(1.0);
    const b4s_vd half = b4s_set1(0.5);

    /* 1A-1: Terminal diffs + Forward/Reverse mode swap */
    for (int k = 0; k < nv; k++) {
        b4s_vd vds = b4s_ld(s->vds, k);
        b4s_vd vgs = b4s_ld(s->vgs, k);
        b4s_vd vbs = b4s_ld(s->vbs, k);
        b4s_vd vbd = vbs - vds;
        b4s_vd vgd = vgs - vds;
        b4s_vd vgb = vgs - vbs;
        b4s_vm m_fwd = vcgeq_f64(vds, z0);
        b4s_st(s->vbd, k, vbd);
        b4s_st(s->vgd, k, vgd);
        b4s_st(s->vgb, k, vgb);
        b4s_stm(s->m_fwd, k, m_fwd);
        b4s_st(s->Vds, k, vbslq_f64(m_fwd, vds, -vds));
        b4s_st(s->Vgs, k, vbslq_f64(m_fwd, vgs, vgd));
        b4s_st(s->Vbs, k, vbslq_f64(m_fwd, vbs, vbd));
    }

    /* 1A-2: Vbseff lower clamp (deferred rare fixup -> branch-free hot loop!) */
    b4s_vm any_lt0 = vdupq_n_u64(0ULL);
    for (int k = 0; k < nv; k++) {
        b4s_vd vbsc = B4S_PP(vbsc, k);
        b4s_vd T0 = b4s_ld(s->Vbs, k) - vbsc - b4s_set1(0.001);
        b4s_vd T1 = vsqrtq_f64(T0 * T0 - b4s_set1(0.004) * vbsc);
        b4s_vd invT1 = one / T1;
        b4s_vm m_lt0 = vcltq_f64(T0, z0);
        any_lt0 = vorrq_u64(any_lt0, m_lt0);
        b4s_st(s->t0, k, T0);
        b4s_st(s->t1, k, T1);
        b4s_st(s->t2, k, invT1);
        b4s_st(s->Vbseff, k, vbsc + half * (T0 + T1));
        b4s_st(s->dVbseff_dVb, k, half * (one + T0 * invT1));
    }
    if (__builtin_expect(b4s_any(any_lt0), 0)) {
        for (int k = 0; k < nv; k++) {
            b4s_vd T0 = b4s_ld(s->t0, k);
            b4s_vm m_ge0 = vcgeq_f64(T0, z0);
            b4s_vd vbsc = B4S_PP(vbsc, k);
            b4s_vd T1 = b4s_ld(s->t1, k);
            b4s_vd invT1 = b4s_ld(s->t2, k);
            b4s_vd T2 = b4s_set1(-0.002) / (T1 - T0);
            b4s_st(s->Vbseff, k, vbslq_f64(m_ge0, b4s_ld(s->Vbseff, k), vbsc * (one + T2)));
            b4s_st(s->dVbseff_dVb, k, vbslq_f64(m_ge0, b4s_ld(s->dVbseff_dVb, k), T2 * vbsc * invT1));
        }
    }

    /* 1A-3: Vbseff upper clamp + Phis */
    for (int k = 0; k < nv; k++) {
        b4s_vd T9 = B4S_PP(phi_095, k);
        b4s_vd T0 = T9 - b4s_ld(s->Vbseff, k) - b4s_set1(0.001);
        b4s_vd T1 = vsqrtq_f64(T0 * T0 + b4s_set1(0.004) * T9);
        b4s_vd Vbseff = T9 - half * (T0 + T1);
        b4s_vd dVb = b4s_ld(s->dVbseff_dVb, k) * (half * (one + T0 / T1));
        b4s_st(s->Vbseff, k, Vbseff);
        b4s_st(s->dVbseff_dVb, k, dVb);
        b4s_st(s->Phis, k, B4S_PP(phi, k) - Vbseff);
    }

    /* 1A-4: sqrtPhis, invSqrtPhis, Xdep, dXdep_dVb */
    for (int k = 0; k < nv; k++) {
        b4s_vd sqP = vsqrtq_f64(b4s_ld(s->Phis, k));
        b4s_vd isqP = one / sqP;
        b4s_vd dsqP = b4s_set1(-0.5) * isqP;
        b4s_vd xd0 = B4S_PP(xdep0OverSqrtPhi, k);
        b4s_st(s->sqrtPhis, k, sqP);
        b4s_st(s->invSqrtPhis, k, isqP);
        b4s_st(s->dsqrtPhis_dVb, k, dsqP);
        b4s_st(s->Xdep, k, xd0 * sqP);
        b4s_st(s->dXdep_dVb, k, xd0 * dsqP);
    }

    /* 1A-5: sqrtXdep, invSqrtXdep, invXdep */
    for (int k = 0; k < nv; k++) {
        b4s_vd sqX = vsqrtq_f64(b4s_ld(s->Xdep, k));
        b4s_vd isqX = one / sqX;
        b4s_st(s->sqrtXdep, k, sqX);
        b4s_st(s->invSqrtXdep, k, isqX);
        b4s_st(s->invXdep, k, isqX * isqX);
    }
}

/* ========================================================================= */
/* Stage 1B: lt1, Theta0 (SVE FEXPA), dvt0w, DIBL, Vth, n, dvtp0             */
/* ========================================================================= */
__attribute__((noinline))
static void
B4S_FN(b4s_s1b_sce_vth_n)(B4S_PP_ARGS, BSIM4Soa24 * restrict s, int nv)
{
    const b4s_vd z0 = b4s_set1(0.0);
    const b4s_vd one = b4s_set1(1.0);
    const b4s_vd half = b4s_set1(0.5);
    const b4s_vd two = b4s_set1(2.0);
    const b4s_vd exp_th = b4s_set1(B4V_EXP_THRESHOLD);
    const b4s_vd nexp_th = b4s_set1(-B4V_EXP_THRESHOLD);
    const b4s_vd min_exp = b4s_set1(B4V_MIN_EXP);

    /* 1B-1: lt1, dlt1_dVb, inv_lt1, T0 = dvt1_leff * inv_lt1 */
    b4s_vm any_lt_m05 = vdupq_n_u64(0ULL);
    b4s_vm any_th_lt  = vdupq_n_u64(0ULL);
    for (int k = 0; k < nv; k++) {
        b4s_vd dvt2 = B4S_PP(dvt2, k);
        b4s_vd T0 = dvt2 * b4s_ld(s->Vbseff, k);
        b4s_vm m_lt = vcltq_f64(T0, b4s_set1(-0.5));
        any_lt_m05 = vorrq_u64(any_lt_m05, m_lt);
        b4s_vd T1 = one + T0;
        b4s_vd fac1 = B4S_PP(factor1, k);
        b4s_vd sqX = b4s_ld(s->sqrtXdep, k);
        b4s_vd lt1 = fac1 * sqX * T1;
        b4s_vd dlt1 = fac1 * (half * b4s_ld(s->invSqrtXdep, k) * T1 * b4s_ld(s->dXdep_dVb, k) + sqX * dvt2);
        b4s_st(s->t0, k, T0);
        b4s_st(s->t1, k, lt1);
        b4s_st(s->t2, k, dlt1);
    }
    if (__builtin_expect(b4s_any(any_lt_m05), 0)) {
        for (int k = 0; k < nv; k++) {
            b4s_vd T0 = b4s_ld(s->t0, k);
            b4s_vm m_ge = vcgeq_f64(T0, b4s_set1(-0.5));
            b4s_vd dvt2 = B4S_PP(dvt2, k);
            b4s_vd T4 = one / (b4s_set1(3.0) + b4s_set1(8.0) * T0);
            b4s_vd T1 = vbslq_f64(m_ge, one + T0, (one + b4s_set1(3.0) * T0) * T4);
            b4s_vd T2 = vbslq_f64(m_ge, dvt2, dvt2 * T4 * T4);
            b4s_vd fac1 = B4S_PP(factor1, k);
            b4s_vd sqX = b4s_ld(s->sqrtXdep, k);
            b4s_st(s->t1, k, fac1 * sqX * T1);
            b4s_st(s->t2, k, fac1 * (half * b4s_ld(s->invSqrtXdep, k) * T1 * b4s_ld(s->dXdep_dVb, k) + sqX * T2));
        }
    }

    /* 1B-2: Theta0 via 6x128b SVE FEXPA */
    for (int k = 0; k < nv; k++) {
        b4s_vd inv_lt1 = one / b4s_ld(s->t1, k);
        b4s_vd T0 = B4S_PP(dvt1_leff, k) * inv_lt1;
        b4s_vm m_lt = vcltq_f64(T0, exp_th);
        any_th_lt = vorrq_u64(any_th_lt, m_lt);
        b4s_st(s->t3, k, inv_lt1);
        b4s_st(s->t4, k, T0);
        b4s_stm(s->mk0, k, m_lt);
    }
    if (b4s_any(any_th_lt)) {
        const b4s_vd th_hi = b4s_set1(1.0 / (B4V_MAX_EXP - 2.0));
        for (int k = 0; k < nv; k++) {
            b4s_vd T0 = b4s_ld(s->t4, k);
            b4s_vd T1 = b4s_exp_cl(T0, -100.0, B4V_EXP_THRESHOLD);
            b4s_vd T2 = T1 - one;
            b4s_vd T4 = T2 * T2 + two * T1 * min_exp;
            b4s_vd invT4 = one / T4;
            b4s_vd dT1 = -T0 * T1 * b4s_ld(s->t2, k) * b4s_ld(s->t3, k);
            b4s_vd dth = dT1 * (T4 - two * T1 * (T2 + min_exp)) * (invT4 * invT4);
            b4s_vm m_lt = b4s_ldm(s->mk0, k);
            b4s_st(s->Theta0, k, vbslq_f64(m_lt, T1 * invT4, th_hi));
            b4s_st(s->dTheta0_dVb, k, vbslq_f64(m_lt, dth, z0));
        }
    } else {
        const b4s_vd th_hi = b4s_set1(1.0 / (B4V_MAX_EXP - 2.0));
        for (int k = 0; k < nv; k++) {
            b4s_st(s->Theta0, k, th_hi);
            b4s_st(s->dTheta0_dVb, k, z0);
        }
    }

    /* 1B-3: Optional dvt0w narrow-width SCE (stored into t5, t6) */
    if (pp->f_dvt0w) {
        b4s_vm any_w_ge = vdupq_n_u64(0ULL);
        b4s_vm any_w_lt = vdupq_n_u64(0ULL);
        for (int k = 0; k < nv; k++) {
            b4s_vd dvt2w = B4S_PP(dvt2w, k);
            b4s_vd T0w = dvt2w * b4s_ld(s->Vbseff, k);
            b4s_vm m_ge = vcgeq_f64(T0w, b4s_set1(-0.5));
            any_w_ge = vorrq_u64(any_w_ge, ~m_ge);
            b4s_vd T1w = one + T0w;
            b4s_vd fac1 = B4S_PP(factor1, k);
            b4s_vd sqX = b4s_ld(s->sqrtXdep, k);
            b4s_st(s->t0, k, T0w);
            b4s_st(s->t1, k, fac1 * sqX * T1w);
            b4s_st(s->t2, k, fac1 * (half * b4s_ld(s->invSqrtXdep, k) * T1w * b4s_ld(s->dXdep_dVb, k) + sqX * dvt2w));
        }
        if (__builtin_expect(b4s_any(any_w_ge), 0)) {
            for (int k = 0; k < nv; k++) {
                b4s_vd T0w = b4s_ld(s->t0, k);
                b4s_vm m_ge = vcgeq_f64(T0w, b4s_set1(-0.5));
                b4s_vd dvt2w = B4S_PP(dvt2w, k);
                b4s_vd T4w = one / (b4s_set1(3.0) + b4s_set1(8.0) * T0w);
                b4s_vd T1w = vbslq_f64(m_ge, one + T0w, (one + b4s_set1(3.0) * T0w) * T4w);
                b4s_vd T2w = vbslq_f64(m_ge, dvt2w, dvt2w * T4w * T4w);
                b4s_vd fac1 = B4S_PP(factor1, k);
                b4s_vd sqX = b4s_ld(s->sqrtXdep, k);
                b4s_st(s->t1, k, fac1 * sqX * T1w);
                b4s_st(s->t2, k, fac1 * (half * b4s_ld(s->invSqrtXdep, k) * T1w * b4s_ld(s->dXdep_dVb, k) + sqX * T2w));
            }
        }
        for (int k = 0; k < nv; k++) {
            b4s_vd inv_ltw = one / b4s_ld(s->t1, k);
            b4s_vd T0 = B4S_PP(dvt1w_weff_leff, k) * inv_ltw;
            b4s_vm m_lt = vcltq_f64(T0, exp_th);
            any_w_lt = vorrq_u64(any_w_lt, m_lt);
            b4s_st(s->t3, k, inv_ltw);
            b4s_st(s->t4, k, T0);
            b4s_stm(s->mk0, k, m_lt);
        }
        const b4s_vd t5_hi = b4s_set1(1.0 / (B4V_MAX_EXP - 2.0));
        if (b4s_any(any_w_lt)) {
            for (int k = 0; k < nv; k++) {
                b4s_vd T0 = b4s_ld(s->t4, k);
                b4s_vd T1 = b4s_exp_cl(T0, -100.0, B4V_EXP_THRESHOLD);
                b4s_vd T2 = T1 - one;
                b4s_vd T4 = T2 * T2 + two * T1 * min_exp;
                b4s_vd invT4 = one / T4;
                b4s_vd dT1 = -T0 * T1 * b4s_ld(s->t2, k) * b4s_ld(s->t3, k);
                b4s_vm m_lt = b4s_ldm(s->mk0, k);
                b4s_vd d0V0 = B4S_PP(dvt0w, k) * B4S_PP(V0, k);
                b4s_st(s->t5, k, d0V0 * vbslq_f64(m_lt, T1 * invT4, t5_hi));
                b4s_st(s->t6, k, d0V0 * vbslq_f64(m_lt, dT1 * (T4 - two * T1 * (T2 + min_exp)) * (invT4 * invT4), z0));
            }
        } else {
            for (int k = 0; k < nv; k++) {
                b4s_st(s->t5, k, B4S_PP(dvt0w, k) * B4S_PP(V0, k) * t5_hi);
                b4s_st(s->t6, k, z0);
            }
        }
    } else {
        for (int k = 0; k < nv; k++) {
            b4s_st(s->t5, k, z0);
            b4s_st(s->t6, k, z0);
        }
    }

    /* 1B-4: DIBL shift + Vth + dVth_dVb + dVth_dVd */
    b4s_vm any_dibl = vdupq_n_u64(0ULL);
    for (int k = 0; k < nv; k++) {
        b4s_vd T3 = B4S_PP(eta0, k) + B4S_PP(etab, k) * b4s_ld(s->Vbseff, k);
        any_dibl = vorrq_u64(any_dibl, vcltq_f64(T3, b4s_set1(1.0e-4)));
        b4s_st(s->t0, k, T3);
        b4s_st(s->t1, k, one);
    }
    if (__builtin_expect(b4s_any(any_dibl), 0)) {
        for (int k = 0; k < nv; k++) {
            b4s_vd T3 = b4s_ld(s->t0, k);
            b4s_vm m_lt = vcltq_f64(T3, b4s_set1(1.0e-4));
            b4s_vd T9 = one / (b4s_set1(3.0) - b4s_set1(2.0e4) * T3);
            b4s_st(s->t0, k, vbslq_f64(m_lt, (b4s_set1(2.0e-4) - T3) * T9, T3));
            b4s_st(s->t1, k, vbslq_f64(m_lt, T9 * T9, one));
        }
    }
    for (int k = 0; k < nv; k++) {
        b4s_vd Vbseff = b4s_ld(s->Vbseff, k);
        b4s_vd Vds = b4s_ld(s->Vds, k);
        b4s_vd th0vb0 = B4S_PP(theta0vb0, k);
        b4s_vd dDIBL = b4s_ld(s->t0, k) * th0vb0;
        b4s_vd d0V0 = B4S_PP(dvt0, k) * B4S_PP(V0, k);
        b4s_vd k1lpe = B4S_PP(k1ox, k) * B4S_PP(lpebFactor, k);
        b4s_vd k3w = B4S_PP(k3b, k) * B4S_PP(vthNarrowW, k);
        b4s_vd kt2 = B4S_PP(kt2_TempRatio, k);
        b4s_vd k2ox = B4S_PP(k2ox, k);
        b4s_vd Vth = B4S_PP(vth_const_T1, k) + k1lpe * b4s_ld(s->sqrtPhis, k)
                   - k2ox * Vbseff - d0V0 * b4s_ld(s->Theta0, k) - b4s_ld(s->t5, k)
                   + k3w * Vbseff + kt2 * Vbseff - dDIBL * Vds;
        b4s_vd dVth_b = k1lpe * b4s_ld(s->dsqrtPhis_dVb, k) - k2ox
                      - d0V0 * b4s_ld(s->dTheta0_dVb, k) - b4s_ld(s->t6, k) + k3w
                      - B4S_PP(etab, k) * Vds * th0vb0 * b4s_ld(s->t1, k) + kt2;
        b4s_st(s->Vth, k, Vth);
        b4s_st(s->dVth_dVb, k, dVth_b);
        b4s_st(s->dVth_dVd, k, -dDIBL);
    }

    /* 1B-5: Subthreshold swing n, dn_dVb, dn_dVd */
    b4s_vm any_n_lt = vdupq_n_u64(0ULL);
    for (int k = 0; k < nv; k++) {
        b4s_vd invXdep = b4s_ld(s->invXdep, k);
        b4s_vd tmp2 = B4S_PP(nfactor, k) * (b4s_set1(B4V_EPSSI) * invXdep);
        b4s_vd cdscb = B4S_PP(cdscb, k);
        b4s_vd cdscd = B4S_PP(cdscd, k);
        b4s_vd tmp3 = B4S_PP(cdsc, k) + cdscb * b4s_ld(s->Vbseff, k) + cdscd * b4s_ld(s->Vds, k);
        b4s_vd invCoxe = B4S_PP(invCoxe, k);
        b4s_vd Th0 = b4s_ld(s->Theta0, k);
        b4s_vd tmp4 = (tmp2 + tmp3 * Th0 + B4S_PP(cit, k)) * invCoxe;
        b4s_vd base_b = (-tmp2 * invXdep * b4s_ld(s->dXdep_dVb, k) + tmp3 * b4s_ld(s->dTheta0_dVb, k) + cdscb * Th0) * invCoxe;
        b4s_vd base_d = cdscd * Th0 * invCoxe;
        any_n_lt = vorrq_u64(any_n_lt, vcltq_f64(tmp4, b4s_set1(-0.5)));
        b4s_st(s->t0, k, tmp4);
        b4s_st(s->n, k, one + tmp4);
        b4s_st(s->dn_dVb, k, base_b);
        b4s_st(s->dn_dVd, k, base_d);
    }
    if (__builtin_expect(b4s_any(any_n_lt), 0)) {
        for (int k = 0; k < nv; k++) {
            b4s_vd tmp4 = b4s_ld(s->t0, k);
            b4s_vm m_ge = vcgeq_f64(tmp4, b4s_set1(-0.5));
            b4s_vd T0 = one / (b4s_set1(3.0) + b4s_set1(8.0) * tmp4);
            b4s_vd T0sq = T0 * T0;
            b4s_st(s->n, k, vbslq_f64(m_ge, b4s_ld(s->n, k), (one + b4s_set1(3.0) * tmp4) * T0));
            b4s_st(s->dn_dVb, k, vbslq_f64(m_ge, b4s_ld(s->dn_dVb, k), b4s_ld(s->dn_dVb, k) * T0sq));
            b4s_st(s->dn_dVd, k, vbslq_f64(m_ge, b4s_ld(s->dn_dVd, k), b4s_ld(s->dn_dVd, k) * T0sq));
        }
    }

    /* 1B-6: Optional pocket implant Vth correction (dvtp0 > 0) */
    if (pp->f_dvtp0) {
        b4s_vm any_ge = vdupq_n_u64(0ULL);
        for (int k = 0; k < nv; k++) {
            b4s_vd T0 = -B4S_PP(dvtp1, k) * b4s_ld(s->Vds, k);
            b4s_vm m_ge = vcgeq_f64(T0, nexp_th);
            any_ge = vorrq_u64(any_ge, m_ge);
            b4s_st(s->t0, k, T0);
            b4s_stm(s->mk0, k, m_ge);
            b4s_st(s->t1, k, min_exp);
            b4s_st(s->t2, k, z0);
        }
        if (b4s_any(any_ge)) {
            for (int k = 0; k < nv; k++) {
                b4s_vd ex = b4s_exp_cl(b4s_ld(s->t0, k), -B4V_EXP_THRESHOLD, 100.0);
                b4s_vm m_ge = b4s_ldm(s->mk0, k);
                b4s_st(s->t1, k, vbslq_f64(m_ge, ex, min_exp));
                b4s_st(s->t2, k, vbslq_f64(m_ge, -B4S_PP(dvtp1, k) * ex, z0));
            }
        }
        for (int k = 0; k < nv; k++) {
            b4s_vd leff = B4S_PP(leff, k);
            b4s_vd dvtp0 = B4S_PP(dvtp0, k);
            b4s_vd T3 = leff + dvtp0 * (one + b4s_ld(s->t1, k));
            b4s_st(s->t3, k, T3);
            b4s_st(s->t4, k, leff / T3);
        }
        b4s_log_arr(s->t5, s->t4, nv);
        for (int k = 0; k < nv; k++) {
            b4s_vd vtm = B4S_PP(vtm, k);
            b4s_vd T4 = vtm * b4s_ld(s->t5, k);
            b4s_vd dT3 = B4S_PP(dvtp0, k) * b4s_ld(s->t2, k);
            b4s_vd dT4 = -vtm * dT3 / b4s_ld(s->t3, k);
            b4s_vd nv_k = b4s_ld(s->n, k);
            b4s_vd dn_d = b4s_ld(s->dn_dVd, k);
            b4s_vd dn_b = b4s_ld(s->dn_dVb, k);
            b4s_st(s->Vth, k, b4s_ld(s->Vth, k) - nv_k * T4);
            b4s_st(s->dVth_dVd, k, b4s_ld(s->dVth_dVd, k) - (dn_d * T4 + nv_k * dT4));
            b4s_st(s->dVth_dVb, k, b4s_ld(s->dVth_dVb, k) - T4 * dn_b);
        }
    }
}

/* ========================================================================= */
/* Stage 1C: Poly Depletion & Vgsteff (SVE FEXPA + batched b4a_log2)         */
/* ========================================================================= */
__attribute__((noinline))
static void
B4S_FN(b4s_s1c_poly_vgsteff)(B4S_PP_ARGS, BSIM4Soa24 * restrict s, int nv)
{
    const b4s_vd z0 = b4s_set1(0.0);
    const b4s_vd one = b4s_set1(1.0);
    const b4s_vd half = b4s_set1(0.5);
    const b4s_vd two = b4s_set1(2.0);
    const b4s_vd exp_th = b4s_set1(B4V_EXP_THRESHOLD);
    const b4s_vd nexp_th = b4s_set1(-B4V_EXP_THRESHOLD);
    const b4s_vd max_exp = b4s_set1(B4V_MAX_EXP);
    const b4s_vd min_exp = b4s_set1(B4V_MIN_EXP);

    /* 1C-1: Poly gate depletion */
    for (int k = 0; k < nv; k++) {
        b4s_st(s->vgs_eff, k, b4s_ld(s->vgs, k));
        b4s_st(s->dvgs_eff_dvg, k, one);
        b4s_st(s->vgd_eff, k, b4s_ld(s->vgd, k));
        b4s_st(s->dvgd_eff_dvg, k, one);
    }
    if (pp->f_ngate_valid) {
        b4s_vm any_gs = vdupq_n_u64(0ULL), any_gd = vdupq_n_u64(0ULL);
        for (int k = 0; k < nv; k++) {
            b4s_vd pv = B4S_PP(vfb_plus_phi, k);
            b4s_vm m_fwd = b4s_ldm(s->m_fwd, k);
            b4s_vm mg = vcgtq_f64(b4s_ld(s->vgs, k), pv);
            b4s_vm md = vcgtq_f64(b4s_ld(s->vgd, k), pv);
            b4s_stm(s->mk0, k, mg);
            b4s_stm(s->mk1, k, md);
            if (pp->f_gidl_en) any_gs = vorrq_u64(any_gs, mg);
            else               any_gs = vorrq_u64(any_gs, vandq_u64(mg, m_fwd));
            if (pp->f_gisl_en) any_gd = vorrq_u64(any_gd, md);
            else               any_gd = vorrq_u64(any_gd, vbicq_u64(md, m_fwd));
        }
        if (b4s_any(any_gs)) {
            for (int k = 0; k < nv; k++) {
                b4s_vd vg = b4s_ld(s->vgs, k);
                b4s_vd T8 = vmaxnmq_f64(vg - B4S_PP(vfb_plus_phi, k), z0);
                b4s_vd invT1 = one / B4S_PP(polyT1, k);
                b4s_vd T4 = vsqrtq_f64(one + two * T8 * invT1);
                b4s_vd T2 = two * T8 / (T4 + one);
                b4s_vd T7 = b4s_set1(1.07) - half * T2 * T2 * invT1;
                b4s_vd T6 = vsqrtq_f64(T7 * T7 + b4s_set1(0.224));
                b4s_vd T5 = b4s_set1(1.12) - half * (T7 + T6);
                b4s_vd deff = one - (half - half / T4) * (one + T7 / T6);
                b4s_vm m = b4s_ldm(s->mk0, k);
                b4s_st(s->vgs_eff, k, vbslq_f64(m, vg - T5, vg));
                b4s_st(s->dvgs_eff_dvg, k, vbslq_f64(m, deff, one));
            }
        }
        if (b4s_any(any_gd)) {
            for (int k = 0; k < nv; k++) {
                b4s_vd vg = b4s_ld(s->vgd, k);
                b4s_vd T8 = vmaxnmq_f64(vg - B4S_PP(vfb_plus_phi, k), z0);
                b4s_vd invT1 = one / B4S_PP(polyT1, k);
                b4s_vd T4 = vsqrtq_f64(one + two * T8 * invT1);
                b4s_vd T2 = two * T8 / (T4 + one);
                b4s_vd T7 = b4s_set1(1.07) - half * T2 * T2 * invT1;
                b4s_vd T6 = vsqrtq_f64(T7 * T7 + b4s_set1(0.224));
                b4s_vd T5 = b4s_set1(1.12) - half * (T7 + T6);
                b4s_vd deff = one - (half - half / T4) * (one + T7 / T6);
                b4s_vm m = b4s_ldm(s->mk1, k);
                b4s_st(s->vgd_eff, k, vbslq_f64(m, vg - T5, vg));
                b4s_st(s->dvgd_eff_dvg, k, vbslq_f64(m, deff, one));
            }
        }
    }

    /* 1C-2: Vgs_eff, Vgst, inv_n, invT0, T10 numerator */
    b4s_vm any_mid1 = vdupq_n_u64(0ULL);
    for (int k = 0; k < nv; k++) {
        b4s_vm m_fwd = b4s_ldm(s->m_fwd, k);
        b4s_vd Vgs_e = vbslq_f64(m_fwd, b4s_ld(s->vgs_eff, k), b4s_ld(s->vgd_eff, k));
        b4s_vd dVgs_e = vbslq_f64(m_fwd, b4s_ld(s->dvgs_eff_dvg, k), b4s_ld(s->dvgd_eff_dvg, k));
        b4s_vd Vgst = Vgs_e - b4s_ld(s->Vth, k);
        b4s_vd nv_k = b4s_ld(s->n, k);
        b4s_vd inv_n = one / nv_k;
        b4s_vd vtm = B4S_PP(vtm, k);
        b4s_vd invT0 = inv_n * (one / vtm);
        b4s_vd mstar = B4S_PP(mstar, k);
        b4s_vd T1 = mstar * Vgst;
        b4s_vd T2 = T1 * invT0;
        b4s_vm m_hi = vcgtq_f64(T2, exp_th);
        b4s_vm m_lo = vcltq_f64(T2, nexp_th);
        b4s_vm m_mid = (~m_hi) & (~m_lo);
        any_mid1 = vorrq_u64(any_mid1, m_mid);
        b4s_vd t10_base = vtm * b4s_set1(B4V_LOG1P_MIN_EXP);
        b4s_st(s->Vgs_eff, k, Vgs_e);
        b4s_st(s->dVgs_eff_dVg, k, dVgs_e);
        b4s_st(s->Vgst, k, Vgst);
        b4s_st(s->t0, k, inv_n);
        b4s_st(s->t1, k, invT0);
        b4s_st(s->t2, k, T2);
        b4s_stm(s->mk0, k, m_mid);
        b4s_st(s->t4, k, vbslq_f64(m_hi, T1, t10_base * nv_k));
        b4s_st(s->t5, k, vbslq_f64(m_hi, mstar * dVgs_e, z0));
        b4s_st(s->t6, k, vbslq_f64(m_hi, -b4s_ld(s->dVth_dVd, k) * mstar, t10_base * b4s_ld(s->dn_dVd, k)));
        b4s_st(s->t7, k, vbslq_f64(m_hi, -b4s_ld(s->dVth_dVb, k) * mstar, t10_base * b4s_ld(s->dn_dVb, k)));
    }
    if (b4s_any(any_mid1)) {
        for (int k = 0; k < nv; k++) {
            b4s_vd ex = b4s_exp_cl(b4s_ld(s->t2, k), -B4V_EXP_THRESHOLD, B4V_EXP_THRESHOLD);
            b4s_st(s->t2, k, ex);
            b4s_st(s->t3, k, one + ex);
        }
        b4s_log_arr(s->Weff, s->t3, nv); /* scratch slot Weff */
        for (int k = 0; k < nv; k++) {
            b4s_vm m_mid = b4s_ldm(s->mk0, k);
            b4s_vd T3 = B4S_PP(vtm, k) * b4s_ld(s->Weff, k);
            b4s_vd dg0 = B4S_PP(mstar, k) * b4s_ld(s->t2, k) / b4s_ld(s->t3, k);
            b4s_vd Vgst = b4s_ld(s->Vgst, k);
            b4s_vd inv_n = b4s_ld(s->t0, k);
            b4s_vd dn_b = b4s_ld(s->dn_dVb, k);
            b4s_vd dn_d = b4s_ld(s->dn_dVd, k);
            b4s_st(s->t4, k, vbslq_f64(m_mid, b4s_ld(s->n, k) * T3, b4s_ld(s->t4, k)));
            b4s_st(s->t5, k, vbslq_f64(m_mid, dg0 * b4s_ld(s->dVgs_eff_dVg, k), b4s_ld(s->t5, k)));
            b4s_st(s->t6, k, vbslq_f64(m_mid, T3 * dn_d - dg0 * (b4s_ld(s->dVth_dVd, k) + Vgst * dn_d * inv_n), b4s_ld(s->t6, k)));
            b4s_st(s->t7, k, vbslq_f64(m_mid, T3 * dn_b - dg0 * (b4s_ld(s->dVth_dVb, k) + Vgst * dn_b * inv_n), b4s_ld(s->t7, k)));
        }
    }

    /* 1C-3: T9 denominator + final Vgsteff & derivs */
    b4s_vm any_mid2 = vdupq_n_u64(0ULL);
    for (int k = 0; k < nv; k++) {
        b4s_vd mstar = B4S_PP(mstar, k);
        b4s_vd T1b = B4S_PP(voffcbn, k) - (one - mstar) * b4s_ld(s->Vgst, k);
        b4s_vd T2b = T1b * b4s_ld(s->t1, k);
        b4s_vm m2_lo = vcltq_f64(T2b, nexp_th);
        b4s_vm m2_hi = vcgtq_f64(T2b, exp_th);
        b4s_vm m2_mid = (~m2_lo) & (~m2_hi);
        any_mid2 = vorrq_u64(any_mid2, m2_mid);
        b4s_vd T3_cl = B4S_PP(coxe_ov_cdep0, k) * vbslq_f64(m2_lo, min_exp, max_exp);
        b4s_st(s->t0, k, T1b);
        b4s_st(s->t2, k, T2b);
        b4s_stm(s->mk1, k, m2_mid);
        /* scratch slots Weff/dWeff_dVg/dWeff_dVb/Rds hold T9, dT9g, dT9d, dT9b */
        b4s_st(s->Weff, k, mstar + T3_cl * b4s_ld(s->n, k));
        b4s_st(s->dWeff_dVg, k, z0);
        b4s_st(s->dWeff_dVb, k, b4s_ld(s->dn_dVd, k) * T3_cl);
        b4s_st(s->Rds, k, b4s_ld(s->dn_dVb, k) * T3_cl);
    }
    if (b4s_any(any_mid2)) {
        for (int k = 0; k < nv; k++) {
            b4s_vd ex = b4s_exp_cl(b4s_ld(s->t2, k), -B4V_EXP_THRESHOLD, B4V_EXP_THRESHOLD);
            b4s_vm m2 = b4s_ldm(s->mk1, k);
            b4s_vd coc = B4S_PP(coxe_ov_cdep0, k);
            b4s_vd mstar = B4S_PP(mstar, k);
            b4s_vd T4 = coc * ex;
            b4s_vd T5 = b4s_ld(s->t0, k) * T4 * b4s_ld(s->t1, k);
            b4s_vd dg0 = (coc * (mstar - one) / B4S_PP(vtm, k)) * ex;
            b4s_vd dn_b = b4s_ld(s->dn_dVb, k);
            b4s_vd dn_d = b4s_ld(s->dn_dVd, k);
            b4s_st(s->Weff, k, vbslq_f64(m2, mstar + b4s_ld(s->n, k) * T4, b4s_ld(s->Weff, k)));
            b4s_st(s->dWeff_dVg, k, vbslq_f64(m2, dg0 * b4s_ld(s->dVgs_eff_dVg, k), b4s_ld(s->dWeff_dVg, k)));
            b4s_st(s->dWeff_dVb, k, vbslq_f64(m2, T4 * dn_d - dg0 * b4s_ld(s->dVth_dVd, k) - T5 * dn_d, b4s_ld(s->dWeff_dVb, k)));
            b4s_st(s->Rds, k, vbslq_f64(m2, T4 * dn_b - dg0 * b4s_ld(s->dVth_dVb, k) - T5 * dn_b, b4s_ld(s->Rds, k)));
        }
    }
    for (int k = 0; k < nv; k++) {
        b4s_vd T9 = b4s_ld(s->Weff, k);
        b4s_vd invT9 = one / T9;
        b4s_vd invT9sq = invT9 * invT9;
        b4s_vd T10 = b4s_ld(s->t4, k);
        b4s_st(s->Vgsteff, k, T10 * invT9);
        b4s_st(s->dVgsteff_dVg, k, (T9 * b4s_ld(s->t5, k) - T10 * b4s_ld(s->dWeff_dVg, k)) * invT9sq);
        b4s_st(s->dVgsteff_dVd, k, (T9 * b4s_ld(s->t6, k) - T10 * b4s_ld(s->dWeff_dVb, k)) * invT9sq);
        b4s_st(s->dVgsteff_dVb, k, (T9 * b4s_ld(s->t7, k) - T10 * b4s_ld(s->Rds, k)) * invT9sq);
    }
}

/* ========================================================================= */
/* Stage 1D: Weff, Rds, Abulk0, Abulk                                        */
/* ========================================================================= */
__attribute__((noinline))
static void
B4S_FN(b4s_s1d_weff_rds_abulk)(B4S_PP_ARGS, BSIM4Soa24 * restrict s, int nv)
{
    const b4s_vd one = b4s_set1(1.0);
    const b4s_vd two = b4s_set1(2.0);

    /* 1D-1: Weff + rare < 2e-8 clamp */
    b4s_vm any_w = vdupq_n_u64(0ULL);
    for (int k = 0; k < nv; k++) {
        b4s_vd T9_phi = b4s_ld(s->sqrtPhis, k) - B4S_PP(sqrtPhi, k);
        b4s_vd dwg = B4S_PP(dwg, k);
        b4s_vd dwb = B4S_PP(dwb, k);
        b4s_vd Weff = B4S_PP(weff, k) - two * (dwg * b4s_ld(s->Vgsteff, k) + dwb * T9_phi);
        any_w = vorrq_u64(any_w, vcltq_f64(Weff, b4s_set1(2.0e-8)));
        b4s_st(s->t0, k, T9_phi);
        b4s_st(s->Weff, k, Weff);
        b4s_st(s->dWeff_dVg, k, -two * dwg);
        b4s_st(s->dWeff_dVb, k, -two * dwb * b4s_ld(s->dsqrtPhis_dVb, k));
    }
    if (__builtin_expect(b4s_any(any_w), 0)) {
        for (int k = 0; k < nv; k++) {
            b4s_vd Weff = b4s_ld(s->Weff, k);
            b4s_vm m_w = vcltq_f64(Weff, b4s_set1(2.0e-8));
            b4s_vd T0 = one / (b4s_set1(6.0e-8) - two * Weff);
            b4s_vd T0s = T0 * T0 * b4s_set1(4.0e-16);
            b4s_st(s->Weff, k, vbslq_f64(m_w, b4s_set1(2.0e-8) * (b4s_set1(4.0e-8) - Weff) * T0, Weff));
            b4s_st(s->dWeff_dVg, k, vbslq_f64(m_w, b4s_ld(s->dWeff_dVg, k) * T0s, b4s_ld(s->dWeff_dVg, k)));
            b4s_st(s->dWeff_dVb, k, vbslq_f64(m_w, b4s_ld(s->dWeff_dVb, k) * T0s, b4s_ld(s->dWeff_dVb, k)));
        }
    }

    /* 1D-2: Rds */
    for (int k = 0; k < nv; k++) {
        b4s_vd prwg = B4S_PP(prwg, k);
        b4s_vd invT0 = one / (one + prwg * b4s_ld(s->Vgsteff, k));
        b4s_vd dT0_g = -prwg * invT0 * invT0;
        b4s_vd prwb = B4S_PP(prwb, k);
        b4s_vd T2 = invT0 + prwb * b4s_ld(s->t0, k);
        b4s_vd sq = vsqrtq_f64(T2 * T2 + b4s_set1(0.01));
        b4s_vd T3 = T2 + sq;
        b4s_vd dT3_base = one + T2 / (T3 - T2);
        b4s_vd r0h = B4S_PP(rds0_half, k);
        b4s_st(s->Rds, k, B4S_PP(rdswmin, k) + T3 * r0h);
        b4s_st(s->dRds_dVg, k, r0h * dT3_base * dT0_g);
        b4s_st(s->dRds_dVb, k, r0h * dT3_base * (prwb * b4s_ld(s->dsqrtPhis_dVb, k)));
    }

    /* 1D-3: Abulk0, Abulk + rare clamps + keta factor */
    b4s_vm any_ab = vdupq_n_u64(0ULL);
    for (int k = 0; k < nv; k++) {
        b4s_vd isqP = b4s_ld(s->invSqrtPhis, k);
        b4s_vd T9 = (b4s_set1(0.5) * B4S_PP(k1ox, k) * B4S_PP(lpebFactor, k)) * isqP;
        b4s_vd T1 = T9 + (B4S_PP(k2ox, k) - B4S_PP(k3b, k) * B4S_PP(vthNarrowW, k));
        b4s_vd dT1_b = -T9 * isqP * b4s_ld(s->dsqrtPhis_dVb, k);

        b4s_vd T9x = vsqrtq_f64(B4S_PP(xj, k) * b4s_ld(s->Xdep, k));
        b4s_vd leff = B4S_PP(leff, k);
        b4s_vd inv_tmp1 = one / (leff + two * T9x);
        b4s_vd T5 = leff * inv_tmp1;
        b4s_vd tmp2 = B4S_PP(a0, k) * T5;
        b4s_vd T2 = tmp2 + B4S_PP(b0_ov_wb1, k);
        b4s_vd dT2_b = -T9x * inv_tmp1 * b4s_ld(s->invXdep, k) * b4s_ld(s->dXdep_dVb, k);
        b4s_vd T7 = T5 * T5 * T5;

        b4s_vd Ab0 = one + T1 * T2;
        b4s_vd dAb0_b = T1 * tmp2 * dT2_b + T2 * dT1_b;
        b4s_vd T8 = B4S_PP(ags_a0, k) * T7;
        b4s_vd dAb_g = -T1 * T8;
        b4s_vd Vgsteff = b4s_ld(s->Vgsteff, k);
        b4s_vd Ab = Ab0 + dAb_g * Vgsteff;
        b4s_vd dAb_b = dAb0_b - T8 * Vgsteff * (dT1_b + b4s_set1(3.0) * T1 * dT2_b);

        any_ab = vorrq_u64(any_ab, vorrq_u64(vcltq_f64(Ab0, b4s_set1(0.1)), vcltq_f64(Ab, b4s_set1(0.1))));
        b4s_st(s->Abulk0, k, Ab0);
        b4s_st(s->dAbulk0_dVb, k, dAb0_b);
        b4s_st(s->Abulk, k, Ab);
        b4s_st(s->dAbulk_dVg, k, dAb_g);
        b4s_st(s->dAbulk_dVb, k, dAb_b);
    }
    if (__builtin_expect(b4s_any(any_ab), 0)) {
        for (int k = 0; k < nv; k++) {
            b4s_vd Ab0 = b4s_ld(s->Abulk0, k);
            b4s_vm m_a0 = vcltq_f64(Ab0, b4s_set1(0.1));
            b4s_vd Ta = one / (b4s_set1(3.0) - b4s_set1(20.0) * Ab0);
            b4s_st(s->Abulk0, k, vbslq_f64(m_a0, (b4s_set1(0.2) - Ab0) * Ta, Ab0));
            b4s_st(s->dAbulk0_dVb, k, vbslq_f64(m_a0, b4s_ld(s->dAbulk0_dVb, k) * Ta * Ta, b4s_ld(s->dAbulk0_dVb, k)));

            b4s_vd Ab = b4s_ld(s->Abulk, k);
            b4s_vm m_ab = vcltq_f64(Ab, b4s_set1(0.1));
            b4s_vd Tb = one / (b4s_set1(3.0) - b4s_set1(20.0) * Ab);
            b4s_vd Tbsq = Tb * Tb;
            b4s_st(s->Abulk, k, vbslq_f64(m_ab, (b4s_set1(0.2) - Ab) * Tb, Ab));
            b4s_st(s->dAbulk_dVb, k, vbslq_f64(m_ab, b4s_ld(s->dAbulk_dVb, k) * Tbsq, b4s_ld(s->dAbulk_dVb, k)));
            b4s_st(s->dAbulk_dVg, k, vbslq_f64(m_ab, b4s_ld(s->dAbulk_dVg, k) * Tbsq, b4s_ld(s->dAbulk_dVg, k)));
        }
    }

    b4s_vm any_k = vdupq_n_u64(0ULL);
    for (int k = 0; k < nv; k++) {
        b4s_vd keta = B4S_PP(keta, k);
        b4s_vd Tk = keta * b4s_ld(s->Vbseff, k);
        any_k = vorrq_u64(any_k, vcltq_f64(Tk, b4s_set1(-0.9)));
        b4s_vd T0 = one / (one + Tk);
        b4s_st(s->t0, k, Tk);
        b4s_st(s->t1, k, T0);
        b4s_st(s->t2, k, -keta * T0 * T0);
    }
    if (__builtin_expect(b4s_any(any_k), 0)) {
        for (int k = 0; k < nv; k++) {
            b4s_vd Tk = b4s_ld(s->t0, k);
            b4s_vm m_k = vcgeq_f64(Tk, b4s_set1(-0.9));
            b4s_vd T1k = one / (b4s_set1(0.8) + Tk);
            b4s_st(s->t1, k, vbslq_f64(m_k, b4s_ld(s->t1, k), (b4s_set1(17.0) + b4s_set1(20.0) * Tk) * T1k));
            b4s_st(s->t2, k, vbslq_f64(m_k, b4s_ld(s->t2, k), -B4S_PP(keta, k) * T1k * T1k));
        }
    }
    for (int k = 0; k < nv; k++) {
        b4s_vd T0 = b4s_ld(s->t1, k);
        b4s_vd dT0 = b4s_ld(s->t2, k);
        b4s_vd Ab = b4s_ld(s->Abulk, k);
        b4s_vd Ab0 = b4s_ld(s->Abulk0, k);
        b4s_st(s->dAbulk_dVg, k, b4s_ld(s->dAbulk_dVg, k) * T0);
        b4s_st(s->dAbulk_dVb, k, b4s_ld(s->dAbulk_dVb, k) * T0 + Ab * dT0);
        b4s_st(s->dAbulk0_dVb, k, b4s_ld(s->dAbulk0_dVb, k) * T0 + Ab0 * dT0);
        b4s_st(s->Abulk, k, Ab * T0);
        b4s_st(s->Abulk0, k, Ab0 * T0);
    }
}

/* ========================================================================= */
/* Stage 1E: Mobility, EsatL, Lambda, Vdsat, Vdseff, Velocity Overshoot      */
/* ========================================================================= */
__attribute__((noinline))
static void
B4S_FN(b4s_s1e_mob_vdseff)(B4S_PP_ARGS, BSIM4Soa24 * restrict s, int nv)
{
    const b4s_vd z0 = b4s_set1(0.0);
    const b4s_vd one = b4s_set1(1.0);
    const b4s_vd half = b4s_set1(0.5);
    const b4s_vd two = b4s_set1(2.0);

    /* 1E-1: Mobility Denominator & ueff */
    b4s_vm any_den = vdupq_n_u64(0ULL);
    for (int k = 0; k < nv; k++) {
        b4s_vd Vgsteff = b4s_ld(s->Vgsteff, k);
        b4s_vd Vth = b4s_ld(s->Vth, k);
        b4s_vd T0 = Vgsteff + Vth + Vth;
        b4s_vd uc = B4S_PP(uc, k);
        b4s_vd T2 = B4S_PP(ua, k) + uc * b4s_ld(s->Vbseff, k);
        b4s_vd invToxe = B4S_PP(invToxe, k);
        b4s_vd ub = B4S_PP(ub, k);
        b4s_vd T3 = T0 * invToxe;
        b4s_vd T5, dDg, dDd, dDb;
        if (!pp->has_ud) {
            T5 = T3 * (T2 + ub * T3);
            dDg = (T2 + two * ub * T3) * invToxe;
            dDd = dDg * two * b4s_ld(s->dVth_dVd, k);
            dDb = dDg * two * b4s_ld(s->dVth_dVb, k) + uc * T3;
        } else if (!pp->is_v6) {
            b4s_vd invT3 = one / T3;
            b4s_vd T6 = B4S_PP(ud, k) * invT3 * invT3 * Vth * Vth;
            T5 = T3 * (T2 + ub * T3) + T6;
            b4s_vd T7 = -two * T6 / T0;
            dDg = (T2 + two * ub * T3) * invToxe + T7;
            dDd = dDg * two * b4s_ld(s->dVth_dVd, k);
            dDb = dDg * two * b4s_ld(s->dVth_dVb, k) + uc * T3;
        } else {
            b4s_vd T12 = vsqrtq_f64(Vth * Vth + b4s_set1(0.0001));
            b4s_vd T9 = one / (Vgsteff + two * T12);
            b4s_vd T10 = T9 * B4S_PP(toxe, k);
            b4s_vd T8 = B4S_PP(ud, k) * T10 * T10 * Vth;
            b4s_vd T6 = T8 * Vth;
            T5 = T3 * (T2 + ub * T3) + T6;
            b4s_vd T7 = -two * T6 * T9;
            b4s_vd T11 = T7 * Vth / T12;
            b4s_vd base_g = (T2 + two * ub * T3) * invToxe;
            b4s_vd T13 = two * (base_g + T11 + T8);
            dDd = T13 * b4s_ld(s->dVth_dVd, k);
            dDb = T13 * b4s_ld(s->dVth_dVb, k) + uc * T3;
            dDg = base_g + T7;
        }
        any_den = vorrq_u64(any_den, vcltq_f64(T5, b4s_set1(-0.8)));
        b4s_st(s->t0, k, T5);
        b4s_st(s->t1, k, one + T5);
        b4s_st(s->t2, k, dDg);
        b4s_st(s->t3, k, dDd);
        b4s_st(s->t4, k, dDb);
    }
    if (__builtin_expect(b4s_any(any_den), 0)) {
        for (int k = 0; k < nv; k++) {
            b4s_vd T5 = b4s_ld(s->t0, k);
            b4s_vm m_den = vcgeq_f64(T5, b4s_set1(-0.8));
            b4s_vd T9 = one / (b4s_set1(7.0) + b4s_set1(10.0) * T5);
            b4s_vd T9sq = T9 * T9;
            b4s_st(s->t1, k, vbslq_f64(m_den, b4s_ld(s->t1, k), (b4s_set1(0.6) + T5) * T9));
            b4s_st(s->t2, k, vbslq_f64(m_den, b4s_ld(s->t2, k), b4s_ld(s->t2, k) * T9sq));
            b4s_st(s->t3, k, vbslq_f64(m_den, b4s_ld(s->t3, k), b4s_ld(s->t3, k) * T9sq));
            b4s_st(s->t4, k, vbslq_f64(m_den, b4s_ld(s->t4, k), b4s_ld(s->t4, k) * T9sq));
        }
    }

    /* 1E-2: ueff, EsatL, WVCoxRds, Vgst2Vtm, tmp2_rw, tmp3_rw */
    for (int k = 0; k < nv; k++) {
        b4s_vd Denomi = b4s_ld(s->t1, k);
        b4s_vd invDen = one / Denomi;
        b4s_vd u0t = B4S_PP(u0temp, k);
        b4s_vd ueff = u0t * invDen;
        b4s_vd inv_u = Denomi * (one / u0t);
        b4s_vd m_u_inv = -ueff * invDen;
        b4s_vd du_g = m_u_inv * b4s_ld(s->t2, k);
        b4s_vd du_d = m_u_inv * b4s_ld(s->t3, k);
        b4s_vd du_b = m_u_inv * b4s_ld(s->t4, k);

        b4s_vd vsat = B4S_PP(vsattemp, k);
        b4s_vd Esat = (two * vsat) * inv_u;
        b4s_vd EsatL = Esat * B4S_PP(leff, k);
        b4s_vd T0_es = -EsatL * inv_u;

        b4s_vd Weff = b4s_ld(s->Weff, k);
        b4s_vd Rds = b4s_ld(s->Rds, k);
        b4s_vd invWeff = one / Weff;
        b4s_vm m_rds = vcgtq_f64(Rds, z0);
        b4s_vd invRds = vbslq_f64(m_rds, one / vmaxnmq_f64(Rds, b4s_set1(1.0e-300)), z0);

        b4s_st(s->ueff, k, ueff);
        b4s_st(s->inv_ueff, k, inv_u);
        b4s_st(s->dueff_dVg, k, du_g);
        b4s_st(s->dueff_dVd, k, du_d);
        b4s_st(s->dueff_dVb, k, du_b);
        b4s_st(s->Esat, k, Esat);
        b4s_st(s->EsatL, k, EsatL);
        b4s_st(s->dEsatL_dVg, k, T0_es * du_g);
        b4s_st(s->dEsatL_dVd, k, T0_es * du_d);
        b4s_st(s->dEsatL_dVb, k, T0_es * du_b);
        b4s_st(s->WVCoxRds, k, Weff * (vsat * B4S_PP(coxe, k)) * Rds);
        b4s_st(s->Vgst2Vtm, k, b4s_ld(s->Vgsteff, k) + two * B4S_PP(vtm, k));
        b4s_st(s->tmp2_rw, k, b4s_ld(s->dRds_dVg, k) * invRds + b4s_ld(s->dWeff_dVg, k) * invWeff);
        b4s_st(s->tmp3_rw, k, b4s_ld(s->dRds_dVb, k) * invRds + b4s_ld(s->dWeff_dVb, k) * invWeff);
    }

    /* 1E-3: Lambda + Vdsat */
    for (int k = 0; k < nv; k++) {
        b4s_vd Lam = B4S_PP(a2, k);
        b4s_vd dLam = z0;
        if (pp->f_has_a1) {
            b4s_vd a1 = B4S_PP(a1, k);
            b4s_vd a2 = B4S_PP(a2, k);
            b4s_vd Vgsteff = b4s_ld(s->Vgsteff, k);
            b4s_vm m_pos = vcgtq_f64(a1, z0);
            b4s_vm m_neg = vcltq_f64(a1, z0);
            if (b4s_any(m_pos)) {
                b4s_vd T0 = one - a2;
                b4s_vd T1 = T0 - a1 * Vgsteff - b4s_set1(0.0001);
                b4s_vd T2 = vsqrtq_f64(vmaxnmq_f64(T1 * T1 + b4s_set1(0.0004) * T0, b4s_set1(1.0e-300)));
                Lam = vbslq_f64(m_pos, a2 + T0 - half * (T1 + T2), Lam);
                dLam = vbslq_f64(m_pos, half * a1 * (one + T1 / T2), dLam);
            }
            if (b4s_any(m_neg)) {
                b4s_vd T1 = a2 + a1 * Vgsteff - b4s_set1(0.0001);
                b4s_vd T2 = vsqrtq_f64(vmaxnmq_f64(T1 * T1 + b4s_set1(0.0004) * a2, b4s_set1(1.0e-300)));
                Lam = vbslq_f64(m_neg, half * (T1 + T2), Lam);
                dLam = vbslq_f64(m_neg, half * a1 * (one + T1 / T2), dLam);
            }
        }
        b4s_st(s->Lambda, k, Lam);
        b4s_st(s->t0, k, dLam);
    }

    b4s_vm any_nonsimple = vdupq_n_u64(0ULL);
    for (int k = 0; k < nv; k++) {
        b4s_vm m_s = vandq_u64(vceqq_f64(b4s_ld(s->Rds, k), z0), vceqq_f64(b4s_ld(s->Lambda, k), one));
        b4s_stm(s->mk0, k, m_s);
        any_nonsimple = vorrq_u64(any_nonsimple, ~m_s);
    }
    if (!b4s_any(any_nonsimple)) {
        for (int k = 0; k < nv; k++) {
            b4s_vd Ab = b4s_ld(s->Abulk, k);
            b4s_vd EL = b4s_ld(s->EsatL, k);
            b4s_vd V2 = b4s_ld(s->Vgst2Vtm, k);
            b4s_vd T0 = one / (Ab * EL + V2);
            b4s_vd T1 = T0 * T0;
            b4s_vd T2 = V2 * T0;
            b4s_vd T3 = EL * V2;
            b4s_vd dEL_g = b4s_ld(s->dEsatL_dVg, k), dEL_d = b4s_ld(s->dEsatL_dVd, k), dEL_b = b4s_ld(s->dEsatL_dVb, k);
            b4s_vd dT0_g = -(Ab * dEL_g + EL * b4s_ld(s->dAbulk_dVg, k) + one) * T1;
            b4s_vd dT0_d = -(Ab * dEL_d) * T1;
            b4s_vd dT0_b = -(Ab * dEL_b + b4s_ld(s->dAbulk_dVb, k) * EL) * T1;
            b4s_st(s->tmp1_lam, k, z0);
            b4s_st(s->Vdsat, k, T3 * T0);
            b4s_st(s->dVdsat_dVg, k, T3 * dT0_g + T2 * dEL_g + EL * T0);
            b4s_st(s->dVdsat_dVd, k, T3 * dT0_d + T2 * dEL_d);
            b4s_st(s->dVdsat_dVb, k, T3 * dT0_b + T2 * dEL_b);
        }
    } else {
        for (int k = 0; k < nv; k++) {
            b4s_vm m_simple = b4s_ldm(s->mk0, k);
            b4s_vd Ab = b4s_ld(s->Abulk, k), dAb_g = b4s_ld(s->dAbulk_dVg, k), dAb_b = b4s_ld(s->dAbulk_dVb, k);
            b4s_vd EL = b4s_ld(s->EsatL, k), dEL_g = b4s_ld(s->dEsatL_dVg, k), dEL_d = b4s_ld(s->dEsatL_dVd, k), dEL_b = b4s_ld(s->dEsatL_dVb, k);
            b4s_vd V2 = b4s_ld(s->Vgst2Vtm, k);
            b4s_vd WVR = b4s_ld(s->WVCoxRds, k);
            b4s_vd t2rw = b4s_ld(s->tmp2_rw, k), t3rw = b4s_ld(s->tmp3_rw, k);
            b4s_vd invLam = one / b4s_ld(s->Lambda, k);
            b4s_vd twoInvM1 = two * invLam - one;
            b4s_vd invLamM1 = invLam - one;
            b4s_vd t1l = b4s_ld(s->t0, k) * invLam * invLam;
            b4s_vd T9 = Ab * WVR;
            b4s_vd T8 = Ab * T9;
            b4s_vd T7 = V2 * T9;
            b4s_vd T6 = V2 * WVR;
            b4s_vd T0 = two * Ab * (T9 - one + invLam);
            b4s_vd dT0_g = two * (T8 * t2rw - Ab * t1l + (two * T9 + invLamM1) * dAb_g);
            b4s_vd dT0_b = two * (two * T9 * dAb_b + T8 * t3rw + invLamM1 * dAb_b);
            b4s_vd T1 = V2 * twoInvM1 + Ab * EL + b4s_set1(3.0) * T7;
            b4s_vd dT1_g = twoInvM1 - two * V2 * t1l + Ab * dEL_g + EL * dAb_g + b4s_set1(3.0) * (T9 + T7 * t2rw + T6 * dAb_g);
            b4s_vd dT1_b = Ab * dEL_b + EL * dAb_b + b4s_set1(3.0) * (T6 * dAb_b + T7 * t3rw);
            b4s_vd dT1_d = Ab * dEL_d;
            b4s_vd T2 = V2 * (EL + two * T6);
            b4s_vd dT2_g = EL + V2 * dEL_g + T6 * (b4s_set1(4.0) + two * V2 * t2rw);
            b4s_vd dT2_b = V2 * (dEL_b + two * T6 * t3rw);
            b4s_vd dT2_d = V2 * dEL_d;
            b4s_vd T3 = vsqrtq_f64(vmaxnmq_f64(T1 * T1 - two * T0 * T2, b4s_set1(1.0e-300)));
            b4s_vd invT0 = one / vbslq_f64(m_simple, one, T0);
            b4s_vd invT3 = one / T3;
            b4s_vd Vdsat = (T1 - T3) * invT0;
            b4s_vd dVg = (dT1_g - (T1 * dT1_g - dT0_g * T2 - T0 * dT2_g) * invT3 - Vdsat * dT0_g) * invT0;
            b4s_vd dVb = (dT1_b - (T1 * dT1_b - dT0_b * T2 - T0 * dT2_b) * invT3 - Vdsat * dT0_b) * invT0;
            b4s_vd dVd = (dT1_d - (T1 * dT1_d - T0 * dT2_d) * invT3) * invT0;
            if (__builtin_expect(b4s_any(m_simple), 0)) {
                b4s_vd sT0 = one / (Ab * EL + V2);
                b4s_vd sT1 = sT0 * sT0, sT2 = V2 * sT0, sT3 = EL * V2;
                b4s_vd sdT0g = -(Ab * dEL_g + EL * dAb_g + one) * sT1;
                b4s_vd sdT0d = -(Ab * dEL_d) * sT1;
                b4s_vd sdT0b = -(Ab * dEL_b + dAb_b * EL) * sT1;
                Vdsat = vbslq_f64(m_simple, sT3 * sT0, Vdsat);
                dVg = vbslq_f64(m_simple, sT3 * sdT0g + sT2 * dEL_g + EL * sT0, dVg);
                dVd = vbslq_f64(m_simple, sT3 * sdT0d + sT2 * dEL_d, dVd);
                dVb = vbslq_f64(m_simple, sT3 * sdT0b + sT2 * dEL_b, dVb);
                t1l = vbslq_f64(m_simple, z0, t1l);
            }
            b4s_st(s->tmp1_lam, k, t1l);
            b4s_st(s->Vdsat, k, Vdsat);
            b4s_st(s->dVdsat_dVg, k, dVg);
            b4s_st(s->dVdsat_dVd, k, dVd);
            b4s_st(s->dVdsat_dVb, k, dVb);
        }
    }

    /* 1E-4: Vdseff + diffVds */
    b4s_vm any_vds_lt = vdupq_n_u64(0ULL);
    for (int k = 0; k < nv; k++) {
        b4s_vd Vdsat = b4s_ld(s->Vdsat, k);
        b4s_vd Vds = b4s_ld(s->Vds, k);
        b4s_vd delta = B4S_PP(delta, k);
        b4s_vd T1 = Vdsat - Vds - delta;
        b4s_vd T2 = vsqrtq_f64(T1 * T1 + b4s_set1(4.0) * delta * Vdsat);
        b4s_vd invT2 = one / T2;
        b4s_vd T0 = T1 * invT2;
        b4s_vd T9 = two * delta;
        b4s_vd T3 = T9 * invT2;
        b4s_vd dVg = b4s_ld(s->dVdsat_dVg, k);
        b4s_vd dVd = b4s_ld(s->dVdsat_dVd, k);
        b4s_vd dVb = b4s_ld(s->dVdsat_dVb, k);
        b4s_vd dT2_g = T0 * dVg + T3 * dVg;
        b4s_vd dT2_d = T0 * (dVd - one) + T3 * dVd;
        b4s_vd dT2_b = T0 * dVb + T3 * dVb;
        any_vds_lt = vorrq_u64(any_vds_lt, vcltq_f64(T1, z0));
        b4s_st(s->t0, k, T1);
        b4s_st(s->t1, k, T2);
        b4s_st(s->t2, k, dT2_g);
        b4s_st(s->t3, k, dT2_d);
        b4s_st(s->t4, k, dT2_b);
        b4s_st(s->Vdseff, k, Vdsat - half * (T1 + T2));
        b4s_st(s->dVdseff_dVg, k, dVg - half * (dVg + dT2_g));
        b4s_st(s->dVdseff_dVd, k, dVd - half * ((dVd - one) + dT2_d));
        b4s_st(s->dVdseff_dVb, k, dVb - half * (dVb + dT2_b));
    }
    if (__builtin_expect(b4s_any(any_vds_lt), 0)) {
        for (int k = 0; k < nv; k++) {
            b4s_vd T1 = b4s_ld(s->t0, k);
            b4s_vm m_ge = vcgeq_f64(T1, z0);
            b4s_vd T2 = b4s_ld(s->t1, k);
            b4s_vd Vdsat = b4s_ld(s->Vdsat, k);
            b4s_vd inv_diff = one / (T2 - T1);
            b4s_vd T4 = (two * B4S_PP(delta, k)) * inv_diff;
            b4s_vd T5 = one - T4;
            b4s_vd T6 = Vdsat * T4 * inv_diff;
            b4s_vd dVg = b4s_ld(s->dVdsat_dVg, k);
            b4s_vd dVd = b4s_ld(s->dVdsat_dVd, k);
            b4s_vd dVb = b4s_ld(s->dVdsat_dVb, k);
            b4s_st(s->Vdseff, k, vbslq_f64(m_ge, b4s_ld(s->Vdseff, k), Vdsat * T5));
            b4s_st(s->dVdseff_dVg, k, vbslq_f64(m_ge, b4s_ld(s->dVdseff_dVg, k), dVg * T5 + T6 * (b4s_ld(s->t2, k) - dVg)));
            b4s_st(s->dVdseff_dVd, k, vbslq_f64(m_ge, b4s_ld(s->dVdseff_dVd, k), dVd * T5 + T6 * (b4s_ld(s->t3, k) - (dVd - one))));
            b4s_st(s->dVdseff_dVb, k, vbslq_f64(m_ge, b4s_ld(s->dVdseff_dVb, k), dVb * T5 + T6 * (b4s_ld(s->t4, k) - dVb)));
        }
    }
    for (int k = 0; k < nv; k++) {
        b4s_vd Vds = b4s_ld(s->Vds, k);
        b4s_vm m_0 = vceqq_f64(Vds, z0);
        b4s_vd Vdseff = vminnmq_f64(vbslq_f64(m_0, z0, b4s_ld(s->Vdseff, k)), Vds);
        b4s_st(s->Vdseff, k, Vdseff);
        b4s_st(s->dVdseff_dVg, k, vbslq_f64(m_0, z0, b4s_ld(s->dVdseff_dVg, k)));
        b4s_st(s->dVdseff_dVb, k, vbslq_f64(m_0, z0, b4s_ld(s->dVdseff_dVb, k)));
        b4s_st(s->diffVds, k, Vds - Vdseff);
    }

    /* 1E-5: Optional Velocity Overshoot (lambda > 0) */
    if (pp->f_lambda) {
        for (int k = 0; k < nv; k++) {
            b4s_vd leff = B4S_PP(leff, k);
            b4s_vd T1 = leff * b4s_ld(s->ueff, k);
            b4s_vd T2 = B4S_PP(lambda, k) / T1;
            b4s_vd T3 = (-T2 / T1) * leff;
            b4s_vd dT2_d = T3 * b4s_ld(s->dueff_dVd, k);
            b4s_vd dT2_g = T3 * b4s_ld(s->dueff_dVg, k);
            b4s_vd dT2_b = T3 * b4s_ld(s->dueff_dVb, k);
            b4s_vd EsatL = b4s_ld(s->EsatL, k);
            b4s_vd T5 = one / (b4s_ld(s->Esat, k) * B4S_PP(litl, k));
            b4s_vd T4 = -T5 / EsatL;
            b4s_vd diffVds = b4s_ld(s->diffVds, k);
            b4s_vd dEL_g = b4s_ld(s->dEsatL_dVg, k), dEL_d = b4s_ld(s->dEsatL_dVd, k), dEL_b = b4s_ld(s->dEsatL_dVb, k);
            b4s_vd T6 = one + diffVds * T5;
            b4s_vd dT6_g = (dEL_g * T4) * diffVds - b4s_ld(s->dVdseff_dVg, k) * T5;
            b4s_vd dT6_d = (dEL_d * T4) * diffVds + (one - b4s_ld(s->dVdseff_dVd, k)) * T5;
            b4s_vd dT6_b = (dEL_b * T4) * diffVds - b4s_ld(s->dVdseff_dVb, k) * T5;
            b4s_vd T7 = two / (T6 * T6 + one);
            b4s_vd T8 = one - T7;
            b4s_vd T9 = T6 * T7 * T7;
            b4s_vd T10 = one + T2 * T8;
            b4s_vm m_eq1 = vceqq_f64(T10, one);
            b4s_vd dT10_g = vbslq_f64(m_eq1, z0, dT2_g * T8 + T2 * T9 * dT6_g);
            b4s_vd dT10_d = vbslq_f64(m_eq1, z0, dT2_d * T8 + T2 * T9 * dT6_d);
            b4s_vd dT10_b = vbslq_f64(m_eq1, z0, dT2_b * T8 + T2 * T9 * dT6_b);
            b4s_st(s->dEsatL_dVg, k, dEL_g * T10 + EsatL * dT10_g);
            b4s_st(s->dEsatL_dVd, k, dEL_d * T10 + EsatL * dT10_d);
            b4s_st(s->dEsatL_dVb, k, dEL_b * T10 + EsatL * dT10_b);
            b4s_vd nEL = EsatL * T10;
            b4s_st(s->EsatL, k, nEL);
            if (pp->is_v6) b4s_st(s->Esat, k, nEL * B4S_PP(invLeff, k));
        }
    }
}

/* ========================================================================= */
/* Stage 2A: Vasat, Idl, FP, Pvag, CLM, DIBL, DITS, SCBE, Idsa               */
/* ========================================================================= */
__attribute__((noinline))
static void
B4S_FN(b4s_s2a_vasat_idl_va)(B4S_PP_ARGS, BSIM4Soa24 * restrict s, int nv)
{
    const b4s_vd z0 = b4s_set1(0.0);
    const b4s_vd one = b4s_set1(1.0);
    const b4s_vd half = b4s_set1(0.5);
    const b4s_vd two = b4s_set1(2.0);
    const b4s_vd max_exp = b4s_set1(B4V_MAX_EXP);
    const b4s_vd exp_th = b4s_set1(B4V_EXP_THRESHOLD);
    const b4s_vd epssi = b4s_set1(B4V_EPSSI);

    /* 2A-1: invVgst2Vtm, invEsatL, Vasat */
    for (int k = 0; k < nv; k++) {
        b4s_vd invV2 = one / b4s_ld(s->Vgst2Vtm, k);
        b4s_vd invEL = one / b4s_ld(s->EsatL, k);
        b4s_st(s->invVgst2Vtm, k, invV2);
        b4s_st(s->invEsatL, k, invEL);
        b4s_vd Ab = b4s_ld(s->Abulk, k);
        b4s_vd Vdsat = b4s_ld(s->Vdsat, k);
        b4s_vd WVR = b4s_ld(s->WVCoxRds, k);
        b4s_vd Vgsteff = b4s_ld(s->Vgsteff, k);
        b4s_vd tmp4 = one - half * Ab * Vdsat * invV2;
        b4s_vd T9 = WVR * Vgsteff;
        b4s_vd T8 = T9 * invV2;
        b4s_vd T0 = b4s_ld(s->EsatL, k) + Vdsat + two * T9 * tmp4;
        b4s_vd T7 = two * WVR * tmp4;
        b4s_vd dT0_g = b4s_ld(s->dEsatL_dVg, k) + b4s_ld(s->dVdsat_dVg, k) + T7 * (one + b4s_ld(s->tmp2_rw, k) * Vgsteff)
                     - T8 * (Ab * b4s_ld(s->dVdsat_dVg, k) - Ab * Vdsat * invV2 + Vdsat * b4s_ld(s->dAbulk_dVg, k));
        b4s_vd dT0_b = b4s_ld(s->dEsatL_dVb, k) + b4s_ld(s->dVdsat_dVb, k) + T7 * b4s_ld(s->tmp3_rw, k) * Vgsteff
                     - T8 * (b4s_ld(s->dAbulk_dVb, k) * Vdsat + Ab * b4s_ld(s->dVdsat_dVb, k));
        b4s_vd dT0_d = b4s_ld(s->dEsatL_dVd, k) + b4s_ld(s->dVdsat_dVd, k) - T8 * Ab * b4s_ld(s->dVdsat_dVd, k);
        b4s_vd T9b = WVR * Ab;
        b4s_vd T1 = two / b4s_ld(s->Lambda, k) - one + T9b;
        b4s_vd dT1_g = -two * b4s_ld(s->tmp1_lam, k) + WVR * (Ab * b4s_ld(s->tmp2_rw, k) + b4s_ld(s->dAbulk_dVg, k));
        b4s_vd dT1_b = b4s_ld(s->dAbulk_dVb, k) * WVR + T9b * b4s_ld(s->tmp3_rw, k);
        b4s_vd invT1 = one / T1;
        b4s_vd Vasat = T0 * invT1;
        b4s_st(s->Vasat, k, Vasat);
        b4s_st(s->dVasat_dVg, k, (dT0_g - Vasat * dT1_g) * invT1);
        b4s_st(s->dVasat_dVb, k, (dT0_b - Vasat * dT1_b) * invT1);
        b4s_st(s->dVasat_dVd, k, dT0_d * invT1);
    }

    /* 2A-2: Idl & CoxeffWovL (batched log + SVE FEXPA exp) */
    for (int k = 0; k < nv; k++) {
        b4s_st(s->t0, k, (b4s_ld(s->Vgsteff, k) + B4S_PP(vtfbphi2, k)) * B4S_PP(inv_2e8_toxp, k));
    }
    b4s_log_arr(s->t1, s->t0, nv);
    for (int k = 0; k < nv; k++) {
        b4s_vd bdos = B4S_PP(bdos0p7, k);
        b4s_vd tmp3 = b4a_exp2(bdos * b4s_ld(s->t1, k));
        b4s_vd invT1 = one / (one + tmp3);
        b4s_vd T2 = bdos * tmp3 / b4s_ld(s->t0, k);
        b4s_vd Tcen = B4S_PP(ados1p9, k) * invT1;
        b4s_vd dTcen_g = -Tcen * T2 * B4S_PP(inv_2e8_toxp, k) * invT1;
        b4s_vd coxp = B4S_PP(coxp, k);
        b4s_vd Coxeff = epssi * coxp / (epssi + coxp * Tcen);
        b4s_vd dCox_g = -Coxeff * Coxeff * dTcen_g * b4s_set1(1.0 / B4V_EPSSI);
        b4s_vd Weff = b4s_ld(s->Weff, k);
        b4s_vd invL = B4S_PP(invLeff, k);
        b4s_vd CWovL = Coxeff * Weff * invL;
        b4s_vd ueff = b4s_ld(s->ueff, k);
        b4s_vd T3 = ueff * invL;
        b4s_st(s->CoxeffWovL, k, CWovL);
        b4s_st(s->t2, k, ueff * CWovL);
        b4s_st(s->t3, k, CWovL * b4s_ld(s->dueff_dVg, k) + T3 * (Weff * dCox_g + Coxeff * b4s_ld(s->dWeff_dVg, k)));
        b4s_st(s->t4, k, CWovL * b4s_ld(s->dueff_dVd, k));
        b4s_st(s->t5, k, CWovL * b4s_ld(s->dueff_dVb, k) + T3 * Coxeff * b4s_ld(s->dWeff_dVb, k));
    }
    for (int k = 0; k < nv; k++) {
        b4s_vd Ab = b4s_ld(s->Abulk, k);
        b4s_vd Vdseff = b4s_ld(s->Vdseff, k);
        b4s_vd invV2 = b4s_ld(s->invVgst2Vtm, k);
        b4s_vd T0a = one - half * Vdseff * Ab * invV2;
        b4s_vd dT0a_g = -half * (Ab * b4s_ld(s->dVdseff_dVg, k) - Ab * Vdseff * invV2 + Vdseff * b4s_ld(s->dAbulk_dVg, k)) * invV2;
        b4s_vd dT0a_d = -half * Ab * b4s_ld(s->dVdseff_dVd, k) * invV2;
        b4s_vd dT0a_b = -half * (Ab * b4s_ld(s->dVdseff_dVb, k) + b4s_ld(s->dAbulk_dVb, k) * Vdseff) * invV2;
        b4s_vd Vgsteff = b4s_ld(s->Vgsteff, k);
        b4s_vd fg1 = Vgsteff * T0a;
        b4s_vd dfg1_g = Vgsteff * dT0a_g + T0a;
        b4s_vd dfg1_d = Vgsteff * dT0a_d;
        b4s_vd dfg1_b = Vgsteff * dT0a_b;
        b4s_vd invEL = b4s_ld(s->invEsatL, k);
        b4s_vd T9 = Vdseff * invEL;
        b4s_vd invFg2 = one / (one + T9);
        b4s_vd dfg2_g = (b4s_ld(s->dVdseff_dVg, k) - T9 * b4s_ld(s->dEsatL_dVg, k)) * invEL;
        b4s_vd dfg2_d = (b4s_ld(s->dVdseff_dVd, k) - T9 * b4s_ld(s->dEsatL_dVd, k)) * invEL;
        b4s_vd dfg2_b = (b4s_ld(s->dVdseff_dVb, k) - T9 * b4s_ld(s->dEsatL_dVb, k)) * invEL;
        b4s_vd beta = b4s_ld(s->t2, k);
        b4s_vd gche = beta * fg1 * invFg2;
        b4s_vd dg_g = (beta * dfg1_g + fg1 * b4s_ld(s->t3, k) - gche * dfg2_g) * invFg2;
        b4s_vd dg_d = (beta * dfg1_d + fg1 * b4s_ld(s->t4, k) - gche * dfg2_d) * invFg2;
        b4s_vd dg_b = (beta * dfg1_b + fg1 * b4s_ld(s->t5, k) - gche * dfg2_b) * invFg2;
        b4s_vd Rds = b4s_ld(s->Rds, k);
        b4s_vd invT0g = one / (one + gche * Rds);
        b4s_vd Idl = gche * invT0g;
        b4s_vd T1g = (one - Idl * Rds) * invT0g;
        b4s_vd T2g = Idl * Idl;
        b4s_st(s->Idl, k, Idl);
        b4s_st(s->dIdl_dVg, k, T1g * dg_g - T2g * b4s_ld(s->dRds_dVg, k));
        b4s_st(s->dIdl_dVd, k, T1g * dg_d);
        b4s_st(s->dIdl_dVb, k, T1g * dg_b - T2g * b4s_ld(s->dRds_dVb, k));
    }

    /* 2A-3: FP & PvagTerm */
    if (pp->f_fprout) {
        for (int k = 0; k < nv; k++) {
            b4s_vd invV2 = b4s_ld(s->invVgst2Vtm, k);
            b4s_vd T9 = (B4S_PP(fprout, k) * B4S_PP(sqrtLeff, k)) * invV2;
            b4s_vd fp = one / (one + T9);
            b4s_st(s->FP, k, fp);
            b4s_st(s->dFP_dVg, k, fp * fp * T9 * invV2);
        }
    } else {
        for (int k = 0; k < nv; k++) { b4s_st(s->FP, k, one); b4s_st(s->dFP_dVg, k, z0); }
    }
    if (pp->pvag != 0.0) {
        b4s_vm any_pv_le = vdupq_n_u64(0ULL);
        for (int k = 0; k < nv; k++) {
            b4s_vd invEL = b4s_ld(s->invEsatL, k);
            b4s_vd T8 = B4S_PP(pvag, k) * invEL;
            b4s_vd T9 = T8 * b4s_ld(s->Vgsteff, k);
            any_pv_le = vorrq_u64(any_pv_le, vcleq_f64(T9, b4s_set1(-0.9)));
            b4s_st(s->t0, k, T8);
            b4s_st(s->t1, k, T9);
            b4s_st(s->Pvag, k, one + T9);
            b4s_st(s->t2, k, one);
        }
        if (__builtin_expect(b4s_any(any_pv_le), 0)) {
            for (int k = 0; k < nv; k++) {
                b4s_vd T9 = b4s_ld(s->t1, k);
                b4s_vm m_gt = vcgtq_f64(T9, b4s_set1(-0.9));
                b4s_vd T4 = one / (b4s_set1(17.0) + b4s_set1(20.0) * T9);
                b4s_st(s->Pvag, k, vbslq_f64(m_gt, b4s_ld(s->Pvag, k), (b4s_set1(0.8) + T9) * T4));
                b4s_st(s->t2, k, vbslq_f64(m_gt, one, T4 * T4));
            }
        }
        for (int k = 0; k < nv; k++) {
            b4s_vd invEL = b4s_ld(s->invEsatL, k);
            b4s_vd sc = b4s_ld(s->t2, k);
            b4s_vd f_bd = -b4s_ld(s->t1, k) * invEL * sc;
            b4s_st(s->dPvag_dVg, k, b4s_ld(s->t0, k) * (one - b4s_ld(s->Vgsteff, k) * b4s_ld(s->dEsatL_dVg, k) * invEL) * sc);
            b4s_st(s->dPvag_dVb, k, f_bd * b4s_ld(s->dEsatL_dVb, k));
            b4s_st(s->dPvag_dVd, k, f_bd * b4s_ld(s->dEsatL_dVd, k));
        }
    } else {
        for (int k = 0; k < nv; k++) {
            b4s_st(s->Pvag, k, one);
            b4s_st(s->dPvag_dVg, k, z0); b4s_st(s->dPvag_dVb, k, z0); b4s_st(s->dPvag_dVd, k, z0);
        }
    }

    /* 2A-4: VACLM & Cclm */
    for (int k = 0; k < nv; k++) {
        b4s_st(s->Cclm, k, max_exp); b4s_st(s->dCclm_dVg, k, z0); b4s_st(s->dCclm_dVb, k, z0); b4s_st(s->dCclm_dVd, k, z0);
        b4s_st(s->VACLM, k, max_exp); b4s_st(s->dVACLM_dVg, k, z0); b4s_st(s->dVACLM_dVb, k, z0); b4s_st(s->dVACLM_dVd, k, z0);
    }
    if (pp->f_pclm) {
        b4s_vm any_clm = vdupq_n_u64(0ULL);
        for (int k = 0; k < nv; k++) {
            b4s_vm m_clm = vcgtq_f64(b4s_ld(s->diffVds, k), b4s_set1(1.0e-10));
            b4s_stm(s->mk0, k, m_clm);
            any_clm = vorrq_u64(any_clm, m_clm);
        }
        if (b4s_any(any_clm)) {
            for (int k = 0; k < nv; k++) {
                b4s_vd Rds = b4s_ld(s->Rds, k), Idl = b4s_ld(s->Idl, k);
                b4s_vd T0 = one + Rds * Idl;
                b4s_vd dT0_g = b4s_ld(s->dRds_dVg, k) * Idl + Rds * b4s_ld(s->dIdl_dVg, k);
                b4s_vd dT0_d = Rds * b4s_ld(s->dIdl_dVd, k);
                b4s_vd dT0_b = b4s_ld(s->dRds_dVb, k) * Idl + Rds * b4s_ld(s->dIdl_dVb, k);
                b4s_vd leff = B4S_PP(leff, k);
                b4s_vd invL = B4S_PP(invLeff, k);
                b4s_vd invEsat = (pp->f_lambda && !pp->is_v6) ? (one / b4s_ld(s->Esat, k)) : (leff * b4s_ld(s->invEsatL, k));
                b4s_vd T2 = b4s_ld(s->Vdsat, k) * invEsat;
                b4s_vd T1 = leff + T2;
                b4s_vd dT1_g = (b4s_ld(s->dVdsat_dVg, k) - T2 * b4s_ld(s->dEsatL_dVg, k) * invL) * invEsat;
                b4s_vd dT1_d = (b4s_ld(s->dVdsat_dVd, k) - T2 * b4s_ld(s->dEsatL_dVd, k) * invL) * invEsat;
                b4s_vd dT1_b = (b4s_ld(s->dVdsat_dVb, k) - T2 * b4s_ld(s->dEsatL_dVb, k) * invL) * invEsat;
                b4s_vd FP = b4s_ld(s->FP, k), Pv = b4s_ld(s->Pvag, k);
                b4s_vd cc = FP * Pv * T0 * T1 * B4S_PP(inv_pclm_litl, k);
                b4s_vd invT0 = one / T0, invT1 = one / T1;
                b4s_vd d_fp_g = pp->f_fprout ? (b4s_ld(s->dFP_dVg, k) / FP) : z0;
                b4s_vd d_pv_g = z0, d_pv_b = z0, d_pv_d = z0;
                if (pp->pvag != 0.0) {
                    b4s_vd invPv = one / Pv;
                    d_pv_g = b4s_ld(s->dPvag_dVg, k) * invPv;
                    d_pv_b = b4s_ld(s->dPvag_dVb, k) * invPv;
                    d_pv_d = b4s_ld(s->dPvag_dVd, k) * invPv;
                }
                b4s_vd dcc_g = cc * (d_fp_g + d_pv_g + dT0_g * invT0 + dT1_g * invT1);
                b4s_vd dcc_b = cc * (d_pv_b + dT0_b * invT0 + dT1_b * invT1);
                b4s_vd dcc_d = cc * (d_pv_d + dT0_d * invT0 + dT1_d * invT1);
                b4s_vd diffVds = b4s_ld(s->diffVds, k);
                b4s_vm m_clm = b4s_ldm(s->mk0, k);
                b4s_st(s->Cclm, k, vbslq_f64(m_clm, cc, max_exp));
                b4s_st(s->dCclm_dVg, k, vbslq_f64(m_clm, dcc_g, z0));
                b4s_st(s->dCclm_dVb, k, vbslq_f64(m_clm, dcc_b, z0));
                b4s_st(s->dCclm_dVd, k, vbslq_f64(m_clm, dcc_d, z0));
                b4s_st(s->VACLM, k, vbslq_f64(m_clm, cc * diffVds, max_exp));
                b4s_st(s->dVACLM_dVg, k, vbslq_f64(m_clm, dcc_g * diffVds - b4s_ld(s->dVdseff_dVg, k) * cc, z0));
                b4s_st(s->dVACLM_dVb, k, vbslq_f64(m_clm, dcc_b * diffVds - b4s_ld(s->dVdseff_dVb, k) * cc, z0));
                b4s_st(s->dVACLM_dVd, k, vbslq_f64(m_clm, dcc_d * diffVds + (one - b4s_ld(s->dVdseff_dVd, k)) * cc, z0));
            }
        }
    }

    /* 2A-5: VADIBL */
    if (pp->f_thetaRout) {
        b4s_vm any_pd = vdupq_n_u64(0ULL);
        for (int k = 0; k < nv; k++) {
            b4s_vd Ab = b4s_ld(s->Abulk, k), Vdsat = b4s_ld(s->Vdsat, k), V2 = b4s_ld(s->Vgst2Vtm, k);
            b4s_vd T8 = Ab * Vdsat, T0 = V2 * T8;
            b4s_vd dT0_g = V2 * Ab * b4s_ld(s->dVdsat_dVg, k) + T8 + V2 * Vdsat * b4s_ld(s->dAbulk_dVg, k);
            b4s_vd dT0_b = V2 * (b4s_ld(s->dAbulk_dVb, k) * Vdsat + Ab * b4s_ld(s->dVdsat_dVb, k));
            b4s_vd dT0_d = V2 * Ab * b4s_ld(s->dVdsat_dVd, k);
            b4s_vd T1 = V2 + T8;
            b4s_vd dT1_g = one + Ab * b4s_ld(s->dVdsat_dVg, k) + Vdsat * b4s_ld(s->dAbulk_dVg, k);
            b4s_vd dT1_b = Ab * b4s_ld(s->dVdsat_dVb, k) + b4s_ld(s->dAbulk_dVb, k) * Vdsat;
            b4s_vd dT1_d = Ab * b4s_ld(s->dVdsat_dVd, k);
            b4s_vd invT1 = one / T1, invT1sq = invT1 * invT1;
            b4s_vd invThR = B4S_PP(inv_thetaRout, k);
            b4s_vd va = (V2 - T0 * invT1) * invThR;
            b4s_vd dva_g = (one - dT0_g * invT1 + T0 * dT1_g * invT1sq) * invThR;
            b4s_vd dva_b = (-dT0_b * invT1 + T0 * dT1_b * invT1sq) * invThR;
            b4s_vd dva_d = (-dT0_d * invT1 + T0 * dT1_d * invT1sq) * invThR;
            if (pp->pdiblb != 0.0) {
                b4s_vd pdiblb = B4S_PP(pdiblb, k);
                b4s_vd T7 = pdiblb * b4s_ld(s->Vbseff, k);
                any_pd = vorrq_u64(any_pd, vcltq_f64(T7, b4s_set1(-0.9)));
                b4s_vd T3_p = one / (one + T7);
                b4s_vd va_p = va * T3_p;
                b4s_st(s->t0, k, T7);
                b4s_st(s->t1, k, va);
                b4s_st(s->t2, k, dva_g);
                b4s_st(s->t3, k, dva_b);
                b4s_st(s->t4, k, dva_d);
                va = va_p;
                dva_b = (dva_b - va_p * pdiblb) * T3_p;
                dva_g = dva_g * T3_p;
                dva_d = dva_d * T3_p;
            }
            b4s_st(s->VADIBL, k, va);
            b4s_st(s->dVADIBL_dVg, k, dva_g);
            b4s_st(s->dVADIBL_dVb, k, dva_b);
            b4s_st(s->dVADIBL_dVd, k, dva_d);
        }
        if (pp->pdiblb != 0.0 && __builtin_expect(b4s_any(any_pd), 0)) {
            for (int k = 0; k < nv; k++) {
                b4s_vd T7 = b4s_ld(s->t0, k);
                b4s_vm m_ge = vcgeq_f64(T7, b4s_set1(-0.9));
                b4s_vd T4_n = one / (b4s_set1(0.8) + T7);
                b4s_vd T3_n = (b4s_set1(17.0) + b4s_set1(20.0) * T7) * T4_n;
                b4s_vd va0 = b4s_ld(s->t1, k);
                b4s_st(s->VADIBL, k, vbslq_f64(m_ge, b4s_ld(s->VADIBL, k), va0 * T3_n));
                b4s_st(s->dVADIBL_dVg, k, vbslq_f64(m_ge, b4s_ld(s->dVADIBL_dVg, k), b4s_ld(s->t2, k) * T3_n));
                b4s_st(s->dVADIBL_dVb, k, vbslq_f64(m_ge, b4s_ld(s->dVADIBL_dVb, k), b4s_ld(s->t3, k) * T3_n - va0 * B4S_PP(pdiblb, k) * T4_n * T4_n));
                b4s_st(s->dVADIBL_dVd, k, vbslq_f64(m_ge, b4s_ld(s->dVADIBL_dVd, k), b4s_ld(s->t4, k) * T3_n));
            }
        }
        if (pp->pvag != 0.0) {
            for (int k = 0; k < nv; k++) {
                b4s_vd va = b4s_ld(s->VADIBL, k), Pv = b4s_ld(s->Pvag, k);
                b4s_st(s->dVADIBL_dVg, k, b4s_ld(s->dVADIBL_dVg, k) * Pv + va * b4s_ld(s->dPvag_dVg, k));
                b4s_st(s->dVADIBL_dVb, k, b4s_ld(s->dVADIBL_dVb, k) * Pv + va * b4s_ld(s->dPvag_dVb, k));
                b4s_st(s->dVADIBL_dVd, k, b4s_ld(s->dVADIBL_dVd, k) * Pv + va * b4s_ld(s->dPvag_dVd, k));
                b4s_st(s->VADIBL, k, va * Pv);
            }
        }
    } else {
        for (int k = 0; k < nv; k++) {
            b4s_st(s->VADIBL, k, max_exp); b4s_st(s->dVADIBL_dVg, k, z0); b4s_st(s->dVADIBL_dVb, k, z0); b4s_st(s->dVADIBL_dVd, k, z0);
        }
    }

    /* 2A-6: VADITS & VASCBE */
    if (pp->f_pdits) {
        b4s_vm any_le = vdupq_n_u64(0ULL);
        for (int k = 0; k < nv; k++) {
            b4s_vd T0 = B4S_PP(pditsd, k) * b4s_ld(s->Vds, k);
            b4s_vm m_le = vcleq_f64(T0, exp_th);
            any_le = vorrq_u64(any_le, m_le);
            b4s_st(s->t0, k, T0);
            b4s_stm(s->mk0, k, m_le);
            b4s_st(s->t1, k, max_exp);
            b4s_st(s->t2, k, z0);
        }
        if (b4s_any(any_le)) {
            for (int k = 0; k < nv; k++) {
                b4s_vd ex = b4s_exp_cl(b4s_ld(s->t0, k), -100.0, B4V_EXP_THRESHOLD);
                b4s_vm m_le = b4s_ldm(s->mk0, k);
                b4s_st(s->t1, k, vbslq_f64(m_le, ex, max_exp));
                b4s_st(s->t2, k, vbslq_f64(m_le, ex * B4S_PP(pditsd, k), z0));
            }
        }
        for (int k = 0; k < nv; k++) {
            b4s_vd pdl = B4S_PP(pditsl_term, k), invp = B4S_PP(inv_pdits, k);
            b4s_vd vd0 = (one + pdl * b4s_ld(s->t1, k)) * invp;
            b4s_st(s->VADITS, k, vd0 * b4s_ld(s->FP, k));
            b4s_st(s->dVADITS_dVg, k, vd0 * b4s_ld(s->dFP_dVg, k));
            b4s_st(s->dVADITS_dVd, k, b4s_ld(s->FP, k) * pdl * b4s_ld(s->t2, k) * invp);
        }
    } else {
        for (int k = 0; k < nv; k++) {
            b4s_st(s->VADITS, k, max_exp); b4s_st(s->dVADITS_dVg, k, z0); b4s_st(s->dVADITS_dVd, k, z0);
        }
    }

    if (pp->f_pscbe) {
        b4s_vm any_sc = vdupq_n_u64(0ULL);
        for (int k = 0; k < nv; k++) {
            b4s_vd scbe_hi = max_exp * B4S_PP(leff, k) * B4S_PP(inv_pscbe2, k);
            b4s_vd thr = B4S_PP(pscbe1_litl, k) * b4s_set1(1.0 / B4V_EXP_THRESHOLD);
            b4s_vm m_act = vcgtq_f64(b4s_ld(s->diffVds, k), thr);
            any_sc = vorrq_u64(any_sc, m_act);
            b4s_stm(s->mk0, k, m_act);
            b4s_st(s->VASCBE, k, scbe_hi);
            b4s_st(s->dVASCBE_dVg, k, z0); b4s_st(s->dVASCBE_dVd, k, z0); b4s_st(s->dVASCBE_dVb, k, z0);
        }
        if (b4s_any(any_sc)) {
            for (int k = 0; k < nv; k++) {
                b4s_vd diff_s = vmaxnmq_f64(b4s_ld(s->diffVds, k), b4s_set1(1.0e-30));
                b4s_vd T0 = B4S_PP(pscbe1_litl, k) / diff_s;
                b4s_vd vs = B4S_PP(leff, k) * b4s_exp_cl(T0, -100.0, B4V_EXP_THRESHOLD) * B4S_PP(inv_pscbe2, k);
                b4s_vd T1 = T0 * vs / diff_s;
                b4s_vm m = b4s_ldm(s->mk0, k);
                b4s_st(s->VASCBE, k, vbslq_f64(m, vs, b4s_ld(s->VASCBE, k)));
                b4s_st(s->dVASCBE_dVg, k, vbslq_f64(m, T1 * b4s_ld(s->dVdseff_dVg, k), z0));
                b4s_st(s->dVASCBE_dVd, k, vbslq_f64(m, -T1 * (one - b4s_ld(s->dVdseff_dVd, k)), z0));
                b4s_st(s->dVASCBE_dVb, k, vbslq_f64(m, T1 * b4s_ld(s->dVdseff_dVb, k), z0));
            }
        }
    } else {
        for (int k = 0; k < nv; k++) {
            b4s_st(s->VASCBE, k, max_exp); b4s_st(s->dVASCBE_dVg, k, z0); b4s_st(s->dVASCBE_dVd, k, z0); b4s_st(s->dVASCBE_dVb, k, z0);
        }
    }

    /* 2A-7: Combine DIBL + DITS + CLM (batched log(Va/Vasat)) -> Idsa */
    for (int k = 0; k < nv; k++) {
        b4s_vd diffVds = b4s_ld(s->diffVds, k);
        b4s_vd invV = one / b4s_ld(s->VADIBL, k);
        b4s_vd T9 = diffVds * invV, T0 = one + T9;
        b4s_vd Idl = b4s_ld(s->Idl, k);
        b4s_vd Idsa = Idl * T0;
        b4s_vd dIg = T0 * b4s_ld(s->dIdl_dVg, k) - Idl * (b4s_ld(s->dVdseff_dVg, k) + T9 * b4s_ld(s->dVADIBL_dVg, k)) * invV;
        b4s_vd dId = T0 * b4s_ld(s->dIdl_dVd, k) + Idl * (one - b4s_ld(s->dVdseff_dVd, k) - T9 * b4s_ld(s->dVADIBL_dVd, k)) * invV;
        b4s_vd dIb = T0 * b4s_ld(s->dIdl_dVb, k) - Idl * (b4s_ld(s->dVdseff_dVb, k) + T9 * b4s_ld(s->dVADIBL_dVb, k)) * invV;

        b4s_vd invD = one / b4s_ld(s->VADITS, k);
        b4s_vd T9d = diffVds * invD, T0d = one + T9d;
        dIg = T0d * dIg - Idsa * (b4s_ld(s->dVdseff_dVg, k) + T9d * b4s_ld(s->dVADITS_dVg, k)) * invD;
        dId = T0d * dId + Idsa * (one - b4s_ld(s->dVdseff_dVd, k) - T9d * b4s_ld(s->dVADITS_dVd, k)) * invD;
        dIb = T0d * dIb - Idsa * b4s_ld(s->dVdseff_dVb, k) * invD;
        Idsa = Idsa * T0d;

        b4s_st(s->Idsa, k, Idsa);
        b4s_st(s->dIdsa_dVg, k, dIg);
        b4s_st(s->dIdsa_dVd, k, dId);
        b4s_st(s->dIdsa_dVb, k, dIb);
        b4s_vd Vasat = b4s_ld(s->Vasat, k);
        b4s_vd Va = Vasat + b4s_ld(s->VACLM, k);
        b4s_st(s->t0, k, Va);
        b4s_st(s->t1, k, Va / Vasat);
    }
    b4s_log_arr(s->t2, s->t1, nv);
    for (int k = 0; k < nv; k++) {
        b4s_vd invVa = one / b4s_ld(s->t0, k);
        b4s_vd invVs = one / b4s_ld(s->Vasat, k);
        b4s_vd invCc = one / b4s_ld(s->Cclm, k);
        b4s_vd dVs_g = b4s_ld(s->dVasat_dVg, k), dVs_b = b4s_ld(s->dVasat_dVb, k), dVs_d = b4s_ld(s->dVasat_dVd, k);
        b4s_vd dT0_g = (dVs_g + b4s_ld(s->dVACLM_dVg, k)) * invVa - dVs_g * invVs;
        b4s_vd dT0_b = (dVs_b + b4s_ld(s->dVACLM_dVb, k)) * invVa - dVs_b * invVs;
        b4s_vd dT0_d = (dVs_d + b4s_ld(s->dVACLM_dVd, k)) * invVa - dVs_d * invVs;
        b4s_vd T1 = b4s_ld(s->t2, k) * invCc;
        b4s_vd T9 = one + T1;
        b4s_vd dT9_g = (dT0_g - T1 * b4s_ld(s->dCclm_dVg, k)) * invCc;
        b4s_vd dT9_b = (dT0_b - T1 * b4s_ld(s->dCclm_dVb, k)) * invCc;
        b4s_vd dT9_d = (dT0_d - T1 * b4s_ld(s->dCclm_dVd, k)) * invCc;
        b4s_vd Idsa = b4s_ld(s->Idsa, k);
        b4s_st(s->dIdsa_dVg, k, b4s_ld(s->dIdsa_dVg, k) * T9 + Idsa * dT9_g);
        b4s_st(s->dIdsa_dVb, k, b4s_ld(s->dIdsa_dVb, k) * T9 + Idsa * dT9_b);
        b4s_st(s->dIdsa_dVd, k, b4s_ld(s->dIdsa_dVd, k) * T9 + Idsa * dT9_d);
        b4s_st(s->Idsa, k, Idsa * T9);
    }
}

/* ========================================================================= */
/* Stage 2B: Isub, SCBE -> Ids/Gm/Gds/Gmb, Fsevl, GIDL/GISL, Diodes, Scatter */
/* ========================================================================= */
__attribute__((noinline))
static void
B4S_FN(b4s_s2b_ids_diode_dc)(
    B4S_PP_ARGS,
    BSIM4Soa24 * restrict s,
    const BSIM4AppleJct * const * restrict jpts,
    BSIM4AppleCheck * const * restrict cpts,
    BSIM4AppleStamp * const * restrict spts,
    BSIM4AppleL2 * const * restrict l2pts,
    int nact, int nv,
    double ckt_gmin)
{
    const b4s_vd z0 = b4s_set1(0.0);
    const b4s_vd one = b4s_set1(1.0);
    const b4s_vd min_exp = b4s_set1(B4V_MIN_EXP);
    const b4s_vd nexp_th = b4s_set1(-B4V_EXP_THRESHOLD);
    const b4s_vd gmin = b4s_set1(ckt_gmin);

    /* 2B-1: Optional Substrate current Isub */
    if (pp->f_isub) {
        b4s_vm any_exp = vdupq_n_u64(0ULL);
        for (int k = 0; k < nv; k++) {
            b4s_vd diffVds = b4s_ld(s->diffVds, k);
            b4s_vd thr = B4S_PP(beta0, k) * b4s_set1(1.0 / B4V_EXP_THRESHOLD);
            b4s_vm m_exp = vcgtq_f64(diffVds, thr);
            any_exp = vorrq_u64(any_exp, m_exp);
            b4s_stm(s->mk0, k, m_exp);
            b4s_vd T3_lo = B4S_PP(alpha_ov_leff, k) * min_exp;
            b4s_st(s->t0, k, T3_lo * diffVds);
            b4s_st(s->t1, k, -T3_lo * b4s_ld(s->dVdseff_dVg, k));
            b4s_st(s->t2, k, T3_lo * (one - b4s_ld(s->dVdseff_dVd, k)));
            b4s_st(s->t3, k, -T3_lo * b4s_ld(s->dVdseff_dVb, k));
        }
        if (b4s_any(any_exp)) {
            for (int k = 0; k < nv; k++) {
                b4s_vd diff_s = vmaxnmq_f64(b4s_ld(s->diffVds, k), b4s_set1(1.0e-30));
                b4s_vd T0 = -B4S_PP(beta0, k) / diff_s;
                b4s_vd T1e = B4S_PP(alpha_ov_leff, k) * diff_s * b4s_exp_cl(T0, -B4V_EXP_THRESHOLD, 0.0);
                b4s_vd T3e = (T1e / diff_s) * (T0 - one);
                b4s_vm m = b4s_ldm(s->mk0, k);
                b4s_st(s->t0, k, vbslq_f64(m, T1e, b4s_ld(s->t0, k)));
                b4s_st(s->t1, k, vbslq_f64(m, T3e * b4s_ld(s->dVdseff_dVg, k), b4s_ld(s->t1, k)));
                b4s_st(s->t2, k, vbslq_f64(m, T3e * (b4s_ld(s->dVdseff_dVd, k) - one), b4s_ld(s->t2, k)));
                b4s_st(s->t3, k, vbslq_f64(m, T3e * b4s_ld(s->dVdseff_dVb, k), b4s_ld(s->t3, k)));
            }
        }
        for (int k = 0; k < nv; k++) {
            b4s_vd Idsa = b4s_ld(s->Idsa, k), Vdseff = b4s_ld(s->Vdseff, k);
            b4s_vd T1 = b4s_ld(s->t0, k), T4 = Idsa * Vdseff;
            b4s_vd gbg0 = T1 * (b4s_ld(s->dIdsa_dVg, k) * Vdseff + Idsa * b4s_ld(s->dVdseff_dVg, k)) + T4 * b4s_ld(s->t1, k);
            b4s_vd gbd0 = T1 * (b4s_ld(s->dIdsa_dVd, k) * Vdseff + Idsa * b4s_ld(s->dVdseff_dVd, k)) + T4 * b4s_ld(s->t2, k);
            b4s_vd gbb0 = T1 * (b4s_ld(s->dIdsa_dVb, k) * Vdseff + Idsa * b4s_ld(s->dVdseff_dVb, k)) + T4 * b4s_ld(s->t3, k);
            gbd0 = gbd0 + gbg0 * b4s_ld(s->dVgsteff_dVd, k);
            gbb0 = (gbb0 + gbg0 * b4s_ld(s->dVgsteff_dVb, k)) * b4s_ld(s->dVbseff_dVb, k);
            gbg0 = gbg0 * b4s_ld(s->dVgsteff_dVg, k);
            b4s_st(s->Isub, k, T1 * T4);
            b4s_st(s->Gbg, k, gbg0);
            b4s_st(s->Gbd, k, gbd0);
            b4s_st(s->Gbb, k, gbb0);
        }
    } else {
        for (int k = 0; k < nv; k++) {
            b4s_st(s->Isub, k, z0); b4s_st(s->Gbg, k, z0); b4s_st(s->Gbd, k, z0); b4s_st(s->Gbb, k, z0);
        }
    }

    /* 2B-2: Add SCBE & assemble Ids, Gm, Gds, Gmb, cdrain */
    for (int k = 0; k < nv; k++) {
        b4s_vd invSC = one / b4s_ld(s->VASCBE, k);
        b4s_vd T9 = b4s_ld(s->diffVds, k) * invSC;
        b4s_vd T0 = one + T9;
        b4s_vd Idsa = b4s_ld(s->Idsa, k);
        b4s_vd Ids = Idsa * T0;
        b4s_vd dVds_g = b4s_ld(s->dVdseff_dVg, k);
        b4s_vd dVds_d = b4s_ld(s->dVdseff_dVd, k);
        b4s_vd dVds_b = b4s_ld(s->dVdseff_dVb, k);
        b4s_vd gm0  = T0 * b4s_ld(s->dIdsa_dVg, k) - Idsa * (dVds_g + T9 * b4s_ld(s->dVASCBE_dVg, k)) * invSC;
        b4s_vd gds0 = T0 * b4s_ld(s->dIdsa_dVd, k) + Idsa * (one - dVds_d - T9 * b4s_ld(s->dVASCBE_dVd, k)) * invSC;
        b4s_vd gmb0 = T0 * b4s_ld(s->dIdsa_dVb, k) - Idsa * (dVds_b + T9 * b4s_ld(s->dVASCBE_dVb, k)) * invSC;
        b4s_vd dVgs_g = b4s_ld(s->dVgsteff_dVg, k);
        b4s_vd dVgs_d = b4s_ld(s->dVgsteff_dVd, k);
        b4s_vd dVgs_b = b4s_ld(s->dVgsteff_dVb, k);
        b4s_vd Vdseff = b4s_ld(s->Vdseff, k);
        b4s_st(s->Gm, k, (Ids * dVds_g + Vdseff * gm0) * dVgs_g);
        b4s_st(s->Gds, k, Ids * (dVds_d + dVds_g * dVgs_d) + Vdseff * (gds0 + gm0 * dVgs_d));
        b4s_st(s->Gmb, k, (Ids * (dVds_b + dVds_g * dVgs_b) + Vdseff * (gmb0 + gm0 * dVgs_b)) * b4s_ld(s->dVbseff_dVb, k));
        b4s_st(s->cdrain, k, Ids * Vdseff);
    }

    /* 2B-3: Optional Source End Velocity Limit (f_vtl) */
    if (pp->f_vtl) {
        b4s_vm any_act = vdupq_n_u64(0ULL);
        for (int k = 0; k < nv; k++) {
            b4s_vd T12 = B4S_PP(invLeff, k) / b4s_ld(s->CoxeffWovL, k);
            b4s_vd Vgsteff = b4s_ld(s->Vgsteff, k);
            b4s_vd T11 = T12 / Vgsteff;
            b4s_vd T10 = -T11 / Vgsteff;
            b4s_vd cd = b4s_ld(s->cdrain, k);
            b4s_vd vs = cd * T11;
            b4s_vd T1 = vs * B4S_PP(inv_vtl_tfactor, k);
            b4s_vm m_act = vcgtq_f64(T1, z0);
            any_act = vorrq_u64(any_act, m_act);
            b4s_stm(s->mk0, k, m_act);
            b4s_st(s->t0, k, vs);
            b4s_st(s->t1, k, T1);
            b4s_st(s->t2, k, b4s_ld(s->Gm, k) * T11 + cd * T10 * b4s_ld(s->dVgsteff_dVg, k));
            b4s_st(s->t3, k, b4s_ld(s->Gds, k) * T11 + cd * T10 * b4s_ld(s->dVgsteff_dVd, k));
            b4s_st(s->t4, k, b4s_ld(s->Gmb, k) * T11 + cd * T10 * b4s_ld(s->dVgsteff_dVb, k));
            b4s_vd s2 = T1 * T1;
            b4s_st(s->t5, k, one + s2 * s2 * s2);
        }
        if (b4s_any(any_act)) {
            b4s_log_arr(s->t6, s->t5, nv);
            for (int k = 0; k < nv; k++) {
                b4s_vm m = b4s_ldm(s->mk0, k);
                b4s_vd T2 = b4s_ld(s->t5, k);
                b4s_vd vs_safe = vbslq_f64(m, b4s_ld(s->t0, k), one);
                b4s_vd T3 = (T2 - one) * b4s_set1(6.0) / vs_safe;
                b4s_vd Fsevl = b4a_exp2(b4s_set1(-1.0 / 6.0) * b4s_ld(s->t6, k));
                b4s_vd T4 = b4s_set1(-1.0 / 6.0) * Fsevl / T2;
                b4s_vd cd = b4s_ld(s->cdrain, k);
                b4s_st(s->Gm, k, vbslq_f64(m, b4s_ld(s->Gm, k) * Fsevl + cd * T4 * T3 * b4s_ld(s->t2, k), b4s_ld(s->Gm, k)));
                b4s_st(s->Gmb, k, vbslq_f64(m, b4s_ld(s->Gmb, k) * Fsevl + cd * T4 * T3 * b4s_ld(s->t4, k), b4s_ld(s->Gmb, k)));
                b4s_st(s->Gds, k, vbslq_f64(m, b4s_ld(s->Gds, k) * Fsevl + cd * T4 * T3 * b4s_ld(s->t3, k), b4s_ld(s->Gds, k)));
                b4s_st(s->cdrain, k, vbslq_f64(m, cd * Fsevl, cd));
            }
        }
    }

    /* 2B-4: Optional GIDL & GISL */
    for (int k = 0; k < nv; k++) {
        b4s_st(s->Igidl, k, z0); b4s_st(s->Ggidld, k, z0); b4s_st(s->Ggidlg, k, z0); b4s_st(s->Ggidlb, k, z0);
        b4s_st(s->Igisl, k, z0); b4s_st(s->Ggisls, k, z0); b4s_st(s->Ggislg, k, z0); b4s_st(s->Ggislb, k, z0);
    }
    if (pp->f_gidl_en) {
        b4s_vm any_act = vdupq_n_u64(0ULL);
        for (int k = 0; k < nv; k++) {
            b4s_vd T1 = (b4s_ld(s->vds, k) - b4s_ld(s->vgs_eff, k) - B4S_PP(egidl, k)) * B4S_PP(inv_3toxe, k);
            b4s_vm m_act = vandq_u64(vcgtq_f64(T1, z0), vcleq_f64(b4s_ld(s->vbd, k), z0));
            any_act = vorrq_u64(any_act, m_act);
            b4s_st(s->t0, k, T1);
            b4s_stm(s->mk0, k, m_act);
        }
        if (b4s_any(any_act)) {
            for (int k = 0; k < nv; k++) {
                b4s_vm m_act = b4s_ldm(s->mk0, k);
                b4s_vd T1s = vmaxnmq_f64(b4s_ld(s->t0, k), b4s_set1(1.0e-30));
                b4s_vd dT1_d = B4S_PP(inv_3toxe, k);
                b4s_vd dT1_g = -b4s_ld(s->dvgs_eff_dvg, k) * dT1_d;
                b4s_vd T2 = B4S_PP(bgidl, k) / T1s;
                b4s_vm m_e = vandq_u64(m_act, vcltq_f64(T2, b4s_set1(100.0)));
                b4s_vd ag = B4S_PP(agidl_weffCJ, k);
                b4s_vd ig_lo = ag * b4s_set1(3.720075976e-44);
                b4s_vd ig = ig_lo * T1s, gd = ig_lo * dT1_d, gg = ig_lo * dT1_g;
                if (b4s_any(m_e)) {
                    b4s_vd ige = ag * T1s * b4s_exp_cl(-T2, -100.0, 0.0);
                    b4s_vd T3 = ige * (one + T2) / T1s;
                    ig = vbslq_f64(m_e, ige, ig);
                    gd = vbslq_f64(m_e, T3 * dT1_d, gd);
                    gg = vbslq_f64(m_e, T3 * dT1_g, gg);
                }
                b4s_vd vbd = b4s_ld(s->vbd, k);
                b4s_vd T4 = vbd * vbd, T5 = -vbd * T4;
                b4s_vd cg = B4S_PP(cgidl, k);
                b4s_vd invT6 = one / (cg + T5);
                b4s_vd T7 = T5 * invT6;
                b4s_vd T8 = b4s_set1(3.0) * cg * T4 * invT6 * invT6;
                b4s_st(s->Ggidld, k, vbslq_f64(m_act, gd * T7 + ig * T8, z0));
                b4s_st(s->Ggidlg, k, vbslq_f64(m_act, gg * T7, z0));
                b4s_st(s->Ggidlb, k, vbslq_f64(m_act, -ig * T8, z0));
                b4s_st(s->Igidl, k, vbslq_f64(m_act, ig * T7, z0));
            }
        }
    }
    if (pp->f_gisl_en) {
        b4s_vm any_act = vdupq_n_u64(0ULL);
        for (int k = 0; k < nv; k++) {
            b4s_vd T1 = (-b4s_ld(s->vds, k) - b4s_ld(s->vgd_eff, k) - B4S_PP(egisl, k)) * B4S_PP(inv_3toxe, k);
            b4s_vm m_act = vandq_u64(vcgtq_f64(T1, z0), vcleq_f64(b4s_ld(s->vbs, k), z0));
            any_act = vorrq_u64(any_act, m_act);
            b4s_st(s->t0, k, T1);
            b4s_stm(s->mk0, k, m_act);
        }
        if (b4s_any(any_act)) {
            for (int k = 0; k < nv; k++) {
                b4s_vm m_act = b4s_ldm(s->mk0, k);
                b4s_vd T1s = vmaxnmq_f64(b4s_ld(s->t0, k), b4s_set1(1.0e-30));
                b4s_vd dT1_d = B4S_PP(inv_3toxe, k);
                b4s_vd dT1_g = -b4s_ld(s->dvgd_eff_dvg, k) * dT1_d;
                b4s_vd T2 = B4S_PP(bgisl, k) / T1s;
                b4s_vm m_e = vandq_u64(m_act, vcltq_f64(T2, b4s_set1(100.0)));
                b4s_vd ag = B4S_PP(agisl_weffCJ, k);
                b4s_vd ig_lo = ag * b4s_set1(3.720075976e-44);
                b4s_vd ig = ig_lo * T1s, gs = ig_lo * dT1_d, gg = ig_lo * dT1_g;
                if (b4s_any(m_e)) {
                    b4s_vd ige = ag * T1s * b4s_exp_cl(-T2, -100.0, 0.0);
                    b4s_vd T3 = ige * (one + T2) / T1s;
                    ig = vbslq_f64(m_e, ige, ig);
                    gs = vbslq_f64(m_e, T3 * dT1_d, gs);
                    gg = vbslq_f64(m_e, T3 * dT1_g, gg);
                }
                b4s_vd vbs = b4s_ld(s->vbs, k);
                b4s_vd T4 = vbs * vbs, T5 = -vbs * T4;
                b4s_vd cg = B4S_PP(cgisl, k);
                b4s_vd invT6 = one / (cg + T5);
                b4s_vd T7 = T5 * invT6;
                b4s_vd T8 = b4s_set1(3.0) * cg * T4 * invT6 * invT6;
                b4s_st(s->Ggisls, k, vbslq_f64(m_act, gs * T7 + ig * T8, z0));
                b4s_st(s->Ggislg, k, vbslq_f64(m_act, gg * T7, z0));
                b4s_st(s->Ggislb, k, vbslq_f64(m_act, -ig * T8, z0));
                b4s_st(s->Igisl, k, vbslq_f64(m_act, ig * T7, z0));
            }
        }
    }

    if (pp->f_nf_ne1) {
        for (int k = 0; k < nv; k++) {
            b4s_vd vnf = B4S_PP(nf, k);
            b4s_st(s->cdrain, k, b4s_ld(s->cdrain, k) * vnf);
            b4s_st(s->Gds, k, b4s_ld(s->Gds, k) * vnf);
            b4s_st(s->Gm,  k, b4s_ld(s->Gm,  k) * vnf);
            b4s_st(s->Gmb, k, b4s_ld(s->Gmb, k) * vnf);
            b4s_st(s->Gbb, k, b4s_ld(s->Gbb, k) * vnf);
            b4s_st(s->Gbg, k, b4s_ld(s->Gbg, k) * vnf);
            b4s_st(s->Gbd, k, b4s_ld(s->Gbd, k) * vnf);
            b4s_st(s->Isub, k, b4s_ld(s->Isub, k) * vnf);
            b4s_st(s->Igidl, k, b4s_ld(s->Igidl, k) * vnf);
            b4s_st(s->Ggidld, k, b4s_ld(s->Ggidld, k) * vnf);
            b4s_st(s->Ggidlg, k, b4s_ld(s->Ggidlg, k) * vnf);
            b4s_st(s->Ggidlb, k, b4s_ld(s->Ggidlb, k) * vnf);
            b4s_st(s->Igisl, k, b4s_ld(s->Igisl, k) * vnf);
            b4s_st(s->Ggisls, k, b4s_ld(s->Ggisls, k) * vnf);
            b4s_st(s->Ggislg, k, b4s_ld(s->Ggislg, k) * vnf);
            b4s_st(s->Ggislb, k, b4s_ld(s->Ggislb, k) * vnf);
        }
    }

    /* 2B-5: Source & Drain Junction Diodes (dioMod == 1) + optional Trap-Tunnel */
    uint16_t jct_any_flags = 0;
    for (int l = 0; l < 2 * nv; l++) jct_any_flags |= jpts[l]->flags;

    {
        b4s_vm any_mid = vdupq_n_u64(0ULL);
        for (int k = 0; k < nv; k++) {
            b4s_vd vbs = b4s_ld(s->vbs, k);
            b4s_vd T2 = vbs * B4S_PP(invNvtms, k);
            b4s_vm m_sat = b4s_jct_mask(jpts, B4A_JF_SRC_SAT, k);
            b4s_vm m_low = vcltq_f64(T2, nexp_th);
            b4s_vm m_mid = vandq_u64(vandq_u64(~m_low, vcleq_f64(vbs, B4S_JCT_LD(jpts, vjsmFwd, k))), m_sat);
            any_mid = vorrq_u64(any_mid, m_mid);
            b4s_st(s->t0, k, T2);
            b4s_st(s->t1, k, z0);
            b4s_stm(s->mk0, k, m_low);
            b4s_stm(s->mk1, k, m_mid);
        }
        if (b4s_any(any_mid)) {
            for (int k = 0; k < nv; k++)
                b4s_st(s->t1, k, b4s_exp_cl(b4s_ld(s->t0, k), -B4V_EXP_THRESHOLD, 100.0));
        }
        for (int k = 0; k < nv; k++) {
            b4s_vd vbs = b4s_ld(s->vbs, k);
            b4s_vd evbs = b4s_ld(s->t1, k);
            b4s_vd invNs = B4S_PP(invNvtms, k);
            b4s_vd ssat = B4S_JCT_LD(jpts, SourceSatCurrent, k);
            b4s_vd ivjs = B4S_JCT_LD(jpts, IVjsmFwd, k);
            b4s_vd vjs  = B4S_JCT_LD(jpts, vjsmFwd, k);
            b4s_vd c_low = ssat * (min_exp - one) + gmin * vbs;
            b4s_vd g_mid = ssat * evbs * invNs + gmin;
            b4s_vd c_mid = ssat * (evbs - one) + gmin * vbs;
            b4s_vd T0h   = ivjs * invNs;
            b4s_vd g_hi  = T0h + gmin;
            b4s_vd c_hi  = ivjs - ssat + T0h * (vbs - vjs) + gmin * vbs;
            b4s_vm m_low = b4s_ldm(s->mk0, k);
            b4s_vm m_mid = b4s_ldm(s->mk1, k);
            b4s_vm m_sat = b4s_jct_mask(jpts, B4A_JF_SRC_SAT, k);
            b4s_st(s->gbs, k, vbslq_f64(m_sat, vbslq_f64(m_low, gmin, vbslq_f64(m_mid, g_mid, g_hi)), gmin));
            b4s_st(s->cbs, k, vbslq_f64(m_sat, vbslq_f64(m_low, c_low, vbslq_f64(m_mid, c_mid, c_hi)), gmin * vbs));
        }
    }
    {
        b4s_vm any_mid = vdupq_n_u64(0ULL);
        for (int k = 0; k < nv; k++) {
            b4s_vd vbd = b4s_ld(s->vbd, k);
            b4s_vd T2 = vbd * B4S_PP(invNvtmd, k);
            b4s_vm m_sat = b4s_jct_mask(jpts, B4A_JF_DRN_SAT, k);
            b4s_vm m_low = vcltq_f64(T2, nexp_th);
            b4s_vm m_mid = vandq_u64(vandq_u64(~m_low, vcleq_f64(vbd, B4S_JCT_LD(jpts, vjdmFwd, k))), m_sat);
            any_mid = vorrq_u64(any_mid, m_mid);
            b4s_st(s->t0, k, T2);
            b4s_st(s->t1, k, z0);
            b4s_stm(s->mk0, k, m_low);
            b4s_stm(s->mk1, k, m_mid);
        }
        if (b4s_any(any_mid)) {
            for (int k = 0; k < nv; k++)
                b4s_st(s->t1, k, b4s_exp_cl(b4s_ld(s->t0, k), -B4V_EXP_THRESHOLD, 100.0));
        }
        for (int k = 0; k < nv; k++) {
            b4s_vd vbd = b4s_ld(s->vbd, k);
            b4s_vd evbd = b4s_ld(s->t1, k);
            b4s_vd invNd = B4S_PP(invNvtmd, k);
            b4s_vd dsat = B4S_JCT_LD(jpts, DrainSatCurrent, k);
            b4s_vd ivjd = B4S_JCT_LD(jpts, IVjdmFwd, k);
            b4s_vd vjd  = B4S_JCT_LD(jpts, vjdmFwd, k);
            b4s_vd c_low = dsat * (min_exp - one) + gmin * vbd;
            b4s_vd g_mid = dsat * evbd * invNd + gmin;
            b4s_vd c_mid = dsat * (evbd - one) + gmin * vbd;
            b4s_vd T0h   = ivjd * invNd;
            b4s_vd g_hi  = T0h + gmin;
            b4s_vd c_hi  = ivjd - dsat + T0h * (vbd - vjd) + gmin * vbd;
            b4s_vm m_low = b4s_ldm(s->mk0, k);
            b4s_vm m_mid = b4s_ldm(s->mk1, k);
            b4s_vm m_sat = b4s_jct_mask(jpts, B4A_JF_DRN_SAT, k);
            b4s_st(s->gbd, k, vbslq_f64(m_sat, vbslq_f64(m_low, gmin, vbslq_f64(m_mid, g_mid, g_hi)), gmin));
            b4s_st(s->cbd, k, vbslq_f64(m_sat, vbslq_f64(m_low, c_low, vbslq_f64(m_mid, c_mid, c_hi)), gmin * vbd));
        }
    }
    if (pp->has_trap_tunnel) {
#if !B4S_MIXED_PP
        if (jct_any_flags & B4A_JF_TT_S)
            b4s_trap_tunnel_full(jpts, B4A_JF_TT_S,    s->vbs, pp->vtss,    pp->invNvtmrs_s,    0, s->gbs, s->cbs, nv);
        if (jct_any_flags & B4A_JF_TT_D)
            b4s_trap_tunnel_full(jpts, B4A_JF_TT_D,    s->vbd, pp->vtsd,    pp->invNvtmrs_d,    1, s->gbd, s->cbd, nv);
        if (jct_any_flags & B4A_JF_TT_SSW)
            b4s_trap_tunnel_full(jpts, B4A_JF_TT_SSW,  s->vbs, pp->vtssws,  pp->invNvtmrssw_s,  2, s->gbs, s->cbs, nv);
        if (jct_any_flags & B4A_JF_TT_DSW)
            b4s_trap_tunnel_full(jpts, B4A_JF_TT_DSW,  s->vbd, pp->vtsswd,  pp->invNvtmrssw_d,  3, s->gbd, s->cbd, nv);
        if (jct_any_flags & B4A_JF_TT_SSWG)
            b4s_trap_tunnel_full(jpts, B4A_JF_TT_SSWG, s->vbs, pp->vtsswgs, pp->invNvtmrsswg_s, 4, s->gbs, s->cbs, nv);
        if (jct_any_flags & B4A_JF_TT_DSWG)
            b4s_trap_tunnel_full(jpts, B4A_JF_TT_DSWG, s->vbd, pp->vtsswgd, pp->invNvtmrsswg_d, 5, s->gbd, s->cbd, nv);
#else
        /* Mixed-PP trap-tunnel: per-lane vt/invNvtm */
        for (int k = 0; k < nv; k++) {
            b4s_vd gbs_v = b4s_ld(s->gbs, k), cbs_v = b4s_ld(s->cbs, k);
            b4s_vd gbd_v = b4s_ld(s->gbd, k), cbd_v = b4s_ld(s->cbd, k);
            if (jct_any_flags & B4A_JF_TT_S)
                va_trap_tunnel_term(b4s_jct_mask(jpts, B4A_JF_TT_S, k), b4s_ld(s->vbs, k), B4S_PP(vtss, k), B4S_PP(invNvtmrs_s, k), B4S_JCT_LD(jpts, SjctRevSat, k), &gbs_v, &cbs_v);
            if (jct_any_flags & B4A_JF_TT_D)
                va_trap_tunnel_term(b4s_jct_mask(jpts, B4A_JF_TT_D, k), b4s_ld(s->vbd, k), B4S_PP(vtsd, k), B4S_PP(invNvtmrs_d, k), B4S_JCT_LD(jpts, DjctRevSat, k), &gbd_v, &cbd_v);
            if (jct_any_flags & B4A_JF_TT_SSW)
                va_trap_tunnel_term(b4s_jct_mask(jpts, B4A_JF_TT_SSW, k), b4s_ld(s->vbs, k), B4S_PP(vtssws, k), B4S_PP(invNvtmrssw_s, k), B4S_JCT_LD(jpts, SswRevSat, k), &gbs_v, &cbs_v);
            if (jct_any_flags & B4A_JF_TT_DSW)
                va_trap_tunnel_term(b4s_jct_mask(jpts, B4A_JF_TT_DSW, k), b4s_ld(s->vbd, k), B4S_PP(vtsswd, k), B4S_PP(invNvtmrssw_d, k), B4S_JCT_LD(jpts, DswRevSat, k), &gbd_v, &cbd_v);
            if (jct_any_flags & B4A_JF_TT_SSWG)
                va_trap_tunnel_term(b4s_jct_mask(jpts, B4A_JF_TT_SSWG, k), b4s_ld(s->vbs, k), B4S_PP(vtsswgs, k), B4S_PP(invNvtmrsswg_s, k), B4S_JCT_LD(jpts, SswgRevSat, k), &gbs_v, &cbs_v);
            if (jct_any_flags & B4A_JF_TT_DSWG)
                va_trap_tunnel_term(b4s_jct_mask(jpts, B4A_JF_TT_DSWG, k), b4s_ld(s->vbd, k), B4S_PP(vtsswgd, k), B4S_PP(invNvtmrsswg_d, k), B4S_JCT_LD(jpts, DswgRevSat, k), &gbd_v, &cbd_v);
            b4s_st(s->gbs, k, gbs_v); b4s_st(s->cbs, k, cbs_v);
            b4s_st(s->gbd, k, gbd_v); b4s_st(s->cbd, k, cbd_v);
        }
#endif
    }

    /* 2B-6: DC stamp & convTest scatter (scalar-per-instance directly from L1D SoA tile -> zero temp stack arrays!) */
    for (int l = 0; l < nact; l++) {
        BSIM4AppleCheck * restrict c  = cpts[l];
        BSIM4AppleStamp * restrict sp = spts[l];
        BSIM4AppleL2    * restrict l2 = l2pts[l];
        const int is_fwd = (s->m_fwd[l] != 0ULL);
#if B4S_MIXED_PP
        const double type = pp_arr[l]->type;
#else
        const double type = pp->type;
#endif
        const double vds = s->vds[l], vgs = s->vgs[l], vbs = s->vbs[l], vbd = s->vbd[l], vgd = s->vgd[l];
        const double cd  = s->cdrain[l], Gm = s->Gm[l], Gds = s->Gds[l], Gmb = s->Gmb[l];
        const double Isub = s->Isub[l], Gbg = s->Gbg[l], Gbd = s->Gbd[l], Gbb = s->Gbb[l];
        const double Igidl = s->Igidl[l], Ggidld = s->Ggidld[l], Ggidlg = s->Ggidlg[l], Ggidlb = s->Ggidlb[l];
        const double Igisl = s->Igisl[l], Ggisls = s->Ggisls[l], Ggislg = s->Ggislg[l], Ggislb = s->Ggislb[l];
        const double gbs = s->gbs[l], cbs = s->cbs[l], gbd = s->gbd[l], cbd = s->cbd[l];
        const double vm = sp->m;

        const double ceqjs = (cbs - gbs * vbs) * type;
        const double ceqjd = (cbd - gbd * vbd) * type;
        const double Gm_st   = is_fwd ? Gm  : -Gm;
        const double Gmbs_st = is_fwd ? Gmb : -Gmb;
        const double FwdSum  = is_fwd ? (Gm + Gmb) : 0.0;
        const double RevSum  = is_fwd ? 0.0 : (Gm + Gmb);
        const double ceqdrn  = is_fwd
            ? ( type * (cd - Gds * vds - Gm * vgs - Gmb * vbs))
            : (-type * (cd + Gds * vds - Gm * vgd - Gmb * vbd));
        const double ceqbd = is_fwd
            ? (type * (Isub + Igidl - (Gbd + Ggidld) * vds - (Gbg + Ggidlg) * vgs - (Gbb + Ggidlb) * vbs))
            : (type * (Igidl - Ggidld * vds - Ggidlg * vgs - Ggidlb * vbs));
        const double ceqbs = is_fwd
            ? (type * (Igisl + Ggisls * vds - Ggislg * vgd - Ggislb * vbd))
            : (type * (Isub + Igisl + (Gbd + Ggisls) * vds - (Gbg + Ggislg) * vgd - (Gbb + Ggislb) * vbd));
        const double gb_sum = Gbd + Gbg + Gbb;
        const double ggidl_sum = Ggidlg + Ggidld + Ggidlb;
        const double ggisl_sum = Ggislg + Ggisls + Ggislb;

        l2->mdc44 = vm * (sp->drainCond + Gds + gbd + RevSum + (is_fwd ? Gbd : 0.0) + Ggidld);
        l2->mdc46 = vm * (Gm_st + (is_fwd ? Gbg : 0.0) + Ggidlg);
        l2->mdc47 = vm * (Gds + FwdSum - (is_fwd ? -gb_sum : 0.0) + ggidl_sum);
        l2->mdc48 = vm * (gbd - Gmbs_st - (is_fwd ? Gbb : 0.0) - Ggidlb);
        l2->mdc51 = vm * (Gds + RevSum - (is_fwd ? 0.0 : -gb_sum) + ggisl_sum);
        l2->mdc52 = vm * (-Gm_st + (is_fwd ? 0.0 : Gbg) + Ggislg);
        l2->mdc53 = vm * (sp->sourceCond + Gds + gbs + FwdSum + (is_fwd ? 0.0 : Gbd) + Ggisls);
        l2->mdc55 = vm * (gbs + Gmbs_st - (is_fwd ? 0.0 : Gbb) - Ggislb);
        l2->mdc58 = vm * (-gbd + (is_fwd ? -Gbd : gb_sum) - Ggidld + ggisl_sum);
        l2->mdc59 = vm * (-Gbg - Ggidlg - Ggislg);
        l2->mdc60 = vm * (-gbs + (is_fwd ? gb_sum : -Gbd) + ggidl_sum - Ggisls);
        l2->mdc61 = vm * (gbd + gbs - Gbb - Ggidlb - Ggislb);
        l2->mdc_rhsd = vm * (ceqjd - ceqbd - ceqdrn);
        l2->mdc_rhsb = vm * (ceqbd + ceqbs - ceqjd - ceqjs);
        l2->mdc_rhss = vm * (ceqdrn - ceqbs + ceqjs);

        const double id_tot = is_fwd ? (cd + Isub - cbd + Igidl) : (cd + cbd - Igidl);
        const double ib_tot = cbs + cbd - Igidl - Igisl - Isub;
        c->Idtot = id_tot;  l2->base_Idtot = id_tot;
        c->Ibtot = ib_tot;  l2->base_Ibtot = ib_tot;
        c->cd_g  = is_fwd ? (Gm + Gbg + Ggidlg) : (Gm - Ggidlg);
        c->cd_b  = is_fwd ? (Gmb + Gbb + Ggidlb - gbd) : (gbd + Gmb - Ggidlb);
        c->cd_d  = is_fwd ? (Gds + Gbd + Ggidld + gbd) : -(gbd + Gmb + Gm + Gds - ggidl_sum);
        c->cb_g  = -(Gbg + Ggidlg + Ggislg);
        c->cb_b  = gbd + gbs - (Gbb + Ggidlb + Ggislb);
        c->cb_d  = is_fwd
            ? (-gbd - (Gbd + Ggidld) + ggisl_sum)
            : (-gbd + (Gbb + Ggislb) + (Gbg + Ggislg) + (Gbd - ggisl_sum + ggidl_sum));
    }
}

/* ========================================================================= */
/* Stage 3A: Intrinsic C-V (capMod == 2, Charge-Thickness Model)             */
/* ========================================================================= */
__attribute__((noinline))
static void
B4S_FN(b4s_s3a_capmod2_cv)(B4S_PP_ARGS, BSIM4Soa24 * restrict s, int nv)
{
    const b4s_vd z0 = b4s_set1(0.0);
    const b4s_vd one = b4s_set1(1.0);
    const b4s_vd half = b4s_set1(0.5);
    const b4s_vd two = b4s_set1(2.0);
    const b4s_vd exp_th = b4s_set1(B4V_EXP_THRESHOLD);
    const b4s_vd nexp_th = b4s_set1(-B4V_EXP_THRESHOLD);
    const b4s_vd max_exp = b4s_set1(B4V_MAX_EXP);
    const b4s_vd min_exp = b4s_set1(B4V_MIN_EXP);
    const b4s_vd epssi = b4s_set1(B4V_EPSSI);

    /* 3A-1: VgsteffCV + 3 derivs (reuse Idl/dIdl_* as VgsteffCV/dVgCV_*) */
    b4s_vm any_mid = vdupq_n_u64(0ULL);
    for (int k = 0; k < nv; k++) {
        b4s_vd noff_p = B4S_PP(noff, k);
        b4s_vd noff = b4s_ld(s->n, k) * noff_p;
        b4s_vd dnoff_d = noff_p * b4s_ld(s->dn_dVd, k);
        b4s_vd dnoff_b = noff_p * b4s_ld(s->dn_dVb, k);
        b4s_vd vtm = B4S_PP(vtm, k);
        b4s_vd T0 = vtm * noff;
        b4s_vd inv_noff = one / noff;
        b4s_vd dVg_off = b4s_ld(s->Vgst, k) - B4S_PP(voffcv, k);
        b4s_vd VgstNVt = dVg_off * inv_noff * (one / vtm);
        b4s_vm m_hi = vcgtq_f64(VgstNVt, exp_th);
        b4s_vm m_lo = vcltq_f64(VgstNVt, nexp_th);
        b4s_vm m_mid = (~m_hi) & (~m_lo);
        any_mid = vorrq_u64(any_mid, m_mid);
        b4s_vd vg_lo = T0 * b4s_set1(B4V_LOG1P_MIN_EXP);
        b4s_vd ratio_lo = vg_lo * inv_noff;
        b4s_st(s->t0, k, T0);
        b4s_st(s->t1, k, inv_noff);
        b4s_st(s->t2, k, dVg_off);
        b4s_st(s->t3, k, VgstNVt);
        b4s_st(s->t4, k, dnoff_d);
        b4s_st(s->t5, k, dnoff_b);
        b4s_stm(s->mk0, k, m_mid);
        b4s_st(s->Idl, k, vbslq_f64(m_hi, dVg_off, vg_lo));
        b4s_st(s->dIdl_dVg, k, vbslq_f64(m_hi, b4s_ld(s->dVgs_eff_dVg, k), z0));
        b4s_st(s->dIdl_dVd, k, vbslq_f64(m_hi, -b4s_ld(s->dVth_dVd, k), ratio_lo * dnoff_d));
        b4s_st(s->dIdl_dVb, k, vbslq_f64(m_hi, -b4s_ld(s->dVth_dVb, k), ratio_lo * dnoff_b));
    }
    if (b4s_any(any_mid)) {
        for (int k = 0; k < nv; k++) {
            b4s_vd ex = b4s_exp_cl(b4s_ld(s->t3, k), -B4V_EXP_THRESHOLD, B4V_EXP_THRESHOLD);
            b4s_st(s->t6, k, ex);
            b4s_st(s->t7, k, one + ex);
        }
        b4s_log_arr(s->t3, s->t7, nv);
        for (int k = 0; k < nv; k++) {
            b4s_vm m_mid = b4s_ldm(s->mk0, k);
            b4s_vd vg = b4s_ld(s->t0, k) * b4s_ld(s->t3, k);
            b4s_vd dg0 = b4s_ld(s->t6, k) / b4s_ld(s->t7, k);
            b4s_vd inv_noff = b4s_ld(s->t1, k);
            b4s_vd dVg_off = b4s_ld(s->t2, k);
            b4s_vd dnd = b4s_ld(s->t4, k), dnb = b4s_ld(s->t5, k);
            b4s_st(s->Idl, k, vbslq_f64(m_mid, vg, b4s_ld(s->Idl, k)));
            b4s_st(s->dIdl_dVd, k, vbslq_f64(m_mid, -dg0 * (b4s_ld(s->dVth_dVd, k) + dVg_off * inv_noff * dnd) + vg * inv_noff * dnd, b4s_ld(s->dIdl_dVd, k)));
            b4s_st(s->dIdl_dVb, k, vbslq_f64(m_mid, -dg0 * (b4s_ld(s->dVth_dVb, k) + dVg_off * inv_noff * dnb) + vg * inv_noff * dnb, b4s_ld(s->dIdl_dVb, k)));
            b4s_st(s->dIdl_dVg, k, vbslq_f64(m_mid, dg0 * b4s_ld(s->dVgs_eff_dVg, k), b4s_ld(s->dIdl_dVg, k)));
        }
    }

    /* 3A-2: Vfbeff, Tcen_ac (SVE FEXPA), Coxeff, Qac0, Qsub0
     * Scratch map: Vasat=Qac0, dVasat_dVg=dQac0_g, dVasat_dVb=dQac0_b
     *              VADIBL=Qsub0, dVADIBL_dVg=dQsub0_g, dVADIBL_dVd=dQsub0_d, dVADIBL_dVb=dQsub0_b */
    b4s_vm any_ac_mid = vdupq_n_u64(0ULL);
    for (int k = 0; k < nv; k++) {
        b4s_vd vfbzb = B4S_PP(vfbzb, k);
        b4s_vd Vgs_e = b4s_ld(s->Vgs_eff, k), VbsCV = b4s_ld(s->Vbseff, k);
        b4s_vd V3 = vfbzb - Vgs_e + VbsCV - b4s_set1(B4V_DELTA_3);
        b4s_vd f4 = b4s_set1(pp->f_vfbzb_le0 ? (-4.0 * B4V_DELTA_3) : (4.0 * B4V_DELTA_3));
        b4s_vd T0_fb = vsqrtq_f64(V3 * V3 + f4 * vfbzb);
        b4s_vd T1_fb = half * (one + V3 / T0_fb);
        b4s_st(s->t0, k, vfbzb - half * (V3 + T0_fb));            /* Vfbeff */
        b4s_st(s->t1, k, T1_fb * b4s_ld(s->dVgs_eff_dVg, k));     /* dVfbeff_dVg */
        b4s_st(s->t2, k, -T1_fb);                                 /* dVfbeff_dVb */

        b4s_vd inv_t = B4S_PP(inv_tox_ctm, k);
        b4s_vd tmp_ac = ((Vgs_e - VbsCV - vfbzb) * inv_t) * B4S_PP(acde, k);
        b4s_vm m_lo = vcleq_f64(tmp_ac, nexp_th);
        b4s_vm m_hi = vcgeq_f64(tmp_ac, exp_th);
        b4s_vm m_mid = (~m_lo) & (~m_hi);
        any_ac_mid = vorrq_u64(any_ac_mid, m_mid);
        b4s_st(s->t3, k, tmp_ac);
        b4s_stm(s->mk0, k, m_mid);
        b4s_st(s->t4, k, B4S_PP(ldeb, k) * vbslq_f64(m_lo, min_exp, max_exp));
        b4s_st(s->t5, k, z0);
        b4s_st(s->t6, k, z0);
    }
    if (b4s_any(any_ac_mid)) {
        for (int k = 0; k < nv; k++) {
            b4s_vm m_mid = b4s_ldm(s->mk0, k);
            b4s_vd tc = B4S_PP(ldeb, k) * b4s_exp_cl(b4s_ld(s->t3, k), -B4V_EXP_THRESHOLD, B4V_EXP_THRESHOLD);
            b4s_vd dtc = B4S_PP(acde, k) * tc;
            b4s_vd inv_t = B4S_PP(inv_tox_ctm, k);
            b4s_st(s->t4, k, vbslq_f64(m_mid, tc, b4s_ld(s->t4, k)));
            b4s_st(s->t5, k, vbslq_f64(m_mid, dtc * (b4s_ld(s->dVgs_eff_dVg, k) * inv_t), z0));
            b4s_st(s->t6, k, vbslq_f64(m_mid, dtc * (-inv_t), z0));
        }
    }
    for (int k = 0; k < nv; k++) {
        b4s_vd ldeb = B4S_PP(ldeb, k), link = B4S_PP(link_ctm, k);
        b4s_vd V3l = ldeb - b4s_ld(s->t4, k) - link;
        b4s_vd V4l = vsqrtq_f64(V3l * V3l + b4s_set1(4.0) * link * ldeb);
        b4s_vd Tcen = ldeb - half * (V3l + V4l);
        b4s_vd T1l = half * (one + V3l / V4l);
        b4s_vd dTc_g = b4s_ld(s->t5, k) * T1l;
        b4s_vd dTc_b = b4s_ld(s->t6, k) * T1l;
        b4s_vd coxp = B4S_PP(coxp, k);
        b4s_vd Coxeff = (epssi * coxp) / (epssi + coxp * Tcen);
        b4s_vd dCox_base = -Coxeff * Coxeff * b4s_set1(1.0 / B4V_EPSSI);
        b4s_vd dCox_g = dCox_base * dTc_g, dCox_b = dCox_base * dTc_b;
        b4s_vd CoxWL_c = B4S_PP(CoxWL_ov_coxe, k);
        b4s_vd CoxWLcen = CoxWL_c * Coxeff;
        b4s_vd Vfbeff = b4s_ld(s->t0, k);
        b4s_vd dVf_g = b4s_ld(s->t1, k), dVf_b = b4s_ld(s->t2, k);
        b4s_vd QovCox_ac = CoxWL_c * (Vfbeff - B4S_PP(vfbzb, k));
        b4s_st(s->Vasat, k, QovCox_ac * Coxeff);
        b4s_st(s->dVasat_dVg, k, CoxWLcen * dVf_g + QovCox_ac * dCox_g);
        b4s_st(s->dVasat_dVb, k, CoxWLcen * dVf_b + QovCox_ac * dCox_b);
        if (!pp->f_k1ox_zero) {
            b4s_vd k1ox = B4S_PP(k1ox, k);
            b4s_vd T0s = half * k1ox;
            b4s_vd T3s = b4s_ld(s->Vgs_eff, k) - Vfbeff - b4s_ld(s->Vbseff, k) - b4s_ld(s->Idl, k);
            b4s_vm m_neg = vcltq_f64(T3s, z0);
            b4s_vd T1_pos = vsqrtq_f64(vmaxnmq_f64(T0s * T0s + T3s, b4s_set1(1.0e-300)));
            b4s_vd T1s = vbslq_f64(m_neg, T0s + T3s / k1ox, T1_pos);
            b4s_vd T2s = vbslq_f64(m_neg, CoxWLcen, CoxWLcen * T0s / T1_pos);
            b4s_vd QovSub = CoxWL_c * k1ox * (T1s - T0s);
            b4s_st(s->VADIBL, k, QovSub * Coxeff);
            b4s_st(s->dVADIBL_dVg, k, T2s * (b4s_ld(s->dVgs_eff_dVg, k) - dVf_g - b4s_ld(s->dIdl_dVg, k)) + QovSub * dCox_g);
            b4s_st(s->dVADIBL_dVd, k, -T2s * b4s_ld(s->dIdl_dVd, k));
            b4s_st(s->dVADIBL_dVb, k, -T2s * (dVf_b + one + b4s_ld(s->dIdl_dVb, k)) + QovSub * dCox_b);
        } else {
            b4s_st(s->VADIBL, k, z0); b4s_st(s->dVADIBL_dVg, k, z0); b4s_st(s->dVADIBL_dVd, k, z0); b4s_st(s->dVADIBL_dVb, k, z0);
        }
    }

    /* 3A-3: DeltaPhi, VgDP, Inversion Tcen_i, Coxeff_i (batched log + SVE FEXPA) */
    for (int k = 0; k < nv; k++) {
        b4s_vd vtm = B4S_PP(vtm, k), moin = B4S_PP(moin, k), k1ox = B4S_PP(k1ox, k), sqPhi = B4S_PP(sqrtPhi, k);
        b4s_vd Den_dp = pp->f_k1ox_le0 ? (b4s_set1(0.25) * moin * vtm) : (moin * vtm * k1ox * k1ox);
        b4s_vd T0_dp  = pp->f_k1ox_le0 ? (half * sqPhi) : (k1ox * sqPhi);
        b4s_vd VgCV = b4s_ld(s->Idl, k);
        b4s_vd T1_dp = two * T0_dp + VgCV;
        b4s_st(s->t0, k, one + T1_dp * VgCV / Den_dp);
        b4s_st(s->t1, k, two * vtm * (T1_dp - T0_dp) / (Den_dp + T1_dp * VgCV)); /* dDeltaPhi_dVg */
        b4s_st(s->t2, k, (VgCV + B4S_PP(vtfbphi2, k)) * B4S_PP(inv_2e8_toxp, k)); /* T0_i */
    }
    b4s_log_arr(s->t3, s->t0, nv);
    b4s_log_arr(s->t4, s->t2, nv);
    /* Store VgDP->Cclm, dVgDP_dVg->dCclm_dVg, Coxeff_i->VACLM, CoxWLcen_i->dVACLM_dVg,
     * dCoxeff_ig/id/ib -> dCclm_dVb / dCclm_dVd / dVACLM_dVb */
    for (int k = 0; k < nv; k++) {
        b4s_vd VgCV = b4s_ld(s->Idl, k);
        b4s_vd DeltaPhi = B4S_PP(vtm, k) * b4s_ld(s->t3, k);
        b4s_vd T0_vg = VgCV - DeltaPhi - b4s_set1(0.001);
        b4s_vd dT0_vg = one - b4s_ld(s->t1, k);
        b4s_vd T1_vg = vsqrtq_f64(T0_vg * T0_vg + VgCV * b4s_set1(0.004));
        b4s_st(s->Cclm, k, half * (T0_vg + T1_vg));
        b4s_st(s->dCclm_dVg, k, half * (dT0_vg + (T0_vg * dT0_vg + b4s_set1(0.002)) / T1_vg));

        b4s_vd bdos = B4S_PP(bdos0p7, k);
        b4s_vd tmp_i = b4a_exp2(bdos * b4s_ld(s->t4, k));
        b4s_vd invT1_i = one / (one + tmp_i);
        b4s_vd T2_i = bdos * tmp_i * B4S_PP(inv_2e8_toxp, k) / b4s_ld(s->t2, k);
        b4s_vd Tcen_i = B4S_PP(ados1p9, k) * invT1_i;
        b4s_vd dTcen_i0 = -Tcen_i * T2_i * invT1_i;
        b4s_vd coxp = B4S_PP(coxp, k);
        b4s_vd Coxeff_i = (epssi * coxp) / (epssi + coxp * Tcen_i);
        b4s_vd dCox_i0 = -Coxeff_i * Coxeff_i * b4s_set1(1.0 / B4V_EPSSI) * dTcen_i0;
        b4s_st(s->VACLM, k, Coxeff_i);
        b4s_st(s->dVACLM_dVg, k, B4S_PP(CoxWL_ov_coxe, k) * Coxeff_i);
        b4s_st(s->dCclm_dVb, k, dCox_i0 * b4s_ld(s->dIdl_dVg, k)); /* dCoxeff_ig */
        b4s_st(s->dCclm_dVd, k, dCox_i0 * b4s_ld(s->dIdl_dVd, k)); /* dCoxeff_id */
        b4s_st(s->dVACLM_dVb, k, dCox_i0 * b4s_ld(s->dIdl_dVb, k)); /* dCoxeff_ib */
    }

    /* 3A-4: VdsatCV & VdseffCV (store VdseffCV->VASCBE, dVdseffCV_g/d/b -> dVASCBE_g/d/b) */
    b4s_vm any_vlt = vdupq_n_u64(0ULL);
    for (int k = 0; k < nv; k++) {
        b4s_vd abf = B4S_PP(abulkCVfactor, k);
        b4s_vd AbCV = b4s_ld(s->Abulk0, k) * abf;
        b4s_vd dAbCV_b = abf * b4s_ld(s->dAbulk0_dVb, k);
        b4s_vd invAbCV = one / AbCV;
        b4s_vd VgDP = b4s_ld(s->Cclm, k);
        b4s_vd VdsatCV = VgDP * invAbCV;
        b4s_vd T0_v = VdsatCV - b4s_ld(s->Vds, k) - b4s_set1(B4V_DELTA_4);
        b4s_vd dT0_g = b4s_ld(s->dCclm_dVg, k) * invAbCV;
        b4s_vd dT0_b = -VdsatCV * dAbCV_b * invAbCV;
        b4s_vd T1_v = vsqrtq_f64(T0_v * T0_v + b4s_set1(4.0 * B4V_DELTA_4) * VdsatCV);
        b4s_vd invT1_v = one / T1_v;
        b4s_vd dT1_base = (T0_v + b4s_set1(2.0 * B4V_DELTA_4)) * invT1_v;
        b4s_vd dT1_d = -T0_v * invT1_v;
        b4s_vd dT1_b = dT1_base * dT0_b;
        b4s_vd dT1_g = dT1_base * dT0_g;
        any_vlt = vorrq_u64(any_vlt, vcltq_f64(T0_v, z0));
        b4s_st(s->t0, k, T0_v);
        b4s_st(s->t1, k, T1_v);
        b4s_st(s->t2, k, VdsatCV);
        b4s_st(s->t3, k, dT0_g);
        b4s_st(s->t4, k, dT0_b);
        b4s_st(s->t5, k, dT1_g);
        b4s_st(s->t6, k, dT1_d);
        b4s_st(s->t7, k, dT1_b);
        b4s_st(s->VASCBE, k, VdsatCV - half * (T0_v + T1_v));
        b4s_st(s->dVASCBE_dVg, k, half * (dT0_g - dT1_g));
        b4s_st(s->dVASCBE_dVd, k, half * (one - dT1_d));
        b4s_st(s->dVASCBE_dVb, k, half * (dT0_b - dT1_b));
        b4s_st(s->VADITS, k, AbCV);
        b4s_st(s->dVADITS_dVg, k, dAbCV_b);
        b4s_st(s->dVADITS_dVd, k, invAbCV);
    }
    if (__builtin_expect(b4s_any(any_vlt), 0)) {
        for (int k = 0; k < nv; k++) {
            b4s_vd T0_v = b4s_ld(s->t0, k);
            b4s_vm m_ge = vcgeq_f64(T0_v, z0);
            b4s_vd T1_v = b4s_ld(s->t1, k);
            b4s_vd inv_diff = one / (T1_v - T0_v);
            b4s_vd T3_v = b4s_set1(2.0 * B4V_DELTA_4) * inv_diff;
            b4s_vd T4_v = one - T3_v;
            b4s_vd VdsatCV = b4s_ld(s->t2, k);
            b4s_vd T5_v = VdsatCV * T3_v * inv_diff;
            b4s_vd vb_fac = pp->is_v6 ? (T4_v - T5_v) : (one - T5_v);
            b4s_vd dT0_g = b4s_ld(s->t3, k), dT0_b = b4s_ld(s->t4, k);
            b4s_st(s->VASCBE, k, vbslq_f64(m_ge, b4s_ld(s->VASCBE, k), VdsatCV * T4_v));
            b4s_st(s->dVASCBE_dVg, k, vbslq_f64(m_ge, b4s_ld(s->dVASCBE_dVg, k), dT0_g * T4_v + T5_v * (b4s_ld(s->t5, k) - dT0_g)));
            b4s_st(s->dVASCBE_dVd, k, vbslq_f64(m_ge, b4s_ld(s->dVASCBE_dVd, k), T5_v * (b4s_ld(s->t6, k) + one)));
            b4s_st(s->dVASCBE_dVb, k, vbslq_f64(m_ge, b4s_ld(s->dVASCBE_dVb, k), dT0_b * vb_fac + T5_v * b4s_ld(s->t7, k)));
        }
    }

    /* 3A-5: Channel charges qgate, qbulk, qdrn + 9 intrinsic capacitances cggb..cbdb */
    for (int k = 0; k < nv; k++) {
        b4s_vm m_vds0 = vceqq_f64(b4s_ld(s->Vds, k), z0);
        b4s_vd VdseffCV = vbslq_f64(m_vds0, z0, b4s_ld(s->VASCBE, k));
        b4s_vd dVd_g = vbslq_f64(m_vds0, z0, b4s_ld(s->dVASCBE_dVg, k));
        b4s_vd dVd_d = b4s_ld(s->dVASCBE_dVd, k);
        b4s_vd dVd_b = vbslq_f64(m_vds0, z0, b4s_ld(s->dVASCBE_dVb, k));

        b4s_vd AbCV = b4s_ld(s->VADITS, k), dAbCV_b = b4s_ld(s->dVADITS_dVg, k), invAbCV = b4s_ld(s->dVADITS_dVd, k);
        b4s_vd T1_q = b4s_ld(s->Cclm, k), dVgDP_g = b4s_ld(s->dCclm_dVg, k);
        b4s_vd T0_q = AbCV * VdseffCV;
        b4s_vd T2_q = b4s_set1(12.0) * (T1_q - half * T0_q + b4s_set1(1.0e-20));
        b4s_vd invT2_q = one / T2_q;
        b4s_vd T3_q = T0_q * invT2_q;
        b4s_vd T4_q = one - b4s_set1(12.0) * T3_q * T3_q;
        b4s_vd T5_q = AbCV * (b4s_set1(6.0) * T0_q * (b4s_set1(4.0) * T1_q - T0_q) * (invT2_q * invT2_q) - half);
        b4s_vd T6_q = T5_q * VdseffCV * invAbCV;

        b4s_vd CoxWLcen_i = b4s_ld(s->dVACLM_dVg, k);
        b4s_vd invCox_i = one / b4s_ld(s->VACLM, k);
        b4s_vd dVgCV_g = b4s_ld(s->dIdl_dVg, k), dVgCV_d = b4s_ld(s->dIdl_dVd, k), dVgCV_b = b4s_ld(s->dIdl_dVb, k);
        b4s_vd dCox_ig = b4s_ld(s->dCclm_dVb, k), dCox_id = b4s_ld(s->dCclm_dVd, k), dCox_ib = b4s_ld(s->dVACLM_dVb, k);

        b4s_vd qgate = CoxWLcen_i * (T1_q - T0_q * (half - T3_q));
        b4s_vd Qov_g = qgate * invCox_i;
        b4s_vd Cgg1_0 = CoxWLcen_i * (T4_q * dVgDP_g + T5_q * dVd_g);
        b4s_vd Cgd1 = CoxWLcen_i * T5_q * dVd_d + Cgg1_0 * dVgCV_d + Qov_g * dCox_id;
        b4s_vd Cgb1 = CoxWLcen_i * (T5_q * dVd_b + T6_q * dAbCV_b) + Cgg1_0 * dVgCV_b + Qov_g * dCox_ib;
        b4s_vd Cgg1 = Cgg1_0 * dVgCV_g + Qov_g * dCox_ig;

        b4s_vd T7_q = one - AbCV;
        b4s_vd T9_q = b4s_set1(12.0) * T7_q * T0_q * T0_q / ((T2_q * T2_q) * AbCV);
        b4s_vd T11_q = -T7_q * T5_q * invAbCV;
        b4s_vd T12_q = -(T9_q * T1_q * invAbCV + VdseffCV * (half - T3_q));
        b4s_vd qbulk = CoxWLcen_i * T7_q * (half * VdseffCV - T0_q * VdseffCV * invT2_q);
        b4s_vd Qov_b = qbulk * invCox_i;
        b4s_vd Cbg1_0 = CoxWLcen_i * (T9_q * dVgDP_g + T11_q * dVd_g);
        b4s_vd Cbd1 = CoxWLcen_i * T11_q * dVd_d + Cbg1_0 * dVgCV_d + Qov_b * dCox_id;
        b4s_vd Cbb1 = CoxWLcen_i * (T11_q * dVd_b + T12_q * dAbCV_b) + Cbg1_0 * dVgCV_b + Qov_b * dCox_ib;
        b4s_vd Cbg1 = Cbg1_0 * dVgCV_g + Qov_b * dCox_ig;

        b4s_vd qsrc, Csg, Csd, Csb;
        if (pp->xpart_mode == 0) {
            b4s_vd T2p = T2_q * b4s_set1(1.0 / 12.0);
            b4s_vd invT2p = one / T2p;
            b4s_vd T3p = half * CoxWLcen_i * (invT2p * invT2p);
            b4s_vd T4p = T1_q * (b4s_set1(2.0 / 3.0) * T0_q * T0_q + T1_q * (T1_q - b4s_set1(4.0 / 3.0) * T0_q))
                       - b4s_set1(2.0 / 15.0) * T0_q * T0_q * T0_q;
            qsrc = -T3p * T4p;
            b4s_vd Qov_s = qsrc * invCox_i;
            b4s_vd T8p = b4s_set1(4.0 / 3.0) * T1_q * (T1_q - T0_q) + b4s_set1(0.4) * T0_q * T0_q;
            b4s_vd T5p = -two * qsrc * invT2p - T3p * (T1_q * (b4s_set1(3.0) * T1_q - b4s_set1(8.0 / 3.0) * T0_q) + b4s_set1(2.0 / 3.0) * T0_q * T0_q);
            b4s_vd T6p = AbCV * (qsrc * invT2p + T3p * T8p);
            b4s_vd T7p = T6p * VdseffCV * invAbCV;
            b4s_vd Csg0 = T5p * dVgDP_g + T6p * dVd_g;
            Csd = Csg0 * dVgCV_d + T6p * dVd_d + Qov_s * dCox_id;
            Csb = Csg0 * dVgCV_b + T6p * dVd_b + T7p * dAbCV_b + Qov_s * dCox_ib;
            Csg = Csg0 * dVgCV_g + Qov_s * dCox_ig;
        } else if (pp->xpart_mode == 2) {
            qsrc = -half * qgate; Csg = -half * Cgg1; Csd = -half * Cgd1; Csb = -half * Cgb1;
        } else {
            qsrc = -CoxWLcen_i * (half * T1_q + b4s_set1(0.25) * T0_q - half * T0_q * T0_q * invT2_q);
            b4s_vd Qov = qsrc * invCox_i;
            b4s_vd T2d = T2_q + T2_q, invT3d = one / (T2d * T2d);
            b4s_vd T7d = -(b4s_set1(0.25) - b4s_set1(12.0) * T0_q * (b4s_set1(4.0) * T1_q - T0_q) * invT3d);
            b4s_vd T4d = -(half + b4s_set1(24.0) * T0_q * T0_q * invT3d) * dVgDP_g;
            b4s_vd T5d = T7d * AbCV, T6d = T7d * VdseffCV;
            b4s_vd Csg0 = CoxWLcen_i * (T4d + T5d * dVd_g);
            Csd = CoxWLcen_i * T5d * dVd_d + Csg0 * dVgCV_d + Qov * dCox_id;
            Csb = CoxWLcen_i * (T5d * dVd_b + T6d * dAbCV_b) + Csg0 * dVgCV_b + Qov * dCox_ib;
            Csg = Csg0 * dVgCV_g + Qov * dCox_ig;
        }

        b4s_vd QacSub = b4s_ld(s->Vasat, k) + b4s_ld(s->VADIBL, k);
        qgate = qgate + QacSub - qbulk;
        qbulk = qbulk - QacSub;
        b4s_vd qdrn = -(qgate + qbulk + qsrc);

        b4s_vd dVb = b4s_ld(s->dVbseff_dVb, k);
        b4s_vd Cbg = Cbg1 - b4s_ld(s->dVasat_dVg, k) - b4s_ld(s->dVADIBL_dVg, k);
        b4s_vd Cbd = Cbd1 - b4s_ld(s->dVADIBL_dVd, k);
        b4s_vd cbb_raw = Cbb1 - b4s_ld(s->dVasat_dVb, k) - b4s_ld(s->dVADIBL_dVb, k);
        b4s_vd Cbb = cbb_raw * dVb;
        b4s_vd Cgg = Cgg1 - Cbg;
        b4s_vd Cgd = Cgd1 - Cbd;
        b4s_vd Cgb = (Cgb1 - cbb_raw) * dVb;
        Csb = Csb * dVb;

        b4s_st(s->qgate, k, qgate); b4s_st(s->qbulk, k, qbulk); b4s_st(s->qdrn, k, qdrn);
        b4s_st(s->cggb, k, Cgg);
        b4s_st(s->cgsb, k, -(Cgg + Cgd + Cgb));
        b4s_st(s->cgdb, k, Cgd);
        b4s_st(s->cdgb, k, -(Cgg + Cbg + Csg));
        b4s_st(s->cdsb, k, Cgg + Cgd + Cgb + Cbg + Cbd + Cbb + Csg + Csd + Csb);
        b4s_st(s->cddb, k, -(Cgd + Cbd + Csd));
        b4s_st(s->cbgb, k, Cbg);
        b4s_st(s->cbsb, k, -(Cbg + Cbd + Cbb));
        b4s_st(s->cbdb, k, Cbd);
    }
}

/* ========================================================================= */
/* Stage 3B: Junction Depletion C + Overlap C + Total Terminal Charges/Caps  */
/* ========================================================================= */
__attribute__((noinline))
static void
B4S_FN(b4s_s3b_jct_ov_cap)(
    B4S_PP_ARGS,
    BSIM4Soa24 * restrict s,
    const BSIM4AppleJct * const * restrict jpts,
    BSIM4AppleL2 * const * restrict l2pts,
    int nact, int nv)
{
    const b4s_vd z0 = b4s_set1(0.0);
    const b4s_vd one = b4s_set1(1.0);
    const b4s_vd half = b4s_set1(0.5);

    uint16_t jct_any_flags = 0;
    for (int l = 0; l < 2 * nv; l++) jct_any_flags |= jpts[l]->flags;

    /* 3B-1: Source-bulk junction depletion C (batched log + SVE FEXPA!) */
    {
        b4s_vm any_neg = vdupq_n_u64(0ULL);
        for (int k = 0; k < nv; k++) {
            b4s_vd vbs = b4s_ld(s->vbs, k);
            b4s_vm m_neg = vcltq_f64(vbs, z0);
            any_neg = vorrq_u64(any_neg, m_neg);
            b4s_stm(s->mk0, k, m_neg);
            b4s_vd T1_f = vbs * B4S_JCT_LD(jpts, jctS_lin, k);
            b4s_vd js = B4S_JCT_LD(jpts, jctS_sum, k);
            b4s_st(s->qbs, k, vbs * (js + half * T1_f));
            b4s_st(s->capbs, k, js + T1_f);
        }
        if (b4s_any(any_neg)) {
            for (int k = 0; k < nv; k++) { b4s_st(s->t0, k, z0); b4s_st(s->t1, k, z0); }
#define B4S_JCT_COMP(flag, v_arr, invPhiF, mjF, halfFlag, phiF, inv1mF, czF) \
            if (jct_any_flags & (flag)) { \
                b4s_vm _any = vdupq_n_u64(0ULL); \
                for (int k = 0; k < nv; k++) { \
                    b4s_vm _m = vandq_u64(b4s_jct_mask(jpts, (flag), k), b4s_ldm(s->mk0, k)); \
                    _any = vorrq_u64(_any, _m); \
                    b4s_stm(s->mk1, k, _m); \
                    b4s_st(s->t2, k, vbslq_f64(_m, one - b4s_ld(s->v_arr, k) * B4S_PP(invPhiF, k), one)); \
                } \
                if (b4s_any(_any)) { \
                    if (pp->halfFlag) { \
                        for (int k = 0; k < nv; k++) b4s_st(s->t3, k, one / vsqrtq_f64(b4s_ld(s->t2, k))); \
                    } else { \
                        b4s_log_arr(s->t4, s->t2, nv); \
                        for (int k = 0; k < nv; k++) b4s_st(s->t3, k, b4a_exp2(-B4S_PP(mjF, k) * b4s_ld(s->t4, k))); \
                    } \
                    for (int k = 0; k < nv; k++) { \
                        b4s_vm _m = b4s_ldm(s->mk1, k); \
                        b4s_vd arg = b4s_ld(s->t2, k), sarg = b4s_ld(s->t3, k); \
                        b4s_vd cz = B4S_JCT_LD(jpts, czF, k); \
                        b4s_st(s->t0, k, vbslq_f64(_m, b4s_ld(s->t0, k) + (B4S_PP(phiF, k) * B4S_PP(inv1mF, k)) * cz * (one - arg * sarg), b4s_ld(s->t0, k))); \
                        b4s_st(s->t1, k, vbslq_f64(_m, b4s_ld(s->t1, k) + cz * sarg, b4s_ld(s->t1, k))); \
                    } \
                } \
            }
            B4S_JCT_COMP(B4A_JF_CZBS,    vbs, invPhiBS,    MJS,    f_mjs_half,    PhiBS,    inv1mMJS,    czbs)
            B4S_JCT_COMP(B4A_JF_CZBSSW,  vbs, invPhiBSWS,  MJSWS,  f_mjsws_half,  PhiBSWS,  inv1mMJSWS,  czbssw)
            B4S_JCT_COMP(B4A_JF_CZBSSWG, vbs, invPhiBSWGS, MJSWGS, f_mjswgs_half, PhiBSWGS, inv1mMJSWGS, czbsswg)
            for (int k = 0; k < nv; k++) {
                b4s_vm m_neg = b4s_ldm(s->mk0, k);
                b4s_st(s->qbs, k, vbslq_f64(m_neg, b4s_ld(s->t0, k), b4s_ld(s->qbs, k)));
                b4s_st(s->capbs, k, vbslq_f64(m_neg, b4s_ld(s->t1, k), b4s_ld(s->capbs, k)));
            }
        }
    }

    /* 3B-2: Drain-bulk junction depletion C */
    {
        b4s_vm any_neg = vdupq_n_u64(0ULL);
        for (int k = 0; k < nv; k++) {
            b4s_vd vbd = b4s_ld(s->vbd, k);
            b4s_vm m_neg = vcltq_f64(vbd, z0);
            any_neg = vorrq_u64(any_neg, m_neg);
            b4s_stm(s->mk0, k, m_neg);
            b4s_vd T1_f = vbd * B4S_JCT_LD(jpts, jctD_lin, k);
            b4s_vd jd = B4S_JCT_LD(jpts, jctD_sum, k);
            b4s_st(s->qbd, k, vbd * (jd + half * T1_f));
            b4s_st(s->capbd, k, jd + T1_f);
        }
        if (b4s_any(any_neg)) {
            for (int k = 0; k < nv; k++) { b4s_st(s->t0, k, z0); b4s_st(s->t1, k, z0); }
            B4S_JCT_COMP(B4A_JF_CZBD,    vbd, invPhiBD,    MJD,    f_mjd_half,    PhiBD,    inv1mMJD,    czbd)
            B4S_JCT_COMP(B4A_JF_CZBDSW,  vbd, invPhiBSWD,  MJSWD,  f_mjswd_half,  PhiBSWD,  inv1mMJSWD,  czbdsw)
            B4S_JCT_COMP(B4A_JF_CZBDSWG, vbd, invPhiBSWGD, MJSWGD, f_mjswgd_half, PhiBSWGD, inv1mMJSWGD, czbdswg)
            for (int k = 0; k < nv; k++) {
                b4s_vm m_neg = b4s_ldm(s->mk0, k);
                b4s_st(s->qbd, k, vbslq_f64(m_neg, b4s_ld(s->t0, k), b4s_ld(s->qbd, k)));
                b4s_st(s->capbd, k, vbslq_f64(m_neg, b4s_ld(s->t1, k), b4s_ld(s->capbd, k)));
            }
        }
    }
#undef B4S_JCT_COMP

    /* 3B-3: Overlap C + Total terminal charges & 12 capacitances + q_lin */
    for (int k = 0; k < nv; k++) {
        b4s_vd vgd = b4s_ld(s->vgd, k), vgs = b4s_ld(s->vgs, k);
        b4s_vd cgdo, qgdo, cgso, qgso;
        if (pp->weffCV_cgdl != 0.0) {
            b4s_vd T0 = vgd + b4s_set1(B4V_DELTA_1);
            b4s_vd T1 = vsqrtq_f64(T0 * T0 + b4s_set1(4.0 * B4V_DELTA_1));
            b4s_vd T2 = half * (T0 - T1);
            b4s_vd T4 = vsqrtq_f64(one - (b4s_set1(4.0) * B4S_PP(inv_ckappad, k)) * T2);
            b4s_vd wcd = B4S_PP(weffCV_cgdl, k);
            b4s_vd cg_tot = B4S_PP(cgdo, k) + wcd;
            cgdo = cg_tot - wcd * (one - one / T4) * (half - half * T0 / T1);
            qgdo = cg_tot * vgd - wcd * (T2 + (half * B4S_PP(ckappad, k)) * (T4 - one));
        } else {
            cgdo = B4S_PP(cgdo, k); qgdo = cgdo * vgd;
        }
        if (pp->weffCV_cgsl != 0.0) {
            b4s_vd T0s = vgs + b4s_set1(B4V_DELTA_1);
            b4s_vd T1s = vsqrtq_f64(T0s * T0s + b4s_set1(4.0 * B4V_DELTA_1));
            b4s_vd T2s = half * (T0s - T1s);
            b4s_vd T4s = vsqrtq_f64(one - (b4s_set1(4.0) * B4S_PP(inv_ckappas, k)) * T2s);
            b4s_vd wcs = B4S_PP(weffCV_cgsl, k);
            b4s_vd cg_tot = B4S_PP(cgso, k) + wcs;
            cgso = cg_tot - wcs * (one - one / T4s) * (half - half * T0s / T1s);
            qgso = cg_tot * vgs - wcs * (T2s + (half * B4S_PP(ckappas, k)) * (T4s - one));
        } else {
            cgso = B4S_PP(cgso, k); qgso = cgso * vgs;
        }
        if (pp->f_nf_ne1) {
            b4s_vd vnf = B4S_PP(nf, k);
            cgdo = cgdo * vnf; cgso = cgso * vnf; qgdo = qgdo * vnf; qgso = qgso * vnf;
        }
        b4s_vd cgbo = B4S_PP(cgbo, k), vgb = b4s_ld(s->vgb, k), vbd = b4s_ld(s->vbd, k), vbs = b4s_ld(s->vbs, k);
        b4s_vd qgb = cgbo * vgb;
        b4s_vd qgate_tot = b4s_ld(s->qgate, k) + qgdo + qgso + qgb;
        b4s_vd qbulk_tot = b4s_ld(s->qbulk, k) - qgb;
        b4s_vd qdrn = b4s_ld(s->qdrn, k);
        b4s_vm m_fwd = b4s_ldm(s->m_fwd, k);
        b4s_vd qdrn_fwd = qdrn - qgdo;
        b4s_vd qdrn_rev = -(qgate_tot + qbulk_tot + (qdrn - qgso));
        b4s_vd qdrn_tot = vbslq_f64(m_fwd, qdrn_fwd, qdrn_rev);
        b4s_vd qbd = b4s_ld(s->qbd, k), qbs = b4s_ld(s->qbs, k);
        b4s_st(s->qg_st, k, qgate_tot);
        b4s_st(s->qd_st, k, qdrn_tot - qbd);
        b4s_st(s->qb_st, k, qbulk_tot + qbd + qbs);

        b4s_vd cggb = b4s_ld(s->cggb, k), cgdb = b4s_ld(s->cgdb, k), cgsb = b4s_ld(s->cgsb, k);
        b4s_vd cdgb = b4s_ld(s->cdgb, k), cddb = b4s_ld(s->cddb, k), cdsb = b4s_ld(s->cdsb, k);
        b4s_vd cbgb = b4s_ld(s->cbgb, k), cbdb = b4s_ld(s->cbdb, k), cbsb = b4s_ld(s->cbsb, k);
        b4s_vd capbd = b4s_ld(s->capbd, k), capbs = b4s_ld(s->capbs, k);

        b4s_vd Cggb = cggb + cgdo + cgso + cgbo;
        b4s_vd Cgdb = vbslq_f64(m_fwd, cgdb, cgsb) - cgdo;
        b4s_vd Cgsb = vbslq_f64(m_fwd, cgsb, cgdb) - cgso;
        b4s_vd cgg_bg_dg = cggb + cbgb + cdgb;
        b4s_vd Cdgb = vbslq_f64(m_fwd, cdgb - cgdo, -(cgg_bg_dg + cgdo));
        b4s_vd Csgb = vbslq_f64(m_fwd, -(cgg_bg_dg + cgso), cdgb - cgso);
        b4s_vd Cbgb = cbgb - cgbo;
        b4s_vd c_sum_d = cgdb + cbdb + cddb;
        b4s_vd c_sum_s = cgsb + cbsb + cdsb;
        b4s_vd Cddb = vbslq_f64(m_fwd, cddb + capbd + cgdo, capbd + cgdo - c_sum_s);
        b4s_vd Cdsb = vbslq_f64(m_fwd, cdsb, -c_sum_d);
        b4s_vd Csdb = vbslq_f64(m_fwd, -c_sum_d, cdsb);
        b4s_vd Cssb = vbslq_f64(m_fwd, capbs + cgso - c_sum_s, cddb + capbs + cgso);
        b4s_vd Cbdb = vbslq_f64(m_fwd, cbdb, cbsb) - capbd;
        b4s_vd Cbsb = vbslq_f64(m_fwd, cbsb, cbdb) - capbs;

        b4s_st(s->Cggb, k, Cggb); b4s_st(s->Cgdb, k, Cgdb); b4s_st(s->Cgsb, k, Cgsb);
        b4s_st(s->Cdgb, k, Cdgb); b4s_st(s->Cddb, k, Cddb); b4s_st(s->Cdsb, k, Cdsb);
        b4s_st(s->Csgb, k, Csgb); b4s_st(s->Csdb, k, Csdb); b4s_st(s->Cssb, k, Cssb);
        b4s_st(s->Cbgb, k, Cbgb); b4s_st(s->Cbdb, k, Cbdb); b4s_st(s->Cbsb, k, Cbsb);
        b4s_st(s->qlg, k, -Cggb * vgb + Cgdb * vbd + Cgsb * vbs);
        b4s_st(s->qld, k, -Cdgb * vgb + Cddb * vbd + Cdsb * vbs);
        b4s_st(s->qlb, k, -Cbgb * vgb + Cbdb * vbd + Cbsb * vbs);
    }

    /* Scatter C-V anchor + capacitances to l2pts[0..nact-1] */
    for (int l = 0; l < nact; l++) {
        BSIM4AppleL2 * restrict l2 = l2pts[l];
        l2->a_vds = s->vds[l]; l2->a_vgs = s->vgs[l]; l2->a_vbs = s->vbs[l]; l2->a_vbd = s->vbd[l];
        l2->qg_st = s->qg_st[l]; l2->qd_st = s->qd_st[l]; l2->qb_st = s->qb_st[l];
        l2->Cggb = s->Cggb[l]; l2->Cgdb = s->Cgdb[l]; l2->Cgsb = s->Cgsb[l];
        l2->Cdgb = s->Cdgb[l]; l2->Cddb = s->Cddb[l]; l2->Cdsb = s->Cdsb[l];
        l2->Csgb = s->Csgb[l]; l2->Csdb = s->Csdb[l]; l2->Cssb = s->Cssb[l];
        l2->Cbgb = s->Cbgb[l]; l2->Cbdb = s->Cbdb[l]; l2->Cbsb = s->Cbsb[l];
        l2->q_lin_g = s->qlg[l]; l2->q_lin_d = s->qld[l]; l2->q_lin_b = s->qlb[l];
    }
}

#undef B4S_FN
#undef B4S_PP_ARGS
#undef B4S_PP_PASS
#undef B4S_PP
#undef B4S_PP2
