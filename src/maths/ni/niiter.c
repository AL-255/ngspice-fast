/**********
Copyright 1990 Regents of the University of California.  All rights reserved.
Author: 1985 Thomas L. Quarles
Modified: 2001 AlansFixes
**********/

/*
 * NIiter(ckt,maxIter)
 *
 *  This subroutine performs the actual numerical iteration.
 *  It uses the sparse matrix stored in the circuit struct
 *  along with the matrix loading program, the load data, the
 *  convergence test function, and the convergence parameters
 */

#include "ngspice/ngspice.h"
#include "ngspice/trandefs.h"
#include "ngspice/cktdefs.h"
#include "ngspice/smpdefs.h"
#include "ngspice/sperror.h"
#include "ngspice/fteext.h"
#if defined(KLU) && NGSPICE_OPT_GENERAL
#include <stdlib.h>
#include <string.h>
#ifdef USE_OMP
#include <omp.h>
#endif
#if NGSPICE_OPT_APPLE && defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#endif

/* Limit the number of 'singular matrix' warnings */
static int msgcount = 0;

static inline double
ni_seconds(const CKTcircuit *ckt)
{
#if NGSPICE_OPT_GENERAL
    if (ckt->CKTfromStash || ckt->CKTprobeOnlyMode)
        return 0.0;
#else
    NG_IGNORE(ckt);
#endif
    return SPfrontEnd->IFseconds();
}

#if defined(KLU) && NGSPICE_OPT_GENERAL
static double *s_super_lu_x = NULL;
static int s_super_lu_cap = 0;
static uint64_t s_super_lu_uid = 0;
static int s_super_lu_nmax = 0;
static int s_super_lu_valid = 0;

static int s_ch_stats_en = 0;
static unsigned long long s_ch_full_fac = 0;
static unsigned long long s_ch_ro_try_i1 = 0, s_ch_ro_acc_i1 = 0;
static unsigned long long s_ch_ro_try_i2 = 0, s_ch_ro_acc_i2 = 0;
static unsigned long long s_ch_sub_try = 0, s_ch_sub_acc = 0;
static unsigned long long s_ch_skip_drift = 0;
static unsigned long long s_ch_skip_noncon = 0;
static unsigned long long s_ch_skip_ag0 = 0;
static unsigned long long s_ch_skip_prevdx = 0;
static unsigned long long s_ch_try_i1 = 0, s_ch_acc_i1 = 0;
static unsigned long long s_ch_try_i2 = 0, s_ch_acc_i2 = 0;
static unsigned long long s_ch_try_nc = 0, s_ch_acc_nc = 0;
static unsigned long long s_ch_hist_i1[6] = {0, 0, 0, 0, 0, 0};
static unsigned long long s_ch_hist_i2[6] = {0, 0, 0, 0, 0, 0};

static void
ni_chord_hist_add(unsigned long long hist[6], double dx)
{
    if (dx < 1.0e-3) hist[0]++;
    else if (dx < 1.0e-2) hist[1]++;
    else if (dx < 5.0e-2) hist[2]++;
    else if (dx < 0.20) hist[3]++;
    else if (dx < 0.50) hist[4]++;
    else hist[5]++;
}

static void
ni_chord_print_stats(void)
{
    if (!s_ch_stats_en)
        return;
    fprintf(stderr,
            "[NI_CHORD_STATS] full_fac=%llu ro_i1=%llu/%llu ro_i2=%llu/%llu sub_ro=%llu/%llu post_i1=%llu/%llu post_i2=%llu/%llu nc_ch=%llu/%llu skip(drift=%llu nc=%llu ag0=%llu pdx=%llu)\n"
            "[NI_CHORD_HIST_I1] <1m=%llu <10m=%llu <50m=%llu <200m=%llu <500m=%llu >=500m=%llu\n"
            "[NI_CHORD_HIST_I2] <1m=%llu <10m=%llu <50m=%llu <200m=%llu <500m=%llu >=500m=%llu\n",
            s_ch_full_fac,
            s_ch_ro_acc_i1, s_ch_ro_try_i1,
            s_ch_ro_acc_i2, s_ch_ro_try_i2,
            s_ch_sub_acc, s_ch_sub_try,
            s_ch_acc_i1, s_ch_try_i1, s_ch_acc_i2, s_ch_try_i2,
            s_ch_acc_nc, s_ch_try_nc,
            s_ch_skip_drift, s_ch_skip_noncon, s_ch_skip_ag0, s_ch_skip_prevdx,
            s_ch_hist_i1[0], s_ch_hist_i1[1], s_ch_hist_i1[2], s_ch_hist_i1[3], s_ch_hist_i1[4], s_ch_hist_i1[5],
            s_ch_hist_i2[0], s_ch_hist_i2[1], s_ch_hist_i2[2], s_ch_hist_i2[3], s_ch_hist_i2[4], s_ch_hist_i2[5]);
}

static double
ni_env_double(const char *name, double defval)
{
    const char *s = getenv(name);
    if (!s || !*s)
        return defval;
    char *end = NULL;
    double v = strtod(s, &end);
    return (end == s) ? defval : v;
}

static void
ni_save_super_lu_x(const CKTcircuit *ckt)
{
    int nmax = ckt->CKTmaxEqNum;
    if (nmax <= 1 || !ckt->CKTrhsOld) {
        s_super_lu_valid = 0;
        return;
    }
    if (s_super_lu_cap < nmax) {
        double *nb = (double *)realloc(s_super_lu_x, (size_t)nmax * sizeof(double));
        if (!nb) {
            s_super_lu_valid = 0;
            return;
        }
        s_super_lu_x = nb;
        s_super_lu_cap = nmax;
    }
    const double * restrict src = ckt->CKTrhsOld;
    double * restrict dst = s_super_lu_x;
#ifdef USE_OMP
    int max_t = omp_get_max_threads();
    int eff = (max_t < 16) ? max_t : 16;
    if (eff > 1 && nmax >= 16384 && !omp_in_parallel()) {
        #pragma omp parallel for schedule(static) num_threads(eff)
        for (int k = 0; k < nmax; k++)
            dst[k] = src[k];
    } else
#endif
    {
        memcpy(dst, src, (size_t)nmax * sizeof(double));
    }
    s_super_lu_uid = ckt->CKTuniqueId;
    s_super_lu_nmax = nmax;
    s_super_lu_valid = (s_super_lu_uid != 0) ? 1 : 0;
}

#if NGSPICE_OPT_APPLE && defined(__aarch64__) && defined(__ARM_NEON)
/* 12-wide (6x128-bit) NEON max |a[k] - b[k]| over [start, end), skipping non-voltage nodes when isVolt != NULL.
 * Uses 6 independent accumulators to saturate Cortex-X925's 6 unified FP/ASIMD pipes.
 * Uses vmaxq_f64 (IEEE-754 NaN-propagating) so !isfinite(mx) catches both NaN and +/-Inf. */
static inline double
ni_max_abs_diff_neon(const double * restrict a, const double * restrict b,
                     const unsigned char * restrict isVolt,
                     int start, int end, int *has_nonfinite_out)
{
    float64x2_t acc0 = vdupq_n_f64(0.0), acc1 = vdupq_n_f64(0.0);
    float64x2_t acc2 = vdupq_n_f64(0.0), acc3 = vdupq_n_f64(0.0);
    float64x2_t acc4 = vdupq_n_f64(0.0), acc5 = vdupq_n_f64(0.0);
    int k = start;
    if (!isVolt) {
        for (; k + 11 < end; k += 12) {
            acc0 = vmaxq_f64(acc0, vabsq_f64(vsubq_f64(vld1q_f64(a + k + 0),  vld1q_f64(b + k + 0))));
            acc1 = vmaxq_f64(acc1, vabsq_f64(vsubq_f64(vld1q_f64(a + k + 2),  vld1q_f64(b + k + 2))));
            acc2 = vmaxq_f64(acc2, vabsq_f64(vsubq_f64(vld1q_f64(a + k + 4),  vld1q_f64(b + k + 4))));
            acc3 = vmaxq_f64(acc3, vabsq_f64(vsubq_f64(vld1q_f64(a + k + 6),  vld1q_f64(b + k + 6))));
            acc4 = vmaxq_f64(acc4, vabsq_f64(vsubq_f64(vld1q_f64(a + k + 8),  vld1q_f64(b + k + 8))));
            acc5 = vmaxq_f64(acc5, vabsq_f64(vsubq_f64(vld1q_f64(a + k + 10), vld1q_f64(b + k + 10))));
        }
        for (; k + 3 < end; k += 4) {
            acc0 = vmaxq_f64(acc0, vabsq_f64(vsubq_f64(vld1q_f64(a + k + 0), vld1q_f64(b + k + 0))));
            acc1 = vmaxq_f64(acc1, vabsq_f64(vsubq_f64(vld1q_f64(a + k + 2), vld1q_f64(b + k + 2))));
        }
    } else {
        for (; k + 11 < end; k += 12) {
            unsigned char all_v = isVolt[k] & isVolt[k + 1] & isVolt[k + 2] & isVolt[k + 3] &
                                  isVolt[k + 4] & isVolt[k + 5] & isVolt[k + 6] & isVolt[k + 7] &
                                  isVolt[k + 8] & isVolt[k + 9] & isVolt[k + 10] & isVolt[k + 11];
            if (all_v != 0) {
                acc0 = vmaxq_f64(acc0, vabsq_f64(vsubq_f64(vld1q_f64(a + k + 0),  vld1q_f64(b + k + 0))));
                acc1 = vmaxq_f64(acc1, vabsq_f64(vsubq_f64(vld1q_f64(a + k + 2),  vld1q_f64(b + k + 2))));
                acc2 = vmaxq_f64(acc2, vabsq_f64(vsubq_f64(vld1q_f64(a + k + 4),  vld1q_f64(b + k + 4))));
                acc3 = vmaxq_f64(acc3, vabsq_f64(vsubq_f64(vld1q_f64(a + k + 6),  vld1q_f64(b + k + 6))));
                acc4 = vmaxq_f64(acc4, vabsq_f64(vsubq_f64(vld1q_f64(a + k + 8),  vld1q_f64(b + k + 8))));
                acc5 = vmaxq_f64(acc5, vabsq_f64(vsubq_f64(vld1q_f64(a + k + 10), vld1q_f64(b + k + 10))));
            } else {
                for (int j = k; j < k + 12; j++) {
                    if (!isVolt[j]) continue;
                    double d = fabs(a[j] - b[j]);
                    if (!isfinite(d)) {
                        if (has_nonfinite_out) *has_nonfinite_out = 1;
                        return 1.0e300;
                    }
                    acc0 = vmaxq_f64(acc0, vdupq_n_f64(d));
                }
            }
        }
        for (; k + 3 < end; k += 4) {
            if ((isVolt[k] & isVolt[k + 1] & isVolt[k + 2] & isVolt[k + 3]) != 0) {
                acc0 = vmaxq_f64(acc0, vabsq_f64(vsubq_f64(vld1q_f64(a + k + 0), vld1q_f64(b + k + 0))));
                acc1 = vmaxq_f64(acc1, vabsq_f64(vsubq_f64(vld1q_f64(a + k + 2), vld1q_f64(b + k + 2))));
            } else {
                for (int j = k; j < k + 4; j++) {
                    if (!isVolt[j]) continue;
                    double d = fabs(a[j] - b[j]);
                    if (!isfinite(d)) {
                        if (has_nonfinite_out) *has_nonfinite_out = 1;
                        return 1.0e300;
                    }
                    acc0 = vmaxq_f64(acc0, vdupq_n_f64(d));
                }
            }
        }
    }
    float64x2_t m01 = vmaxq_f64(acc0, acc1);
    float64x2_t m23 = vmaxq_f64(acc2, acc3);
    float64x2_t m45 = vmaxq_f64(acc4, acc5);
    float64x2_t acc = vmaxq_f64(vmaxq_f64(m01, m23), m45);
    double mx0 = vgetq_lane_f64(acc, 0);
    double mx1 = vgetq_lane_f64(acc, 1);
    double mx = (!isfinite(mx0) || !isfinite(mx1)) ? mx0 + mx1 : (mx0 > mx1 ? mx0 : mx1);
    if (!isfinite(mx)) {
        if (has_nonfinite_out) *has_nonfinite_out = 1;
        return 1.0e300;
    }
    for (; k < end; k++) {
        if (isVolt && !isVolt[k]) continue;
        double d = fabs(a[k] - b[k]);
        if (!isfinite(d)) {
            if (has_nonfinite_out) *has_nonfinite_out = 1;
            return 1.0e300;
        }
        if (d > mx) mx = d;
    }
    return mx;
}
#endif

static double
ni_max_drift_from_lu(const CKTcircuit *ckt)
{
    int nmax = ckt->CKTmaxEqNum;
    if (!s_super_lu_valid || ckt->CKTuniqueId == 0 || s_super_lu_uid != ckt->CKTuniqueId ||
        s_super_lu_nmax != nmax || !s_super_lu_x || !ckt->CKTrhsOld || nmax <= 1)
    {
        return 0.0;
    }
    const double * restrict ro = ckt->CKTrhsOld;
    const double * restrict lx = s_super_lu_x;
    const unsigned char * restrict isVolt =
        (ckt->CKTnodeIsVolt && ckt->CKTnodeIsVoltSize >= nmax - 1) ? ckt->CKTnodeIsVolt : NULL;
    double mx = 0.0;
#ifdef USE_OMP
    int max_t = omp_get_max_threads();
    int eff = (max_t < 16) ? max_t : 16;
    if (eff > 1 && nmax >= 16384 && !omp_in_parallel()) {
#if defined(__aarch64__) && defined(__linux__)
        if (eff > 10) {
            #pragma omp parallel for schedule(guided, 2048) num_threads(eff) reduction(max:mx)
            for (int k = 1; k < nmax; k++) {
                if (isVolt && !isVolt[k]) continue;
                double d = fabs(ro[k] - lx[k]);
                if (d > mx) mx = d;
            }
            return mx;
        }
#endif
        #pragma omp parallel for schedule(static) num_threads(eff) reduction(max:mx)
        for (int k = 1; k < nmax; k++) {
            if (isVolt && !isVolt[k]) continue;
            double d = fabs(ro[k] - lx[k]);
            if (d > mx) mx = d;
        }
        return mx;
    }
#endif
#if NGSPICE_OPT_APPLE && defined(__aarch64__) && defined(__ARM_NEON)
    return ni_max_abs_diff_neon(ro, lx, isVolt, 1, nmax, NULL);
#else
    for (int k = 1; k < nmax; k++) {
        if (isVolt && !isVolt[k]) continue;
        double d = fabs(ro[k] - lx[k]);
        if (d > mx) mx = d;
    }
    return mx;
#endif
}

static void
ni_save_ckt_lu_x(CKTcircuit *ckt)
{
    int nmax = ckt->CKTmaxEqNum;
    if (nmax <= 1 || !ckt->CKTrhsOld)
        return;
    if (ckt->CKTkluLuXCap < nmax) {
        double *nb = (double *)realloc(ckt->CKTkluLuX, (size_t)nmax * sizeof(double));
        if (!nb)
            return;
        ckt->CKTkluLuX = nb;
        ckt->CKTkluLuXCap = nmax;
    }
    const double * restrict src = ckt->CKTrhsOld;
    double * restrict dst = ckt->CKTkluLuX;
#ifdef USE_OMP
    int max_t = omp_get_max_threads();
    int eff = (max_t < 16) ? max_t : 16;
    if (eff > 1 && nmax >= 16384 && !omp_in_parallel()) {
        #pragma omp parallel for schedule(static) num_threads(eff)
        for (int k = 0; k < nmax; k++)
            dst[k] = src[k];
    } else
#endif
    {
        memcpy(dst, src, (size_t)nmax * sizeof(double));
    }
}

static double
ni_ckt_vdd_scale(const CKTcircuit *ckt)
{
    int nmax = ckt->CKTmaxEqNum;
    if (!ckt->CKTkluLuX || ckt->CKTkluLuXCap < nmax || nmax <= 1)
        return 1.0;
    const double * restrict lx = ckt->CKTkluLuX;
    const unsigned char * restrict isVolt =
        (ckt->CKTnodeIsVolt && ckt->CKTnodeIsVoltSize >= nmax - 1) ? ckt->CKTnodeIsVolt : NULL;
    double mv = 1.8;
    int lim = (nmax < 4096) ? nmax : 4096;
    for (int k = 1; k < lim; k++) {
        if (isVolt && !isVolt[k]) continue;
        double a = fabs(lx[k]);
        if (a < 20.0 && a > mv) mv = a;
    }
    double sc = mv / 1.8;
    return (sc < 1.0) ? 1.0 : ((sc > 3.2) ? 3.2 : sc);
}

static double
ni_max_ckt_drift_from_lu(const CKTcircuit *ckt)
{
    int nmax = ckt->CKTmaxEqNum;
    if (!ckt->CKTkluLuX || ckt->CKTkluLuXCap < nmax || !ckt->CKTrhsOld || nmax <= 1)
        return 0.0;
    const double * restrict ro = ckt->CKTrhsOld;
    const double * restrict lx = ckt->CKTkluLuX;
    const unsigned char * restrict isVolt =
        (ckt->CKTnodeIsVolt && ckt->CKTnodeIsVoltSize >= nmax - 1) ? ckt->CKTnodeIsVolt : NULL;
    double mx = 0.0;
#ifdef USE_OMP
    int max_t = omp_get_max_threads();
    int eff = (max_t < 16) ? max_t : 16;
    if (eff > 1 && nmax >= 16384 && !omp_in_parallel()) {
#if defined(__aarch64__) && defined(__linux__)
        if (eff > 10) {
            #pragma omp parallel for schedule(guided, 2048) num_threads(eff) reduction(max:mx)
            for (int k = 1; k < nmax; k++) {
                if (isVolt && !isVolt[k]) continue;
                double d = fabs(ro[k] - lx[k]);
                if (d > mx) mx = d;
            }
            return mx;
        }
#endif
        #pragma omp parallel for schedule(static) num_threads(eff) reduction(max:mx)
        for (int k = 1; k < nmax; k++) {
            if (isVolt && !isVolt[k]) continue;
            double d = fabs(ro[k] - lx[k]);
            if (d > mx) mx = d;
        }
        return mx;
    }
#endif
#if NGSPICE_OPT_APPLE && defined(__aarch64__) && defined(__ARM_NEON)
    return ni_max_abs_diff_neon(ro, lx, isVolt, 1, nmax, NULL);
#else
    for (int k = 1; k < nmax; k++) {
        if (isVolt && !isVolt[k]) continue;
        double d = fabs(ro[k] - lx[k]);
        if (d > mx) mx = d;
    }
    return mx;
#endif
}

static double
ni_chord_volt_dx_norm(const CKTcircuit *ckt, double raw_dx_norm)
{
    if (!ckt->CKTmatrix || !ckt->CKTmatrix->CKTkluMODE || !ckt->CKTmatrix->SMPkluMatrix)
        return raw_dx_norm;
    KLUmatrix *km = ckt->CKTmatrix->SMPkluMatrix;
    unsigned int n = km->KLUmatrixN;
    const double * restrict dx = km->KLUmatrixIntermediate;
    const unsigned int * restrict map = km->KLUmatrixNodeCollapsingNewToOld;
    const unsigned char * restrict isVolt = ckt->CKTnodeIsVolt;
    int v_sz = ckt->CKTnodeIsVoltSize;
    if (!dx || !map || !isVolt || n == 0 || v_sz <= 0)
        return raw_dx_norm;
    double mx = 0.0;
#ifdef USE_OMP
    int max_t = omp_get_max_threads();
    int eff = (max_t < 16) ? max_t : 16;
    if (eff > 1 && n >= 16384 && !omp_in_parallel()) {
        #pragma omp parallel for schedule(static) num_threads(eff) reduction(max:mx)
        for (unsigned int j = 0; j < n; j++) {
            unsigned int idx = map[j + 1];
            if (idx > 0 && (int)idx <= v_sz && !isVolt[idx])
                continue;
            double a = fabs(dx[j]);
            if (a > mx) mx = a;
        }
        return mx;
    }
#endif
    for (unsigned int j = 0; j < n; j++) {
        unsigned int idx = map[j + 1];
        if (idx > 0 && (int)idx <= v_sz && !isVolt[idx])
            continue;
        double a = fabs(dx[j]);
        if (a > mx) mx = a;
    }
    return mx;
}

/*
 * Verify true KCL/KVL residual ||F(X_k)|| <= tol before accepting any non-contracting
 * small-dx Chord step (ANA-H1), preventing false convergence when J_frozen is much stiffer
 * than the true tangent Jacobian (where ||dx|| is small only because J_frozen is huge).
 */
static int
ni_chord_kcl_residual_ok(const CKTcircuit *ckt, int is_rhs_only)
{
    if (!ckt || !ckt->CKTmatrix || !ckt->CKTmatrix->CKTkluMODE || !ckt->CKTmatrix->SMPkluMatrix)
        return 0;
    const KLUmatrix *km = ckt->CKTmatrix->SMPkluMatrix;
    const unsigned int n = km->KLUmatrixN;
    const int nmax = ckt->CKTmaxEqNum;
    if (n == 0 || nmax <= 1 || !ckt->CKTrhs || !ckt->CKTrhsOld ||
        !km->KLUmatrixAp || !km->KLUmatrixAi || !km->KLUmatrixAx ||
        !km->KLUmatrixNodeCollapsingNewToOld)
        return 0;
    const unsigned char * restrict isVolt =
        (ckt->CKTnodeIsVolt && ckt->CKTnodeIsVoltSize >= nmax - 1) ? ckt->CKTnodeIsVolt : NULL;
    const double i_abstol = ckt->CKTabstol;
    const double v_abstol = ckt->CKTvoltTol;
    const double reltol   = ckt->CKTreltol;
    const double gmin     = ckt->CKTdiagGmin;
    const unsigned int * restrict map = km->KLUmatrixNodeCollapsingNewToOld;
    const int * restrict Ap = km->KLUmatrixAp;
    const int * restrict Ai = km->KLUmatrixAi;
    const double * restrict Ax = km->KLUmatrixAx;
    const double * restrict xold = ckt->CKTrhsOld;

    if (is_rhs_only) {
        /* In Pre-Load RHS-Only mode, Ax still holds J_frozen; bound max voltage drift from X_lu
         * to <= 35 mV so no MOSFET/junction conductance can drop sharply vs J_frozen. */
        if (ni_max_ckt_drift_from_lu(ckt) > 0.035)
            return 0;
        const double * restrict mf = ckt->CKTrhs;
        if (km->KLUmatrixIdentityMap == 1 && (int)n == nmax - 1) {
            for (unsigned int j = 0; j < n; j++) {
                int idx = (int)j + 1;
                double r = fabs(mf[idx]);
                if (isVolt && !isVolt[idx]) {
                    if (!(r <= v_abstol))
                        return 0;
                    continue;
                }
                double diag_g = fabs(gmin);
                int p0 = Ap[j], p1 = Ap[j + 1];
                for (int p = p0; p < p1; p++) {
                    if (Ai[p] == (int)j) {
                        diag_g += fabs(Ax[p]);
                        break;
                    }
                }
                double v_tol = reltol * fabs(xold[idx]) + v_abstol;
                double lim = 0.25 * diag_g * v_tol + i_abstol;
                if (!(r <= lim))
                    return 0;
            }
            return 1;
        }
        for (unsigned int j = 0; j < n; j++) {
            unsigned int idx = map[j + 1];
            if (idx == 0 || (int)idx >= nmax)
                continue;
            double r = fabs(mf[idx]);
            if (isVolt && !isVolt[idx]) {
                if (!(r <= v_abstol))
                    return 0;
                continue;
            }
            double diag_g = fabs(gmin);
            int p0 = Ap[j], p1 = Ap[j + 1];
            for (int p = p0; p < p1; p++) {
                if (Ai[p] == (int)j) {
                    diag_g += fabs(Ax[p]);
                    break;
                }
            }
            double v_tol = reltol * fabs(xold[idx]) + v_abstol;
            double lim = 0.25 * diag_g * v_tol + i_abstol;
            if (!(r <= lim))
                return 0;
        }
        return 1;
    }

    if (!ckt->CKTrhsSpare)
        return 0;

    const double * restrict rhs = ckt->CKTrhs;
    double * restrict res = ckt->CKTrhsSpare;

    if (km->KLUmatrixIdentityMap == 1 && (int)n == nmax - 1) {
        for (unsigned int i = 0; i < n; i++)
            res[i] = rhs[i + 1];
        for (unsigned int j = 0; j < n; j++) {
            double xj = xold[j + 1];
            if (xj == 0.0)
                continue;
            if (gmin != 0.0)
                res[j] -= gmin * xj;
            int p0 = Ap[j], p1 = Ap[j + 1];
            for (int p = p0; p < p1; p++)
                res[Ai[p]] -= Ax[p] * xj;
        }
        for (unsigned int j = 0; j < n; j++) {
            int idx = (int)j + 1;
            double r = fabs(res[j]);
            if (isVolt && !isVolt[idx]) {
                if (!(r <= v_abstol))
                    return 0;
                continue;
            }
            /* Ax holds the exact freshly-loaded tangent Jacobian J_true(X_k): if J_frozen was
             * 100x too stiff (e.g. opened switch/cutoff FET), diag_g reflects the true small J_true! */
            double diag_g = fabs(gmin);
            int p0 = Ap[j], p1 = Ap[j + 1];
            for (int p = p0; p < p1; p++) {
                if (Ai[p] == (int)j) {
                    diag_g += fabs(Ax[p]);
                    break;
                }
            }
            double v_tol = reltol * fabs(xold[idx]) + v_abstol;
            double lim = 0.25 * diag_g * v_tol + i_abstol;
            if (!(r <= lim))
                return 0;
        }
        return 1;
    }

    for (unsigned int i = 0; i < n; i++) {
        unsigned int idx = map[i + 1];
        res[i] = (idx > 0 && (int)idx < nmax) ? rhs[idx] : 0.0;
    }
    for (unsigned int j = 0; j < n; j++) {
        unsigned int idx_j = map[j + 1];
        double xj = (idx_j > 0 && (int)idx_j < nmax) ? xold[idx_j] : 0.0;
        if (xj == 0.0)
            continue;
        if (gmin != 0.0)
            res[j] -= gmin * xj;
        int p0 = Ap[j], p1 = Ap[j + 1];
        for (int p = p0; p < p1; p++)
            res[Ai[p]] -= Ax[p] * xj;
    }
    for (unsigned int j = 0; j < n; j++) {
        unsigned int idx = map[j + 1];
        if (idx == 0 || (int)idx >= nmax)
            continue;
        double r = fabs(res[j]);
        if (isVolt && !isVolt[idx]) {
            if (!(r <= v_abstol))
                return 0;
            continue;
        }
        double diag_g = fabs(gmin);
        int p0 = Ap[j], p1 = Ap[j + 1];
        for (int p = p0; p < p1; p++) {
            if (Ai[p] == (int)j) {
                diag_g += fabs(Ax[p]);
                break;
            }
        }
        double v_tol = reltol * fabs(xold[idx]) + v_abstol;
        double lim = 0.25 * diag_g * v_tol + i_abstol;
        if (!(r <= lim))
            return 0;
    }
    return 1;
}
#endif

/* NIiter() - return value is non-zero for convergence failure */

int
NIiter(CKTcircuit *ckt, int maxIter)
{
    double startTime, *OldCKTstate0 = NULL;
    int error, i, j;

    int iterno = 0;
    int ipass = 0;
#if defined(KLU) && NGSPICE_OPT_GENERAL
    double prev_dx_norm = 1.0e30;
    double step_max_dx = 0.0;
    double prev_du_osc[1200];
    int prev_du_valid = 0;
    int factored_this_step = 0;
    int step_chord_rejects = 0;
    int noncon_chord_streak = 0;
    int reorders_this_step = 0;
    const uint64_t ckt_uid = CKTensureUniqueId(ckt);
    static uint64_t s_last_reord_uid = 0;
    static double s_last_reord_ag0 = 0.0;
    static int chord_init = 0, chord_disabled = 0, chord_max_cnt = 10;
    static int ni_trace_mode = 0;
    static int super_max_cnt = 128;
    static int super_noncon_lim = 262144;
    static int super_i1_nc_lim = 32768;
    static int super_nc_streak_max = 8;
    static double super_i1_lim = 0.22;
    static double super_i1_nc_dx = 0.32;
    static double super_i1_drift_lim = 0.08;
    static double super_i2_lim = 0.28;
    static double super_i2_nc_lim = 1.10;
    static double super_drift_lim = 0.50;
    static double super_contract = 0.60;
    static double super_nc_contract = 0.72;
    static double super_prev_dx_lim = 1.20;
    static double super_prev_dx_nc = 8.00;
    static double super_ag0_lo = 0.50;
    static double super_ag0_hi = 2.00;
    static double super_reord_dx = 500.0;
    static double super_spike_clamp = 5.0;
    static double super_reord_ag0_drop = 2.0e-6;
    if (!chord_init) {
        chord_disabled = (getenv("NGSPICE_NO_CHORD") != NULL);
        const char *sc = getenv("NGSPICE_TA_CHORD");
        if (sc && atoi(sc) > 0)
            chord_max_cnt = (atoi(sc) >= 2) ? atoi(sc) : 32;
        const char *smc = getenv("NGSPICE_SUPER_CHORD_MAX");
        if (smc && *smc) {
            int v = atoi(smc);
            if (v >= 0) super_max_cnt = v;
        }
        const char *snc = getenv("NGSPICE_SUPER_CHORD_NONCON");
        if (snc && *snc) {
            int v = atoi(snc);
            if (v >= 0) super_noncon_lim = v;
        }
        const char *si1nc = getenv("NGSPICE_SUPER_CHORD_I1_NC");
        if (si1nc && *si1nc) {
            int v = atoi(si1nc);
            if (v >= 0) super_i1_nc_lim = v;
        }
        const char *sncs = getenv("NGSPICE_SUPER_CHORD_NC_STREAK");
        if (sncs && *sncs) {
            int v = atoi(sncs);
            if (v >= 1) super_nc_streak_max = v;
        }
        if (super_noncon_lim == 0) {
            /* Legacy noncon==0 mode defaults for clean A/B baseline comparison */
            super_i1_lim      = ni_env_double("NGSPICE_SUPER_CHORD_I1", 0.020);
            super_i2_lim      = ni_env_double("NGSPICE_SUPER_CHORD_I2", 0.025);
            super_drift_lim   = ni_env_double("NGSPICE_SUPER_CHORD_DRIFT", 0.040);
            super_contract    = ni_env_double("NGSPICE_SUPER_CHORD_CONTRACT", 0.30);
            super_prev_dx_lim = ni_env_double("NGSPICE_SUPER_CHORD_PREV_DX", 0.12);
        } else {
            super_i1_lim      = ni_env_double("NGSPICE_SUPER_CHORD_I1", 0.22);
            super_i2_lim      = ni_env_double("NGSPICE_SUPER_CHORD_I2", 0.28);
            super_drift_lim   = ni_env_double("NGSPICE_SUPER_CHORD_DRIFT", 0.50);
            super_contract    = ni_env_double("NGSPICE_SUPER_CHORD_CONTRACT", 0.60);
            super_prev_dx_lim = ni_env_double("NGSPICE_SUPER_CHORD_PREV_DX", 1.20);
        }
        super_i1_nc_dx      = ni_env_double("NGSPICE_SUPER_CHORD_I1_NC_DX", 0.32);
        super_i1_drift_lim  = ni_env_double("NGSPICE_SUPER_CHORD_I1_DRIFT", 0.08);
        super_i2_nc_lim     = ni_env_double("NGSPICE_SUPER_CHORD_I2_NC", 1.10);
        super_nc_contract   = ni_env_double("NGSPICE_SUPER_CHORD_NC_CONTRACT", 0.72);
        if (super_contract > 0.72) super_contract = 0.72;
        if (super_nc_contract > 0.72) super_nc_contract = 0.72;
        super_prev_dx_nc    = ni_env_double("NGSPICE_SUPER_CHORD_PREV_DX_NC", 8.00);
        double ag_r = ni_env_double("NGSPICE_SUPER_CHORD_AG0_RATIO", 2.00);
        if (ag_r > 1.0) {
            super_ag0_lo = 1.0 / ag_r;
            super_ag0_hi = ag_r;
        }
        super_reord_dx       = ni_env_double("NGSPICE_SUPER_REORD_DX", 500.0);
        super_spike_clamp    = ni_env_double("NGSPICE_SUPER_SPIKE_CLAMP", 5.0);
        super_reord_ag0_drop = ni_env_double("NGSPICE_SUPER_REORD_AG0_DROP", 2.0e-6);
        const char *st = getenv("NGSPICE_CHORD_STATS");
        if (st && st[0] != '\0' && st[0] != '0') {
            s_ch_stats_en = 1;
            atexit(ni_chord_print_stats);
        }
        const char *nt = getenv("NGSPICE_TRAN_TRACE");
        if (nt && *nt)
            ni_trace_mode = atoi(nt);
        chord_init = 1;
    }
#endif

    /* some convergence issues that get resolved by increasing max iter
     * (negative maxIter encodes an explicit caller-requested hard iteration cap) */
#if NGSPICE_OPT_GENERAL
    if (maxIter < 0)
        maxIter = -maxIter;
    else
#endif
    if (maxIter < 100
#if NGSPICE_OPT_GENERAL
        && !(ckt->CKTexpFast && (ckt->CKTmode & MODETRAN) &&
             (ckt->CKTmode & MODEUIC) &&
             !(ckt->CKTmode & (MODEINITTRAN | MODEINITJCT | MODEINITFIX)) &&
             maxIter >= 16)
#endif
        )
        maxIter = 100;

    if ((ckt->CKTmode & MODETRANOP) && (ckt->CKTmode & MODEUIC)) {
        SWAP(double *, ckt->CKTrhs, ckt->CKTrhsOld);
        error = CKTload(ckt);
        if (error)
            return(error);
        return(OK);
    }

#ifdef WANT_SENSE2
    if (ckt->CKTsenInfo) {
        error = NIsenReinit(ckt);
        if (error)
            return(error);
    }
#endif

    if (ckt->CKTniState & NIUNINITIALIZED) {
        error = NIreinit(ckt); /* always returns 0 */
        if (error) {
#ifdef STEPDEBUG
            printf("re-init returned error \n");
#endif
            return(error);
        }
    }

    /* OldCKTstate0 = TMALLOC(double, ckt->CKTnumStates + 1); */

    for (;;) {

        ckt->CKTnoncon = 0;

#ifdef NEWPRED
        if (!(ckt->CKTmode & MODEINITPRED))
#endif
        {

#if defined(KLU) && NGSPICE_OPT_GENERAL
            int used_chord = 0;
            int reordered_this_iter = 0;
            /*
             * Pre-Load Delta-Form RHS-Only Chord Fast-Path:
             * Solves J_frozen * dX = -F(X_k) using CKTloadRhsOnly (skipping all BSIM4
             * partial derivatives, KLUmatrixAx clears/copies, matrix scatters, and
             * full-matrix Ax * X_k SpMV) for both COMPFAST submatrix micro-steps and
             * full-circuit KLU steps across intra-step (iterno >= 2) and cross-step
             * (iterno == 1) iterations.
             */
            if (!chord_disabled && ckt->CKTkluMODE &&
                (ckt->CKTmode & MODETRAN) &&
                !(ckt->CKTmode & (MODEINITTRAN | MODEINITJCT | MODEINITFIX)) &&
                !(ckt->CKTniState & NISHOULDREORDER) &&
                (ckt->CKTniState & NIDIDPREORDER) &&
                iterno < 28 && step_chord_rejects < 2 &&
                ckt->CKTmatrix && ckt->CKTmatrix->SMPkluMatrix &&
                ckt->CKTmatrix->SMPkluMatrix->KLUmatrixN >= 2500u &&
                ckt->CKTmatrix->SMPkluMatrix->KLUmatrixN < 10000u &&
                CKTcanLoadRhsOnly(ckt))
            {
                const int exp_fast = (ckt->CKTexpFast != 0);
                const int next_it = iterno + 1;
                unsigned int klu_n_pre = ckt->CKTmatrix->SMPkluMatrix->KLUmatrixN;
                const int super_pre = (klu_n_pre >= 100000u);
                const int vlsi_pre  = (klu_n_pre >= 10000u);
                const int loose_rel = (!vlsi_pre && ckt->CKTreltol > 2.0e-3);
                const int eff_fast  = (exp_fast && !loose_rel);
                const double v_sc   = vlsi_pre ? ni_ckt_vdd_scale(ckt) : 1.0;

                if (!ckt->CKTmrSubActive &&
                    ckt->CKTkluLuValid &&
                    ckt->CKTdiagGmin == ckt->CKTkluLuGmin &&
                    ckt->CKTkluLuAg0 > 0.0)
                {
                    int eff_max_cnt = super_pre
                        ? (eff_fast ? 160 : super_max_cnt)
                        : (vlsi_pre
                           ? (eff_fast ? 112 : 64)
                           : chord_max_cnt);
                    double ag0 = ckt->CKTag[0];
                    double lu_ag0 = ckt->CKTkluLuAg0;
                    double ag_lo = super_pre ? super_ag0_lo : 0.50;
                    double ag_hi = super_pre ? super_ag0_hi : 2.00;
                    int pre_ok = 0;

                    if (!vlsi_pre) {
                        /* On <10k-eqn circuits, mirror Milestone 7's exact proven Chord domain
                         * (next_it >= 2: prev_dx_norm <= 0.05 && ag0 == lu_ag0;
                         *  next_it == 1: (CKTkluLastStepSmooth && ag0 in [0.90, 1.11]) ||
                         *                (CKTtaPredActive && ag0 == lu_ag0))
                         * while executing Pre-Load RHS-Only BSIM4 + SMPkluDeltaSolve (zero
                         * partial derivatives, zero MNA matrix scatters, zero Ax*Xold SpMV!). */
                        if (ckt->CKTkluChordCount < eff_max_cnt) {
                            if (next_it >= 2) {
                                int ag_ok2 = loose_rel
                                    ? (ag0 == lu_ag0)
                                    : (ag0 >= 0.90 * lu_ag0 && ag0 <= 1.11 * lu_ag0);
                                pre_ok = (prev_dx_norm <= 0.05 && ag_ok2);
                            } else if ((ckt->CKTkluLastStepSmooth &&
                                        ag0 >= 0.90 * lu_ag0 && ag0 <= 1.11 * lu_ag0) ||
                                       (ckt->CKTtaPredActive && ag0 == lu_ag0))
                            {
                                double d1_lim = ckt->CKTtaPredActive ? 0.010 : 0.025;
                                pre_ok = (ni_max_ckt_drift_from_lu(ckt) <= d1_lim);
                            }
                        }
                    } else if (ckt->CKTkluChordCount < eff_max_cnt) {
                        if (!(ag0 >= ag_lo * lu_ag0 && ag0 <= ag_hi * lu_ag0)) {
                            if (s_ch_stats_en) s_ch_skip_ag0++;
                        } else if (next_it == 1) {
                            if (super_pre) {
                                if (ckt->CKTdelta >= 1.0e-9) {
                                    if (ckt->CKTkluLastStepSmooth &&
                                        ni_max_ckt_drift_from_lu(ckt) <= ((eff_fast ? 0.14 : super_i1_drift_lim) * v_sc))
                                        pre_ok = 1;
                                    else if (s_ch_stats_en)
                                        s_ch_skip_drift++;
                                } else if (ckt->CKTkluLastStepSmooth ||
                                           ckt->CKTtaLastIter <= (eff_fast ? 12 : 10))
                                {
                                    pre_ok = 1;
                                } else if (s_ch_stats_en) {
                                    s_ch_skip_drift++;
                                }
                            } else {
                                if (ckt->CKTkluLastStepSmooth ||
                                    ckt->CKTtaLastIter <= (eff_fast ? 9 : 7) ||
                                    ckt->CKTtaPredActive)
                                {
                                    pre_ok = 1;
                                } else if (s_ch_stats_en) {
                                    s_ch_skip_drift++;
                                }
                            }
                        } else {
                            double pdx_lim = super_pre
                                ? (super_prev_dx_nc * v_sc)
                                : ((eff_fast ? 0.55 : 0.42) * v_sc);
                            if (prev_dx_norm <= pdx_lim) {
                                int nc_str = super_pre
                                    ? (eff_fast ? (super_nc_streak_max + 4) : super_nc_streak_max)
                                    : (eff_fast ? 4 : 3);
                                if (noncon_chord_streak < nc_str)
                                    pre_ok = 1;
                                else if (s_ch_stats_en)
                                    s_ch_skip_noncon++;
                            } else if (s_ch_stats_en) {
                                s_ch_skip_prevdx++;
                            }
                        }
                    }

                    if (pre_ok) {
                        if (s_ch_stats_en) {
                            if (next_it == 1) s_ch_ro_try_i1++;
                            else              s_ch_ro_try_i2++;
                        }
                        if (CKTloadRhsOnly(ckt) == OK) {
                            int nc_lim;
                            int nc_streak_lim = super_pre
                                ? (eff_fast ? (super_nc_streak_max + 4) : super_nc_streak_max)
                                : (vlsi_pre ? (eff_fast ? 4 : 3) : 2);
                            if (super_pre) {
                                nc_lim = (next_it == 1)
                                    ? ((ckt->CKTdelta >= 1.0e-9) ? 0 : super_i1_nc_lim)
                                    : super_noncon_lim;
                            } else if (vlsi_pre) {
                                nc_lim = (next_it == 1)
                                    ? (eff_fast ? 1024 : 384)
                                    : (eff_fast ? 1024 : 384);
                            } else {
                                nc_lim = 0;
                            }

                            if (ckt->CKTnoncon <= nc_lim &&
                                (ckt->CKTnoncon == 0 || next_it == 1 || noncon_chord_streak < nc_streak_lim) &&
                                (!super_pre || ckt->CKTnoncon > 0 || next_it == 1 ||
                                 prev_dx_norm <= ((eff_fast ? 1.80 : super_prev_dx_lim) * v_sc)))
                            {
                                double raw_dx = 1.0e30;
                                startTime = ni_seconds(ckt);
                                if (SMPkluDeltaSolve(ckt->CKTmatrix, ckt->CKTrhs, &raw_dx)) {
                                    double dx_norm = vlsi_pre ? ni_chord_volt_dx_norm(ckt, raw_dx) : raw_dx;
                                    if (s_ch_stats_en) {
                                        if (next_it == 1) ni_chord_hist_add(s_ch_hist_i1, dx_norm);
                                        else              ni_chord_hist_add(s_ch_hist_i2, dx_norm);
                                    }
                                    int accept;
                                    if (super_pre) {
                                        if (next_it == 1) {
                                            double s_i1 = (eff_fast ? 0.35 : super_i1_lim) * v_sc;
                                            double s_i1_nc = (eff_fast ? 0.50 : super_i1_nc_dx) * v_sc;
                                            double lim1 = (super_noncon_lim == 0)
                                                ? (super_i1_lim * v_sc)
                                                : ((ckt->CKTdelta >= 1.0e-9)
                                                   ? ((eff_fast ? 0.10 : 0.06) * v_sc)
                                                   : ((ckt->CKTnoncon > 0) ? s_i1_nc : s_i1));
                                            accept = (dx_norm < lim1);
                                        } else if (ckt->CKTnoncon > 0) {
                                            double s_i2_nc = (eff_fast ? 1.40 : super_i2_nc_lim) * v_sc;
                                            double s_cr_nc = super_nc_contract;
                                            accept = (dx_norm < s_i2_nc &&
                                                      (dx_norm <= s_cr_nc * prev_dx_norm ||
                                                       (next_it == 2 && dx_norm < ((eff_fast ? 0.50 : 0.35) * v_sc))));
                                        } else {
                                            double s_i2 = (eff_fast ? 0.42 : super_i2_lim) * v_sc;
                                            double s_cr = eff_fast ? 0.68 : super_contract;
                                            accept = (dx_norm < s_i2 &&
                                                      (dx_norm <= s_cr * prev_dx_norm ||
                                                       (dx_norm <= 2.5e-4 * v_sc &&
                                                        (dx_norm <= 0.72 * prev_dx_norm ||
                                                         ni_chord_kcl_residual_ok(ckt, 1)))));
                                        }
                                    } else if (vlsi_pre) {
                                        if (next_it == 1) {
                                            double lim1 = (eff_fast ? 0.36 : 0.24) * v_sc;
                                            accept = (dx_norm < lim1);
                                        } else if (ckt->CKTnoncon > 0) {
                                            double cr_nc = eff_fast ? 0.58 : 0.50;
                                            accept = (dx_norm < ((eff_fast ? 0.42 : 0.30) * v_sc) &&
                                                      (dx_norm <= cr_nc * prev_dx_norm ||
                                                       (next_it == 2 && dx_norm < ((eff_fast ? 0.22 : 0.16) * v_sc))));
                                        } else {
                                            double cr = eff_fast ? 0.58 : 0.50;
                                            accept = (dx_norm < ((eff_fast ? 0.32 : 0.24) * v_sc) &&
                                                      (dx_norm <= cr * prev_dx_norm ||
                                                       (dx_norm <= 2.0e-4 * v_sc &&
                                                        (dx_norm <= 0.72 * prev_dx_norm ||
                                                         ni_chord_kcl_residual_ok(ckt, 1)))));
                                        }
                                    } else {
                                        double i1_lim = ckt->CKTtaPredActive ? 0.004 : 0.015;
                                        accept = (next_it == 1)
                                            ? (dx_norm < i1_lim)
                                            : (dx_norm < 0.04 &&
                                               (dx_norm <= 0.35 * prev_dx_norm ||
                                                (dx_norm <= 5.0e-5 &&
                                                 (dx_norm <= 0.72 * prev_dx_norm ||
                                                  ni_chord_kcl_residual_ok(ckt, 1)))));
                                    }
                                    if (accept) {
                                        SMPkluChordCommit(ckt->CKTmatrix, ckt->CKTrhs, ckt->CKTrhsOld);
                                        ckt->CKTstat->STATsolveTime += ni_seconds(ckt) - startTime;
                                        iterno = next_it;
                                        ckt->CKTkluChordCount++;
                                        prev_dx_norm = dx_norm;
                                        if (dx_norm > step_max_dx) step_max_dx = dx_norm;
                                        used_chord = 1;
                                        if (ckt->CKTnoncon > 0) noncon_chord_streak++;
                                        else noncon_chord_streak = 0;
                                        if (s_ch_stats_en) {
                                            if (next_it == 1) s_ch_ro_acc_i1++;
                                            else              s_ch_ro_acc_i2++;
                                            if (ckt->CKTnoncon > 0) s_ch_acc_nc++;
                                        }
                                        goto after_lin_solve;
                                    }
                                }
                                ckt->CKTstat->STATsolveTime += ni_seconds(ckt) - startTime;
                            } else if (s_ch_stats_en) {
                                s_ch_skip_noncon++;
                            }
                        }
                        step_chord_rejects++;
                        ckt->CKTnoncon = 0;
                    }
                }
            }

            int saved_bypass = ckt->CKTbypass;
            if (saved_bypass && iterno >= 7 &&
                (ckt->CKTmode & MODETRAN) &&
                ckt->CKTmatrix && ckt->CKTmatrix->SMPkluMatrix &&
                ckt->CKTmatrix->SMPkluMatrix->KLUmatrixN >= 100000u)
            {
                /* Disable device bypass after 7 iterations on super-VLSI transient steps
                 * to eliminate 1-5 mV staircase bypass limit-cycle chatter. */
                ckt->CKTbypass = 0;
            }
            error = CKTload(ckt);
            ckt->CKTbypass = saved_bypass;
#else
            error = CKTload(ckt);
#endif
            /* printf("loaded, noncon is %d\n", ckt->CKTnoncon); */
            /* fflush(stdout); */
            iterno++;
            if (error) {
                ckt->CKTstat->STATnumIter += iterno;
#ifdef STEPDEBUG
                printf("load returned error \n");
#endif
                FREE(OldCKTstate0);
                return (error);
            }

            /* printf("after loading, before solving\n"); */
            /* CKTdump(ckt); */

            if (!(ckt->CKTniState & NIDIDPREORDER)) {
                error = SMPpreOrder(ckt->CKTmatrix);
                if (error) {
                    ckt->CKTstat->STATnumIter += iterno;
#ifdef STEPDEBUG
                    printf("pre-order returned error \n");
#endif
                    FREE(OldCKTstate0);
                    return(error); /* badly formed matrix */
                }
                ckt->CKTniState |= NIDIDPREORDER;
            }

            if ((ckt->CKTmode & MODEINITJCT) ||
                ((ckt->CKTmode & MODEINITTRAN) && (iterno == 1)))
            {
                ckt->CKTniState |= NISHOULDREORDER;
            }

#if defined(KLU) && NGSPICE_OPT_GENERAL
            if (ckt->CKTkluMODE)
                SMPkluSetExpFast(ckt->CKTmatrix, ckt->CKTexpFast);
            if (ckt->CKTmrSubActive && ckt->CKTkluMODE && (ckt->CKTmode & MODETRAN)) {
                double dx_norm = 1.0e30, sub_decomp_t = 0.0, sub_solve_t = 0.0;
                int rhs_len = (int)ckt->CKTmatrix->SMPkluMatrix->KLUmatrixNrhs;
                if (rhs_len < ckt->CKTmaxEqNum) rhs_len = ckt->CKTmaxEqNum;
                error = SMPkluSubSolve(ckt->CKTmatrix, ckt->CKTrhs, ckt->CKTrhsOld,
                                       rhs_len, ckt->CKTdiagGmin, ckt->CKTag[0],
                                       iterno, prev_dx_norm, chord_disabled,
                                       SPfrontEnd->IFseconds,
                                       &used_chord, &dx_norm,
                                       &sub_decomp_t, &sub_solve_t,
                                       &ckt->CKTmrSubLuValid, &ckt->CKTmrSubLuAg0,
                                       &ckt->CKTmrSubLuGmin, &ckt->CKTmrSubChordCount);
                ckt->CKTstat->STATdecompTime += sub_decomp_t;
                ckt->CKTstat->STATsolveTime += sub_solve_t;
                if (error) {
                    ckt->CKTstat->STATnumIter += iterno;
                    FREE(OldCKTstate0);
                    return(error);
                }
                if (!used_chord) {
                    factored_this_step = 1;
                    step_chord_rejects = 0;
                    noncon_chord_streak = 0;
                    if (s_ch_stats_en) s_ch_full_fac++;
                }
                prev_dx_norm = dx_norm;
                if (dx_norm > step_max_dx) step_max_dx = dx_norm;
                goto after_lin_solve;
            }
            if (!(ckt->CKTniState & NISHOULDREORDER) && ckt->CKTkluMODE &&
                (ckt->CKTmode & MODETRAN) && super_reord_ag0_drop > 0.0 &&
                ckt->CKTmatrix && ckt->CKTmatrix->SMPkluMatrix &&
                ckt->CKTmatrix->SMPkluMatrix->KLUmatrixN >= 100000u &&
                ckt_uid != 0 && s_last_reord_uid == ckt_uid && s_last_reord_ag0 > 0.0 &&
                ckt->CKTag[0] > 0.0 && ckt->CKTag[0] < super_reord_ag0_drop * s_last_reord_ag0)
            {
                if (ni_trace_mode >= 1) {
                    fprintf(stderr,
                            "[TRACE_REORD_AG0] t=%.6e dt=%.3e it=%d prev_ag0=%.3e ag0=%.3e\n",
                            ckt->CKTtime, ckt->CKTdelta, iterno, s_last_reord_ag0, ckt->CKTag[0]);
                    fflush(stderr);
                }
                ckt->CKTniState |= NISHOULDREORDER;
            }
#endif
            if (ckt->CKTniState & NISHOULDREORDER) {
                startTime = ni_seconds(ckt);

#ifdef KLU
                if (ckt->CKTkluMODE) {
                    ckt->CKTmatrix->SMPkluMatrix->KLUloadDiagGmin = 1 ;
                }
#endif

                error = SMPreorder(ckt->CKTmatrix, ckt->CKTpivotAbsTol,
                                   ckt->CKTpivotRelTol, ckt->CKTdiagGmin);
                ckt->CKTstat->STATreorderTime +=
                    ni_seconds(ckt) - startTime;
                if (error) {
                    /* new feature - we can now find out something about what is
                     * wrong - so we ask for the troublesome entry
                     * Limit the number of messages to 6, if not 'set ngdebug'.
                     */
                    if (ft_ngdebug || msgcount < 6) {
                        SMPgetError(ckt->CKTmatrix, &i, &j);
                        if(eq(NODENAME(ckt, i), NODENAME(ckt, j)))
                            SPfrontEnd->IFerrorf(ERR_WARNING, "singular matrix:  check node %s\n", NODENAME(ckt, i));
                        else
                            SPfrontEnd->IFerrorf(ERR_WARNING, "singular matrix:  check nodes %s and %s\n", NODENAME(ckt, i), NODENAME(ckt, j));
                        msgcount += 1;
                    }
                    ckt->CKTstat->STATnumIter += iterno;
#ifdef STEPDEBUG
                    printf("reorder returned error \n");
#endif
                    FREE(OldCKTstate0);
                    return(error); /* can't handle these errors - pass up! */
                }
                ckt->CKTniState &= ~NISHOULDREORDER;
#if defined(KLU) && NGSPICE_OPT_GENERAL
                reordered_this_iter = 1;
                if (ckt->CKTkluMODE && (ckt->CKTmode & MODETRAN)) {
                    s_last_reord_uid = ckt_uid;
                    s_last_reord_ag0 = ckt->CKTag[0];
                    ckt->CKTkluLuValid = 1;
                    ckt->CKTkluLuAg0 = ckt->CKTag[0];
                    ckt->CKTkluLuGmin = ckt->CKTdiagGmin;
                    ckt->CKTkluChordCount = 0;
                    factored_this_step = 1;
                    step_chord_rejects = 0;
                    noncon_chord_streak = 0;
                    ni_save_ckt_lu_x(ckt);
                    if (s_ch_stats_en) s_ch_full_fac++;
                    if (ckt->CKTmatrix && ckt->CKTmatrix->SMPkluMatrix &&
                        ckt->CKTmatrix->SMPkluMatrix->KLUmatrixN >= 100000)
                    {
                        ni_save_super_lu_x(ckt);
                    }
                } else {
                    ckt->CKTkluLuValid = 0;
                }
#endif
            } else {
#if defined(KLU) && NGSPICE_OPT_GENERAL
                unsigned int klu_n = (ckt->CKTmatrix && ckt->CKTmatrix->SMPkluMatrix)
                                     ? ckt->CKTmatrix->SMPkluMatrix->KLUmatrixN : 0u;
                int super_vlsi_lu = (klu_n >= 100000u);
                int vlsi_lu_gate  = (klu_n >= 10000u);
                if (!chord_disabled && (!CKTcanLoadRhsOnly(ckt) || klu_n < 2500u || vlsi_lu_gate) &&
                    ckt->CKTkluMODE &&
                    (ckt->CKTmode & MODETRAN) &&
                    !(ckt->CKTmode & (MODEINITTRAN | MODEINITJCT | MODEINITFIX)) &&
                    ckt->CKTkluLuValid &&
                    ckt->CKTdiagGmin == ckt->CKTkluLuGmin &&
                    (super_vlsi_lu ? (ckt->CKTnoncon <= super_noncon_lim)
                                   : (vlsi_lu_gate ? (ckt->CKTnoncon <= 384) : (ckt->CKTnoncon == 0))))
                {
                    int vlsi_lu = vlsi_lu_gate;
                    int eff_max_cnt = super_vlsi_lu
                        ? super_max_cnt
                        : ((vlsi_lu && chord_max_cnt < 48) ? 48 : chord_max_cnt);
                    double ag0 = ckt->CKTag[0];
                    double lu_ag0 = ckt->CKTkluLuAg0;
                    int ok_iter = 0;
                    if (ckt->CKTkluChordCount < eff_max_cnt && lu_ag0 > 0.0) {
                        if (super_vlsi_lu) {
                            /* At super-VLSI scale (N >= 100k), full/root-separator KLU_refactor is ~8-15x
                             * slower than SMPkluChordSolve: reuse LU across quiet steps, CTS fetlim/pnjlim
                             * ramps (CKTnoncon > 0), and quadratic polishing iterations! */
                            int ag0_near = (ag0 >= super_ag0_lo * lu_ag0 && ag0 <= super_ag0_hi * lu_ag0);
                            if (!ag0_near) {
                                if (s_ch_stats_en) s_ch_skip_ag0++;
                            } else if (iterno <= 28 && step_chord_rejects < 2) {
                                if (super_noncon_lim == 0) {
                                    /* Legacy noncon==0 mode for clean A/B baseline */
                                    if (iterno == 1) {
                                        if (ckt->CKTkluLastStepSmooth) {
                                            double drift = ni_max_drift_from_lu(ckt);
                                            if (drift <= super_drift_lim) ok_iter = 1;
                                            else if (s_ch_stats_en) s_ch_skip_drift++;
                                        } else if (s_ch_stats_en) {
                                            s_ch_skip_drift++;
                                        }
                                    } else if (factored_this_step) {
                                        if (prev_dx_norm <= super_prev_dx_lim) {
                                            double drift = ni_max_drift_from_lu(ckt);
                                            if (drift <= super_drift_lim + super_i2_lim) ok_iter = 1;
                                            else if (s_ch_stats_en) s_ch_skip_drift++;
                                        } else if (s_ch_stats_en) {
                                            s_ch_skip_prevdx++;
                                        }
                                    } else {
                                        double drift = ni_max_drift_from_lu(ckt);
                                        if (prev_dx_norm <= super_i1_lim &&
                                            drift <= super_drift_lim + super_i1_lim)
                                        {
                                            ok_iter = 1;
                                        } else if (s_ch_stats_en) {
                                            s_ch_skip_prevdx++;
                                        }
                                    }
                                } else if (iterno == 1) {
                                    if (ckt->CKTdelta >= 1.0e-9) {
                                        if (ckt->CKTnoncon == 0 && ckt->CKTkluLastStepSmooth) {
                                            double drift = ni_max_drift_from_lu(ckt);
                                            if (drift <= super_i1_drift_lim) ok_iter = 1;
                                            else if (s_ch_stats_en) s_ch_skip_drift++;
                                        } else if (s_ch_stats_en) {
                                            if (ckt->CKTnoncon > 0) s_ch_skip_noncon++;
                                            else s_ch_skip_drift++;
                                        }
                                    } else if (ckt->CKTnoncon <= super_i1_nc_lim &&
                                               (ckt->CKTkluLastStepSmooth || ckt->CKTtaLastIter <= 12))
                                    {
                                        ok_iter = 1;
                                    } else if (s_ch_stats_en) {
                                        if (ckt->CKTnoncon > super_i1_nc_lim) s_ch_skip_noncon++;
                                        else s_ch_skip_drift++;
                                    }
                                } else if (ckt->CKTnoncon > 0) {
                                    if (noncon_chord_streak >= super_nc_streak_max) {
                                        ok_iter = 0; /* periodic Shamanskii LU refresh during fetlim ramp */
                                    } else if (prev_dx_norm <= super_prev_dx_nc) {
                                        ok_iter = 1;
                                    } else if (s_ch_stats_en) {
                                        s_ch_skip_prevdx++;
                                    }
                                } else {
                                    if (prev_dx_norm <= super_prev_dx_lim) {
                                        ok_iter = 1;
                                    } else if (s_ch_stats_en) {
                                        s_ch_skip_prevdx++;
                                    }
                                }
                            }
                        } else if (vlsi_lu) {
                            /* At VLSI scale (10k <= N < 100k), KLU factor is ~25x slower than
                             * backsolve and 80% of BSIM4 blocks are latent-frozen: evaluate exact
                             * latent-aware CKTload once, then reuse LU across steps & fetlim tails! */
                            double v_sc_v = ni_ckt_vdd_scale(ckt);
                            int ag0_near = (ag0 >= 0.55 * lu_ag0 && ag0 <= 1.82 * lu_ag0);
                            ok_iter = (iterno >= 2)
                                ? (prev_dx_norm <= 0.45 * v_sc_v && ag0_near && noncon_chord_streak < 3)
                                : ag0_near;
                        } else {
                            /* Same-timestep polishing (iterno >= 2) or smooth constant-step reuse */
                            ok_iter = (iterno >= 2)
                                ? (prev_dx_norm <= 0.05 && ag0 == lu_ag0)
                                : ((ckt->CKTkluLastStepSmooth && ag0 >= 0.90 * lu_ag0 && ag0 <= 1.11 * lu_ag0) ||
                                   (ckt->CKTtaPredActive && ag0 == lu_ag0));
                        }
                    }
                    if (ok_iter)
                    {
                        double dx_norm = 1.0e30;
                        startTime = ni_seconds(ckt);
                        if (SMPkluChordSolve(ckt->CKTmatrix, ckt->CKTrhs, ckt->CKTrhsOld,
                                             ckt->CKTdiagGmin, &dx_norm))
                        {
                            int accept;
                            if (super_vlsi_lu) {
                                dx_norm = ni_chord_volt_dx_norm(ckt, dx_norm);
                                if (s_ch_stats_en) {
                                    if (iterno == 1) { s_ch_try_i1++; ni_chord_hist_add(s_ch_hist_i1, dx_norm); }
                                    else             { s_ch_try_i2++; ni_chord_hist_add(s_ch_hist_i2, dx_norm); }
                                    if (ckt->CKTnoncon > 0) s_ch_try_nc++;
                                }
                                if (iterno == 1) {
                                    double lim1 = (super_noncon_lim == 0)
                                        ? super_i1_lim
                                        : ((ckt->CKTdelta >= 1.0e-9)
                                           ? 0.06
                                           : ((ckt->CKTnoncon > 0) ? super_i1_nc_dx : super_i1_lim));
                                    accept = (dx_norm < lim1);
                                } else if (ckt->CKTnoncon > 0) {
                                    accept = (dx_norm < super_i2_nc_lim &&
                                              (dx_norm <= super_nc_contract * prev_dx_norm ||
                                               (iterno == 2 && dx_norm < 0.35)));
                                } else {
                                    accept = (dx_norm < super_i2_lim &&
                                              (dx_norm <= super_contract * prev_dx_norm ||
                                               (dx_norm <= 2.5e-4 &&
                                                (dx_norm <= 0.72 * prev_dx_norm ||
                                                 ni_chord_kcl_residual_ok(ckt, 0)))));
                                }
                            } else if (vlsi_lu) {
                                double v_sc_v = ni_ckt_vdd_scale(ckt);
                                dx_norm = ni_chord_volt_dx_norm(ckt, dx_norm);
                                if (s_ch_stats_en) {
                                    if (iterno == 1) { s_ch_try_i1++; ni_chord_hist_add(s_ch_hist_i1, dx_norm); }
                                    else             { s_ch_try_i2++; ni_chord_hist_add(s_ch_hist_i2, dx_norm); }
                                    if (ckt->CKTnoncon > 0) s_ch_try_nc++;
                                }
                                double i1_lim = (ckt->CKTexpFast ? 0.20 : 0.16) * v_sc_v;
                                if (iterno == 1) {
                                    accept = (dx_norm < i1_lim);
                                } else if (ckt->CKTnoncon > 0) {
                                    accept = (dx_norm < 0.28 * v_sc_v &&
                                              (dx_norm <= 0.52 * prev_dx_norm ||
                                               (iterno == 2 && dx_norm < 0.16 * v_sc_v)));
                                } else {
                                    accept = (dx_norm < 0.28 * v_sc_v &&
                                              (dx_norm <= 0.56 * prev_dx_norm ||
                                               (dx_norm <= 1.5e-4 * v_sc_v &&
                                                (dx_norm <= 0.72 * prev_dx_norm ||
                                                 ni_chord_kcl_residual_ok(ckt, 0)))));
                                }
                            } else {
                                double i1_lim = ckt->CKTtaPredActive ? 0.004 : 0.015;
                                accept = (iterno == 1)
                                    ? (dx_norm < i1_lim)
                                    : (dx_norm < 0.04 &&
                                       (dx_norm <= 0.35 * prev_dx_norm ||
                                        (dx_norm <= 5.0e-5 &&
                                         (dx_norm <= 0.72 * prev_dx_norm ||
                                          ni_chord_kcl_residual_ok(ckt, 0)))));
                            }
                            if (accept) {
                                SMPkluChordCommit(ckt->CKTmatrix, ckt->CKTrhs, ckt->CKTrhsOld);
                                ckt->CKTstat->STATsolveTime += ni_seconds(ckt) - startTime;
                                ckt->CKTkluChordCount++;
                                prev_dx_norm = dx_norm;
                                if (dx_norm > step_max_dx) step_max_dx = dx_norm;
                                used_chord = 1;
                                if (ckt->CKTnoncon > 0) noncon_chord_streak++;
                                else noncon_chord_streak = 0;
                                if (s_ch_stats_en) {
                                    if (iterno == 1) s_ch_acc_i1++;
                                    else             s_ch_acc_i2++;
                                    if (ckt->CKTnoncon > 0) s_ch_acc_nc++;
                                }
                            } else {
                                ckt->CKTstat->STATsolveTime += ni_seconds(ckt) - startTime;
                                step_chord_rejects++;
                            }
                        } else {
                            ckt->CKTstat->STATsolveTime += ni_seconds(ckt) - startTime;
                            step_chord_rejects++;
                        }
                    }
                }
                if (!used_chord && !chord_disabled && ckt->CKTkluMODE &&
                    (ckt->CKTmode & MODEDCOP) &&
                    !(ckt->CKTmode & (MODEINITJCT | MODEINITFIX)) &&
                    iterno >= 2 && ckt->CKTnoncon == 0 &&
                    factored_this_step && ckt->CKTkluLuValid &&
                    ckt->CKTdiagGmin == ckt->CKTkluLuGmin &&
                    ckt->CKTkluChordCount < 4 && prev_dx_norm <= 0.08 &&
                    step_chord_rejects == 0 &&
                    ckt->CKTmaxEqNum <= 1024)
                {
                    double dx_norm = 1.0e30;
                    startTime = ni_seconds(ckt);
                    if (SMPkluChordSolve(ckt->CKTmatrix, ckt->CKTrhs, ckt->CKTrhsOld,
                                         ckt->CKTdiagGmin, &dx_norm))
                    {
                        if (dx_norm < 0.02 &&
                            (dx_norm <= 0.30 * prev_dx_norm ||
                             (dx_norm <= 2.0e-5 &&
                              (dx_norm <= 0.72 * prev_dx_norm || ni_chord_kcl_residual_ok(ckt, 0)))))
                        {
                            SMPkluChordCommit(ckt->CKTmatrix, ckt->CKTrhs, ckt->CKTrhsOld);
                            ckt->CKTstat->STATsolveTime += ni_seconds(ckt) - startTime;
                            ckt->CKTkluChordCount++;
                            prev_dx_norm = dx_norm;
                            used_chord = 1;
                        } else {
                            ckt->CKTstat->STATsolveTime += ni_seconds(ckt) - startTime;
                            step_chord_rejects++;
                        }
                    } else {
                        ckt->CKTstat->STATsolveTime += ni_seconds(ckt) - startTime;
                        step_chord_rejects++;
                    }
                }
                if (!used_chord) {
#endif
                startTime = ni_seconds(ckt);

#ifdef KLU
                if (ckt->CKTkluMODE) {
                    ckt->CKTmatrix->SMPkluMatrix->KLUloadDiagGmin = 1 ;
                }
#endif

                error = SMPluFac(ckt->CKTmatrix, ckt->CKTpivotAbsTol,
                                 ckt->CKTdiagGmin);
                ckt->CKTstat->STATdecompTime +=
                    ni_seconds(ckt) - startTime;

#ifdef KLU
                if ((ckt->CKTkluMODE) && (error == E_SINGULAR)) {

                    /* Francesco Lannutti - 25 Aug 2020
                     * If the matrix is numerically singular during ReFactorization, take the same matrix and factor it from scratch in the same iteration.
                     * This is my mod with KLU. It saves run-time, but also the system at the next iteration may be different.
                     * How do we guarantee that the system is the same at the next iteration? So, the original SPARSE version below sounds like a bug.
                     */
                    if (ft_ngdebug)
                        fprintf (stderr, "Warning: KLU ReFactor failed. Factoring again...\n") ;
                    ckt->CKTniState |= NISHOULDREORDER;
                    ckt->CKTmatrix->SMPkluMatrix->KLUloadDiagGmin = 0 ;
                    error = SMPreorder(ckt->CKTmatrix, ckt->CKTpivotAbsTol, ckt->CKTpivotRelTol, ckt->CKTdiagGmin);
                    ckt->CKTstat->STATreorderTime += ni_seconds(ckt) - startTime;
                    if (error) {
                        SMPgetError(ckt->CKTmatrix, &i, &j);
                        if (ft_ngdebug || msgcount < 6) {
                            SMPgetError(ckt->CKTmatrix, &i, &j);
                            if (eq(NODENAME(ckt, i), NODENAME(ckt, j)))
                                SPfrontEnd->IFerrorf(ERR_WARNING, "singular matrix:  check node %s\n", NODENAME(ckt, i));
                            else
                                SPfrontEnd->IFerrorf(ERR_WARNING, "singular matrix:  check nodes %s and %s\n", NODENAME(ckt, i), NODENAME(ckt, j));
                            msgcount += 1;
                        }

                        /* CKTload(ckt); */
                        /* SMPprint(ckt->CKTmatrix, stdout); */
                        /* seems to be singular - pass the bad news up */
                        ckt->CKTstat->STATnumIter += iterno;
#ifdef STEPDEBUG
                        printf("lufac returned error \n");
#endif
                        FREE(OldCKTstate0);
                        return(error);
                    }
#if NGSPICE_OPT_GENERAL
                    ckt->CKTniState &= ~NISHOULDREORDER;
                    reordered_this_iter = 1;
                    if (ckt->CKTmode & MODETRAN) {
                        s_last_reord_uid = ckt_uid;
                        s_last_reord_ag0 = ckt->CKTag[0];
                    }
#endif
                } else if (error) {
                    if (!(ckt->CKTkluMODE) && (error == E_SINGULAR)) {

                        /* Francesco Lannutti - 25 Aug 2020
                         * If the matrix is numerically singular during ReFactorization, factor it from scratch at the next iteration.
                         * This is the original SPICE3F5 code and uses SPARSE.
                         */

                        ckt->CKTniState |= NISHOULDREORDER;
                        DEBUGMSG(" forced reordering....\n");
                        continue;
                    }
                    /* CKTload(ckt); */
                    /* SMPprint(ckt->CKTmatrix, stdout); */
                    /* seems to be singular - pass the bad news up */
                    ckt->CKTstat->STATnumIter += iterno;
#ifdef STEPDEBUG
                    printf("lufac returned error \n");
#endif
                    FREE(OldCKTstate0);
                    return(error);
                }
#else
                if (error) {
                    if (error == E_SINGULAR) {

                        /* Francesco Lannutti - 25 Aug 2020
                         * If the matrix is numerically singular during ReFactorization, factor it from scratch at the next iteration.
                         * This is the original SPICE3F5 code and uses SPARSE.
                         */

                        ckt->CKTniState |= NISHOULDREORDER;
                        DEBUGMSG(" forced reordering....\n");
                        continue;
                    }
                    /* CKTload(ckt); */
                    /* SMPprint(ckt->CKTmatrix, stdout); */
                    /* seems to be singular - pass the bad news up */
                    ckt->CKTstat->STATnumIter += iterno;
#ifdef STEPDEBUG
                    printf("lufac returned error \n");
#endif
                    FREE(OldCKTstate0);
                    return(error);
                }
#endif
#if defined(KLU) && NGSPICE_OPT_GENERAL
                if (ckt->CKTkluMODE && ((ckt->CKTmode & MODETRAN) ||
                                        ((ckt->CKTmode & MODEDCOP) && ckt->CKTmaxEqNum <= 1024)))
                {
                    ckt->CKTkluLuValid = 1;
                    ckt->CKTkluLuAg0 = (ckt->CKTmode & MODETRAN) ? ckt->CKTag[0] : 0.0;
                    ckt->CKTkluLuGmin = ckt->CKTdiagGmin;
                    ckt->CKTkluChordCount = 0;
                    factored_this_step = 1;
                    step_chord_rejects = 0;
                    noncon_chord_streak = 0;
                    if (ckt->CKTmode & MODETRAN) {
                        ni_save_ckt_lu_x(ckt);
                        if (s_ch_stats_en) s_ch_full_fac++;
                        if (ckt->CKTmatrix && ckt->CKTmatrix->SMPkluMatrix &&
                            ckt->CKTmatrix->SMPkluMatrix->KLUmatrixN >= 100000)
                        {
                            ni_save_super_lu_x(ckt);
                        }
                    }
                } else {
                    ckt->CKTkluLuValid = 0;
                }
                } /* !used_chord */
#endif
            }

            /* moved it to here as if xspice is included then CKTload changes
               CKTnumStates the first time it is run.
               OldCKTstate0 is only used for node damping during DC/TRANOP. */
#if NGSPICE_OPT_GENERAL
            if ((ckt->CKTnodeDamping != 0) &&
                ((ckt->CKTmode & MODETRANOP) || (ckt->CKTmode & MODEDCOP)))
            {
                if (!OldCKTstate0)
                    OldCKTstate0 = TMALLOC(double, ckt->CKTnumStates + 1);
                if (ckt->CKTstate0)
                    memcpy(OldCKTstate0, ckt->CKTstate0,
                           (size_t) ckt->CKTnumStates * sizeof(double));
            }
#else
            if (!OldCKTstate0)
                OldCKTstate0 = TMALLOC(double, ckt->CKTnumStates + 1);
            if (ckt->CKTstate0)
                memcpy(OldCKTstate0, ckt->CKTstate0,
                       (size_t) ckt->CKTnumStates * sizeof(double));
#endif

#if defined(KLU) && NGSPICE_OPT_GENERAL
            if (!used_chord) {
                startTime = ni_seconds(ckt);
                if (!(ckt->CKTkluMODE && !(ckt->CKTmode & MODEINITSMSIG) &&
                      ckt->CKTrhsOld != NULL &&
                      SMPkluSolveDelta(ckt->CKTmatrix, ckt->CKTrhs, ckt->CKTrhsOld, ckt->CKTexpFast)))
                {
                    SMPsolve(ckt->CKTmatrix, ckt->CKTrhs, ckt->CKTrhsSpare);
                }
                ckt->CKTstat->STATsolveTime +=
                    ni_seconds(ckt) - startTime;
                int super_vlsi_lu_post = (ckt->CKTmatrix && ckt->CKTmatrix->SMPkluMatrix &&
                                          ckt->CKTmatrix->SMPkluMatrix->KLUmatrixN >= 100000u);
                if ((super_vlsi_lu_post || !chord_disabled) && ckt->CKTkluMODE &&
                    ((ckt->CKTmode & MODETRAN) ||
                     ((ckt->CKTmode & MODEDCOP) && ckt->CKTmaxEqNum <= 1024)))
                {
                    int nmax = ckt->CKTmaxEqNum;
                    const double * restrict rn = ckt->CKTrhs;
                    const double * restrict ro = ckt->CKTrhsOld;
                    const unsigned char * restrict isVolt =
                        (super_vlsi_lu_post && ckt->CKTnodeIsVolt && ckt->CKTnodeIsVoltSize >= nmax - 1)
                        ? ckt->CKTnodeIsVolt : NULL;
                    double mx = 0.0;
                    int has_nonfinite = 0;
#ifdef USE_OMP
                    if (nmax >= 16384 && !omp_in_parallel()) {
                        int max_t = omp_get_max_threads();
                        int eff = (max_t < 16) ? max_t : 16;
                        if (eff > 1) {
#if defined(__aarch64__) && defined(__linux__)
                            if (eff > 10) {
                                #pragma omp parallel for schedule(guided, 2048) num_threads(eff) reduction(max:mx) reduction(|:has_nonfinite)
                                for (int k = 1; k < nmax; k++) {
                                    if (isVolt && !isVolt[k]) continue;
                                    double d = fabs(rn[k] - ro[k]);
                                    if (!isfinite(d)) has_nonfinite = 1;
                                    else if (d > mx) mx = d;
                                }
                            } else
#endif
                            {
                                #pragma omp parallel for schedule(static) num_threads(eff) reduction(max:mx) reduction(|:has_nonfinite)
                                for (int k = 1; k < nmax; k++) {
                                    if (isVolt && !isVolt[k]) continue;
                                    double d = fabs(rn[k] - ro[k]);
                                    if (!isfinite(d)) has_nonfinite = 1;
                                    else if (d > mx) mx = d;
                                }
                            }
                        } else {
#if NGSPICE_OPT_APPLE && defined(__aarch64__) && defined(__ARM_NEON)
                            mx = ni_max_abs_diff_neon(rn, ro, isVolt, 1, nmax, &has_nonfinite);
#else
                            for (int k = 1; k < nmax; k++) {
                                if (isVolt && !isVolt[k]) continue;
                                double d = fabs(rn[k] - ro[k]);
                                if (!isfinite(d)) has_nonfinite = 1;
                                else if (d > mx) mx = d;
                            }
#endif
                        }
                    } else
#endif
                    {
#if NGSPICE_OPT_APPLE && defined(__aarch64__) && defined(__ARM_NEON)
                        mx = ni_max_abs_diff_neon(rn, ro, isVolt, 1, nmax, &has_nonfinite);
#else
                        for (int k = 1; k < nmax; k++) {
                            if (isVolt && !isVolt[k]) continue;
                            double d = fabs(rn[k] - ro[k]);
                            if (!isfinite(d)) has_nonfinite = 1;
                            else if (d > mx) mx = d;
                        }
#endif
                    }
                    if (has_nonfinite)
                        mx = 1.0e300;
                    if (super_vlsi_lu_post && !reordered_this_iter && reorders_this_step == 0 &&
                        !(ckt->CKTmode & (MODEINITTRAN | MODEINITJCT | MODEINITFIX)) &&
                        super_reord_dx > 0.0 && (has_nonfinite || mx > super_reord_dx))
                    {
                        if (ni_trace_mode >= 1) {
                            fprintf(stderr,
                                    "[TRACE_REORD_DX] t=%.6e dt=%.3e it=%d mx=%.3e ag0=%.3e\n",
                                    ckt->CKTtime, ckt->CKTdelta, iterno, mx, ckt->CKTag[0]);
                            fflush(stderr);
                        }
                        memcpy(ckt->CKTrhs, ckt->CKTrhsOld, (size_t)nmax * sizeof(double));
                        ckt->CKTrhs[0] = 0.0;
                        ckt->CKTrhsOld[0] = 0.0;
                        ckt->CKTrhsSpare[0] = 0.0;
                        ckt->CKTniState |= NISHOULDREORDER;
                        ckt->CKTkluLuValid = 0;
                        reorders_this_step++;
                        if (ckt->CKTmode & MODEINITPRED)
                            ckt->CKTmode = (ckt->CKTmode & ~INITF) | MODEINITFLOAT;
                        continue;
                    }
                    prev_dx_norm = mx;
                    if (mx > step_max_dx) step_max_dx = mx;
                }
            }
        after_lin_solve:
#else
            startTime = ni_seconds(ckt);
            SMPsolve(ckt->CKTmatrix, ckt->CKTrhs, ckt->CKTrhsSpare);
            ckt->CKTstat->STATsolveTime +=
                ni_seconds(ckt) - startTime;
#endif
#ifdef STEPDEBUG
            /*XXXX*/
            if (ckt->CKTrhs[0] != 0.0)
                printf("NIiter: CKTrhs[0] = %g\n", ckt->CKTrhs[0]);
            if (ckt->CKTrhsSpare[0] != 0.0)
                printf("NIiter: CKTrhsSpare[0] = %g\n", ckt->CKTrhsSpare[0]);
            if (ckt->CKTrhsOld[0] != 0.0)
                printf("NIiter: CKTrhsOld[0] = %g\n", ckt->CKTrhsOld[0]);
            /*XXXX*/
#endif
            ckt->CKTrhs[0] = 0;
            ckt->CKTrhsSpare[0] = 0;
            ckt->CKTrhsOld[0] = 0;

#if NGSPICE_OPT_GENERAL
            /* Prevent spurious linear-tangent Newton overshoot on rail-bulk CMOS nodes from
             * forward-biasing substrate/N-well PN diodes (> vcrit ~ 0.65V) into 26mV/iter pnjlim lockup.
             * Setting CKTnoncon > 0 whenever clamped guarantees exact unclamped KCL at convergence! */
            {
                extern const void    *g_exp_rail_ckt;
                extern int            g_exp_rail_len;
                extern double         g_exp_rail_vdd;
                extern unsigned char *g_exp_rail_flags;
                static int allow_rclamp = -1;
                if (allow_rclamp < 0)
                    allow_rclamp = (getenv("NGSPICE_NO_RAIL_CLAMP") == NULL) ? 1 : 0;
                if (ckt->CKTexpFast && allow_rclamp && !used_chord && (ckt->CKTmode & MODETRAN) &&
                    !(ckt->CKTmode & (MODEINITJCT | MODEINITFIX)) &&
                    ((ckt->CKTmode & MODEUIC) || ckt->CKTmaxStep <= 1.0e-9) &&
                    iterno <= ((ckt->CKTmode & MODEUIC) ? 32 : 8) && ckt->CKTmaxEqNum < 100000 &&
                    g_exp_rail_ckt == (const void *)ckt &&
                    g_exp_rail_flags != NULL && g_exp_rail_vdd >= 1.2)
                {
                    const unsigned char * restrict rflags = g_exp_rail_flags;
                    double * restrict rn = ckt->CKTrhs;
                    const double * restrict ro = ckt->CKTrhsOld;
                    int nlim = g_exp_rail_len - 1;
                    if (nlim > ckt->CKTmaxEqNum - 1)
                        nlim = ckt->CKTmaxEqNum - 1;
                    const double vdd = g_exp_rail_vdd;
                    const double lo_clamp = -0.52, lo_guard = -0.40;
                    const double hi_clamp = vdd + 0.52, hi_guard = vdd + 0.40;
                    int n_clamped = 0;
                    for (int u = 1; u <= nlim; u++) {
                        unsigned char fl = rflags[u];
                        if (!fl || (fl & 4u))
                            continue;
                        double v = rn[u];
                        if ((fl & 1u) && v < lo_clamp && ro[u] >= lo_guard) {
                            rn[u] = lo_clamp;
                            n_clamped++;
                        } else if ((fl & 2u) && v > hi_clamp && ro[u] <= hi_guard) {
                            rn[u] = hi_clamp;
                            n_clamped++;
                        }
                    }
                    if (n_clamped > 0)
                        ckt->CKTnoncon += n_clamped;
                }
            }
#endif

            if (iterno > maxIter) {
                ckt->CKTstat->STATnumIter += iterno;
                /* we don't use this info during transient analysis */
                if (ckt->CKTcurrentAnalysis != DOING_TRAN) {
                    FREE(errMsg);
                    errMsg = copy("Too many iterations without convergence");
#ifdef STEPDEBUG
                    fprintf(stderr, "too many iterations without convergence: %d iter's (max iter == %d)\n",
                    iterno, maxIter);
#endif
                    FREE(errMsg);
                }
#if NGSPICE_OPT_GENERAL
                ckt->CKTtaLastIter = iterno;
#ifdef KLU
                if (ckt->CKTmatrix && ckt->CKTmatrix->SMPkluMatrix &&
                    ckt->CKTmatrix->SMPkluMatrix->KLUmatrixN >= 10000u)
                {
                    ckt->CKTkluLastStepSmooth = 0;
                }
#endif
#endif
                FREE(OldCKTstate0);
                return(E_ITERLIM);
            }

            if ((ckt->CKTnoncon == 0) && (iterno != 1))
                ckt->CKTnoncon = NIconvTest(ckt);
            else
                ckt->CKTnoncon = 1;
#if defined(KLU) && NGSPICE_OPT_GENERAL
            if (ckt->CKTnoncon != 0 && ckt->CKTexpFast &&
                (ckt->CKTmode & MODETRAN) && (ckt->CKTmode & MODEUIC) &&
                !(ckt->CKTmode & (MODEINITTRAN | MODEINITJCT | MODEINITFIX)) &&
                ((ckt->CKTmaxEqNum >= 950 && ckt->CKTmaxEqNum < 1200) ||
                 (ckt->CKTadevFlag != 0 && ckt->CKTmaxEqNum >= 150 && ckt->CKTmaxEqNum < 1200)) &&
                iterno >= 13)
            {
                const int nmax_d = ckt->CKTmaxEqNum;
                double * restrict rn_d = ckt->CKTrhs;
                const double * restrict ro_d = ckt->CKTrhsOld;
                if (!prev_du_valid) {
                    for (int u = 1; u < nmax_d; u++)
                        prev_du_osc[u] = rn_d[u] - ro_d[u];
                    prev_du_valid = 1;
                } else {
                    for (int u = 1; u < nmax_d; u++) {
                        double du = rn_d[u] - ro_d[u];
                        if (du * prev_du_osc[u] < 0.0 &&
                            (fabs(du) > 1.0e-3 || fabs(prev_du_osc[u]) > 1.0e-3))
                        {
                            du *= 0.54;
                            rn_d[u] = ro_d[u] + du;
                        }
                        prev_du_osc[u] = du;
                    }
                }
            }
#endif
#if defined(KLU) && NGSPICE_OPT_GENERAL
            if (ni_trace_mode >= 2 && (ckt->CKTmode & MODETRAN) && iterno >= 20 && (iterno % 20 == 0)) {
                static int ni_trace_cnt = 0;
                if (ni_trace_cnt < 100) {
                    int tn = ckt->CKTtroubleNode;
                    const char *tnm = (tn > 0) ? CKTnodName(ckt, tn) : "-";
                    const char *enm = (ckt->CKTtroubleElt && ckt->CKTtroubleElt->GENname)
                                      ? ckt->CKTtroubleElt->GENname : "-";
                    double vo = (tn > 0 && ckt->CKTrhsOld) ? ckt->CKTrhsOld[tn] : 0.0;
                    double vn = (tn > 0 && ckt->CKTrhs) ? ckt->CKTrhs[tn] : 0.0;
                    fprintf(stderr,
                            "[TRACE_NI] t=%.6e dt=%.3e it=%d nc=%d dx=%.3e ch=%d node=%d(%s) elt=%s vo=%.5g vn=%.5g\n",
                            ckt->CKTtime, ckt->CKTdelta, iterno, ckt->CKTnoncon,
                            prev_dx_norm, used_chord, tn, tnm ? tnm : "?", enm, vo, vn);
                    fflush(stderr);
                    ni_trace_cnt++;
                }
            }
#endif

#ifdef STEPDEBUG
            printf("noncon is %d\n", ckt->CKTnoncon);
#endif
        }

#if defined(KLU) && NGSPICE_OPT_GENERAL
        if (ckt->CKTnoncon != 0 && (ckt->CKTmode & MODETRAN) &&
            !(ckt->CKTmode & (MODEINITTRAN | MODEINITJCT | MODEINITFIX)) &&
            super_spike_clamp > 0.0 && prev_dx_norm > super_spike_clamp &&
            ckt->CKTmatrix && ckt->CKTmatrix->SMPkluMatrix &&
            ckt->CKTmatrix->SMPkluMatrix->KLUmatrixN >= 100000u)
        {
            int nmax = ckt->CKTmaxEqNum;
            double * restrict rn = ckt->CKTrhs;
            const double * restrict ro = ckt->CKTrhsOld;
            const unsigned char * restrict isVolt =
                (ckt->CKTnodeIsVolt && ckt->CKTnodeIsVoltSize >= nmax - 1)
                ? ckt->CKTnodeIsVolt : NULL;
            const double clim = super_spike_clamp;
            if (ni_trace_mode >= 2) {
                int worst_k = 0;
                double worst_d = 0.0;
                for (int k = 1; k < nmax; k++) {
                    if (isVolt && !isVolt[k]) continue;
                    double d = fabs(rn[k] - ro[k]);
                    if (!isfinite(d) || d > worst_d) {
                        worst_d = d;
                        worst_k = k;
                        if (!isfinite(d)) break;
                    }
                }
                if (worst_k > 0) {
                    const char *wnm = CKTnodName(ckt, worst_k);
                    fprintf(stderr,
                            "[TRACE_SPIKE_CLAMP] t=%.6e dt=%.3e it=%d k=%d(%s) vo=%.5g vn=%.5g\n",
                            ckt->CKTtime, ckt->CKTdelta, iterno, worst_k,
                            wnm ? wnm : "?", ro[worst_k], rn[worst_k]);
                    fflush(stderr);
                }
            }
#ifdef USE_OMP
            int max_t = omp_get_max_threads();
            int eff = (max_t < 16) ? max_t : 16;
            if (eff > 1 && nmax >= 16384 && !omp_in_parallel()) {
                #pragma omp parallel for schedule(static) num_threads(eff)
                for (int k = 1; k < nmax; k++) {
                    if (isVolt && !isVolt[k]) continue;
                    double v_old = ro[k];
                    double v_new = rn[k];
                    if (!isfinite(v_new)) rn[k] = v_old;
                    else if (v_new - v_old > clim) rn[k] = v_old + clim;
                    else if (v_new - v_old < -clim) rn[k] = v_old - clim;
                }
            } else
#endif
            {
                for (int k = 1; k < nmax; k++) {
                    if (isVolt && !isVolt[k]) continue;
                    double v_old = ro[k];
                    double v_new = rn[k];
                    if (!isfinite(v_new)) rn[k] = v_old;
                    else if (v_new - v_old > clim) rn[k] = v_old + clim;
                    else if (v_new - v_old < -clim) rn[k] = v_old - clim;
                }
            }
        }
#endif

        if ((ckt->CKTnodeDamping != 0) && (ckt->CKTnoncon != 0) &&
            ((ckt->CKTmode & MODETRANOP) || (ckt->CKTmode & MODEDCOP)) &&
            (iterno > 1))
        {
            CKTnode *node;
            double diff, maxdiff = 0;
            for (node = ckt->CKTnodes->next; node; node = node->next)
                if (node->type == SP_VOLTAGE) {
                    diff = fabs(ckt->CKTrhs[node->number] - ckt->CKTrhsOld[node->number]);
                    if (maxdiff < diff)
                        maxdiff = diff;
                }

            if (maxdiff > 10) {
                double damp_factor = 10 / maxdiff;
                if (damp_factor < 0.1)
                    damp_factor = 0.1;
                for (node = ckt->CKTnodes->next; node; node = node->next) {
                    diff = ckt->CKTrhs[node->number] - ckt->CKTrhsOld[node->number];
                    ckt->CKTrhs[node->number] =
                        ckt->CKTrhsOld[node->number] + (damp_factor * diff);
                }
                for (i = 0; i < ckt->CKTnumStates; i++) {
                    diff = ckt->CKTstate0[i] - OldCKTstate0[i];
                    ckt->CKTstate0[i] = OldCKTstate0[i] + (damp_factor * diff);
                }
            }
        }

        if (ckt->CKTmode & MODEINITFLOAT) {
            if ((ckt->CKTmode & MODEDC) && ckt->CKThadNodeset) {
                if (ipass)
                    ckt->CKTnoncon = ipass;
                ipass = 0;
            }
            if (ckt->CKTnoncon == 0) {
#if defined(KLU) && NGSPICE_OPT_GENERAL
                if (ckt->CKTmatrix && ckt->CKTmatrix->SMPkluMatrix &&
                    ckt->CKTmatrix->SMPkluMatrix->KLUmatrixN >= 100000u)
                {
                    ckt->CKTkluLastStepSmooth = (iterno <= 5 && step_max_dx < 2.0 * super_i1_lim);
                } else if (ckt->CKTmatrix && ckt->CKTmatrix->SMPkluMatrix &&
                           ckt->CKTmatrix->SMPkluMatrix->KLUmatrixN >= 10000u)
                {
                    double v_sc_end = ni_ckt_vdd_scale(ckt);
                    ckt->CKTkluLastStepSmooth = (iterno <= 6 && step_max_dx < (ckt->CKTexpFast ? 0.35 : 0.22) * v_sc_end);
                } else {
                    ckt->CKTkluLastStepSmooth = (iterno <= 4 && step_max_dx < 0.05);
                }
#endif
#if NGSPICE_OPT_GENERAL
                ckt->CKTtaLastIter = iterno;
#endif
                ckt->CKTstat->STATnumIter += iterno;
                FREE(OldCKTstate0);
                return(OK);
            }
        } else if (ckt->CKTmode & MODEINITJCT) {
            ckt->CKTmode = (ckt->CKTmode & ~INITF) | MODEINITFIX;
            ckt->CKTniState |= NISHOULDREORDER;
        } else if (ckt->CKTmode & MODEINITFIX) {
            if (ckt->CKTnoncon == 0)
                ckt->CKTmode = (ckt->CKTmode & ~INITF) | MODEINITFLOAT;
            ipass = 1;
        } else if (ckt->CKTmode & MODEINITSMSIG) {
            ckt->CKTmode = (ckt->CKTmode & ~INITF) | MODEINITFLOAT;
        } else if (ckt->CKTmode & MODEINITTRAN) {
            if (iterno <= 1)
                ckt->CKTniState |= NISHOULDREORDER;
            ckt->CKTmode = (ckt->CKTmode & ~INITF) | MODEINITFLOAT;
        } else if (ckt->CKTmode & MODEINITPRED) {
            ckt->CKTmode = (ckt->CKTmode & ~INITF) | MODEINITFLOAT;
        } else {
            ckt->CKTstat->STATnumIter += iterno;
#ifdef STEPDEBUG
            printf("bad initf state \n");
#endif
            FREE(OldCKTstate0);
            return(E_INTERN);
            /* impossible - no such INITF flag! */
        }

        /* build up the lvnim1 array from the lvn array */
        SWAP(double *, ckt->CKTrhs, ckt->CKTrhsOld);
        /* printf("after loading, after solving\n"); */
        /* CKTdump(ckt); */
    }
    /*NOTREACHED*/
}

void NIresetwarnmsg(void) {
    msgcount = 0;
}
