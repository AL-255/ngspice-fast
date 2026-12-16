/*
 * lat_subsolver.c -- FastSPICE Partition-Local Compact Solver & Device Evaluator
 *
 * Implements the subsolver subsystem declared in ngspice/latency_engine.h:
 *   - Compact local MNA system per partition P_k (internal unknowns 0..n_int-1,
 *     external port Dirichlet voltages supplied via port_voltages[]).
 *   - Inline dense Gaussian elimination with partial pivoting for tiny
 *     partitions (n_int <= cfg->small_dense_thresh); compact CSC + KLU with
 *     read-only shared klu_symbolic* across isomorphic templates for larger
 *     partitions.
 *   - 100% OpenMP thread-safe partition-scoped device evaluation & stamping
 *     (BSIM4v5, BSIM4v6, CAP, RES, DIO, VSRC, ISRC) using stack-local
 *     CKTcircuit views and per-partition device state history buffers
 *     (zero mutation of global CKTcircuit, CKTmatrix, CKTrhs, or CKTstates).
 *   - Local Newton-Raphson loop with Shamanskii/Chord Jacobian reuse, strict
 *     SPICE voltage/current convergence checks, and local divided-difference
 *     LTE timestep control.
 *   - Window snapshot/rollback, waveform ring-buffer interpolation, and global
 *     CKTcircuit sync/export at macro-window boundaries.
 */

#include "ngspice/ngspice.h"
#include "ngspice/latency_engine.h"

#if NGSPICE_OPT_LATENCY

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <time.h>

#include "ngspice/cktdefs.h"
#include "ngspice/devdefs.h"
#include "ngspice/trandefs.h"
#include "ngspice/const.h"
#include "ngspice/sperror.h"
#include "ngspice/compatmode.h"

#ifdef KLU
#include "ngspice/klu.h"
#endif

#ifdef USE_OMP
#include <omp.h>
#endif

#include "cap/capdefs.h"
#include "res/resdefs.h"
#include "dio/diodefs.h"
#include "vsrc/vsrcdefs.h"
#include "isrc/isrcdefs.h"

#include "bsim4v5/bsim4v5def.h"
#ifdef NMOS
#undef NMOS
#endif
#ifdef PMOS
#undef PMOS
#endif
#include "bsim4v6/bsim4v6def.h"

#ifdef USE_OMP
extern int BSIM4v5LoadOMP(BSIM4v5instance *here, CKTcircuit *ckt);
extern int BSIM4v6LoadOMP(BSIM4v6instance *here, CKTcircuit *ckt);
#endif

/* =========================================================================
 * Internal Constants & Helpers
 * ========================================================================= */

#define LAT_STACK_VLOC_CAP       320
#define LAT_MAX_CHORD_PER_STEP   4
#define LAT_MAX_CHORD_CROSS_STEP 16

/* Local state slot counts per device kind */
#define LAT_CAP_NSTATES      2   /* [0]=qcap, [1]=ccap */
#define LAT_DIO_NSTATES      5   /* [0]=vd, [1]=cd, [2]=gd, [3]=qcap, [4]=ccap */
#define LAT_B4V5_NSTATES     (BSIM4v5numStates + 2) /* +2 for von, mode */
#define LAT_B4V6_NSTATES     (BSIM4v6numStates + 2) /* +2 for von, mode */
#define LAT_B4_MAX_NSTATES   ((LAT_B4V5_NSTATES > LAT_B4V6_NSTATES) ? LAT_B4V5_NSTATES : LAT_B4V6_NSTATES)

/* Per-MOSFET lazily-allocated remapped instance & fast 4-terminal stamp bypass cache */
typedef struct LatMosStampCache {
    void         *remapped_inst; /* Pre-copied BSIM4v5/v6 instance with local nodes & soff */
    int           valid;         /* 1 if 4-terminal stamp cache is populated & noncon==0 */
    int           ord;
    double        eval_t;
    const double *s1_ptr;
    double        ag0;
    double        gmin;
    double        v_dp, v_gp, v_sp, v_bp;
    double        rhsd, rhsg, rhsb, rhss;
    double        g[16];
    double        s0_snap[LAT_B4_MAX_NSTATES];
} LatMosStampCache;

typedef struct LatPartFastCache {
    int               n_devs;
    int               n_mos;
    int              *dev_to_mos; /* [n_devs] -> 0..n_mos-1 or -1 */
    LatMosStampCache *mos;        /* [n_mos] */
} LatPartFastCache;

static inline LatPartFastCache *
lat_get_fast_cache(const LatPartSolver *ps)
{
    if (!ps || !ps->rhs_work || ps->n_int <= 0)
        return NULL;
    size_t off = ((size_t)ps->n_int + 1u) & ~(size_t)1u;
    LatPartFastCache *fc = NULL;
    memcpy(&fc, ps->rhs_work + off, sizeof(fc));
    return fc;
}

static inline void
lat_set_fast_cache(LatPartSolver *ps, LatPartFastCache *fc)
{
    if (!ps || !ps->rhs_work || ps->n_int <= 0)
        return;
    size_t off = ((size_t)ps->n_int + 1u) & ~(size_t)1u;
    memcpy(ps->rhs_work + off, &fc, sizeof(fc));
}

static void
lat_invalidate_fast_cache(LatPartSolver *ps)
{
    LatPartFastCache *fc = lat_get_fast_cache(ps);
    if (!fc)
        return;
    for (int m = 0; m < fc->n_mos; m++)
        fc->mos[m].valid = 0;
}

static void
lat_free_fast_cache(LatPartSolver *ps)
{
    LatPartFastCache *fc = lat_get_fast_cache(ps);
    if (!fc)
        return;
    if (fc->mos) {
        for (int m = 0; m < fc->n_mos; m++)
            free(fc->mos[m].remapped_inst);
        free(fc->mos);
    }
    free(fc->dev_to_mos);
    free(fc);
    lat_set_fast_cache(ps, NULL);
}

static double
lat_now_sec(void)
{
#if defined(CLOCK_MONOTONIC)
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0)
        return (double)ts.tv_sec + 1.0e-9 * (double)ts.tv_nsec;
#endif
    return (double)clock() / (double)CLOCKS_PER_SEC;
}

static inline double
lat_max2(double a, double b)
{
    return (a > b) ? a : b;
}

static inline double
lat_min2(double a, double b)
{
    return (a < b) ? a : b;
}

/* =========================================================================
 * Integration Coefficients & Local LTE Estimation
 * ========================================================================= */

static void
lat_compute_ag(int method, int ord, double dt, const double *dt_old,
               double xmu, double ag[4])
{
    ag[0] = 0.0;
    ag[1] = 0.0;
    ag[2] = 0.0;
    ag[3] = 0.0;

    if (ord <= 1) {
        /* Backward Euler (GEAR-1 or TRAP-1) */
        ag[0] = 1.0 / dt;
        ag[1] = -1.0 / dt;
        return;
    }

    if (method == TRAPEZOIDAL) {
        double denom = 1.0 - xmu;
        if (denom <= 1.0e-6)
            denom = 0.5;
        ag[0] = 1.0 / (dt * denom);
        ag[1] = xmu / denom;
        return;
    }

    /* Variable-step BDF2 (GEAR-2) matching NIcomCof */
    double h0 = dt;
    double h1 = (dt_old && dt_old[0] > 0.0) ? dt_old[0] : dt;
    if (h1 <= 0.0 || h1 > 1.0e6 * h0 || h0 > 1.0e6 * h1) {
        ag[0] = 1.0 / dt;
        ag[1] = -1.0 / dt;
        return;
    }
    double h01 = h0 + h1;
    ag[2] = h0 / (h1 * h01);
    ag[1] = -h01 / (h0 * h1);
    ag[0] = (2.0 * h0 + h1) / (h0 * h01);
}

static inline double
lat_integrate_charge(int method, int ord, const double ag[4],
                     double q0, double q1, double q2, double i1,
                     double cap, double *geq_out, double *ceq_out)
{
    double cval;
    if (ord == 2 && method == GEAR) {
        cval = ag[0] * q0 + ag[1] * q1 + ag[2] * q2;
    } else if (ord == 2 && method == TRAPEZOIDAL) {
        cval = -ag[1] * i1 + ag[0] * (q0 - q1);
    } else {
        cval = ag[0] * q0 + ag[1] * q1;
    }
    *ceq_out = cval - ag[0] * q0;
    *geq_out = ag[0] * cap;
    return cval;
}

/* Exact divided-difference LTE estimator matching CKTterr() */
static inline void
lat_terr_charge(int qidx, int method, int ord, double dt, const double *dt_old,
                const double *s0, const double *s1, const double *s2, const double *s3,
                double reltol, double abstol, double chgtol, double trtol,
                double *time_step, double *max_i_out)
{
    int cidx = qidx + 1;
    double q0 = s0[qidx];
    double q1 = s1[qidx];
    double c0 = fabs(s0[cidx]);
    double c1 = fabs(s1[cidx]);
    if (max_i_out && c0 > *max_i_out)
        *max_i_out = c0;

    double volttol = abstol + reltol * lat_max2(c0, c1);
    double qmax = lat_max2(fabs(q0), fabs(q1));
    double chargetol = reltol * lat_max2(qmax, chgtol) / dt;
    double tol = lat_max2(volttol, chargetol);

    double diff[4];
    double deltmp[3];
    diff[0] = q0;
    diff[1] = q1;
    diff[2] = s2[qidx];
    diff[3] = (ord >= 2 && s3) ? s3[qidx] : s2[qidx];

    deltmp[0] = dt;
    deltmp[1] = (dt_old[0] > 0.0) ? dt_old[0] : dt;
    deltmp[2] = (dt_old[1] > 0.0) ? dt_old[1] : deltmp[1];

    int j = ord;
    for (;;) {
        for (int i = 0; i <= j; i++) {
            double denom = deltmp[i];
            if (denom <= 0.0)
                return;
            diff[i] = (diff[i] - diff[i + 1]) / denom;
        }
        if (--j < 0)
            break;
        for (int i = 0; i <= j; i++)
            deltmp[i] = deltmp[i + 1] + ((i == 0) ? dt : dt_old[i - 1]);
    }

    double factor;
    if (method == TRAPEZOIDAL)
        factor = (ord == 2) ? 0.08333333333 : 0.5;
    else
        factor = (ord == 2) ? 0.2222222222 : 0.5;

    double den = lat_max2(abstol, factor * fabs(diff[0]));
    double del = trtol * tol / den;
    if (ord == 2)
        del = sqrt(del);

    if (del < *time_step)
        *time_step = del;
}

/* =========================================================================
 * Inline Small-Dense LU Solver (Gaussian Elimination with Partial Pivoting)
 * ========================================================================= */

static int
lat_dense_lu_factor(int n, const double *A, double *LU, int *piv)
{
    memcpy(LU, A, (size_t)n * (size_t)n * sizeof(double));
    for (int i = 0; i < n; i++)
        piv[i] = i;

    for (int k = 0; k < n; k++) {
        int best = k;
        double best_abs = fabs(LU[k * n + k]);
        for (int i = k + 1; i < n; i++) {
            double v = fabs(LU[i * n + k]);
            if (v > best_abs) {
                best_abs = v;
                best = i;
            }
        }
        if (best_abs <= 1.0e-300 || !isfinite(best_abs))
            return 0;

        if (best != k) {
            int tp = piv[k];
            piv[k] = piv[best];
            piv[best] = tp;
            double *rk = LU + (size_t)k * (size_t)n;
            double *rb = LU + (size_t)best * (size_t)n;
            for (int j = 0; j < n; j++) {
                double t = rk[j];
                rk[j] = rb[j];
                rb[j] = t;
            }
        }

        double diag = LU[k * n + k];
        double inv_diag = 1.0 / diag;
        const double *rk = LU + (size_t)k * (size_t)n;
        for (int i = k + 1; i < n; i++) {
            double *ri = LU + (size_t)i * (size_t)n;
            double mult = ri[k] * inv_diag;
            ri[k] = mult;
            if (mult != 0.0) {
                for (int j = k + 1; j < n; j++)
                    ri[j] -= mult * rk[j];
            }
        }
    }
    return 1;
}

static void
lat_dense_lu_solve(int n, const double *LU, const int *piv,
                   const double *b, double *x)
{
    for (int i = 0; i < n; i++)
        x[i] = b[piv[i]];

    for (int i = 1; i < n; i++) {
        const double *ri = LU + (size_t)i * (size_t)n;
        double s = x[i];
        for (int j = 0; j < i; j++)
            s -= ri[j] * x[j];
        x[i] = s;
    }

    for (int i = n - 1; i >= 0; i--) {
        const double *ri = LU + (size_t)i * (size_t)n;
        double s = x[i];
        for (int j = i + 1; j < n; j++)
            s -= ri[j] * x[j];
        x[i] = s / ri[i];
    }
}

/* =========================================================================
 * Sparse CSC Pattern Helpers
 * ========================================================================= */

typedef struct LatCooPair {
    int col;
    int row;
} LatCooPair;

typedef struct LatCooBuf {
    LatCooPair *data;
    int         len;
    int         cap;
} LatCooBuf;

static int
lat_coo_push(LatCooBuf *buf, int row, int col)
{
    if (row < 0 || col < 0)
        return 1;
    if (buf->len >= buf->cap) {
        int ncap = (buf->cap == 0) ? 64 : buf->cap * 2;
        LatCooPair *nd = (LatCooPair *)realloc(buf->data, (size_t)ncap * sizeof(LatCooPair));
        if (!nd)
            return 0;
        buf->data = nd;
        buf->cap = ncap;
    }
    buf->data[buf->len].col = col;
    buf->data[buf->len].row = row;
    buf->len++;
    return 1;
}

static int
lat_coo_cmp(const void *a, const void *b)
{
    const LatCooPair *pa = (const LatCooPair *)a;
    const LatCooPair *pb = (const LatCooPair *)b;
    if (pa->col != pb->col)
        return (pa->col < pb->col) ? -1 : 1;
    if (pa->row != pb->row)
        return (pa->row < pb->row) ? -1 : 1;
    return 0;
}

static int
lat_coo_to_csc(int n, LatCooBuf *buf, int **ap_out, int **ai_out, int *nz_out)
{
    /* Ensure every diagonal (i, i) is present */
    for (int i = 0; i < n; i++) {
        if (!lat_coo_push(buf, i, i))
            return 0;
    }
    if (buf->len > 1)
        qsort(buf->data, (size_t)buf->len, sizeof(LatCooPair), lat_coo_cmp);

    /* Deduplicate in-place */
    int uniq = 0;
    for (int i = 0; i < buf->len; i++) {
        if (i == 0 ||
            buf->data[i].col != buf->data[i - 1].col ||
            buf->data[i].row != buf->data[i - 1].row)
        {
            buf->data[uniq++] = buf->data[i];
        }
    }

    int *Ap = (int *)calloc((size_t)(n + 1), sizeof(int));
    int *Ai = (int *)malloc((size_t)(uniq > 0 ? uniq : 1) * sizeof(int));
    if (!Ap || !Ai) {
        free(Ap);
        free(Ai);
        return 0;
    }
    for (int i = 0; i < uniq; i++)
        Ap[buf->data[i].col + 1]++;
    for (int c = 0; c < n; c++)
        Ap[c + 1] += Ap[c];
    for (int i = 0; i < uniq; i++)
        Ai[i] = buf->data[i].row;

    *ap_out = Ap;
    *ai_out = Ai;
    *nz_out = uniq;
    return 1;
}

static inline int
lat_csc_find_slot(const int *Ap, const int *Ai, int row, int col)
{
    int lo = Ap[col];
    int hi = Ap[col + 1] - 1;
    while (lo <= hi) {
        int mid = lo + ((hi - lo) >> 1);
        int r = Ai[mid];
        if (r == row)
            return mid;
        if (r < row)
            lo = mid + 1;
        else
            hi = mid - 1;
    }
    return -1;
}

/* =========================================================================
 * Thread-Safe Independent Source Evaluator (VSRC / ISRC)
 * ========================================================================= */

static double
lat_eval_vsrc_at_time(const CKTcircuit *ckt, const VSRCinstance *here, double t_query)
{
    double time = t_query;
    double value = here->VSRCdcValue;

    switch (here->VSRCfunctionType) {
    default:
        value = here->VSRCdcValue;
        break;

    case PULSE: {
        double V1 = here->VSRCcoeffs[0];
        double V2 = here->VSRCcoeffs[1];
        double TD = (here->VSRCfunctionOrder > 2) ? here->VSRCcoeffs[2] : 0.0;
        double TR = (here->VSRCfunctionOrder > 3 && here->VSRCcoeffs[3] > 0.0)
                    ? here->VSRCcoeffs[3] : ckt->CKTstep;
        double TF = (here->VSRCfunctionOrder > 4 && here->VSRCcoeffs[4] > 0.0)
                    ? here->VSRCcoeffs[4] : ckt->CKTstep;
        double PW;
        if (here->VSRCfunctionOrder == 5) {
            PW = 0.0;
        } else {
            PW = (here->VSRCfunctionOrder > 5 && here->VSRCcoeffs[5] >= 0.0)
                 ? here->VSRCcoeffs[5] : ckt->CKTfinalTime;
        }
        double PER = (here->VSRCfunctionOrder > 6 && here->VSRCcoeffs[6] > 0.0)
                     ? here->VSRCcoeffs[6] : ckt->CKTfinalTime;
        double PHASE = (here->VSRCfunctionOrder > 7) ? here->VSRCcoeffs[7] : 0.0;
        double tmax = 1.0e99;

        time -= TD;
        if (newcompat.xs) {
            double phase = fmod(PHASE / 360.0, 1.0);
            double deltat = phase * PER;
            while (deltat > 0.0)
                deltat -= PER;
            time += deltat;
        } else if (PHASE > 0.0) {
            tmax = PHASE * PER;
        }

        if (!newcompat.xs && time > tmax) {
            value = V1;
        } else {
            if (PER > 0.0 && time > PER) {
                double basetime = PER * floor(time / PER);
                time -= basetime;
            }
            if (time <= 0.0 || time >= TR + PW + TF)
                value = V1;
            else if (time >= TR && time <= TR + PW)
                value = V2;
            else if (time > 0.0 && time < TR)
                value = V1 + (V2 - V1) * time / TR;
            else
                value = V2 + (V1 - V2) * (time - (TR + PW)) / TF;
        }
        break;
    }

    case SINE: {
        double VO = here->VSRCcoeffs[0];
        double VA = here->VSRCcoeffs[1];
        double FREQ = (here->VSRCfunctionOrder > 2 && here->VSRCcoeffs[2] != 0.0)
                      ? here->VSRCcoeffs[2] : (1.0 / ckt->CKTfinalTime);
        double TD = (here->VSRCfunctionOrder > 3) ? here->VSRCcoeffs[3] : 0.0;
        double THETA = (here->VSRCfunctionOrder > 4) ? here->VSRCcoeffs[4] : 0.0;
        double PHASE = (here->VSRCfunctionOrder > 5) ? here->VSRCcoeffs[5] : 0.0;
        double phase = PHASE * M_PI / 180.0;
        time -= TD;
        if (time <= 0.0)
            value = VO + VA * sin(phase);
        else
            value = VO + VA * sin(FREQ * time * 2.0 * M_PI + phase) * exp(-time * THETA);
        break;
    }

    case EXP: {
        double V1 = here->VSRCcoeffs[0];
        double V2 = here->VSRCcoeffs[1];
        double TD1 = (here->VSRCfunctionOrder > 2 && here->VSRCcoeffs[2] != 0.0)
                     ? here->VSRCcoeffs[2] : ckt->CKTstep;
        double TAU1 = (here->VSRCfunctionOrder > 3 && here->VSRCcoeffs[3] != 0.0)
                      ? here->VSRCcoeffs[3] : ckt->CKTstep;
        double TD2 = (here->VSRCfunctionOrder > 4 && here->VSRCcoeffs[4] != 0.0)
                     ? here->VSRCcoeffs[4] : (TD1 + ckt->CKTstep);
        double TAU2 = (here->VSRCfunctionOrder > 5 && here->VSRCcoeffs[5] != 0.0)
                      ? here->VSRCcoeffs[5] : ckt->CKTstep;
        if (time <= TD1)
            value = V1;
        else if (time <= TD2)
            value = V1 + (V2 - V1) * (1.0 - exp(-(time - TD1) / TAU1));
        else
            value = V1 + (V2 - V1) * (1.0 - exp(-(time - TD1) / TAU1))
                       + (V1 - V2) * (1.0 - exp(-(time - TD2) / TAU2));
        break;
    }

    case SFFM: {
        double VO = here->VSRCcoeffs[0];
        double VA = here->VSRCcoeffs[1];
        double FC = (here->VSRCfunctionOrder > 2) ? here->VSRCcoeffs[2] : (5.0 / ckt->CKTfinalTime);
        double MDI = (here->VSRCfunctionOrder > 3) ? here->VSRCcoeffs[3] : 90.0;
        double FM = (here->VSRCfunctionOrder > 4 && here->VSRCcoeffs[4] != 0.0)
                    ? here->VSRCcoeffs[4] : (500.0 / ckt->CKTfinalTime);
        double TD = (here->VSRCfunctionOrder > 5) ? here->VSRCcoeffs[5] : 0.0;
        double PHASEM = (here->VSRCfunctionOrder > 6) ? here->VSRCcoeffs[6] : 0.0;
        double PHASEC = (here->VSRCfunctionOrder > 7) ? here->VSRCcoeffs[7] : 0.0;
        if (MDI > FC / FM) MDI = FC / FM;
        else if (MDI < 0.0) MDI = 0.0;
        double phasec = PHASEC * M_PI / 180.0;
        double phasem = PHASEM * M_PI / 180.0;
        time -= TD;
        if (time <= 0.0)
            value = 0.0;
        else
            value = VO + VA * sin((2.0 * M_PI * FC * time + phasec) +
                                  MDI * sin(2.0 * M_PI * FM * time + phasem));
        break;
    }

    case AM: {
        double VO = here->VSRCcoeffs[0];
        double VMO = here->VSRCcoeffs[1];
        double VMA = (here->VSRCfunctionOrder > 2) ? here->VSRCcoeffs[2] : 1.0;
        double FM = (here->VSRCfunctionOrder > 3) ? here->VSRCcoeffs[3] : (5.0 / ckt->CKTfinalTime);
        double FC = (here->VSRCfunctionOrder > 4) ? here->VSRCcoeffs[4] : (500.0 / ckt->CKTfinalTime);
        double TD = (here->VSRCfunctionOrder > 5) ? here->VSRCcoeffs[5] : 0.0;
        double PHASEM = (here->VSRCfunctionOrder > 6) ? here->VSRCcoeffs[6] : 0.0;
        double PHASEC = (here->VSRCfunctionOrder > 7) ? here->VSRCcoeffs[7] : 0.0;
        double phasec = PHASEC * M_PI / 180.0;
        double phasem = PHASEM * M_PI / 180.0;
        time -= TD;
        if (time <= 0.0)
            value = 0.0;
        else
            value = VO + (VMO + VMA * sin(2.0 * M_PI * FM * time + phasem)) *
                         sin(2.0 * M_PI * FC * time + phasec);
        break;
    }

    case PWL: {
        int ord = here->VSRCfunctionOrder;
        if (ord < 2) {
            value = here->VSRCdcValue;
            break;
        }
        time -= here->VSRCrdelay;
        if (time <= here->VSRCcoeffs[0]) {
            value = here->VSRCcoeffs[1];
            break;
        }
        double end_time = here->VSRCcoeffs[ord - 2];
        if (time > end_time) {
            if (here->VSRCrGiven) {
                double t0 = here->VSRCcoeffs[here->VSRCrBreakpt];
                double period = end_time - t0;
                if (period > 0.0) {
                    time -= t0;
                    time -= period * floor(time / period);
                    time += t0;
                }
            } else {
                value = here->VSRCcoeffs[ord - 1];
                break;
            }
        }
        value = here->VSRCcoeffs[ord - 1];
        for (int i = 2; i < ord; i += 2) {
            double itime = here->VSRCcoeffs[i];
            if (itime >= time) {
                double tprev = here->VSRCcoeffs[i - 2];
                double dt_seg = itime - tprev;
                double frac = (dt_seg > 0.0) ? ((time - tprev) / dt_seg) : 0.0;
                value = here->VSRCcoeffs[i - 1] +
                        frac * (here->VSRCcoeffs[i + 1] - here->VSRCcoeffs[i - 1]);
                break;
            }
        }
        break;
    }
    }

    return value;
}

static double
lat_eval_isrc_at_time(const CKTcircuit *ckt, const ISRCinstance *here, double t_query)
{
    double time = t_query;
    double value = here->ISRCdcValue;
    double m = here->ISRCmValue;

    switch (here->ISRCfunctionType) {
    default:
        value = here->ISRCdcValue;
        break;

    case PULSE: {
        double V1 = here->ISRCcoeffs[0];
        double V2 = here->ISRCcoeffs[1];
        double TD = (here->ISRCfunctionOrder > 2) ? here->ISRCcoeffs[2] : 0.0;
        double TR = (here->ISRCfunctionOrder > 3 && here->ISRCcoeffs[3] > 0.0)
                    ? here->ISRCcoeffs[3] : ckt->CKTstep;
        double TF = (here->ISRCfunctionOrder > 4 && here->ISRCcoeffs[4] > 0.0)
                    ? here->ISRCcoeffs[4] : ckt->CKTstep;
        double PW;
        if (here->ISRCfunctionOrder == 5) {
            PW = 0.0;
        } else {
            PW = (here->ISRCfunctionOrder > 5 && here->ISRCcoeffs[5] >= 0.0)
                 ? here->ISRCcoeffs[5] : ckt->CKTfinalTime;
        }
        double PER = (here->ISRCfunctionOrder > 6 && here->ISRCcoeffs[6] > 0.0)
                     ? here->ISRCcoeffs[6] : ckt->CKTfinalTime;
        double PHASE = (here->ISRCfunctionOrder > 7) ? here->ISRCcoeffs[7] : 0.0;
        double tmax = 1.0e99;

        time -= TD;
        if (newcompat.xs) {
            double phase = fmod(PHASE / 360.0, 1.0);
            double deltat = phase * PER;
            while (deltat > 0.0)
                deltat -= PER;
            time += deltat;
        } else if (PHASE > 0.0) {
            tmax = PHASE * PER;
        }

        if (!newcompat.xs && time > tmax) {
            value = V1;
        } else {
            if (PER > 0.0 && time > PER) {
                double basetime = PER * floor(time / PER);
                time -= basetime;
            }
            if (time <= 0.0 || time >= TR + PW + TF)
                value = V1;
            else if (time >= TR && time <= TR + PW)
                value = V2;
            else if (time > 0.0 && time < TR)
                value = V1 + (V2 - V1) * time / TR;
            else
                value = V2 + (V1 - V2) * (time - (TR + PW)) / TF;
        }
        break;
    }

    case SINE: {
        double VO = here->ISRCcoeffs[0];
        double VA = here->ISRCcoeffs[1];
        double FREQ = (here->ISRCfunctionOrder > 2 && here->ISRCcoeffs[2] != 0.0)
                      ? here->ISRCcoeffs[2] : (1.0 / ckt->CKTfinalTime);
        double TD = (here->ISRCfunctionOrder > 3) ? here->ISRCcoeffs[3] : 0.0;
        double THETA = (here->ISRCfunctionOrder > 4) ? here->ISRCcoeffs[4] : 0.0;
        double PHASE = (here->ISRCfunctionOrder > 5) ? here->ISRCcoeffs[5] : 0.0;
        double phase = PHASE * M_PI / 180.0;
        time -= TD;
        if (time <= 0.0)
            value = VO + VA * sin(phase);
        else
            value = VO + VA * sin(FREQ * time * 2.0 * M_PI + phase) * exp(-time * THETA);
        break;
    }

    case EXP: {
        double V1 = here->ISRCcoeffs[0];
        double V2 = here->ISRCcoeffs[1];
        double TD1 = (here->ISRCfunctionOrder > 2 && here->ISRCcoeffs[2] != 0.0)
                     ? here->ISRCcoeffs[2] : ckt->CKTstep;
        double TAU1 = (here->ISRCfunctionOrder > 3 && here->ISRCcoeffs[3] != 0.0)
                      ? here->ISRCcoeffs[3] : ckt->CKTstep;
        double TD2 = (here->ISRCfunctionOrder > 4 && here->ISRCcoeffs[4] != 0.0)
                     ? here->ISRCcoeffs[4] : (TD1 + ckt->CKTstep);
        double TAU2 = (here->ISRCfunctionOrder > 5 && here->ISRCcoeffs[5] != 0.0)
                      ? here->ISRCcoeffs[5] : ckt->CKTstep;
        if (time <= TD1)
            value = V1;
        else if (time <= TD2)
            value = V1 + (V2 - V1) * (1.0 - exp(-(time - TD1) / TAU1));
        else
            value = V1 + (V2 - V1) * (1.0 - exp(-(time - TD1) / TAU1))
                       + (V1 - V2) * (1.0 - exp(-(time - TD2) / TAU2));
        break;
    }

    case SFFM: {
        double VO = here->ISRCcoeffs[0];
        double VA = here->ISRCcoeffs[1];
        double FC = (here->ISRCfunctionOrder > 2) ? here->ISRCcoeffs[2] : (5.0 / ckt->CKTfinalTime);
        double MDI = (here->ISRCfunctionOrder > 3) ? here->ISRCcoeffs[3] : 90.0;
        double FM = (here->ISRCfunctionOrder > 4 && here->ISRCcoeffs[4] != 0.0)
                    ? here->ISRCcoeffs[4] : (500.0 / ckt->CKTfinalTime);
        double TD = (here->ISRCfunctionOrder > 5) ? here->ISRCcoeffs[5] : 0.0;
        double PHASEM = (here->ISRCfunctionOrder > 6) ? here->ISRCcoeffs[6] : 0.0;
        double PHASEC = (here->ISRCfunctionOrder > 7) ? here->ISRCcoeffs[7] : 0.0;
        if (MDI > FC / FM) MDI = FC / FM;
        else if (MDI < 0.0) MDI = 0.0;
        double phasec = PHASEC * M_PI / 180.0;
        double phasem = PHASEM * M_PI / 180.0;
        time -= TD;
        if (time <= 0.0)
            value = 0.0;
        else
            value = VO + VA * sin((2.0 * M_PI * FC * time + phasec) +
                                  MDI * sin(2.0 * M_PI * FM * time + phasem));
        break;
    }

    case AM: {
        double VO = here->ISRCcoeffs[0];
        double VMO = here->ISRCcoeffs[1];
        double VMA = (here->ISRCfunctionOrder > 2) ? here->ISRCcoeffs[2] : 1.0;
        double FM = (here->ISRCfunctionOrder > 3) ? here->ISRCcoeffs[3] : (5.0 / ckt->CKTfinalTime);
        double FC = (here->ISRCfunctionOrder > 4) ? here->ISRCcoeffs[4] : (500.0 / ckt->CKTfinalTime);
        double TD = (here->ISRCfunctionOrder > 5) ? here->ISRCcoeffs[5] : 0.0;
        double PHASEM = (here->ISRCfunctionOrder > 6) ? here->ISRCcoeffs[6] : 0.0;
        double PHASEC = (here->ISRCfunctionOrder > 7) ? here->ISRCcoeffs[7] : 0.0;
        double phasec = PHASEC * M_PI / 180.0;
        double phasem = PHASEM * M_PI / 180.0;
        time -= TD;
        if (time <= 0.0)
            value = 0.0;
        else
            value = VO + (VMO + VMA * sin(2.0 * M_PI * FM * time + phasem)) *
                         sin(2.0 * M_PI * FC * time + phasec);
        break;
    }

    case PWL: {
        int ord = here->ISRCfunctionOrder;
        if (ord < 2) {
            value = here->ISRCdcValue;
            break;
        }
        time -= here->ISRCrdelay;
        if (time <= here->ISRCcoeffs[0]) {
            value = here->ISRCcoeffs[1];
            break;
        }
        double end_time = here->ISRCcoeffs[ord - 2];
        if (time > end_time) {
            if (here->ISRCrGiven) {
                double t0 = here->ISRCcoeffs[here->ISRCrBreakpt];
                double period = end_time - t0;
                if (period > 0.0) {
                    time -= t0;
                    time -= period * floor(time / period);
                    time += t0;
                }
            } else {
                value = here->ISRCcoeffs[ord - 1];
                break;
            }
        }
        value = here->ISRCcoeffs[ord - 1];
        for (int i = 2; i < ord; i += 2) {
            double itime = here->ISRCcoeffs[i];
            if (itime >= time) {
                double tprev = here->ISRCcoeffs[i - 2];
                double dt_seg = itime - tprev;
                double frac = (dt_seg > 0.0) ? ((time - tprev) / dt_seg) : 0.0;
                value = here->ISRCcoeffs[i - 1] +
                        frac * (here->ISRCcoeffs[i + 1] - here->ISRCcoeffs[i - 1]);
                break;
            }
        }
        break;
    }
    }

    return m * value;
}

double
lat_eval_src_at_time(const CKTcircuit *ckt, const LatDevRef *dref, double t_query)
{
    if (!ckt || !dref || !dref->inst)
        return 0.0;
    if (dref->kind == LAT_DEV_VSRC)
        return lat_eval_vsrc_at_time(ckt, (const VSRCinstance *)dref->inst, t_query);
    if (dref->kind == LAT_DEV_ISRC)
        return lat_eval_isrc_at_time(ckt, (const ISRCinstance *)dref->inst, t_query);
    return 0.0;
}

/* =========================================================================
 * Unified Local Matrix / RHS Stamping Helpers
 *
 * Local voltage vector v_loc[] layout:
 *   0                      : ground (always 0.0)
 *   1 .. n_int             : internal unknowns (0-based matrix idx = lnode - 1)
 *   n_int+1 .. n_int+n_ports : external Dirichlet port voltages
 *
 * Modes:
 *   rhs_only == 0 (Full Newton):
 *     A_II * x_new = b_I - A_IP * v_port
 *     - internal-internal (r, c): A[r, c] += val
 *     - internal-port     (r, p): rhs[r]  -= val * v_loc[p]
 *     - rhs               (r)   : rhs[r]  += val
 *
 *   rhs_only == 1 (Chord / Residual-Only):
 *     -F(v_cur) = b_I - (A_II * v_I + A_IP * v_P)
 *     - internal-any      (r, c): rhs[r]  -= val * v_loc[c]
 *     - rhs               (r)   : rhs[r]  += val
 * ========================================================================= */

typedef struct LatStampTarget {
    int           n_int;
    int           use_dense;
    int           rhs_only;
    const int    *Ap;
    const int    *Ai;
    double       *Ax;
    double       *dense_A;
    double       *rhs;
    const double *v_loc;
} LatStampTarget;

static inline void
lat_stamp_rhs(const LatStampTarget *st, int lrow, double val)
{
    if (lrow >= 1 && lrow <= st->n_int)
        st->rhs[lrow - 1] += val;
}

/* Fast stamp using precomputed CSC slot when available */
static inline void
lat_stamp_mat_slot(const LatStampTarget *st, int lrow, int lcol, int slot, double val)
{
    if (lrow < 1 || lrow > st->n_int || lcol <= 0 || val == 0.0)
        return;
    int r = lrow - 1;
    if (st->rhs_only) {
        st->rhs[r] -= val * st->v_loc[lcol];
        return;
    }
    if (lcol <= st->n_int) {
        int c = lcol - 1;
        if (st->use_dense)
            st->dense_A[(size_t)r * (size_t)st->n_int + (size_t)c] += val;
        else if (slot >= 0)
            st->Ax[slot] += val;
    } else {
        st->rhs[r] -= val * st->v_loc[lcol];
    }
}

/* General stamp with CSC binary search fallback (for extended BSIM4 modes) */
static inline void
lat_stamp_mat_gen(const LatStampTarget *st, int lrow, int lcol, double val)
{
    if (lrow < 1 || lrow > st->n_int || lcol <= 0 || val == 0.0)
        return;
    int r = lrow - 1;
    if (st->rhs_only) {
        st->rhs[r] -= val * st->v_loc[lcol];
        return;
    }
    if (lcol <= st->n_int) {
        int c = lcol - 1;
        if (st->use_dense) {
            st->dense_A[(size_t)r * (size_t)st->n_int + (size_t)c] += val;
        } else {
            int slot = lat_csc_find_slot(st->Ap, st->Ai, r, c);
            if (slot >= 0)
                st->Ax[slot] += val;
        }
    } else {
        st->rhs[r] -= val * st->v_loc[lcol];
    }
}

/* =========================================================================
 * Node Mapping Helper (used during lat_subsolver_init)
 * ========================================================================= */

static inline int
lat_map_node_init(const LatPartitionGraph *g, int part_id, int n_int,
                  const int *port_mark, int gnode, int *unmapped_flag)
{
    if (gnode <= 0)
        return 0;
    if (gnode > g->n_rhs) {
        *unmapped_flag = 1;
        return 0;
    }
    if (g->node_to_part[gnode] == part_id) {
        int li = g->node_to_local[gnode];
        if (li >= 0 && li < n_int)
            return 1 + li;
    }
    int pidx = port_mark[gnode];
    if (pidx >= 0)
        return 1 + n_int + pidx;
    *unmapped_flag = 1;
    return 0;
}

static inline void
lat_coo_push_if_int(LatCooBuf *coo, int n_int, int lrow, int lcol, int *ok)
{
    if (!(*ok))
        return;
    if (lrow >= 1 && lrow <= n_int && lcol >= 1 && lcol <= n_int) {
        if (!lat_coo_push(coo, lrow - 1, lcol - 1))
            *ok = 0;
    }
}

static inline int
lat_slot_if_int(const int *Ap, const int *Ai, int n_int, int lrow, int lcol)
{
    if (lrow >= 1 && lrow <= n_int && lcol >= 1 && lcol <= n_int)
        return lat_csc_find_slot(Ap, Ai, lrow - 1, lcol - 1);
    return -1;
}

/* =========================================================================
 * Stamp Map Descriptor Layouts per Device Kind
 *
 * ps->stamp_map layout:
 *   [0 .. n_devs - 1]     : offset into stamp_map for device d
 *   [n_devs .. end]       : per-device packed int records:
 *
 *   RES   (6 ints): lp, ln, sPP, sNN, sPN, sNP
 *   CAP   (6 ints): lp, ln, sPP, sNN, sPN, sNP
 *   VSRC  (7 ints): lp, ln, lbr, sPB, sNB, sBP, sBN
 *   ISRC  (2 ints): lp, ln
 *   DIO   (13 ints): lpos, lneg, lposP, lposSwP, lqp, ltemp,
 *                    sPP, sNN, sP2P2, sPP2, sNP2, sP2P, sP2N
 *   B4V5/B4V6 (35 ints):
 *     [0..11] : ld, lge, ls, lb, ldp, lgp, lgm, lsp, lbp, ldb, lsb, lq
 *     [12]    : is_std4
 *     [13..34]: 22 CSC slots for std4 (GPgp..Ss)
 * ========================================================================= */

#define LAT_REC_RES_LEN   6
#define LAT_REC_CAP_LEN   6
#define LAT_REC_VSRC_LEN  7
#define LAT_REC_ISRC_LEN  2
#define LAT_REC_DIO_LEN   13
#define LAT_REC_MOS_LEN   35

static int
lat_rec_len_for_kind(LatDevKind kind)
{
    switch (kind) {
    case LAT_DEV_RES:     return LAT_REC_RES_LEN;
    case LAT_DEV_CAP:     return LAT_REC_CAP_LEN;
    case LAT_DEV_VSRC:    return LAT_REC_VSRC_LEN;
    case LAT_DEV_ISRC:    return LAT_REC_ISRC_LEN;
    case LAT_DEV_DIO:     return LAT_REC_DIO_LEN;
    case LAT_DEV_BSIM4V5: return LAT_REC_MOS_LEN;
    case LAT_DEV_BSIM4V6: return LAT_REC_MOS_LEN;
    default:              return 0;
    }
}

static int
lat_nstates_for_kind(LatDevKind kind)
{
    switch (kind) {
    case LAT_DEV_CAP:     return LAT_CAP_NSTATES;
    case LAT_DEV_DIO:     return LAT_DIO_NSTATES;
    case LAT_DEV_BSIM4V5: return LAT_B4V5_NSTATES;
    case LAT_DEV_BSIM4V6: return LAT_B4V6_NSTATES;
    default:              return 0;
    }
}

/* =========================================================================
 * Device Evaluators & Stampers (100% Thread-Safe, Partition-Scoped)
 * ========================================================================= */

static inline void
lat_stamp_res(const RESinstance *here, const int *rec, const LatStampTarget *st)
{
    double g = here->RESconduct;
    int lp = rec[0], ln = rec[1];
    lat_stamp_mat_slot(st, lp, lp, rec[2],  g);
    lat_stamp_mat_slot(st, ln, ln, rec[3],  g);
    lat_stamp_mat_slot(st, lp, ln, rec[4], -g);
    lat_stamp_mat_slot(st, ln, lp, rec[5], -g);
}

static inline void
lat_stamp_cap(const CAPinstance *here, const int *rec, const LatStampTarget *st,
              int method, int ord, const double ag[4],
              double *s0, const double *s1, const double *s2, int soff)
{
    int lp = rec[0], ln = rec[1];
    double vcap = st->v_loc[lp] - st->v_loc[ln];
    double C = here->CAPcapac;
    double q0 = C * vcap;
    double geq, ceq;
    double ccap = lat_integrate_charge(method, ord, ag,
                                       q0, s1[soff], s2[soff], s1[soff + 1],
                                       C, &geq, &ceq);
    s0[soff]     = q0;
    s0[soff + 1] = ccap;

    double m = here->CAPm;
    double mgeq = m * geq;
    double mceq = m * ceq;

    lat_stamp_mat_slot(st, lp, lp, rec[2],  mgeq);
    lat_stamp_mat_slot(st, ln, ln, rec[3],  mgeq);
    lat_stamp_mat_slot(st, lp, ln, rec[4], -mgeq);
    lat_stamp_mat_slot(st, ln, lp, rec[5], -mgeq);
    lat_stamp_rhs(st, lp, -mceq);
    lat_stamp_rhs(st, ln,  mceq);
}

static inline void
lat_stamp_vsrc(const CKTcircuit *ckt, const LatDevRef *dref, const int *rec,
               const LatStampTarget *st, double t_target)
{
    int lp = rec[0], ln = rec[1], lbr = rec[2];
    double val = lat_eval_vsrc_at_time(ckt, (const VSRCinstance *)dref->inst, t_target);
    lat_stamp_mat_slot(st, lp,  lbr, rec[3],  1.0);
    lat_stamp_mat_slot(st, ln,  lbr, rec[4], -1.0);
    lat_stamp_mat_slot(st, lbr, lp,  rec[5],  1.0);
    lat_stamp_mat_slot(st, lbr, ln,  rec[6], -1.0);
    lat_stamp_rhs(st, lbr, val);
}

static inline void
lat_stamp_isrc(const CKTcircuit *ckt, const LatDevRef *dref, const int *rec,
               const LatStampTarget *st, double t_target)
{
    int lp = rec[0], ln = rec[1];
    double val = lat_eval_isrc_at_time(ckt, (const ISRCinstance *)dref->inst, t_target);
    lat_stamp_rhs(st, lp, -val);
    lat_stamp_rhs(st, ln,  val);
}

/* Thread-safe standard diode evaluation & stamping matching dioload.c */
static int
lat_stamp_dio(const CKTcircuit *ckt, const DIOmodel *model, const DIOinstance *here,
              const int *rec, const LatStampTarget *st,
              int method, int ord, const double ag[4],
              double *s0, const double *s1, const double *s2, int soff,
              int *noncon_io)
{
    int selfheat = ((here->DIOtempNode > 0) && (here->DIOthermal) && (model->DIOrth0Given));
    int revrec   = ((here->DIOqpNode > 0) && (model->DIOsoftRevRecParam != 0.0) &&
                    (here->DIOtTransitTime != 0.0));
    if (selfheat || revrec || model->DIOresistSWGiven)
        return 0; /* rare thermal/soft-recovery/separate-SW diode => global fallback */

    int lpos  = rec[0];
    int lneg  = rec[1];
    int lposP = rec[2];

    double vt     = CONSTKoverQ * here->DIOtemp;
    double vte    = model->DIOemissionCoeff * vt;
    double vtesw  = model->DIOswEmissionCoeff * vt;
    double vtebrk = model->DIObrkdEmissionCoeff * vt;
    double vterec = model->DIOrecEmissionCoeff * vt;
    double gspr   = here->DIOtConductance;
    double csat   = here->DIOtSatCur;
    double csatsw = here->DIOtSatSWCur;

    double vd = st->v_loc[lposP] - st->v_loc[lneg];
    double vd_old = s0[soff + 0];
    int check_dio = 0;

    if (model->DIObreakdownVoltageGiven &&
        vd < lat_min2(0.0, -here->DIOtBrkdwnV + 10.0 * vtebrk))
    {
        double vdtemp = -(vd + here->DIOtBrkdwnV);
        vdtemp = DEVpnjlim(vdtemp, -(vd_old + here->DIOtBrkdwnV),
                           vtebrk, here->DIOtVcrit, &check_dio);
        vd = -(vdtemp + here->DIOtBrkdwnV);
    } else {
        vd = DEVpnjlim(vd, vd_old, vte, here->DIOtVcrit, &check_dio);
    }

    double cdsw = 0.0, gdsw = 0.0;
    if (model->DIOsatSWCurGiven && model->DIOswEmissionCoeffGiven) {
        if (vd >= -3.0 * vtesw) {
            double evd = exp(vd / vtesw);
            cdsw = csatsw * (evd - 1.0);
            gdsw = csatsw * evd / vtesw;
        } else if (!model->DIObreakdownVoltageGiven || vd >= -here->DIOtBrkdwnV) {
            double argsw = 3.0 * vtesw / (vd * CONSTe);
            argsw = argsw * argsw * argsw;
            cdsw = -csatsw * (1.0 + argsw);
            gdsw = csatsw * 3.0 * argsw / vd;
        } else {
            double evrev = exp(-(here->DIOtBrkdwnV + vd) / vtebrk);
            cdsw = -csatsw * evrev;
            gdsw = csatsw * evrev / vtebrk;
        }
    }

    double cdb = 0.0, gdb = 0.0;
    if (vd >= -3.0 * vte) {
        double evd = exp(vd / vte);
        cdb = csat * (evd - 1.0);
        gdb = csat * evd / vte;
        if (model->DIOsatSWCurGiven && !model->DIOswEmissionCoeffGiven) {
            cdsw = csatsw * (evd - 1.0);
            gdsw = csatsw * evd / vte;
        }
        if (model->DIOrecSatCurGiven) {
            double evd_rec = exp(vd / vterec);
            double cdb_rec = here->DIOtRecSatCur * (evd_rec - 1.0);
            double gdb_rec = here->DIOtRecSatCur * evd_rec / vterec;
            double r1 = 1.0 - vd / here->DIOtJctPot;
            double t1 = r1 * r1 + 0.005;
            double gen_fac = pow(t1, 0.5 * here->DIOtGradingCoeff);
            double gen_fac_vd = -here->DIOtGradingCoeff * r1 *
                                pow(t1, 0.5 * here->DIOtGradingCoeff - 1.0);
            cdb_rec *= gen_fac;
            gdb_rec = gdb_rec * gen_fac + cdb_rec * gen_fac_vd;
            cdb += cdb_rec;
            gdb += gdb_rec;
        }
    } else if (!model->DIObreakdownVoltageGiven || vd >= -here->DIOtBrkdwnV) {
        double arg = 3.0 * vte / (vd * CONSTe);
        arg = arg * arg * arg;
        if (model->DIOrecSatCurGiven) {
            double evd_rec = exp((-3.0 * vte) / vterec);
            double cdb_rec = here->DIOtRecSatCur * (evd_rec - 1.0);
            double r1 = 1.0 - (-3.0 * vte) / here->DIOtJctPot;
            double t1 = r1 * r1 + 0.005;
            double gen_fac = pow(t1, 0.5 * here->DIOtGradingCoeff);
            cdb = -csat * (1.0 + arg) + gen_fac * cdb_rec;
        } else {
            cdb = -csat * (1.0 + arg);
        }
        gdb = csat * 3.0 * arg / vd;
        if (model->DIOsatSWCurGiven && !model->DIOswEmissionCoeffGiven) {
            cdsw = -csatsw * (1.0 + arg);
            gdsw = csatsw * 3.0 * arg / vd;
        }
    } else {
        double evrev = exp(-(here->DIOtBrkdwnV + vd) / vtebrk);
        if (model->DIOrecSatCurGiven) {
            double evd_rec = exp((-3.0 * vte) / vterec);
            double cdb_rec = here->DIOtRecSatCur * (evd_rec - 1.0);
            double r1 = 1.0 - (-3.0 * vte) / here->DIOtJctPot;
            double t1 = r1 * r1 + 0.005;
            double gen_fac = pow(t1, 0.5 * here->DIOtGradingCoeff);
            cdb = -csat * evrev + gen_fac * cdb_rec;
        } else {
            cdb = -csat * evrev;
        }
        gdb = csat * evrev / vtebrk;
        if (model->DIOsatSWCurGiven && !model->DIOswEmissionCoeffGiven) {
            cdsw = -csatsw * evrev;
            gdsw = csatsw * evrev / vtebrk;
        }
    }

    if (model->DIOtunSatSWCurGiven) {
        double vtetun = model->DIOtunEmissionCoeff * vt;
        double evd = exp(-vd / vtetun);
        cdsw -= here->DIOtTunSatSWCur * (evd - 1.0);
        gdsw += here->DIOtTunSatSWCur * evd / vtetun;
    }
    if (model->DIOtunSatCurGiven) {
        double vtetun = model->DIOtunEmissionCoeff * vt;
        double evd = exp(-vd / vtetun);
        cdb -= here->DIOtTunSatCur * (evd - 1.0);
        gdb += here->DIOtTunSatCur * evd / vtetun;
    }

    if (vd >= -3.0 * vte) {
        if (model->DIOforwardKneeCurrentGiven && cdb > 1.0e-18) {
            double ikf = here->DIOforwardKneeCurrent;
            double s = sqrt(cdb / ikf);
            gdb = ((1.0 + s) * gdb - cdb * gdb / (2.0 * s * ikf)) /
                  (1.0 + 2.0 * s + cdb / ikf);
            cdb = cdb / (1.0 + s);
        }
    } else {
        if (model->DIOreverseKneeCurrentGiven && cdb < -1.0e-18) {
            double ikr = here->DIOreverseKneeCurrent;
            double s = sqrt(cdb / (-ikr));
            gdb = ((1.0 + s) * gdb + cdb * gdb / (2.0 * s * ikr)) /
                  (1.0 + 2.0 * s - cdb / ikr);
            cdb = cdb / (1.0 + s);
        }
    }
    if (model->DIOforwardSWKneeCurrentGiven && cdsw > 1.0e-18) {
        double ikp = here->DIOforwardSWKneeCurrent;
        double s = sqrt(cdsw / ikp);
        gdsw = ((1.0 + s) * gdsw - cdsw * gdsw / (2.0 * s * ikp)) /
               (1.0 + 2.0 * s + cdsw / ikp);
        cdsw = cdsw / (1.0 + s);
    }

    double cd = cdb + cdsw + ckt->CKTgmin * vd;
    double gd = gdb + gdsw + ckt->CKTgmin;

    /* Charge storage (depletion + SW + diffusion + metal/poly) */
    double czero = here->DIOtJctCap;
    double deplcharge, deplcap;
    if (vd < here->DIOtDepCap) {
        double arg = 1.0 - vd / here->DIOtJctPot;
        double sarg = exp(-here->DIOtGradingCoeff * log(arg));
        deplcharge = here->DIOtJctPot * czero * (1.0 - arg * sarg) /
                     (1.0 - here->DIOtGradingCoeff);
        deplcap = czero * sarg;
    } else {
        double czof2 = czero / here->DIOtF2;
        deplcharge = czero * here->DIOtF1 + czof2 * (
            here->DIOtF3 * (vd - here->DIOtDepCap) +
            (here->DIOtGradingCoeff / (2.0 * here->DIOtJctPot)) *
            (vd * vd - here->DIOtDepCap * here->DIOtDepCap));
        deplcap = czof2 * (here->DIOtF3 + here->DIOtGradingCoeff * vd / here->DIOtJctPot);
    }

    double czeroSW = here->DIOtJctSWCap;
    double deplchargeSW, deplcapSW;
    if (vd < here->DIOtDepSWCap) {
        double argSW = 1.0 - vd / here->DIOtJctSWPot;
        double sargSW = exp(-model->DIOgradingSWCoeff * log(argSW));
        deplchargeSW = here->DIOtJctSWPot * czeroSW * (1.0 - argSW * sargSW) /
                       (1.0 - model->DIOgradingSWCoeff);
        deplcapSW = czeroSW * sargSW;
    } else {
        double czof2SW = czeroSW / here->DIOtF2SW;
        deplchargeSW = czeroSW * here->DIOtF1 + czof2SW * (
            here->DIOtF3SW * (vd - here->DIOtDepSWCap) +
            (model->DIOgradingSWCoeff / (2.0 * here->DIOtJctSWPot)) *
            (vd * vd - here->DIOtDepSWCap * here->DIOtDepSWCap));
        deplcapSW = czof2SW * (here->DIOtF3SW +
                               model->DIOgradingSWCoeff * vd / here->DIOtJctSWPot);
    }

    double diffcharge = here->DIOtTransitTime * cd;
    double diffcap    = here->DIOtTransitTime * gd;
    double q0   = diffcharge + deplcharge + deplchargeSW + (here->DIOcmetal + here->DIOcpoly) * vd;
    double capd = diffcap    + deplcap    + deplcapSW    + here->DIOcmetal + here->DIOcpoly;

    double geq, ceq;
    double ccap = lat_integrate_charge(method, ord, ag,
                                       q0, s1[soff + 3], s2[soff + 3], s1[soff + 4],
                                       capd, &geq, &ceq);
    gd += geq;
    cd += ccap;

    if (check_dio)
        (*noncon_io)++;

    s0[soff + 0] = vd;
    s0[soff + 1] = cd;
    s0[soff + 2] = gd;
    s0[soff + 3] = q0;
    s0[soff + 4] = ccap;

    double cdeq = cd - gd * vd;
    lat_stamp_rhs(st, lneg,   cdeq);
    lat_stamp_rhs(st, lposP, -cdeq);

    lat_stamp_mat_slot(st, lpos,  lpos,  rec[6],   gspr);
    lat_stamp_mat_slot(st, lneg,  lneg,  rec[7],   gd);
    lat_stamp_mat_slot(st, lposP, lposP, rec[8],   gd + gspr);
    lat_stamp_mat_slot(st, lpos,  lposP, rec[9],  -gspr);
    lat_stamp_mat_slot(st, lneg,  lposP, rec[10], -gd);
    lat_stamp_mat_slot(st, lposP, lpos,  rec[11], -gspr);
    lat_stamp_mat_slot(st, lposP, lneg,  rec[12], -gd);
    return 1;
}

#ifdef USE_OMP

#define LAT_SET_FIELD(obj, type, field, val) do { \
    int _lat_v = (val); \
    memcpy((unsigned char *)&(obj) + offsetof(type, field), &_lat_v, sizeof(int)); \
} while (0)

static LatPartFastCache *
lat_ensure_fast_cache(LatPartSolver *ps, const LatPartition *part)
{
    LatPartFastCache *fc = lat_get_fast_cache(ps);
    if (fc || !part || part->n_mos <= 0 || !ps->stamp_map || !ps->state.dev_state_off)
        return fc;

    fc = (LatPartFastCache *)calloc(1, sizeof(LatPartFastCache));
    if (!fc)
        return NULL;
    fc->n_devs = part->n_devs;
    fc->dev_to_mos = (int *)malloc((size_t)(part->n_devs > 0 ? part->n_devs : 1) * sizeof(int));
    if (!fc->dev_to_mos) {
        free(fc);
        return NULL;
    }

    int nm = 0;
    for (int d = 0; d < part->n_devs; d++) {
        LatDevKind k = part->devs[d].kind;
        if (k == LAT_DEV_BSIM4V5 || k == LAT_DEV_BSIM4V6)
            fc->dev_to_mos[d] = nm++;
        else
            fc->dev_to_mos[d] = -1;
    }
    fc->n_mos = nm;
    if (nm == 0) {
        lat_set_fast_cache(ps, fc);
        return fc;
    }

    fc->mos = (LatMosStampCache *)calloc((size_t)nm, sizeof(LatMosStampCache));
    if (!fc->mos) {
        free(fc->dev_to_mos);
        free(fc);
        return NULL;
    }

    for (int d = 0; d < part->n_devs; d++) {
        int mi = fc->dev_to_mos[d];
        if (mi < 0)
            continue;
        int map_off = ps->stamp_map[d];
        if (map_off < 0)
            continue;
        const int *rec = ps->stamp_map + map_off;
        int soff = ps->state.dev_state_off[d];
        const LatDevRef *dref = &part->devs[d];

        if (dref->kind == LAT_DEV_BSIM4V5) {
            BSIM4v5instance *ci = (BSIM4v5instance *)malloc(sizeof(BSIM4v5instance));
            if (ci) {
                memcpy(ci, dref->inst, sizeof(BSIM4v5instance));
                LAT_SET_FIELD(*ci, BSIM4v5instance, BSIM4v5dNode,    rec[0]);
                LAT_SET_FIELD(*ci, BSIM4v5instance, BSIM4v5gNodeExt, rec[1]);
                LAT_SET_FIELD(*ci, BSIM4v5instance, BSIM4v5sNode,    rec[2]);
                LAT_SET_FIELD(*ci, BSIM4v5instance, BSIM4v5bNode,    rec[3]);
                ci->BSIM4v5dNodePrime = rec[4];
                ci->BSIM4v5gNodePrime = rec[5];
                ci->BSIM4v5gNodeMid   = rec[6];
                ci->BSIM4v5sNodePrime = rec[7];
                ci->BSIM4v5bNodePrime = rec[8];
                ci->BSIM4v5dbNode     = rec[9];
                ci->BSIM4v5sbNode     = rec[10];
                ci->BSIM4v5qNode      = rec[11];
                ci->BSIM4v5states     = soff;
                fc->mos[mi].remapped_inst = ci;
            }
        } else if (dref->kind == LAT_DEV_BSIM4V6) {
            BSIM4v6instance *ci = (BSIM4v6instance *)malloc(sizeof(BSIM4v6instance));
            if (ci) {
                memcpy(ci, dref->inst, sizeof(BSIM4v6instance));
                LAT_SET_FIELD(*ci, BSIM4v6instance, BSIM4v6dNode,    rec[0]);
                LAT_SET_FIELD(*ci, BSIM4v6instance, BSIM4v6gNodeExt, rec[1]);
                LAT_SET_FIELD(*ci, BSIM4v6instance, BSIM4v6sNode,    rec[2]);
                LAT_SET_FIELD(*ci, BSIM4v6instance, BSIM4v6bNode,    rec[3]);
                ci->BSIM4v6dNodePrime = rec[4];
                ci->BSIM4v6gNodePrime = rec[5];
                ci->BSIM4v6gNodeMid   = rec[6];
                ci->BSIM4v6sNodePrime = rec[7];
                ci->BSIM4v6bNodePrime = rec[8];
                ci->BSIM4v6dbNode     = rec[9];
                ci->BSIM4v6sbNode     = rec[10];
                ci->BSIM4v6qNode      = rec[11];
                ci->BSIM4v6states     = soff;
                fc->mos[mi].remapped_inst = ci;
            }
        }
    }

    lat_set_fast_cache(ps, fc);
    return fc;
}

static inline int
lat_mos_try_bypass_std4(const LatMosStampCache *mc, const LatStampTarget *st,
                        int ldp, int lgp, int lsp, int lbp, const int *slots,
                        double t_target, int ord, double ag0, double gmin, double vntol,
                        double *s0, const double *s1, const double *s2,
                        int soff, int nstates)
{
    if (!mc || !mc->valid || mc->ag0 != ag0 || mc->gmin != gmin)
        return 0;

    double vdp = st->v_loc[ldp];
    double vgp = st->v_loc[lgp];
    double vsp = st->v_loc[lsp];
    double vbp = st->v_loc[lbp];

    double dv = fabs(vdp - mc->v_dp);
    double t1 = fabs(vgp - mc->v_gp); if (t1 > dv) dv = t1;
    double t2 = fabs(vsp - mc->v_sp); if (t2 > dv) dv = t2;
    double t3 = fabs(vbp - mc->v_bp); if (t3 > dv) dv = t3;

    if (mc->eval_t == t_target && mc->s1_ptr == s1 && mc->ord == ord) {
        /* Same-step NR iteration bypass: history s1/s2 identical */
        double vtol_b = 0.1 * vntol;
        if (vtol_b > 2.0e-6) vtol_b = 2.0e-6;
        if (dv > vtol_b)
            return 0;
    } else {
        /* Cross-step steady-state bypass: require tiny dv & zero charge change */
        if (dv > 1.0e-7)
            return 0;
        if (fabs(s1[soff + 11] - mc->s0_snap[11]) > 1.0e-18 ||
            fabs(s1[soff + 13] - mc->s0_snap[13]) > 1.0e-18 ||
            fabs(s1[soff + 15] - mc->s0_snap[15]) > 1.0e-18)
            return 0;
        if (fabs(s2[soff + 11] - s1[soff + 11]) > 1.0e-18 ||
            fabs(s2[soff + 13] - s1[soff + 13]) > 1.0e-18 ||
            fabs(s2[soff + 15] - s1[soff + 15]) > 1.0e-18)
            return 0;
        if (fabs(s1[soff + 12]) > 1.0e-15 ||
            fabs(s1[soff + 14]) > 1.0e-15 ||
            fabs(s1[soff + 16]) > 1.0e-15)
            return 0;
    }

    memcpy(s0 + soff, mc->s0_snap, (size_t)nstates * sizeof(double));

    lat_stamp_rhs(st, ldp,  mc->rhsd);
    lat_stamp_rhs(st, lgp, -mc->rhsg);
    lat_stamp_rhs(st, lbp,  mc->rhsb);
    lat_stamp_rhs(st, lsp,  mc->rhss);

    lat_stamp_mat_slot(st, lgp, lgp, slots[0],  mc->g[0]);
    lat_stamp_mat_slot(st, lgp, ldp, slots[1],  mc->g[1]);
    lat_stamp_mat_slot(st, lgp, lsp, slots[2],  mc->g[2]);
    lat_stamp_mat_slot(st, lgp, lbp, slots[3],  mc->g[3]);

    lat_stamp_mat_slot(st, ldp, ldp, slots[4],  mc->g[4]);
    lat_stamp_mat_slot(st, ldp, lgp, slots[5],  mc->g[5]);
    lat_stamp_mat_slot(st, ldp, lsp, slots[6],  mc->g[6]);
    lat_stamp_mat_slot(st, ldp, lbp, slots[7],  mc->g[7]);

    lat_stamp_mat_slot(st, lsp, ldp, slots[8],  mc->g[8]);
    lat_stamp_mat_slot(st, lsp, lgp, slots[9],  mc->g[9]);
    lat_stamp_mat_slot(st, lsp, lsp, slots[10], mc->g[10]);
    lat_stamp_mat_slot(st, lsp, lbp, slots[11], mc->g[11]);

    lat_stamp_mat_slot(st, lbp, ldp, slots[12], mc->g[12]);
    lat_stamp_mat_slot(st, lbp, lgp, slots[13], mc->g[13]);
    lat_stamp_mat_slot(st, lbp, lsp, slots[14], mc->g[14]);
    lat_stamp_mat_slot(st, lbp, lbp, slots[15], mc->g[15]);
    return 1;
}

/* Thread-safe BSIM4v5 evaluation via cached remapped instance + BSIM4v5LoadOMP */
static int
lat_stamp_bsim4v5(CKTcircuit *local_ckt, const BSIM4v5instance *orig,
                  LatMosStampCache *mc, const int *rec, const LatStampTarget *st,
                  double t_target, int ord, double ag0, double vntol,
                  double *s0, const double *s1, const double *s2, int soff)
{
    int ld  = rec[0];  int lge = rec[1];  int ls  = rec[2];  int lb  = rec[3];
    int ldp = rec[4];  int lgp = rec[5];  int lgm = rec[6];  int lsp = rec[7];
    int lbp = rec[8];  int ldb = rec[9];  int lsb = rec[10]; int lq  = rec[11];
    int is_std4 = rec[12];
    const int *slots = rec + 13;

    /* Fast 4-terminal stamp bypass before invoking BSIM4v5LoadOMP */
    if (is_std4 && ld == ldp && ls == lsp &&
        lat_mos_try_bypass_std4(mc, st, ldp, lgp, lsp, lbp, slots,
                                t_target, ord, ag0, local_ckt->CKTgmin, vntol,
                                s0, s1, s2, soff, LAT_B4V5_NSTATES))
    {
        return 1;
    }

    BSIM4v5instance stack_inst;
    BSIM4v5instance *inst_p;
    if (mc && mc->remapped_inst) {
        inst_p = (BSIM4v5instance *)mc->remapped_inst;
    } else {
        memcpy(&stack_inst, orig, sizeof(BSIM4v5instance));
        LAT_SET_FIELD(stack_inst, BSIM4v5instance, BSIM4v5dNode,    ld);
        LAT_SET_FIELD(stack_inst, BSIM4v5instance, BSIM4v5gNodeExt, lge);
        LAT_SET_FIELD(stack_inst, BSIM4v5instance, BSIM4v5sNode,    ls);
        LAT_SET_FIELD(stack_inst, BSIM4v5instance, BSIM4v5bNode,    lb);
        stack_inst.BSIM4v5dNodePrime = ldp;
        stack_inst.BSIM4v5gNodePrime = lgp;
        stack_inst.BSIM4v5gNodeMid   = lgm;
        stack_inst.BSIM4v5sNodePrime = lsp;
        stack_inst.BSIM4v5bNodePrime = lbp;
        stack_inst.BSIM4v5dbNode     = ldb;
        stack_inst.BSIM4v5sbNode     = lsb;
        stack_inst.BSIM4v5qNode      = lq;
        stack_inst.BSIM4v5states     = soff;
        inst_p = &stack_inst;
    }
    const BSIM4v5model *model = BSIM4v5modPtr(orig);

    /* Restore persisted local von/mode for voltage limiting */
    inst_p->BSIM4v5von  = s0[soff + BSIM4v5numStates + 0];
    inst_p->BSIM4v5mode = (s0[soff + BSIM4v5numStates + 1] < 0.0) ? -1 : 1;

    int noncon_before = local_ckt->CKTnoncon;
    int err = BSIM4v5LoadOMP(inst_p, local_ckt);
    if (err != OK)
        return 0;

    s0[soff + BSIM4v5numStates + 0] = inst_p->BSIM4v5von;
    s0[soff + BSIM4v5numStates + 1] = (double)inst_p->BSIM4v5mode;

    if (is_std4) {
        double rhsd = inst_p->BSIM4v5rhsdPrime;
        double rhsg = inst_p->BSIM4v5rhsgPrime;
        double rhsb = inst_p->BSIM4v5rhsbPrime;
        double rhss = inst_p->BSIM4v5rhssPrime;

        double g0  =  inst_p->BSIM4v5_34; double g1  =  inst_p->BSIM4v5_35;
        double g2  =  inst_p->BSIM4v5_36; double g3  =  inst_p->BSIM4v5_37;
        double g4  =  inst_p->BSIM4v5_44; double g5  =  inst_p->BSIM4v5_46;
        double g6  = -inst_p->BSIM4v5_47; double g7  = -inst_p->BSIM4v5_48;
        double g8  = -inst_p->BSIM4v5_51; double g9  =  inst_p->BSIM4v5_52;
        double g10 =  inst_p->BSIM4v5_53; double g11 = -inst_p->BSIM4v5_55;
        double g12 =  inst_p->BSIM4v5_58; double g13 =  inst_p->BSIM4v5_59;
        double g14 =  inst_p->BSIM4v5_60; double g15 =  inst_p->BSIM4v5_61;

        if (mc && ld == ldp && ls == lsp) {
            if (local_ckt->CKTnoncon == noncon_before) {
                mc->valid  = 1;
                mc->ord    = ord;
                mc->eval_t = t_target;
                mc->s1_ptr = s1;
                mc->ag0    = ag0;
                mc->gmin   = local_ckt->CKTgmin;
                mc->v_dp   = st->v_loc[ldp];
                mc->v_gp   = st->v_loc[lgp];
                mc->v_sp   = st->v_loc[lsp];
                mc->v_bp   = st->v_loc[lbp];
                mc->rhsd   = rhsd; mc->rhsg = rhsg;
                mc->rhsb   = rhsb; mc->rhss = rhss;
                mc->g[0]  = g0;  mc->g[1]  = g1;  mc->g[2]  = g2;  mc->g[3]  = g3;
                mc->g[4]  = g4;  mc->g[5]  = g5;  mc->g[6]  = g6;  mc->g[7]  = g7;
                mc->g[8]  = g8;  mc->g[9]  = g9;  mc->g[10] = g10; mc->g[11] = g11;
                mc->g[12] = g12; mc->g[13] = g13; mc->g[14] = g14; mc->g[15] = g15;
                memcpy(mc->s0_snap, s0 + soff, LAT_B4V5_NSTATES * sizeof(double));
            } else {
                mc->valid = 0;
            }
        }

        lat_stamp_rhs(st, ldp,  rhsd);
        lat_stamp_rhs(st, lgp, -rhsg);
        lat_stamp_rhs(st, lbp,  rhsb);
        lat_stamp_rhs(st, lsp,  rhss);

        lat_stamp_mat_slot(st, lgp, lgp, slots[0],  g0);
        lat_stamp_mat_slot(st, lgp, ldp, slots[1],  g1);
        lat_stamp_mat_slot(st, lgp, lsp, slots[2],  g2);
        lat_stamp_mat_slot(st, lgp, lbp, slots[3],  g3);

        lat_stamp_mat_slot(st, ldp, ldp, slots[4],  g4);
        lat_stamp_mat_slot(st, ldp, lgp, slots[5],  g5);
        lat_stamp_mat_slot(st, ldp, lsp, slots[6],  g6);
        lat_stamp_mat_slot(st, ldp, lbp, slots[7],  g7);

        lat_stamp_mat_slot(st, lsp, ldp, slots[8],  g8);
        lat_stamp_mat_slot(st, lsp, lgp, slots[9],  g9);
        lat_stamp_mat_slot(st, lsp, lsp, slots[10], g10);
        lat_stamp_mat_slot(st, lsp, lbp, slots[11], g11);

        lat_stamp_mat_slot(st, lbp, ldp, slots[12], g12);
        lat_stamp_mat_slot(st, lbp, lgp, slots[13], g13);
        lat_stamp_mat_slot(st, lbp, lsp, slots[14], g14);
        lat_stamp_mat_slot(st, lbp, lbp, slots[15], g15);

        if (ld != ldp) {
            lat_stamp_mat_slot(st, ldp, ld,  slots[16], -inst_p->BSIM4v5_45);
            lat_stamp_mat_slot(st, ld,  ldp, slots[17], -inst_p->BSIM4v5_49);
            lat_stamp_mat_slot(st, ld,  ld,  slots[18],  inst_p->BSIM4v5_50);
        }
        if (ls != lsp) {
            lat_stamp_mat_slot(st, lsp, ls,  slots[19], -inst_p->BSIM4v5_54);
            lat_stamp_mat_slot(st, ls,  lsp, slots[20], -inst_p->BSIM4v5_56);
            lat_stamp_mat_slot(st, ls,  ls,  slots[21],  inst_p->BSIM4v5_57);
        }
        return 1;
    }

    /* Extended BSIM4v5 modes (rgateMod / rbodyMod / rdsMod / trnqsMod) */
    BSIM4v5instance inst = *inst_p;
    lat_stamp_rhs(st, ldp,  inst.BSIM4v5rhsdPrime);
    lat_stamp_rhs(st, lgp, -inst.BSIM4v5rhsgPrime);
    if (inst.BSIM4v5rgateMod == 2)
        lat_stamp_rhs(st, lge, -inst.BSIM4v5rhsgExt);
    else if (inst.BSIM4v5rgateMod == 3)
        lat_stamp_rhs(st, lgm, -inst.BSIM4v5grhsMid);

    if (!inst.BSIM4v5rbodyMod) {
        lat_stamp_rhs(st, lbp, inst.BSIM4v5rhsbPrime);
        lat_stamp_rhs(st, lsp, inst.BSIM4v5rhssPrime);
    } else {
        lat_stamp_rhs(st, ldb, -inst.BSIM4v5rhsdb);
        lat_stamp_rhs(st, lbp,  inst.BSIM4v5rhsbPrime);
        lat_stamp_rhs(st, lsb, -inst.BSIM4v5rhssb);
        lat_stamp_rhs(st, lsp,  inst.BSIM4v5rhssPrime);
    }
    if (model->BSIM4v5rdsMod) {
        lat_stamp_rhs(st, ld, -inst.BSIM4v5rhsd);
        lat_stamp_rhs(st, ls,  inst.BSIM4v5rhss);
    }
    if (inst.BSIM4v5trnqsMod)
        lat_stamp_rhs(st, lq, inst.BSIM4v5rhsq);

    if (inst.BSIM4v5rgateMod == 1) {
        lat_stamp_mat_gen(st, lge, lge,  inst.BSIM4v5_1);
        lat_stamp_mat_gen(st, lgp, lge, -inst.BSIM4v5_2);
        lat_stamp_mat_gen(st, lge, lgp, -inst.BSIM4v5_3);
        lat_stamp_mat_gen(st, lgp, lgp,  inst.BSIM4v5_4);
        lat_stamp_mat_gen(st, lgp, ldp,  inst.BSIM4v5_5);
        lat_stamp_mat_gen(st, lgp, lsp,  inst.BSIM4v5_6);
        lat_stamp_mat_gen(st, lgp, lbp,  inst.BSIM4v5_7);
    } else if (inst.BSIM4v5rgateMod == 2) {
        lat_stamp_mat_gen(st, lge, lge,  inst.BSIM4v5_8);
        lat_stamp_mat_gen(st, lge, lgp,  inst.BSIM4v5_9);
        lat_stamp_mat_gen(st, lge, ldp,  inst.BSIM4v5_10);
        lat_stamp_mat_gen(st, lge, lsp,  inst.BSIM4v5_11);
        lat_stamp_mat_gen(st, lge, lbp,  inst.BSIM4v5_12);
        lat_stamp_mat_gen(st, lgp, lge, -inst.BSIM4v5_13);
        lat_stamp_mat_gen(st, lgp, lgp,  inst.BSIM4v5_14);
        lat_stamp_mat_gen(st, lgp, ldp,  inst.BSIM4v5_15);
        lat_stamp_mat_gen(st, lgp, lsp,  inst.BSIM4v5_16);
        lat_stamp_mat_gen(st, lgp, lbp,  inst.BSIM4v5_17);
    } else if (inst.BSIM4v5rgateMod == 3) {
        lat_stamp_mat_gen(st, lge, lge,  inst.BSIM4v5_18);
        lat_stamp_mat_gen(st, lge, lgm, -inst.BSIM4v5_19);
        lat_stamp_mat_gen(st, lgm, lge, -inst.BSIM4v5_20);
        lat_stamp_mat_gen(st, lgm, lgm,  inst.BSIM4v5_21);
        lat_stamp_mat_gen(st, lgm, ldp,  inst.BSIM4v5_22);
        lat_stamp_mat_gen(st, lgm, lgp,  inst.BSIM4v5_23);
        lat_stamp_mat_gen(st, lgm, lsp,  inst.BSIM4v5_24);
        lat_stamp_mat_gen(st, lgm, lbp,  inst.BSIM4v5_25);
        lat_stamp_mat_gen(st, ldp, lgm,  inst.BSIM4v5_26);
        lat_stamp_mat_gen(st, lgp, lgm, -inst.BSIM4v5_27);
        lat_stamp_mat_gen(st, lsp, lgm,  inst.BSIM4v5_28);
        lat_stamp_mat_gen(st, lbp, lgm,  inst.BSIM4v5_29);
        lat_stamp_mat_gen(st, lgp, lgp,  inst.BSIM4v5_30);
        lat_stamp_mat_gen(st, lgp, ldp,  inst.BSIM4v5_31);
        lat_stamp_mat_gen(st, lgp, lsp,  inst.BSIM4v5_32);
        lat_stamp_mat_gen(st, lgp, lbp,  inst.BSIM4v5_33);
    } else {
        lat_stamp_mat_gen(st, lgp, lgp,  inst.BSIM4v5_34);
        lat_stamp_mat_gen(st, lgp, ldp,  inst.BSIM4v5_35);
        lat_stamp_mat_gen(st, lgp, lsp,  inst.BSIM4v5_36);
        lat_stamp_mat_gen(st, lgp, lbp,  inst.BSIM4v5_37);
    }

    if (model->BSIM4v5rdsMod) {
        lat_stamp_mat_gen(st, ld, lgp, inst.BSIM4v5_38);
        lat_stamp_mat_gen(st, ld, lsp, inst.BSIM4v5_39);
        lat_stamp_mat_gen(st, ld, lbp, inst.BSIM4v5_40);
        lat_stamp_mat_gen(st, ls, ldp, inst.BSIM4v5_41);
        lat_stamp_mat_gen(st, ls, lgp, inst.BSIM4v5_42);
        lat_stamp_mat_gen(st, ls, lbp, inst.BSIM4v5_43);
    }

    lat_stamp_mat_gen(st, ldp, ldp,  inst.BSIM4v5_44);
    lat_stamp_mat_gen(st, ldp, lgp,  inst.BSIM4v5_46);
    lat_stamp_mat_gen(st, ldp, lsp, -inst.BSIM4v5_47);
    lat_stamp_mat_gen(st, ldp, lbp, -inst.BSIM4v5_48);
    if (ld != ldp || model->BSIM4v5rdsMod) {
        lat_stamp_mat_gen(st, ldp, ld,  -inst.BSIM4v5_45);
        lat_stamp_mat_gen(st, ld,  ldp, -inst.BSIM4v5_49);
        lat_stamp_mat_gen(st, ld,  ld,   inst.BSIM4v5_50);
    }

    lat_stamp_mat_gen(st, lsp, ldp, -inst.BSIM4v5_51);
    lat_stamp_mat_gen(st, lsp, lgp,  inst.BSIM4v5_52);
    lat_stamp_mat_gen(st, lsp, lsp,  inst.BSIM4v5_53);
    lat_stamp_mat_gen(st, lsp, lbp, -inst.BSIM4v5_55);
    if (ls != lsp || model->BSIM4v5rdsMod) {
        lat_stamp_mat_gen(st, lsp, ls,  -inst.BSIM4v5_54);
        lat_stamp_mat_gen(st, ls,  lsp, -inst.BSIM4v5_56);
        lat_stamp_mat_gen(st, ls,  ls,   inst.BSIM4v5_57);
    }

    lat_stamp_mat_gen(st, lbp, ldp, inst.BSIM4v5_58);
    lat_stamp_mat_gen(st, lbp, lgp, inst.BSIM4v5_59);
    lat_stamp_mat_gen(st, lbp, lsp, inst.BSIM4v5_60);
    lat_stamp_mat_gen(st, lbp, lbp, inst.BSIM4v5_61);

    if (inst.BSIM4v5rbodyMod) {
        lat_stamp_mat_gen(st, ldp, ldb,  inst.BSIM4v5_78);
        lat_stamp_mat_gen(st, lsp, lsb, -inst.BSIM4v5_79);
        lat_stamp_mat_gen(st, ldb, ldp,  inst.BSIM4v5_80);
        lat_stamp_mat_gen(st, ldb, ldb,  inst.BSIM4v5_81);
        lat_stamp_mat_gen(st, ldb, lbp, -inst.BSIM4v5_82);
        lat_stamp_mat_gen(st, ldb, lb,  -inst.BSIM4v5_83);
        lat_stamp_mat_gen(st, lbp, ldb, -inst.BSIM4v5_84);
        lat_stamp_mat_gen(st, lbp, lb,  -inst.BSIM4v5_85);
        lat_stamp_mat_gen(st, lbp, lsb, -inst.BSIM4v5_86);
        lat_stamp_mat_gen(st, lbp, lbp,  inst.BSIM4v5_87);
        lat_stamp_mat_gen(st, lsb, lsp,  inst.BSIM4v5_88);
        lat_stamp_mat_gen(st, lsb, lbp, -inst.BSIM4v5_89);
        lat_stamp_mat_gen(st, lsb, lb,  -inst.BSIM4v5_90);
        lat_stamp_mat_gen(st, lsb, lsb,  inst.BSIM4v5_91);
        lat_stamp_mat_gen(st, lb,  ldb, -inst.BSIM4v5_92);
        lat_stamp_mat_gen(st, lb,  lbp, -inst.BSIM4v5_93);
        lat_stamp_mat_gen(st, lb,  lsb, -inst.BSIM4v5_94);
        lat_stamp_mat_gen(st, lb,  lb,   inst.BSIM4v5_95);
    }

    if (inst.BSIM4v5trnqsMod) {
        lat_stamp_mat_gen(st, lq,  lq,   inst.BSIM4v5_96);
        lat_stamp_mat_gen(st, lq,  lgp,  inst.BSIM4v5_97);
        lat_stamp_mat_gen(st, lq,  ldp,  inst.BSIM4v5_98);
        lat_stamp_mat_gen(st, lq,  lsp,  inst.BSIM4v5_99);
        lat_stamp_mat_gen(st, lq,  lbp,  inst.BSIM4v5_100);
        lat_stamp_mat_gen(st, ldp, lq,   inst.BSIM4v5_101);
        lat_stamp_mat_gen(st, lsp, lq,   inst.BSIM4v5_102);
        lat_stamp_mat_gen(st, lgp, lq,  -inst.BSIM4v5_103);
    }
    return 1;
}

/* Thread-safe BSIM4v6 evaluation via cached remapped instance + BSIM4v6LoadOMP */
static int
lat_stamp_bsim4v6(CKTcircuit *local_ckt, const BSIM4v6instance *orig,
                  LatMosStampCache *mc, const int *rec, const LatStampTarget *st,
                  double t_target, int ord, double ag0, double vntol,
                  double *s0, const double *s1, const double *s2, int soff)
{
    int ld  = rec[0];  int lge = rec[1];  int ls  = rec[2];  int lb  = rec[3];
    int ldp = rec[4];  int lgp = rec[5];  int lgm = rec[6];  int lsp = rec[7];
    int lbp = rec[8];  int ldb = rec[9];  int lsb = rec[10]; int lq  = rec[11];
    int is_std4 = rec[12];
    const int *slots = rec + 13;

    if (is_std4 && ld == ldp && ls == lsp &&
        lat_mos_try_bypass_std4(mc, st, ldp, lgp, lsp, lbp, slots,
                                t_target, ord, ag0, local_ckt->CKTgmin, vntol,
                                s0, s1, s2, soff, LAT_B4V6_NSTATES))
    {
        return 1;
    }

    BSIM4v6instance stack_inst;
    BSIM4v6instance *inst_p;
    if (mc && mc->remapped_inst) {
        inst_p = (BSIM4v6instance *)mc->remapped_inst;
    } else {
        memcpy(&stack_inst, orig, sizeof(BSIM4v6instance));
        LAT_SET_FIELD(stack_inst, BSIM4v6instance, BSIM4v6dNode,    ld);
        LAT_SET_FIELD(stack_inst, BSIM4v6instance, BSIM4v6gNodeExt, lge);
        LAT_SET_FIELD(stack_inst, BSIM4v6instance, BSIM4v6sNode,    ls);
        LAT_SET_FIELD(stack_inst, BSIM4v6instance, BSIM4v6bNode,    lb);
        stack_inst.BSIM4v6dNodePrime = ldp;
        stack_inst.BSIM4v6gNodePrime = lgp;
        stack_inst.BSIM4v6gNodeMid   = lgm;
        stack_inst.BSIM4v6sNodePrime = lsp;
        stack_inst.BSIM4v6bNodePrime = lbp;
        stack_inst.BSIM4v6dbNode     = ldb;
        stack_inst.BSIM4v6sbNode     = lsb;
        stack_inst.BSIM4v6qNode      = lq;
        stack_inst.BSIM4v6states     = soff;
        inst_p = &stack_inst;
    }
    const BSIM4v6model *model = BSIM4v6modPtr(orig);

    inst_p->BSIM4v6von  = s0[soff + BSIM4v6numStates + 0];
    inst_p->BSIM4v6mode = (s0[soff + BSIM4v6numStates + 1] < 0.0) ? -1 : 1;

    int noncon_before = local_ckt->CKTnoncon;
    int err = BSIM4v6LoadOMP(inst_p, local_ckt);
    if (err != OK)
        return 0;

    s0[soff + BSIM4v6numStates + 0] = inst_p->BSIM4v6von;
    s0[soff + BSIM4v6numStates + 1] = (double)inst_p->BSIM4v6mode;

    if (is_std4) {
        double rhsd = inst_p->BSIM4v6rhsdPrime;
        double rhsg = inst_p->BSIM4v6rhsgPrime;
        double rhsb = inst_p->BSIM4v6rhsbPrime;
        double rhss = inst_p->BSIM4v6rhssPrime;

        double g0  =  inst_p->BSIM4v6_34; double g1  =  inst_p->BSIM4v6_35;
        double g2  =  inst_p->BSIM4v6_36; double g3  =  inst_p->BSIM4v6_37;
        double g4  =  inst_p->BSIM4v6_44; double g5  =  inst_p->BSIM4v6_46;
        double g6  = -inst_p->BSIM4v6_47; double g7  = -inst_p->BSIM4v6_48;
        double g8  = -inst_p->BSIM4v6_51; double g9  =  inst_p->BSIM4v6_52;
        double g10 =  inst_p->BSIM4v6_53; double g11 = -inst_p->BSIM4v6_55;
        double g12 =  inst_p->BSIM4v6_58; double g13 =  inst_p->BSIM4v6_59;
        double g14 =  inst_p->BSIM4v6_60; double g15 =  inst_p->BSIM4v6_61;

        if (mc && ld == ldp && ls == lsp) {
            if (local_ckt->CKTnoncon == noncon_before) {
                mc->valid  = 1;
                mc->ord    = ord;
                mc->eval_t = t_target;
                mc->s1_ptr = s1;
                mc->ag0    = ag0;
                mc->gmin   = local_ckt->CKTgmin;
                mc->v_dp   = st->v_loc[ldp];
                mc->v_gp   = st->v_loc[lgp];
                mc->v_sp   = st->v_loc[lsp];
                mc->v_bp   = st->v_loc[lbp];
                mc->rhsd   = rhsd; mc->rhsg = rhsg;
                mc->rhsb   = rhsb; mc->rhss = rhss;
                mc->g[0]  = g0;  mc->g[1]  = g1;  mc->g[2]  = g2;  mc->g[3]  = g3;
                mc->g[4]  = g4;  mc->g[5]  = g5;  mc->g[6]  = g6;  mc->g[7]  = g7;
                mc->g[8]  = g8;  mc->g[9]  = g9;  mc->g[10] = g10; mc->g[11] = g11;
                mc->g[12] = g12; mc->g[13] = g13; mc->g[14] = g14; mc->g[15] = g15;
                memcpy(mc->s0_snap, s0 + soff, LAT_B4V6_NSTATES * sizeof(double));
            } else {
                mc->valid = 0;
            }
        }

        lat_stamp_rhs(st, ldp,  rhsd);
        lat_stamp_rhs(st, lgp, -rhsg);
        lat_stamp_rhs(st, lbp,  rhsb);
        lat_stamp_rhs(st, lsp,  rhss);

        lat_stamp_mat_slot(st, lgp, lgp, slots[0],  g0);
        lat_stamp_mat_slot(st, lgp, ldp, slots[1],  g1);
        lat_stamp_mat_slot(st, lgp, lsp, slots[2],  g2);
        lat_stamp_mat_slot(st, lgp, lbp, slots[3],  g3);

        lat_stamp_mat_slot(st, ldp, ldp, slots[4],  g4);
        lat_stamp_mat_slot(st, ldp, lgp, slots[5],  g5);
        lat_stamp_mat_slot(st, ldp, lsp, slots[6],  g6);
        lat_stamp_mat_slot(st, ldp, lbp, slots[7],  g7);

        lat_stamp_mat_slot(st, lsp, ldp, slots[8],  g8);
        lat_stamp_mat_slot(st, lsp, lgp, slots[9],  g9);
        lat_stamp_mat_slot(st, lsp, lsp, slots[10], g10);
        lat_stamp_mat_slot(st, lsp, lbp, slots[11], g11);

        lat_stamp_mat_slot(st, lbp, ldp, slots[12], g12);
        lat_stamp_mat_slot(st, lbp, lgp, slots[13], g13);
        lat_stamp_mat_slot(st, lbp, lsp, slots[14], g14);
        lat_stamp_mat_slot(st, lbp, lbp, slots[15], g15);

        if (ld != ldp) {
            lat_stamp_mat_slot(st, ldp, ld,  slots[16], -inst_p->BSIM4v6_45);
            lat_stamp_mat_slot(st, ld,  ldp, slots[17], -inst_p->BSIM4v6_49);
            lat_stamp_mat_slot(st, ld,  ld,  slots[18],  inst_p->BSIM4v6_50);
        }
        if (ls != lsp) {
            lat_stamp_mat_slot(st, lsp, ls,  slots[19], -inst_p->BSIM4v6_54);
            lat_stamp_mat_slot(st, ls,  lsp, slots[20], -inst_p->BSIM4v6_56);
            lat_stamp_mat_slot(st, ls,  ls,  slots[21],  inst_p->BSIM4v6_57);
        }
        return 1;
    }

    BSIM4v6instance inst = *inst_p;

    lat_stamp_rhs(st, ldp,  inst.BSIM4v6rhsdPrime);
    lat_stamp_rhs(st, lgp, -inst.BSIM4v6rhsgPrime);
    if (inst.BSIM4v6rgateMod == 2)
        lat_stamp_rhs(st, lge, -inst.BSIM4v6rhsgExt);
    else if (inst.BSIM4v6rgateMod == 3)
        lat_stamp_rhs(st, lgm, -inst.BSIM4v6grhsMid);

    if (!inst.BSIM4v6rbodyMod) {
        lat_stamp_rhs(st, lbp, inst.BSIM4v6rhsbPrime);
        lat_stamp_rhs(st, lsp, inst.BSIM4v6rhssPrime);
    } else {
        lat_stamp_rhs(st, ldb, -inst.BSIM4v6rhsdb);
        lat_stamp_rhs(st, lbp,  inst.BSIM4v6rhsbPrime);
        lat_stamp_rhs(st, lsb, -inst.BSIM4v6rhssb);
        lat_stamp_rhs(st, lsp,  inst.BSIM4v6rhssPrime);
    }
    if (model->BSIM4v6rdsMod) {
        lat_stamp_rhs(st, ld, -inst.BSIM4v6rhsd);
        lat_stamp_rhs(st, ls,  inst.BSIM4v6rhss);
    }
    if (inst.BSIM4v6trnqsMod)
        lat_stamp_rhs(st, lq, inst.BSIM4v6rhsq);

    if (inst.BSIM4v6rgateMod == 1) {
        lat_stamp_mat_gen(st, lge, lge,  inst.BSIM4v6_1);
        lat_stamp_mat_gen(st, lgp, lge, -inst.BSIM4v6_2);
        lat_stamp_mat_gen(st, lge, lgp, -inst.BSIM4v6_3);
        lat_stamp_mat_gen(st, lgp, lgp,  inst.BSIM4v6_4);
        lat_stamp_mat_gen(st, lgp, ldp,  inst.BSIM4v6_5);
        lat_stamp_mat_gen(st, lgp, lsp,  inst.BSIM4v6_6);
        lat_stamp_mat_gen(st, lgp, lbp,  inst.BSIM4v6_7);
    } else if (inst.BSIM4v6rgateMod == 2) {
        lat_stamp_mat_gen(st, lge, lge,  inst.BSIM4v6_8);
        lat_stamp_mat_gen(st, lge, lgp,  inst.BSIM4v6_9);
        lat_stamp_mat_gen(st, lge, ldp,  inst.BSIM4v6_10);
        lat_stamp_mat_gen(st, lge, lsp,  inst.BSIM4v6_11);
        lat_stamp_mat_gen(st, lge, lbp,  inst.BSIM4v6_12);
        lat_stamp_mat_gen(st, lgp, lge, -inst.BSIM4v6_13);
        lat_stamp_mat_gen(st, lgp, lgp,  inst.BSIM4v6_14);
        lat_stamp_mat_gen(st, lgp, ldp,  inst.BSIM4v6_15);
        lat_stamp_mat_gen(st, lgp, lsp,  inst.BSIM4v6_16);
        lat_stamp_mat_gen(st, lgp, lbp,  inst.BSIM4v6_17);
    } else if (inst.BSIM4v6rgateMod == 3) {
        lat_stamp_mat_gen(st, lge, lge,  inst.BSIM4v6_18);
        lat_stamp_mat_gen(st, lge, lgm, -inst.BSIM4v6_19);
        lat_stamp_mat_gen(st, lgm, lge, -inst.BSIM4v6_20);
        lat_stamp_mat_gen(st, lgm, lgm,  inst.BSIM4v6_21);
        lat_stamp_mat_gen(st, lgm, ldp,  inst.BSIM4v6_22);
        lat_stamp_mat_gen(st, lgm, lgp,  inst.BSIM4v6_23);
        lat_stamp_mat_gen(st, lgm, lsp,  inst.BSIM4v6_24);
        lat_stamp_mat_gen(st, lgm, lbp,  inst.BSIM4v6_25);
        lat_stamp_mat_gen(st, ldp, lgm,  inst.BSIM4v6_26);
        lat_stamp_mat_gen(st, lgp, lgm, -inst.BSIM4v6_27);
        lat_stamp_mat_gen(st, lsp, lgm,  inst.BSIM4v6_28);
        lat_stamp_mat_gen(st, lbp, lgm,  inst.BSIM4v6_29);
        lat_stamp_mat_gen(st, lgp, lgp,  inst.BSIM4v6_30);
        lat_stamp_mat_gen(st, lgp, ldp,  inst.BSIM4v6_31);
        lat_stamp_mat_gen(st, lgp, lsp,  inst.BSIM4v6_32);
        lat_stamp_mat_gen(st, lgp, lbp,  inst.BSIM4v6_33);
    } else {
        lat_stamp_mat_gen(st, lgp, lgp,  inst.BSIM4v6_34);
        lat_stamp_mat_gen(st, lgp, ldp,  inst.BSIM4v6_35);
        lat_stamp_mat_gen(st, lgp, lsp,  inst.BSIM4v6_36);
        lat_stamp_mat_gen(st, lgp, lbp,  inst.BSIM4v6_37);
    }

    if (model->BSIM4v6rdsMod) {
        lat_stamp_mat_gen(st, ld, lgp, inst.BSIM4v6_38);
        lat_stamp_mat_gen(st, ld, lsp, inst.BSIM4v6_39);
        lat_stamp_mat_gen(st, ld, lbp, inst.BSIM4v6_40);
        lat_stamp_mat_gen(st, ls, ldp, inst.BSIM4v6_41);
        lat_stamp_mat_gen(st, ls, lgp, inst.BSIM4v6_42);
        lat_stamp_mat_gen(st, ls, lbp, inst.BSIM4v6_43);
    }

    lat_stamp_mat_gen(st, ldp, ldp,  inst.BSIM4v6_44);
    lat_stamp_mat_gen(st, ldp, lgp,  inst.BSIM4v6_46);
    lat_stamp_mat_gen(st, ldp, lsp, -inst.BSIM4v6_47);
    lat_stamp_mat_gen(st, ldp, lbp, -inst.BSIM4v6_48);
    if (ld != ldp || model->BSIM4v6rdsMod) {
        lat_stamp_mat_gen(st, ldp, ld,  -inst.BSIM4v6_45);
        lat_stamp_mat_gen(st, ld,  ldp, -inst.BSIM4v6_49);
        lat_stamp_mat_gen(st, ld,  ld,   inst.BSIM4v6_50);
    }

    lat_stamp_mat_gen(st, lsp, ldp, -inst.BSIM4v6_51);
    lat_stamp_mat_gen(st, lsp, lgp,  inst.BSIM4v6_52);
    lat_stamp_mat_gen(st, lsp, lsp,  inst.BSIM4v6_53);
    lat_stamp_mat_gen(st, lsp, lbp, -inst.BSIM4v6_55);
    if (ls != lsp || model->BSIM4v6rdsMod) {
        lat_stamp_mat_gen(st, lsp, ls,  -inst.BSIM4v6_54);
        lat_stamp_mat_gen(st, ls,  lsp, -inst.BSIM4v6_56);
        lat_stamp_mat_gen(st, ls,  ls,   inst.BSIM4v6_57);
    }

    lat_stamp_mat_gen(st, lbp, ldp, inst.BSIM4v6_58);
    lat_stamp_mat_gen(st, lbp, lgp, inst.BSIM4v6_59);
    lat_stamp_mat_gen(st, lbp, lsp, inst.BSIM4v6_60);
    lat_stamp_mat_gen(st, lbp, lbp, inst.BSIM4v6_61);

    if (inst.BSIM4v6rbodyMod) {
        lat_stamp_mat_gen(st, ldp, ldb,  inst.BSIM4v6_78);
        lat_stamp_mat_gen(st, lsp, lsb, -inst.BSIM4v6_79);
        lat_stamp_mat_gen(st, ldb, ldp,  inst.BSIM4v6_80);
        lat_stamp_mat_gen(st, ldb, ldb,  inst.BSIM4v6_81);
        lat_stamp_mat_gen(st, ldb, lbp, -inst.BSIM4v6_82);
        lat_stamp_mat_gen(st, ldb, lb,  -inst.BSIM4v6_83);
        lat_stamp_mat_gen(st, lbp, ldb, -inst.BSIM4v6_84);
        lat_stamp_mat_gen(st, lbp, lb,  -inst.BSIM4v6_85);
        lat_stamp_mat_gen(st, lbp, lsb, -inst.BSIM4v6_86);
        lat_stamp_mat_gen(st, lbp, lbp,  inst.BSIM4v6_87);
        lat_stamp_mat_gen(st, lsb, lsp,  inst.BSIM4v6_88);
        lat_stamp_mat_gen(st, lsb, lbp, -inst.BSIM4v6_89);
        lat_stamp_mat_gen(st, lsb, lb,  -inst.BSIM4v6_90);
        lat_stamp_mat_gen(st, lsb, lsb,  inst.BSIM4v6_91);
        lat_stamp_mat_gen(st, lb,  ldb, -inst.BSIM4v6_92);
        lat_stamp_mat_gen(st, lb,  lbp, -inst.BSIM4v6_93);
        lat_stamp_mat_gen(st, lb,  lsb, -inst.BSIM4v6_94);
        lat_stamp_mat_gen(st, lb,  lb,   inst.BSIM4v6_95);
    }

    if (inst.BSIM4v6trnqsMod) {
        lat_stamp_mat_gen(st, lq,  lq,   inst.BSIM4v6_96);
        lat_stamp_mat_gen(st, lq,  lgp,  inst.BSIM4v6_97);
        lat_stamp_mat_gen(st, lq,  ldp,  inst.BSIM4v6_98);
        lat_stamp_mat_gen(st, lq,  lsp,  inst.BSIM4v6_99);
        lat_stamp_mat_gen(st, lq,  lbp,  inst.BSIM4v6_100);
        lat_stamp_mat_gen(st, ldp, lq,   inst.BSIM4v6_101);
        lat_stamp_mat_gen(st, lsp, lq,   inst.BSIM4v6_102);
        lat_stamp_mat_gen(st, lgp, lq,  -inst.BSIM4v6_103);
    }
    return 1;
}
#endif /* USE_OMP */

/* =========================================================================
 * Subsolver Initialization & Destruction
 * ========================================================================= */

static void
lat_part_solver_free(LatPartSolver *ps)
{
    if (!ps)
        return;

    lat_free_fast_cache(ps);

    if (ps->owns_pattern) {
        free(ps->Ap);
        free(ps->Ai);
    }
    free(ps->Ax);
    free(ps->rhs);
    free(ps->rhs_work);
    free(ps->dense_A);
    free(ps->dense_LU);
    free(ps->dense_piv);
    free(ps->port_v);
    free(ps->stamp_map);

#ifdef KLU
    if (ps->klu_num) {
        klu_free_numeric(&ps->klu_num, &ps->klu_com);
        ps->klu_num = NULL;
    }
    if (ps->owns_klu_sym && ps->klu_sym) {
        klu_free_symbolic(&ps->klu_sym, &ps->klu_com);
        ps->klu_sym = NULL;
    }
#endif

    LatPartState *st = &ps->state;
    free(st->v_curr);
    free(st->v_prev);
    free(st->v_trial);
    free(st->v_wake_ref);
    free(st->v_win_start);
    free(st->wave_v);
    free(st->dev_state_off);
    for (int i = 0; i < LAT_LOCAL_STATES; i++)
        free(st->dev_state[i]);
    free(st->dev_state_win_start);

    memset(ps, 0, sizeof(*ps));
}

LatSubsolverCtx *
lat_subsolver_init(CKTcircuit *ckt, LatPartitionGraph *g, const LatConfig *cfg)
{
    if (!ckt || !g || !cfg || g->n_parts <= 0)
        return NULL;

    double t0 = lat_now_sec();

    LatSubsolverCtx *ctx = (LatSubsolverCtx *)calloc(1, sizeof(LatSubsolverCtx));
    if (!ctx)
        return NULL;

    ctx->graph = g;
    ctx->n_parts = g->n_parts;
    ctx->solvers = (LatPartSolver *)calloc((size_t)g->n_parts, sizeof(LatPartSolver));
    if (!ctx->solvers) {
        free(ctx);
        return NULL;
    }

    int *port_mark = (int *)malloc((size_t)(g->n_rhs + 2) * sizeof(int));
    if (!port_mark) {
        free(ctx->solvers);
        free(ctx);
        return NULL;
    }
    for (int i = 0; i <= g->n_rhs + 1; i++)
        port_mark[i] = -1;

    LatCooBuf coo;
    memset(&coo, 0, sizeof(coo));

    int dense_thresh = (cfg->use_small_dense && cfg->small_dense_thresh > 0)
                       ? cfg->small_dense_thresh : 0;

    for (int p = 0; p < g->n_parts; p++) {
        const LatPartition *part = &g->parts[p];
        LatPartSolver *ps = &ctx->solvers[p];
        LatPartState  *st = &ps->state;

        int n_int   = part->n_int;
        int n_ports = part->n_ports;
        int n_devs  = part->n_devs;

        ps->part_id = p;
        ps->n_int   = n_int;
        ps->n_ports = n_ports;
        st->order   = 1;
        st->status  = LAT_STATUS_ACTIVE;

        if (n_int <= 0)
            continue;

        ps->use_dense = (dense_thresh > 0 && n_int <= dense_thresh) ? 1 : 0;
#ifndef KLU
        ps->use_dense = 1;
#endif

        /* Allocate per-partition state & RHS vectors
         * Reserve 2 extra aligned doubles at the tail of rhs_work for LatPartFastCache* */
        size_t rhs_work_cap = (((size_t)n_int + 1u) & ~(size_t)1u) + 2u;
        ps->rhs      = (double *)calloc((size_t)n_int, sizeof(double));
        ps->rhs_work = (double *)calloc(rhs_work_cap, sizeof(double));
        ps->port_v   = (double *)calloc((size_t)(n_ports > 0 ? n_ports : 1), sizeof(double));

        st->v_curr      = (double *)calloc((size_t)n_int, sizeof(double));
        st->v_prev      = (double *)calloc((size_t)n_int, sizeof(double));
        st->v_trial     = (double *)calloc((size_t)n_int, sizeof(double));
        st->v_wake_ref  = (double *)calloc((size_t)n_int, sizeof(double));
        st->v_win_start = (double *)calloc((size_t)n_int, sizeof(double));
        st->wave_v      = (double *)calloc((size_t)LAT_WAVE_HIST_CAP * (size_t)n_int, sizeof(double));

        if (!ps->rhs || !ps->rhs_work || !ps->port_v ||
            !st->v_curr || !st->v_prev || !st->v_trial ||
            !st->v_wake_ref || !st->v_win_start || !st->wave_v)
        {
            goto fail;
        }

        /* Compute per-device state offsets and stamp_map size */
        int total_dev_states = 0;
        int total_map_ints = n_devs;
        if (n_devs > 0) {
            st->dev_state_off = (int *)malloc((size_t)n_devs * sizeof(int));
            if (!st->dev_state_off)
                goto fail;
        }
        for (int d = 0; d < n_devs; d++) {
            st->dev_state_off[d] = total_dev_states;
            total_dev_states += lat_nstates_for_kind(part->devs[d].kind);
            total_map_ints += lat_rec_len_for_kind(part->devs[d].kind);
        }
        st->n_dev_states = total_dev_states;

        if (total_dev_states > 0) {
            for (int k = 0; k < LAT_LOCAL_STATES; k++) {
                st->dev_state[k] = (double *)calloc((size_t)total_dev_states, sizeof(double));
                if (!st->dev_state[k])
                    goto fail;
            }
            st->dev_state_win_start = (double *)calloc((size_t)total_dev_states, sizeof(double));
            if (!st->dev_state_win_start)
                goto fail;
        }

        /* Populate O(1) port lookup for this partition */
        for (int j = 0; j < n_ports; j++) {
            int pn = part->port_nodes[j];
            if (pn > 0 && pn <= g->n_rhs)
                port_mark[pn] = j;
        }

        /* Allocate stamp_map */
        if (total_map_ints > 0) {
            ps->stamp_map = (int *)malloc((size_t)total_map_ints * sizeof(int));
            if (!ps->stamp_map) {
                for (int j = 0; j < n_ports; j++) {
                    int pn = part->port_nodes[j];
                    if (pn > 0 && pn <= g->n_rhs) port_mark[pn] = -1;
                }
                goto fail;
            }
            ps->stamp_map_len = total_map_ints;
        }

        /* Pass 1: fill local node indices in stamp_map & collect CSC sparsity COO pairs */
        coo.len = 0;
        int coo_ok = 1;
        int unmapped = 0;
        int cur_off = n_devs;

        for (int d = 0; d < n_devs; d++) {
            const LatDevRef *dref = &part->devs[d];
            int rlen = lat_rec_len_for_kind(dref->kind);
            if (rlen == 0) {
                ps->stamp_map[d] = -1;
                continue;
            }
            ps->stamp_map[d] = cur_off;
            int *rec = ps->stamp_map + cur_off;
            for (int k = 0; k < rlen; k++)
                rec[k] = -1;
            cur_off += rlen;

            switch (dref->kind) {
            case LAT_DEV_RES: {
                const RESinstance *h = (const RESinstance *)dref->inst;
                int lp = lat_map_node_init(g, p, n_int, port_mark, h->RESposNode, &unmapped);
                int ln = lat_map_node_init(g, p, n_int, port_mark, h->RESnegNode, &unmapped);
                rec[0] = lp; rec[1] = ln;
                if (!ps->use_dense) {
                    lat_coo_push_if_int(&coo, n_int, lp, lp, &coo_ok);
                    lat_coo_push_if_int(&coo, n_int, ln, ln, &coo_ok);
                    lat_coo_push_if_int(&coo, n_int, lp, ln, &coo_ok);
                    lat_coo_push_if_int(&coo, n_int, ln, lp, &coo_ok);
                }
                break;
            }
            case LAT_DEV_CAP: {
                const CAPinstance *h = (const CAPinstance *)dref->inst;
                int lp = lat_map_node_init(g, p, n_int, port_mark, h->CAPposNode, &unmapped);
                int ln = lat_map_node_init(g, p, n_int, port_mark, h->CAPnegNode, &unmapped);
                rec[0] = lp; rec[1] = ln;
                if (!ps->use_dense) {
                    lat_coo_push_if_int(&coo, n_int, lp, lp, &coo_ok);
                    lat_coo_push_if_int(&coo, n_int, ln, ln, &coo_ok);
                    lat_coo_push_if_int(&coo, n_int, lp, ln, &coo_ok);
                    lat_coo_push_if_int(&coo, n_int, ln, lp, &coo_ok);
                }
                break;
            }
            case LAT_DEV_VSRC: {
                const VSRCinstance *h = (const VSRCinstance *)dref->inst;
                int lp  = lat_map_node_init(g, p, n_int, port_mark, h->VSRCposNode, &unmapped);
                int ln  = lat_map_node_init(g, p, n_int, port_mark, h->VSRCnegNode, &unmapped);
                int lbr = lat_map_node_init(g, p, n_int, port_mark, h->VSRCbranch,  &unmapped);
                rec[0] = lp; rec[1] = ln; rec[2] = lbr;
                if (!ps->use_dense) {
                    lat_coo_push_if_int(&coo, n_int, lp,  lbr, &coo_ok);
                    lat_coo_push_if_int(&coo, n_int, ln,  lbr, &coo_ok);
                    lat_coo_push_if_int(&coo, n_int, lbr, lp,  &coo_ok);
                    lat_coo_push_if_int(&coo, n_int, lbr, ln,  &coo_ok);
                }
                break;
            }
            case LAT_DEV_ISRC: {
                const ISRCinstance *h = (const ISRCinstance *)dref->inst;
                rec[0] = lat_map_node_init(g, p, n_int, port_mark, h->ISRCposNode, &unmapped);
                rec[1] = lat_map_node_init(g, p, n_int, port_mark, h->ISRCnegNode, &unmapped);
                break;
            }
            case LAT_DEV_DIO: {
                const DIOinstance *h = (const DIOinstance *)dref->inst;
                int lpos    = lat_map_node_init(g, p, n_int, port_mark, h->DIOposNode, &unmapped);
                int lneg    = lat_map_node_init(g, p, n_int, port_mark, h->DIOnegNode, &unmapped);
                int lposP   = lat_map_node_init(g, p, n_int, port_mark, h->DIOposPrimeNode, &unmapped);
                int lposSwP = (h->DIOposSwPrimeNode > 0) ? lat_map_node_init(g, p, n_int, port_mark, h->DIOposSwPrimeNode, &unmapped) : 0;
                int lqp     = (h->DIOqpNode > 0)         ? lat_map_node_init(g, p, n_int, port_mark, h->DIOqpNode, &unmapped)         : 0;
                int ltemp   = (h->DIOtempNode > 0)       ? lat_map_node_init(g, p, n_int, port_mark, h->DIOtempNode, &unmapped)       : 0;
                rec[0] = lpos; rec[1] = lneg; rec[2] = lposP;
                rec[3] = lposSwP; rec[4] = lqp; rec[5] = ltemp;
                if (!ps->use_dense) {
                    lat_coo_push_if_int(&coo, n_int, lpos,  lpos,  &coo_ok);
                    lat_coo_push_if_int(&coo, n_int, lneg,  lneg,  &coo_ok);
                    lat_coo_push_if_int(&coo, n_int, lposP, lposP, &coo_ok);
                    lat_coo_push_if_int(&coo, n_int, lpos,  lposP, &coo_ok);
                    lat_coo_push_if_int(&coo, n_int, lneg,  lposP, &coo_ok);
                    lat_coo_push_if_int(&coo, n_int, lposP, lpos,  &coo_ok);
                    lat_coo_push_if_int(&coo, n_int, lposP, lneg,  &coo_ok);
                }
                break;
            }
            case LAT_DEV_BSIM4V5: {
                const BSIM4v5instance *h = (const BSIM4v5instance *)dref->inst;
                const BSIM4v5model *m = BSIM4v5modPtr(h);
                int ld  = lat_map_node_init(g, p, n_int, port_mark, h->BSIM4v5dNode,      &unmapped);
                int lge = lat_map_node_init(g, p, n_int, port_mark, h->BSIM4v5gNodeExt,   &unmapped);
                int ls  = lat_map_node_init(g, p, n_int, port_mark, h->BSIM4v5sNode,      &unmapped);
                int lb  = lat_map_node_init(g, p, n_int, port_mark, h->BSIM4v5bNode,      &unmapped);
                int ldp = lat_map_node_init(g, p, n_int, port_mark, h->BSIM4v5dNodePrime, &unmapped);
                int lgp = lat_map_node_init(g, p, n_int, port_mark, h->BSIM4v5gNodePrime, &unmapped);
                int lgm = (h->BSIM4v5rgateMod == 3)
                          ? lat_map_node_init(g, p, n_int, port_mark, h->BSIM4v5gNodeMid, &unmapped) : lgp;
                int lsp = lat_map_node_init(g, p, n_int, port_mark, h->BSIM4v5sNodePrime, &unmapped);
                int lbp = lat_map_node_init(g, p, n_int, port_mark, h->BSIM4v5bNodePrime, &unmapped);
                int ldb = h->BSIM4v5rbodyMod
                          ? lat_map_node_init(g, p, n_int, port_mark, h->BSIM4v5dbNode, &unmapped) : lbp;
                int lsb = h->BSIM4v5rbodyMod
                          ? lat_map_node_init(g, p, n_int, port_mark, h->BSIM4v5sbNode, &unmapped) : lbp;
                int lq  = h->BSIM4v5trnqsMod
                          ? lat_map_node_init(g, p, n_int, port_mark, h->BSIM4v5qNode, &unmapped) : 0;
                int is_std4 = (h->BSIM4v5rgateMod == 0 && !h->BSIM4v5rbodyMod &&
                               !m->BSIM4v5rdsMod && !h->BSIM4v5trnqsMod) ? 1 : 0;
                rec[0] = ld;  rec[1] = lge; rec[2] = ls;  rec[3] = lb;
                rec[4] = ldp; rec[5] = lgp; rec[6] = lgm; rec[7] = lsp;
                rec[8] = lbp; rec[9] = ldb; rec[10] = lsb; rec[11] = lq;
                rec[12] = is_std4;

                if (!ps->use_dense) {
                    int t4[4] = { ldp, lgp, lsp, lbp };
                    for (int a = 0; a < 4; a++)
                        for (int b = 0; b < 4; b++)
                            lat_coo_push_if_int(&coo, n_int, t4[a], t4[b], &coo_ok);
                    if (ld != ldp || m->BSIM4v5rdsMod) {
                        lat_coo_push_if_int(&coo, n_int, ldp, ld,  &coo_ok);
                        lat_coo_push_if_int(&coo, n_int, ld,  ldp, &coo_ok);
                        lat_coo_push_if_int(&coo, n_int, ld,  ld,  &coo_ok);
                    }
                    if (ls != lsp || m->BSIM4v5rdsMod) {
                        lat_coo_push_if_int(&coo, n_int, lsp, ls,  &coo_ok);
                        lat_coo_push_if_int(&coo, n_int, ls,  lsp, &coo_ok);
                        lat_coo_push_if_int(&coo, n_int, ls,  ls,  &coo_ok);
                    }
                    if (!is_std4) {
                        int all_t[12] = { ld, lge, ls, lb, ldp, lgp, lgm, lsp, lbp, ldb, lsb, lq };
                        for (int a = 0; a < 12; a++)
                            for (int b = 0; b < 12; b++)
                                if (all_t[a] > 0 && all_t[b] > 0)
                                    lat_coo_push_if_int(&coo, n_int, all_t[a], all_t[b], &coo_ok);
                    }
                }
                break;
            }
            case LAT_DEV_BSIM4V6: {
                const BSIM4v6instance *h = (const BSIM4v6instance *)dref->inst;
                const BSIM4v6model *m = BSIM4v6modPtr(h);
                int ld  = lat_map_node_init(g, p, n_int, port_mark, h->BSIM4v6dNode,      &unmapped);
                int lge = lat_map_node_init(g, p, n_int, port_mark, h->BSIM4v6gNodeExt,   &unmapped);
                int ls  = lat_map_node_init(g, p, n_int, port_mark, h->BSIM4v6sNode,      &unmapped);
                int lb  = lat_map_node_init(g, p, n_int, port_mark, h->BSIM4v6bNode,      &unmapped);
                int ldp = lat_map_node_init(g, p, n_int, port_mark, h->BSIM4v6dNodePrime, &unmapped);
                int lgp = lat_map_node_init(g, p, n_int, port_mark, h->BSIM4v6gNodePrime, &unmapped);
                int lgm = (h->BSIM4v6rgateMod == 3)
                          ? lat_map_node_init(g, p, n_int, port_mark, h->BSIM4v6gNodeMid, &unmapped) : lgp;
                int lsp = lat_map_node_init(g, p, n_int, port_mark, h->BSIM4v6sNodePrime, &unmapped);
                int lbp = lat_map_node_init(g, p, n_int, port_mark, h->BSIM4v6bNodePrime, &unmapped);
                int ldb = h->BSIM4v6rbodyMod
                          ? lat_map_node_init(g, p, n_int, port_mark, h->BSIM4v6dbNode, &unmapped) : lbp;
                int lsb = h->BSIM4v6rbodyMod
                          ? lat_map_node_init(g, p, n_int, port_mark, h->BSIM4v6sbNode, &unmapped) : lbp;
                int lq  = h->BSIM4v6trnqsMod
                          ? lat_map_node_init(g, p, n_int, port_mark, h->BSIM4v6qNode, &unmapped) : 0;
                int is_std4 = (h->BSIM4v6rgateMod == 0 && !h->BSIM4v6rbodyMod &&
                               !m->BSIM4v6rdsMod && !h->BSIM4v6trnqsMod) ? 1 : 0;
                rec[0] = ld;  rec[1] = lge; rec[2] = ls;  rec[3] = lb;
                rec[4] = ldp; rec[5] = lgp; rec[6] = lgm; rec[7] = lsp;
                rec[8] = lbp; rec[9] = ldb; rec[10] = lsb; rec[11] = lq;
                rec[12] = is_std4;

                if (!ps->use_dense) {
                    int t4[4] = { ldp, lgp, lsp, lbp };
                    for (int a = 0; a < 4; a++)
                        for (int b = 0; b < 4; b++)
                            lat_coo_push_if_int(&coo, n_int, t4[a], t4[b], &coo_ok);
                    if (ld != ldp || m->BSIM4v6rdsMod) {
                        lat_coo_push_if_int(&coo, n_int, ldp, ld,  &coo_ok);
                        lat_coo_push_if_int(&coo, n_int, ld,  ldp, &coo_ok);
                        lat_coo_push_if_int(&coo, n_int, ld,  ld,  &coo_ok);
                    }
                    if (ls != lsp || m->BSIM4v6rdsMod) {
                        lat_coo_push_if_int(&coo, n_int, lsp, ls,  &coo_ok);
                        lat_coo_push_if_int(&coo, n_int, ls,  lsp, &coo_ok);
                        lat_coo_push_if_int(&coo, n_int, ls,  ls,  &coo_ok);
                    }
                    if (!is_std4) {
                        int all_t[12] = { ld, lge, ls, lb, ldp, lgp, lgm, lsp, lbp, ldb, lsb, lq };
                        for (int a = 0; a < 12; a++)
                            for (int b = 0; b < 12; b++)
                                if (all_t[a] > 0 && all_t[b] > 0)
                                    lat_coo_push_if_int(&coo, n_int, all_t[a], all_t[b], &coo_ok);
                    }
                }
                break;
            }
            default:
                break;
            }
        }

        /* Reset port_mark entries for this partition */
        for (int j = 0; j < n_ports; j++) {
            int pn = part->port_nodes[j];
            if (pn > 0 && pn <= g->n_rhs)
                port_mark[pn] = -1;
        }

        if (!coo_ok)
            goto fail;

        /* If any terminal couldn't be mapped to local/port/ground, mark fallback */
        if (unmapped) {
            free(ps->stamp_map);
            ps->stamp_map = NULL;
            ps->stamp_map_len = 0;
        }

        if (ps->use_dense) {
            size_t n2 = (size_t)n_int * (size_t)n_int;
            ps->dense_A   = (double *)calloc(n2, sizeof(double));
            ps->dense_LU  = (double *)calloc(n2, sizeof(double));
            ps->dense_piv = (int *)calloc((size_t)n_int, sizeof(int));
            if (!ps->dense_A || !ps->dense_LU || !ps->dense_piv)
                goto fail;
            ps->nz = (int)n2;
            ctx->n_dense_parts++;
        } else {
#ifdef KLU
            int *Ap = NULL, *Ai = NULL;
            int nz = 0;
            if (!lat_coo_to_csc(n_int, &coo, &Ap, &Ai, &nz))
                goto fail;

            klu_defaults(&ps->klu_com);

            int shared_ok = 0;
            int tid = part->template_id;
            if (cfg->use_isomorphic_sym && tid >= 0 && tid < g->n_templates) {
                LatTemplate *tpl = &g->templates[tid];
                if (tpl->Ap == NULL) {
                    klu_symbolic *sym = klu_analyze(n_int, Ap, Ai, &ps->klu_com);
                    if (!sym) {
                        free(Ap);
                        free(Ai);
                        goto fail;
                    }
                    tpl->nz      = nz;
                    tpl->Ap      = Ap;
                    tpl->Ai      = Ai;
                    tpl->klu_sym = sym;

                    ps->nz           = nz;
                    ps->Ap           = tpl->Ap;
                    ps->Ai           = tpl->Ai;
                    ps->klu_sym      = tpl->klu_sym;
                    ps->owns_pattern = 0;
                    ps->owns_klu_sym = 0;
                    shared_ok = 1;
                } else if (tpl->nz == nz &&
                           tpl->klu_sym != NULL &&
                           memcmp(tpl->Ap, Ap, (size_t)(n_int + 1) * sizeof(int)) == 0 &&
                           memcmp(tpl->Ai, Ai, (size_t)nz * sizeof(int)) == 0)
                {
                    /* Exact CSC isomorphism verified: share read-only Ap, Ai, klu_symbolic */
                    free(Ap);
                    free(Ai);
                    ps->nz           = tpl->nz;
                    ps->Ap           = tpl->Ap;
                    ps->Ai           = tpl->Ai;
                    ps->klu_sym      = tpl->klu_sym;
                    ps->owns_pattern = 0;
                    ps->owns_klu_sym = 0;
                    ctx->n_sym_shared++;
                    shared_ok = 1;
                }
            }

            if (!shared_ok) {
                klu_symbolic *sym = klu_analyze(n_int, Ap, Ai, &ps->klu_com);
                if (!sym) {
                    free(Ap);
                    free(Ai);
                    goto fail;
                }
                ps->nz           = nz;
                ps->Ap           = Ap;
                ps->Ai           = Ai;
                ps->klu_sym      = sym;
                ps->owns_pattern = 1;
                ps->owns_klu_sym = 1;
            }

            ps->Ax = (double *)calloc((size_t)(nz > 0 ? nz : 1), sizeof(double));
            if (!ps->Ax)
                goto fail;

            /* Pass 2: precompute O(1) CSC slot offsets in stamp_map */
            if (ps->stamp_map) {
                for (int d = 0; d < n_devs; d++) {
                    int off = ps->stamp_map[d];
                    if (off < 0)
                        continue;
                    int *rec = ps->stamp_map + off;
                    switch (part->devs[d].kind) {
                    case LAT_DEV_RES:
                    case LAT_DEV_CAP: {
                        int lp = rec[0], ln = rec[1];
                        rec[2] = lat_slot_if_int(ps->Ap, ps->Ai, n_int, lp, lp);
                        rec[3] = lat_slot_if_int(ps->Ap, ps->Ai, n_int, ln, ln);
                        rec[4] = lat_slot_if_int(ps->Ap, ps->Ai, n_int, lp, ln);
                        rec[5] = lat_slot_if_int(ps->Ap, ps->Ai, n_int, ln, lp);
                        break;
                    }
                    case LAT_DEV_VSRC: {
                        int lp = rec[0], ln = rec[1], lbr = rec[2];
                        rec[3] = lat_slot_if_int(ps->Ap, ps->Ai, n_int, lp,  lbr);
                        rec[4] = lat_slot_if_int(ps->Ap, ps->Ai, n_int, ln,  lbr);
                        rec[5] = lat_slot_if_int(ps->Ap, ps->Ai, n_int, lbr, lp);
                        rec[6] = lat_slot_if_int(ps->Ap, ps->Ai, n_int, lbr, ln);
                        break;
                    }
                    case LAT_DEV_DIO: {
                        int lpos = rec[0], lneg = rec[1], lposP = rec[2];
                        rec[6]  = lat_slot_if_int(ps->Ap, ps->Ai, n_int, lpos,  lpos);
                        rec[7]  = lat_slot_if_int(ps->Ap, ps->Ai, n_int, lneg,  lneg);
                        rec[8]  = lat_slot_if_int(ps->Ap, ps->Ai, n_int, lposP, lposP);
                        rec[9]  = lat_slot_if_int(ps->Ap, ps->Ai, n_int, lpos,  lposP);
                        rec[10] = lat_slot_if_int(ps->Ap, ps->Ai, n_int, lneg,  lposP);
                        rec[11] = lat_slot_if_int(ps->Ap, ps->Ai, n_int, lposP, lpos);
                        rec[12] = lat_slot_if_int(ps->Ap, ps->Ai, n_int, lposP, lneg);
                        break;
                    }
                    case LAT_DEV_BSIM4V5:
                    case LAT_DEV_BSIM4V6: {
                        int ld = rec[0], ls = rec[2];
                        int ldp = rec[4], lgp = rec[5], lsp = rec[7], lbp = rec[8];
                        int *sl = rec + 13;
                        sl[0]  = lat_slot_if_int(ps->Ap, ps->Ai, n_int, lgp, lgp);
                        sl[1]  = lat_slot_if_int(ps->Ap, ps->Ai, n_int, lgp, ldp);
                        sl[2]  = lat_slot_if_int(ps->Ap, ps->Ai, n_int, lgp, lsp);
                        sl[3]  = lat_slot_if_int(ps->Ap, ps->Ai, n_int, lgp, lbp);
                        sl[4]  = lat_slot_if_int(ps->Ap, ps->Ai, n_int, ldp, ldp);
                        sl[5]  = lat_slot_if_int(ps->Ap, ps->Ai, n_int, ldp, lgp);
                        sl[6]  = lat_slot_if_int(ps->Ap, ps->Ai, n_int, ldp, lsp);
                        sl[7]  = lat_slot_if_int(ps->Ap, ps->Ai, n_int, ldp, lbp);
                        sl[8]  = lat_slot_if_int(ps->Ap, ps->Ai, n_int, lsp, ldp);
                        sl[9]  = lat_slot_if_int(ps->Ap, ps->Ai, n_int, lsp, lgp);
                        sl[10] = lat_slot_if_int(ps->Ap, ps->Ai, n_int, lsp, lsp);
                        sl[11] = lat_slot_if_int(ps->Ap, ps->Ai, n_int, lsp, lbp);
                        sl[12] = lat_slot_if_int(ps->Ap, ps->Ai, n_int, lbp, ldp);
                        sl[13] = lat_slot_if_int(ps->Ap, ps->Ai, n_int, lbp, lgp);
                        sl[14] = lat_slot_if_int(ps->Ap, ps->Ai, n_int, lbp, lsp);
                        sl[15] = lat_slot_if_int(ps->Ap, ps->Ai, n_int, lbp, lbp);
                        sl[16] = lat_slot_if_int(ps->Ap, ps->Ai, n_int, ldp, ld);
                        sl[17] = lat_slot_if_int(ps->Ap, ps->Ai, n_int, ld,  ldp);
                        sl[18] = lat_slot_if_int(ps->Ap, ps->Ai, n_int, ld,  ld);
                        sl[19] = lat_slot_if_int(ps->Ap, ps->Ai, n_int, lsp, ls);
                        sl[20] = lat_slot_if_int(ps->Ap, ps->Ai, n_int, ls,  lsp);
                        sl[21] = lat_slot_if_int(ps->Ap, ps->Ai, n_int, ls,  ls);
                        break;
                    }
                    default:
                        break;
                    }
                }
            }
            ctx->n_klu_parts++;
#endif /* KLU */
        }
    }

    free(coo.data);
    free(port_mark);
    ctx->init_time_s = lat_now_sec() - t0;
    return ctx;

fail:
    free(coo.data);
    free(port_mark);
    lat_subsolver_destroy(ctx);
    return NULL;
}

void
lat_subsolver_destroy(LatSubsolverCtx *ctx)
{
    if (!ctx)
        return;

    if (ctx->solvers) {
        for (int p = 0; p < ctx->n_parts; p++)
            lat_part_solver_free(&ctx->solvers[p]);
        free(ctx->solvers);
        ctx->solvers = NULL;
    }

    /* Free template-owned CSC patterns & shared klu_symbolic handles */
    if (ctx->graph && ctx->graph->templates) {
#ifdef KLU
        klu_common com;
        klu_defaults(&com);
#endif
        for (int t = 0; t < ctx->graph->n_templates; t++) {
            LatTemplate *tpl = &ctx->graph->templates[t];
            free(tpl->Ap);
            free(tpl->Ai);
            tpl->Ap = NULL;
            tpl->Ai = NULL;
            tpl->nz = 0;
#ifdef KLU
            if (tpl->klu_sym) {
                klu_free_symbolic(&tpl->klu_sym, &com);
                tpl->klu_sym = NULL;
            }
#else
            tpl->klu_sym = NULL;
#endif
        }
    }

    free(ctx);
}

/* =========================================================================
 * Sync From / Export To Global CKTcircuit & Window Snapshot/Rollback/Commit
 * ========================================================================= */

void
lat_subsolver_sync_from_ckt(LatSubsolverCtx *ctx, const CKTcircuit *ckt, double t_sync)
{
    if (!ctx || !ckt || !ctx->graph || !ctx->solvers)
        return;

    const LatPartitionGraph *g = ctx->graph;
    const double *rhsOld = ckt->CKTrhsOld;
    const double *g_s0   = ckt->CKTstate0;
    const double *g_s1   = ckt->CKTstate1;
    const double *g_s2   = ckt->CKTstate2;
    double dt_init = (ckt->CKTdelta > 0.0) ? ckt->CKTdelta
                   : ((ckt->CKTstep > 0.0) ? ckt->CKTstep : 1.0e-12);
    int is_t0 = (t_sync <= 0.0);
    double keep_tol = lat_max2(5.0 * ckt->CKTvoltTol, 1.0e-4);
    int n_parts = ctx->n_parts;

#ifdef USE_OMP
    #pragma omp parallel for schedule(static) if (n_parts >= 512)
#endif
    for (int p = 0; p < n_parts; p++) {
        const LatPartition *part = &g->parts[p];
        LatPartSolver *ps = &ctx->solvers[p];
        LatPartState  *st = &ps->state;
        int n_int = ps->n_int;

        if (n_int <= 0) {
            st->t_curr = t_sync;
            continue;
        }

        /* Incremental sync when already initialized (t_sync > 0 && wave_count > 0):
         * preserve quiet_streak, LAT_STATUS_LATENT, lu_valid, dt_next, order, and
         * waveform history for partitions whose voltages barely moved! */
        int can_incremental = (!is_t0 && st->wave_count > 0 && t_sync >= st->t_curr);
        double max_sync_dv = 0.0;
        if (can_incremental) {
            for (int i = 0; i < n_int; i++) {
                int gn = part->int_nodes[i];
                double v = (rhsOld && gn > 0 && gn <= g->n_rhs) ? rhsOld[gn] : 0.0;
                double dv = fabs(v - st->v_curr[i]);
                if (dv > max_sync_dv)
                    max_sync_dv = dv;
            }
        }

        if (can_incremental && max_sync_dv <= keep_tol) {
            /* Smooth incremental re-anchor: keep latency/LU/LTE continuity! */
            int is_latent_unchanged = (st->status == LAT_STATUS_LATENT && max_sync_dv <= 1.0e-6);

            if (!is_latent_unchanged || max_sync_dv > 0.0) {
                for (int i = 0; i < n_int; i++) {
                    int gn = part->int_nodes[i];
                    double v = (rhsOld && gn > 0 && gn <= g->n_rhs) ? rhsOld[gn] : 0.0;
                    st->v_curr[i]      = v;
                    st->v_trial[i]     = v;
                    st->v_win_start[i] = v;
                }
            } else {
                memcpy(st->v_win_start, st->v_curr, (size_t)n_int * sizeof(double));
            }

            /* Append (or overwrite head) in waveform ring buffer without wiping history */
            int head = st->wave_head;
            if (t_sync > st->wave_t[head] + 1.0e-30) {
                int nh = (head + 1) % LAT_WAVE_HIST_CAP;
                st->wave_head = nh;
                if (st->wave_count < LAT_WAVE_HIST_CAP)
                    st->wave_count++;
                st->wave_t[nh] = t_sync;
                memcpy(st->wave_v + (size_t)nh * (size_t)n_int, st->v_curr,
                       (size_t)n_int * sizeof(double));
            } else {
                st->wave_t[head] = t_sync;
                memcpy(st->wave_v + (size_t)head * (size_t)n_int, st->v_curr,
                       (size_t)n_int * sizeof(double));
            }

            st->t_curr       = t_sync;
            st->t_win_start  = t_sync;
            st->dt_win_start = (st->dt_curr > 0.0) ? st->dt_curr : dt_init;
            if (st->dt_next <= 0.0)
                st->dt_next = dt_init;
            st->order_win_start = st->order;
            ps->chord_count = 0;

            /* Skip expensive O(n_devs*31) dev_state copy for sleeping unchanged partitions */
            if (is_latent_unchanged)
                continue;

            /* Refresh only current committed slot dev_state[1] & win_start, preserving [2]/[3] */
            if (st->n_dev_states > 0 && st->dev_state_off) {
                double *ls0 = st->dev_state[0];
                double *ls1 = st->dev_state[1];
                for (int d = 0; d < part->n_devs; d++) {
                    const LatDevRef *dref = &part->devs[d];
                    int soff = st->dev_state_off[d];
                    switch (dref->kind) {
                    case LAT_DEV_CAP: {
                        const CAPinstance *h = (const CAPinstance *)dref->inst;
                        double vp = (rhsOld && h->CAPposNode > 0) ? rhsOld[h->CAPposNode] : 0.0;
                        double vn = (rhsOld && h->CAPnegNode > 0) ? rhsOld[h->CAPnegNode] : 0.0;
                        double q_now = h->CAPcapac * (vp - vn);
                        double i_now = ls1[soff + 1];
                        if (g_s0 && h->CAPqcap >= 0) {
                            double gs0_q = g_s0[h->CAPqcap];
                            if (fabs(gs0_q - q_now) <= 1.0e-3 * fabs(q_now) + 1.0e-18)
                                i_now = g_s0[h->CAPqcap + 1];
                        }
                        ls1[soff] = q_now; ls1[soff + 1] = i_now;
                        ls0[soff] = q_now; ls0[soff + 1] = i_now;
                        break;
                    }
                    case LAT_DEV_DIO: {
                        const DIOinstance *h = (const DIOinstance *)dref->inst;
                        if (g_s0 && h->DIOstate >= 0) {
                            ls1[soff+0] = g_s0[h->DIOvoltage];
                            ls1[soff+1] = g_s0[h->DIOcurrent];
                            ls1[soff+2] = g_s0[h->DIOconduct];
                            ls1[soff+3] = g_s0[h->DIOcapCharge];
                            ls1[soff+4] = g_s0[h->DIOcapCurrent];
                            memcpy(ls0 + soff, ls1 + soff, LAT_DIO_NSTATES * sizeof(double));
                        }
                        break;
                    }
                    case LAT_DEV_BSIM4V5: {
                        const BSIM4v5instance *h = (const BSIM4v5instance *)dref->inst;
                        int goff = h->BSIM4v5states;
                        if (g_s0 && goff >= 0)
                            memcpy(ls1 + soff, g_s0 + goff, BSIM4v5numStates * sizeof(double));
                        ls1[soff + BSIM4v5numStates + 0] = h->BSIM4v5von;
                        ls1[soff + BSIM4v5numStates + 1] = (h->BSIM4v5mode < 0) ? -1.0 : 1.0;
                        memcpy(ls0 + soff, ls1 + soff, LAT_B4V5_NSTATES * sizeof(double));
                        break;
                    }
                    case LAT_DEV_BSIM4V6: {
                        const BSIM4v6instance *h = (const BSIM4v6instance *)dref->inst;
                        int goff = h->BSIM4v6states;
                        if (g_s0 && goff >= 0)
                            memcpy(ls1 + soff, g_s0 + goff, BSIM4v6numStates * sizeof(double));
                        ls1[soff + BSIM4v6numStates + 0] = h->BSIM4v6von;
                        ls1[soff + BSIM4v6numStates + 1] = (h->BSIM4v6mode < 0) ? -1.0 : 1.0;
                        memcpy(ls0 + soff, ls1 + soff, LAT_B4V6_NSTATES * sizeof(double));
                        break;
                    }
                    default:
                        break;
                    }
                }
                memcpy(st->dev_state_win_start, st->dev_state[1],
                       (size_t)st->n_dev_states * sizeof(double));
            }
            continue;
        }

        /* Full sync (initial DCOP t_sync==0, or partition moved > keep_tol during global step) */
        st->t_curr  = t_sync;
        st->dt_curr = dt_init;
        st->dt_next = dt_init;
        for (int k = 0; k < LAT_LOCAL_STATES; k++) {
            double d = (k < 7 && ckt->CKTdeltaOld[k] > 0.0) ? ckt->CKTdeltaOld[k] : dt_init;
            st->dt_old[k] = d;
        }
        st->order        = is_t0 ? 1 : ((ckt->CKTorder >= 2) ? 2 : 1);
        st->quiet_streak = 0;
        ps->lu_valid     = 0;
        ps->chord_count  = 0;
        lat_invalidate_fast_cache(ps);

        for (int i = 0; i < n_int; i++) {
            int gn = part->int_nodes[i];
            double v = (rhsOld && gn > 0 && gn <= g->n_rhs) ? rhsOld[gn] : 0.0;
            st->v_prev[i]      = can_incremental ? st->v_curr[i] : v;
            st->v_curr[i]      = v;
            st->v_trial[i]     = v;
            st->v_wake_ref[i]  = v;
            st->v_win_start[i] = v;
        }

        st->t_win_start     = t_sync;
        st->dt_win_start    = dt_init;
        st->order_win_start = st->order;
        if (can_incremental && t_sync > st->wave_t[st->wave_head] + 1.0e-30) {
            int nh = (st->wave_head + 1) % LAT_WAVE_HIST_CAP;
            st->wave_head = nh;
            if (st->wave_count < LAT_WAVE_HIST_CAP)
                st->wave_count++;
            st->wave_t[nh] = t_sync;
            memcpy(st->wave_v + (size_t)nh * (size_t)n_int, st->v_curr,
                   (size_t)n_int * sizeof(double));
        } else {
            st->wave_head  = 0;
            st->wave_count = 1;
            st->wave_t[0]  = t_sync;
            memcpy(st->wave_v, st->v_curr, (size_t)n_int * sizeof(double));
        }

        /* Sync per-device state history into thread-isolated dev_state[0..3]
         * Layout: [1]=t_sync (committed), [2]=prev1, [3]=prev2, [0]=trial copy */
        if (st->n_dev_states > 0 && st->dev_state_off) {
            double *ls0 = st->dev_state[0];
            double *ls1 = st->dev_state[1];
            double *ls2 = st->dev_state[2];
            double *ls3 = st->dev_state[3];

            for (int d = 0; d < part->n_devs; d++) {
                const LatDevRef *dref = &part->devs[d];
                int soff = st->dev_state_off[d];

                switch (dref->kind) {
                case LAT_DEV_CAP: {
                    const CAPinstance *h = (const CAPinstance *)dref->inst;
                    double vp = (rhsOld && h->CAPposNode > 0) ? rhsOld[h->CAPposNode] : 0.0;
                    double vn = (rhsOld && h->CAPnegNode > 0) ? rhsOld[h->CAPnegNode] : 0.0;
                    double q_now = h->CAPcapac * (vp - vn);
                    double i_now = 0.0;
                    double q_p1  = q_now;
                    double q_p2  = q_now;
                    if (!is_t0 && g_s0 && g_s1 && h->CAPqcap >= 0) {
                        double gs0_q = g_s0[h->CAPqcap];
                        if (fabs(gs0_q - q_now) <= 1.0e-3 * fabs(q_now) + 1.0e-18) {
                            i_now = g_s0[h->CAPqcap + 1];
                            q_p1  = g_s1[h->CAPqcap];
                            q_p2  = g_s2 ? g_s2[h->CAPqcap] : q_p1;
                        }
                    }
                    ls1[soff] = q_now;  ls1[soff + 1] = i_now;
                    ls2[soff] = q_p1;   ls2[soff + 1] = i_now;
                    ls3[soff] = q_p2;   ls3[soff + 1] = i_now;
                    ls0[soff] = q_now;  ls0[soff + 1] = i_now;
                    break;
                }
                case LAT_DEV_DIO: {
                    const DIOinstance *h = (const DIOinstance *)dref->inst;
                    double vp = (rhsOld && h->DIOposPrimeNode > 0) ? rhsOld[h->DIOposPrimeNode] : 0.0;
                    double vn = (rhsOld && h->DIOnegNode > 0) ? rhsOld[h->DIOnegNode] : 0.0;
                    double vd = vp - vn;
                    double cd = 0.0, gd = ckt->CKTgmin, q0 = 0.0, i0 = 0.0;
                    double q1 = 0.0, q2 = 0.0;
                    if (g_s0 && h->DIOstate >= 0) {
                        vd = g_s0[h->DIOvoltage];
                        cd = g_s0[h->DIOcurrent];
                        gd = g_s0[h->DIOconduct];
                        q0 = g_s0[h->DIOcapCharge];
                        i0 = is_t0 ? 0.0 : g_s0[h->DIOcapCurrent];
                        q1 = (!is_t0 && g_s1) ? g_s1[h->DIOcapCharge] : q0;
                        q2 = (!is_t0 && g_s2) ? g_s2[h->DIOcapCharge] : q1;
                    }
                    ls1[soff+0] = vd; ls1[soff+1] = cd; ls1[soff+2] = gd; ls1[soff+3] = q0; ls1[soff+4] = i0;
                    ls2[soff+0] = vd; ls2[soff+1] = cd; ls2[soff+2] = gd; ls2[soff+3] = q1; ls2[soff+4] = i0;
                    ls3[soff+0] = vd; ls3[soff+1] = cd; ls3[soff+2] = gd; ls3[soff+3] = q2; ls3[soff+4] = i0;
                    memcpy(ls0 + soff, ls1 + soff, LAT_DIO_NSTATES * sizeof(double));
                    break;
                }
                case LAT_DEV_BSIM4V5: {
                    const BSIM4v5instance *h = (const BSIM4v5instance *)dref->inst;
                    int goff = h->BSIM4v5states;
                    if (g_s0 && goff >= 0) {
                        memcpy(ls1 + soff, g_s0 + goff, BSIM4v5numStates * sizeof(double));
                        if (!is_t0 && g_s1)
                            memcpy(ls2 + soff, g_s1 + goff, BSIM4v5numStates * sizeof(double));
                        else
                            memcpy(ls2 + soff, ls1 + soff, BSIM4v5numStates * sizeof(double));
                        if (!is_t0 && g_s2)
                            memcpy(ls3 + soff, g_s2 + goff, BSIM4v5numStates * sizeof(double));
                        else
                            memcpy(ls3 + soff, ls2 + soff, BSIM4v5numStates * sizeof(double));
                    } else {
                        memset(ls1 + soff, 0, BSIM4v5numStates * sizeof(double));
                        memset(ls2 + soff, 0, BSIM4v5numStates * sizeof(double));
                        memset(ls3 + soff, 0, BSIM4v5numStates * sizeof(double));
                    }
                    double von  = h->BSIM4v5von;
                    double mode = (h->BSIM4v5mode < 0) ? -1.0 : 1.0;
                    ls1[soff + BSIM4v5numStates + 0] = von;
                    ls1[soff + BSIM4v5numStates + 1] = mode;
                    ls2[soff + BSIM4v5numStates + 0] = von;
                    ls2[soff + BSIM4v5numStates + 1] = mode;
                    ls3[soff + BSIM4v5numStates + 0] = von;
                    ls3[soff + BSIM4v5numStates + 1] = mode;
                    memcpy(ls0 + soff, ls1 + soff, LAT_B4V5_NSTATES * sizeof(double));
                    break;
                }
                case LAT_DEV_BSIM4V6: {
                    const BSIM4v6instance *h = (const BSIM4v6instance *)dref->inst;
                    int goff = h->BSIM4v6states;
                    if (g_s0 && goff >= 0) {
                        memcpy(ls1 + soff, g_s0 + goff, BSIM4v6numStates * sizeof(double));
                        if (!is_t0 && g_s1)
                            memcpy(ls2 + soff, g_s1 + goff, BSIM4v6numStates * sizeof(double));
                        else
                            memcpy(ls2 + soff, ls1 + soff, BSIM4v6numStates * sizeof(double));
                        if (!is_t0 && g_s2)
                            memcpy(ls3 + soff, g_s2 + goff, BSIM4v6numStates * sizeof(double));
                        else
                            memcpy(ls3 + soff, ls2 + soff, BSIM4v6numStates * sizeof(double));
                    } else {
                        memset(ls1 + soff, 0, BSIM4v6numStates * sizeof(double));
                        memset(ls2 + soff, 0, BSIM4v6numStates * sizeof(double));
                        memset(ls3 + soff, 0, BSIM4v6numStates * sizeof(double));
                    }
                    double von  = h->BSIM4v6von;
                    double mode = (h->BSIM4v6mode < 0) ? -1.0 : 1.0;
                    ls1[soff + BSIM4v6numStates + 0] = von;
                    ls1[soff + BSIM4v6numStates + 1] = mode;
                    ls2[soff + BSIM4v6numStates + 0] = von;
                    ls2[soff + BSIM4v6numStates + 1] = mode;
                    ls3[soff + BSIM4v6numStates + 0] = von;
                    ls3[soff + BSIM4v6numStates + 1] = mode;
                    memcpy(ls0 + soff, ls1 + soff, LAT_B4V6_NSTATES * sizeof(double));
                    break;
                }
                default:
                    break;
                }
            }
            memcpy(st->dev_state_win_start, st->dev_state[1],
                   (size_t)st->n_dev_states * sizeof(double));
        }
    }
}

void
lat_subsolver_export_to_ckt(const LatSubsolverCtx *ctx, CKTcircuit *ckt, double t_target)
{
    if (!ctx || !ckt || !ctx->graph || !ctx->solvers)
        return;

    const LatPartitionGraph *g = ctx->graph;
    double *rhsOld = ckt->CKTrhsOld;
    double *rhs    = ckt->CKTrhs;
    double *g_s0   = ckt->CKTstate0;
    int n_parts    = ctx->n_parts;

#ifdef USE_OMP
    #pragma omp parallel for schedule(static) if (n_parts >= 512)
#endif
    for (int p = 0; p < n_parts; p++) {
        const LatPartition *part = &g->parts[p];
        const LatPartSolver *ps  = &ctx->solvers[p];
        const LatPartState  *st  = &ps->state;
        int n_int = ps->n_int;

        if (n_int <= 0)
            continue;

        int exact_time = (fabs(t_target - st->t_curr) <= 1.0e-30);
        for (int i = 0; i < n_int; i++) {
            int gn = part->int_nodes[i];
            if (gn <= 0 || gn > g->n_rhs)
                continue;
            double v;
            if (exact_time || st->status == LAT_STATUS_LATENT)
                v = st->v_curr[i];
            else
                lat_part_interp_node(ps, i, t_target, &v);
            if (rhsOld) rhsOld[gn] = v;
            if (rhs)    rhs[gn]    = v;
        }

        /* Skip device state export for completely latent partitions that did not step */
        if (st->status == LAT_STATUS_LATENT && st->t_curr <= st->t_win_start)
            continue;

        /* Export committed device states back to global CKTstate0 for warm sync */
        if (g_s0 && st->n_dev_states > 0 && st->dev_state[1] && st->dev_state_off) {
            const double *ls1 = st->dev_state[1];
            for (int d = 0; d < part->n_devs; d++) {
                const LatDevRef *dref = &part->devs[d];
                if ((dref->flags & LAT_DEV_FLAG_BOUNDARY) && !(dref->flags & LAT_DEV_FLAG_PRIMARY))
                    continue;
                int soff = st->dev_state_off[d];
                switch (dref->kind) {
                case LAT_DEV_CAP: {
                    const CAPinstance *h = (const CAPinstance *)dref->inst;
                    if (h->CAPqcap >= 0) {
                        g_s0[h->CAPqcap]     = ls1[soff];
                        g_s0[h->CAPqcap + 1] = ls1[soff + 1];
                    }
                    break;
                }
                case LAT_DEV_DIO: {
                    const DIOinstance *h = (const DIOinstance *)dref->inst;
                    if (h->DIOstate >= 0) {
                        g_s0[h->DIOvoltage]    = ls1[soff + 0];
                        g_s0[h->DIOcurrent]    = ls1[soff + 1];
                        g_s0[h->DIOconduct]    = ls1[soff + 2];
                        g_s0[h->DIOcapCharge]  = ls1[soff + 3];
                        g_s0[h->DIOcapCurrent] = ls1[soff + 4];
                    }
                    break;
                }
                case LAT_DEV_BSIM4V5: {
                    BSIM4v5instance *h = (BSIM4v5instance *)dref->inst;
                    if (h->BSIM4v5states >= 0) {
                        memcpy(g_s0 + h->BSIM4v5states, ls1 + soff,
                               BSIM4v5numStates * sizeof(double));
                    }
                    h->BSIM4v5von  = ls1[soff + BSIM4v5numStates + 0];
                    h->BSIM4v5mode = (ls1[soff + BSIM4v5numStates + 1] < 0.0) ? -1 : 1;
                    break;
                }
                case LAT_DEV_BSIM4V6: {
                    BSIM4v6instance *h = (BSIM4v6instance *)dref->inst;
                    if (h->BSIM4v6states >= 0) {
                        memcpy(g_s0 + h->BSIM4v6states, ls1 + soff,
                               BSIM4v6numStates * sizeof(double));
                    }
                    h->BSIM4v6von  = ls1[soff + BSIM4v6numStates + 0];
                    h->BSIM4v6mode = (ls1[soff + BSIM4v6numStates + 1] < 0.0) ? -1 : 1;
                    break;
                }
                default:
                    break;
                }
            }
        }
    }
}

void
lat_part_save_window_snapshot(LatPartSolver *ps)
{
    if (!ps)
        return;
    LatPartState *st = &ps->state;
    st->t_win_start     = st->t_curr;
    st->dt_win_start    = st->dt_curr;
    st->order_win_start = st->order;
    if (ps->n_int > 0 && st->v_win_start && st->v_curr)
        memcpy(st->v_win_start, st->v_curr, (size_t)ps->n_int * sizeof(double));
    if (st->n_dev_states > 0 && st->dev_state_win_start && st->dev_state[1])
        memcpy(st->dev_state_win_start, st->dev_state[1],
               (size_t)st->n_dev_states * sizeof(double));
}

void
lat_part_rollback_window(LatPartSolver *ps)
{
    if (!ps)
        return;
    LatPartState *st = &ps->state;
    st->t_curr       = st->t_win_start;
    st->dt_curr      = st->dt_win_start;
    st->dt_next      = st->dt_win_start;
    st->order        = 1;
    st->quiet_streak = 0;

    if (ps->n_int > 0 && st->v_win_start) {
        size_t nb = (size_t)ps->n_int * sizeof(double);
        memcpy(st->v_curr,     st->v_win_start, nb);
        memcpy(st->v_prev,     st->v_win_start, nb);
        memcpy(st->v_trial,    st->v_win_start, nb);
        memcpy(st->v_wake_ref, st->v_win_start, nb);
        st->wave_head  = 0;
        st->wave_count = 1;
        st->wave_t[0]  = st->t_curr;
        memcpy(st->wave_v, st->v_curr, nb);
    }

    if (st->n_dev_states > 0 && st->dev_state_win_start) {
        size_t sb = (size_t)st->n_dev_states * sizeof(double);
        for (int k = 0; k < LAT_LOCAL_STATES; k++)
            memcpy(st->dev_state[k], st->dev_state_win_start, sb);
    }

    ps->lu_valid    = 0;
    ps->chord_count = 0;
    lat_invalidate_fast_cache(ps);
}

void
lat_part_commit_step(LatPartSolver *ps, double t_new, double dt_used, double dt_next)
{
    if (!ps)
        return;
    LatPartState *st = &ps->state;
    int n_int = ps->n_int;

    /* Rotate local device state history pointers O(1): [3]<-[2]<-[1]<-[0] */
    if (st->n_dev_states > 0 && st->dev_state[0]) {
        double *recycled = st->dev_state[LAT_LOCAL_STATES - 1];
        for (int k = LAT_LOCAL_STATES - 1; k > 0; k--)
            st->dev_state[k] = st->dev_state[k - 1];
        st->dev_state[0] = recycled;
    }

    for (int k = LAT_LOCAL_STATES - 1; k > 0; k--)
        st->dt_old[k] = st->dt_old[k - 1];
    st->dt_old[0] = dt_used;

    if (n_int > 0) {
        size_t nb = (size_t)n_int * sizeof(double);
        memcpy(st->v_prev, st->v_curr, nb);
        memcpy(st->v_curr, st->v_trial, nb);

        int nh = (st->wave_head + 1) % LAT_WAVE_HIST_CAP;
        st->wave_head = nh;
        if (st->wave_count < LAT_WAVE_HIST_CAP)
            st->wave_count++;
        st->wave_t[nh] = t_new;
        memcpy(st->wave_v + (size_t)nh * (size_t)n_int, st->v_curr, nb);
    }

    st->t_curr  = t_new;
    st->dt_curr = dt_used;
    st->dt_next = dt_next;

    if (st->order < 2 && st->wave_count >= 2 && dt_used > 0.0)
        st->order = 2;

    ps->stat_steps_accepted++;
}

void
lat_part_interp_node(const LatPartSolver *ps, int local_idx, double t_query, double *v_out)
{
    if (!v_out)
        return;
    if (!ps || local_idx < 0 || local_idx >= ps->n_int) {
        *v_out = 0.0;
        return;
    }

    const LatPartState *st = &ps->state;
    int n_int = ps->n_int;
    int cnt = st->wave_count;
    if (cnt <= 0 || !st->wave_v) {
        *v_out = st->v_curr ? st->v_curr[local_idx] : 0.0;
        return;
    }

    int head = st->wave_head;
    double t0 = st->wave_t[head];
    double v0 = st->wave_v[(size_t)head * (size_t)n_int + (size_t)local_idx];

    if (cnt == 1 || fabs(t_query - t0) <= 1.0e-30) {
        *v_out = v0;
        return;
    }

    if (t_query > t0) {
        /* If upstream partition is latent, its voltage is constant */
        if (st->status == LAT_STATUS_LATENT) {
            *v_out = v0;
            return;
        }
        int prev = (head + LAT_WAVE_HIST_CAP - 1) % LAT_WAVE_HIST_CAP;
        double t1 = st->wave_t[prev];
        double dt01 = t0 - t1;
        if (dt01 > 0.0) {
            double v1 = st->wave_v[(size_t)prev * (size_t)n_int + (size_t)local_idx];
            double alpha = (t_query - t0) / dt01;
            if (alpha > 1.0)
                alpha = 1.0;
            *v_out = v0 + alpha * (v0 - v1);
        } else {
            *v_out = v0;
        }
        return;
    }

    /* Walk backwards from newest sample to find bracketing interval [t_lo, t_hi] */
    int hi_idx = head;
    double t_hi = t0;
    double v_hi = v0;
    for (int step = 1; step < cnt; step++) {
        int lo_idx = (head + LAT_WAVE_HIST_CAP - step) % LAT_WAVE_HIST_CAP;
        double t_lo = st->wave_t[lo_idx];
        double v_lo = st->wave_v[(size_t)lo_idx * (size_t)n_int + (size_t)local_idx];
        if (t_query >= t_lo || step == cnt - 1) {
            double span = t_hi - t_lo;
            if (t_query <= t_lo || span <= 0.0) {
                *v_out = v_lo;
                return;
            }
            /* Linear interpolation */
            double frac = (t_query - t_lo) / span;
            double v_lin = v_lo + frac * (v_hi - v_lo);

            /* Monotone-clamped quadratic Lagrange refinement when a 3rd point exists */
            if (step + 1 < cnt) {
                int p2_idx = (head + LAT_WAVE_HIST_CAP - (step + 1)) % LAT_WAVE_HIST_CAP;
                double t2 = st->wave_t[p2_idx];
                double d12 = t_lo - t2;
                if (d12 > 0.0 && d12 >= 0.2 * span && d12 <= 5.0 * span) {
                    double v2 = st->wave_v[(size_t)p2_idx * (size_t)n_int + (size_t)local_idx];
                    double d02 = t_hi - t2;
                    double L_hi = ((t_query - t_lo) * (t_query - t2)) / (span * d02);
                    double L_lo = ((t_query - t_hi) * (t_query - t2)) / ((-span) * d12);
                    double L_2  = ((t_query - t_hi) * (t_query - t_lo)) / ((-d02) * (-d12));
                    double v_q  = L_hi * v_hi + L_lo * v_lo + L_2 * v2;
                    double vlo_b = lat_min2(v_lo, v_hi);
                    double vhi_b = lat_max2(v_lo, v_hi);
                    double pad = 0.25 * (vhi_b - vlo_b);
                    if (v_q >= vlo_b - pad && v_q <= vhi_b + pad) {
                        *v_out = v_q;
                        return;
                    }
                }
            }
            *v_out = v_lin;
            return;
        }
        hi_idx = lo_idx;
        t_hi = t_lo;
        v_hi = v_lo;
        (void)hi_idx;
    }

    *v_out = v_hi;
}

/* =========================================================================
 * Partition-Scoped Device Evaluation Driver
 * ========================================================================= */

static int
lat_eval_partition(const CKTcircuit *ckt, CKTcircuit *local_ckt,
                   const LatPartition *part, LatPartSolver *ps,
                   LatPartFastCache *fc,
                   const LatStampTarget *st, double t_target,
                   int method, int ord, const double ag[4],
                   double diag_reg)
{
    int n_int = ps->n_int;
    LatPartState *pstate = &ps->state;
    double *s0 = pstate->dev_state[0];
    const double *s1 = pstate->dev_state[1];
    const double *s2 = pstate->dev_state[2];

    memset(ps->rhs, 0, (size_t)n_int * sizeof(double));
    if (!st->rhs_only) {
        if (ps->use_dense)
            memset(ps->dense_A, 0, (size_t)n_int * (size_t)n_int * sizeof(double));
        else
            memset(ps->Ax, 0, (size_t)ps->nz * sizeof(double));
    }

    /* Optional diagonal gmin / regularization (skipping VSRC branch rows) */
    double dg = ckt->CKTdiagGmin + diag_reg;
    if (dg > 0.0) {
        for (int i = 0; i < n_int; i++) {
            int lnode = i + 1;
            int is_br = 0;
            if (part->n_vsrc > 0 && ps->stamp_map) {
                for (int d = 0; d < part->n_devs; d++) {
                    if (part->devs[d].kind == LAT_DEV_VSRC) {
                        const int *rec = ps->stamp_map + ps->stamp_map[d];
                        if (rec[2] == lnode) { is_br = 1; break; }
                    }
                }
            }
            if (!is_br)
                lat_stamp_mat_gen(st, lnode, lnode, dg);
        }
    }

    local_ckt->CKTnoncon = 0;
    int noncon = 0;

    for (int d = 0; d < part->n_devs; d++) {
        const LatDevRef *dref = &part->devs[d];
        int map_off = ps->stamp_map ? ps->stamp_map[d] : -1;
        if (map_off < 0)
            return -1; /* unsupported or unmapped device => global fallback */
        const int *rec = ps->stamp_map + map_off;
        int soff = pstate->dev_state_off ? pstate->dev_state_off[d] : 0;

        switch (dref->kind) {
        case LAT_DEV_RES:
            lat_stamp_res((const RESinstance *)dref->inst, rec, st);
            break;

        case LAT_DEV_CAP:
            lat_stamp_cap((const CAPinstance *)dref->inst, rec, st,
                          method, ord, ag, s0, s1, s2, soff);
            break;

        case LAT_DEV_VSRC:
            lat_stamp_vsrc(ckt, dref, rec, st, t_target);
            break;

        case LAT_DEV_ISRC:
            lat_stamp_isrc(ckt, dref, rec, st, t_target);
            break;

        case LAT_DEV_DIO:
            if (!lat_stamp_dio(ckt, (const DIOmodel *)dref->model,
                               (const DIOinstance *)dref->inst, rec, st,
                               method, ord, ag, s0, s1, s2, soff, &noncon))
            {
                return -1;
            }
            break;

        case LAT_DEV_BSIM4V5:
#ifdef USE_OMP
            {
                LatMosStampCache *mc = (fc && fc->dev_to_mos && fc->dev_to_mos[d] >= 0)
                                       ? &fc->mos[fc->dev_to_mos[d]] : NULL;
                if (!lat_stamp_bsim4v5(local_ckt, (const BSIM4v5instance *)dref->inst,
                                       mc, rec, st, t_target, ord, ag[0], ckt->CKTvoltTol,
                                       s0, s1, s2, soff))
                {
                    return -1;
                }
            }
            break;
#else
            return -1;
#endif

        case LAT_DEV_BSIM4V6:
#ifdef USE_OMP
            {
                LatMosStampCache *mc = (fc && fc->dev_to_mos && fc->dev_to_mos[d] >= 0)
                                       ? &fc->mos[fc->dev_to_mos[d]] : NULL;
                if (!lat_stamp_bsim4v6(local_ckt, (const BSIM4v6instance *)dref->inst,
                                       mc, rec, st, t_target, ord, ag[0], ckt->CKTvoltTol,
                                       s0, s1, s2, soff))
                {
                    return -1;
                }
            }
            break;
#else
            return -1;
#endif

        default:
            return -1;
        }
    }

    local_ckt->CKTnoncon += noncon;
    return 0;
}

/* =========================================================================
 * Local Linear Solve Helper (Dense or KLU)
 * ========================================================================= */

static int
lat_linear_factor_and_solve(LatPartSolver *ps, int need_lu, double ag0,
                            double gmin, double *sol_out)
{
    int n_int = ps->n_int;

    if (ps->use_dense) {
        if (need_lu || !ps->lu_valid) {
            if (!lat_dense_lu_factor(n_int, ps->dense_A, ps->dense_LU, ps->dense_piv))
                return 0;
            ps->stat_lu_factors++;
            ps->lu_valid    = 1;
            ps->lu_ag0      = ag0;
            ps->lu_gmin     = gmin;
            ps->chord_count = 0;
        } else {
            ps->stat_chord_reuses++;
            ps->chord_count++;
        }
        lat_dense_lu_solve(n_int, ps->dense_LU, ps->dense_piv, ps->rhs, sol_out);
        return 1;
    }

#ifdef KLU
    if (!ps->klu_sym)
        return 0;

    if (need_lu || !ps->lu_valid || !ps->klu_num) {
        int refactored = 0;
        if (ps->klu_num != NULL) {
            int ok = klu_refactor(ps->Ap, ps->Ai, ps->Ax,
                                  ps->klu_sym, ps->klu_num, &ps->klu_com);
            if (ok && ps->klu_com.status == KLU_OK && ps->klu_num->lu_finite) {
                refactored = 1;
                ps->stat_lu_refactors++;
            } else {
                klu_free_numeric(&ps->klu_num, &ps->klu_com);
                ps->klu_num = NULL;
            }
        }
        if (!refactored) {
            ps->klu_num = klu_factor(ps->Ap, ps->Ai, ps->Ax,
                                     ps->klu_sym, &ps->klu_com);
            if (!ps->klu_num || ps->klu_com.status != KLU_OK || !ps->klu_num->lu_finite) {
                if (ps->klu_num) {
                    klu_free_numeric(&ps->klu_num, &ps->klu_com);
                    ps->klu_num = NULL;
                }
                ps->lu_valid = 0;
                return 0;
            }
            ps->stat_lu_factors++;
        }
        ps->lu_valid    = 1;
        ps->lu_ag0      = ag0;
        ps->lu_gmin     = gmin;
        ps->chord_count = 0;
    } else {
        ps->stat_chord_reuses++;
        ps->chord_count++;
    }

    memcpy(sol_out, ps->rhs, (size_t)n_int * sizeof(double));
    int sret = klu_solve(ps->klu_sym, ps->klu_num, n_int, 1, sol_out, &ps->klu_com);
    if (!sret || ps->klu_com.status != KLU_OK)
        return 0;
    return 1;
#else
    (void)need_lu; (void)ag0; (void)gmin; (void)sol_out;
    return 0;
#endif
}

/* =========================================================================
 * Local Step Solver (OpenMP Thread-Safe!)
 * ========================================================================= */

LatStepResult
lat_part_step(const CKTcircuit *ckt,
              const LatConfig *cfg,
              const LatPartitionGraph *g,
              LatPartSolver *ps,
              double t_target,
              double dt,
              const double *port_voltages,
              LatStepOut *out)
{
    if (!out)
        return LAT_STEP_ERROR;
    memset(out, 0, sizeof(*out));
    out->status = LAT_STEP_ERROR;

    if (!ckt || !cfg || !g || !ps || dt <= 0.0 || !isfinite(dt))
        return LAT_STEP_ERROR;

    int pid = ps->part_id;
    if (pid < 0 || pid >= g->n_parts)
        return LAT_STEP_ERROR;

    const LatPartition *part = &g->parts[pid];
    LatPartState *pstate = &ps->state;
    int n_int   = ps->n_int;
    int n_ports = ps->n_ports;

    if (n_int <= 0) {
        out->status   = LAT_STEP_OK;
        out->dt_next  = dt * 2.0;
        out->is_quiet = 1;
        return LAT_STEP_OK;
    }

    /* Fallback cleanly if partition had unmapped devices or unsupported types */
    if (part->n_devs > 0 && !ps->stamp_map) {
        out->status = LAT_STEP_FALLBACK_GLOBAL;
        return LAT_STEP_FALLBACK_GLOBAL;
    }
#ifndef USE_OMP
    if (part->n_mos > 0) {
        out->status = LAT_STEP_FALLBACK_GLOBAL;
        return LAT_STEP_FALLBACK_GLOBAL;
    }
#endif

    /* Allocate local voltage vector v_loc[0 .. n_int + n_ports] on stack when small */
    int vloc_len = 1 + n_int + n_ports;
    double v_loc_stack[LAT_STACK_VLOC_CAP];
    double *v_loc = (vloc_len <= LAT_STACK_VLOC_CAP)
                    ? v_loc_stack
                    : (double *)malloc((size_t)vloc_len * sizeof(double));
    if (!v_loc)
        return LAT_STEP_ERROR;

    v_loc[0] = 0.0;
    if (n_ports > 0) {
        if (port_voltages) {
            if (port_voltages != ps->port_v)
                memcpy(ps->port_v, port_voltages, (size_t)n_ports * sizeof(double));
            memcpy(v_loc + 1 + n_int, port_voltages, (size_t)n_ports * sizeof(double));
        } else {
            for (int j = 0; j < n_ports; j++) {
                int gn = part->port_nodes[j];
                double pv = (ckt->CKTrhsOld && gn > 0 && gn <= g->n_rhs) ? ckt->CKTrhsOld[gn] : 0.0;
                ps->port_v[j] = pv;
                v_loc[1 + n_int + j] = pv;
            }
        }
    }

    /* Warm-start initial guess for internal nodes */
    if (pstate->wave_count >= 2 && pstate->dt_curr > 0.0) {
        double alpha = lat_min2(dt / pstate->dt_curr, 1.0);
        for (int i = 0; i < n_int; i++) {
            double dv = pstate->v_curr[i] - pstate->v_prev[i];
            double pred = (fabs(dv) < 0.25) ? (pstate->v_curr[i] + alpha * dv) : pstate->v_curr[i];
            pstate->v_trial[i] = pred;
            v_loc[1 + i] = pred;
        }
    } else {
        for (int i = 0; i < n_int; i++) {
            pstate->v_trial[i] = pstate->v_curr[i];
            v_loc[1 + i] = pstate->v_curr[i];
        }
    }

    /* Initialize trial device state s0 from committed s1 */
    if (pstate->n_dev_states > 0) {
        memcpy(pstate->dev_state[0], pstate->dev_state[1],
               (size_t)pstate->n_dev_states * sizeof(double));
    }

    /* Compute local integration method, order, and coefficients */
    int method = (ckt->CKTintegrateMethod == TRAPEZOIDAL) ? TRAPEZOIDAL : GEAR;
    int ord = pstate->order;
    if (ord < 1 || pstate->wave_count < 2 || pstate->dt_old[0] <= 0.0)
        ord = 1;
    else if (ord > 2)
        ord = 2;

    double ag[4];
    lat_compute_ag(method, ord, dt, pstate->dt_old, ckt->CKTxmu, ag);

    /* Stack-local CKTcircuit view (zero mutation of shared global ckt) */
    CKTcircuit local_ckt = *ckt;
    local_ckt.CKTtime            = t_target;
    local_ckt.CKTdelta           = dt;
    local_ckt.CKTdeltaOld[0]     = dt;
    local_ckt.CKTdeltaOld[1]     = (pstate->dt_old[0] > 0.0) ? pstate->dt_old[0] : dt;
    local_ckt.CKTdeltaOld[2]     = (pstate->dt_old[1] > 0.0) ? pstate->dt_old[1] : dt;
    local_ckt.CKTdeltaOld[3]     = (pstate->dt_old[2] > 0.0) ? pstate->dt_old[2] : dt;
    local_ckt.CKTorder           = ord;
    local_ckt.CKTintegrateMethod = method;
    local_ckt.CKTag[0]           = ag[0];
    local_ckt.CKTag[1]           = ag[1];
    local_ckt.CKTag[2]           = ag[2];
    local_ckt.CKTag[3]           = ag[3];
    local_ckt.CKTrhsOld          = v_loc;
    local_ckt.CKTstate0          = pstate->dev_state[0];
    local_ckt.CKTstate1          = pstate->dev_state[1];
    local_ckt.CKTstate2          = pstate->dev_state[2];
    local_ckt.CKTstate3          = pstate->dev_state[3];
    local_ckt.CKTstates[0]       = pstate->dev_state[0];
    local_ckt.CKTstates[1]       = pstate->dev_state[1];
    local_ckt.CKTstates[2]       = pstate->dev_state[2];
    local_ckt.CKTstates[3]       = pstate->dev_state[3];
    local_ckt.CKTmode            = MODETRAN | MODEINITFLOAT;
    local_ckt.CKTbypass          = 0;
#if NGSPICE_OPT_GENERAL
    local_ckt.CKTtaPredActive    = 0;
#endif
    local_ckt.CKTnoncon          = 0;

    int max_iter = (cfg->max_local_iter > 0) ? cfg->max_local_iter : 20;
    double reltol = ckt->CKTreltol;
    double vntol  = ckt->CKTvoltTol;
    double abstol = ckt->CKTabstol;

    LatStampTarget st;
    st.n_int     = n_int;
    st.use_dense = ps->use_dense;
    st.rhs_only  = 0;
    st.Ap        = ps->Ap;
    st.Ai        = ps->Ai;
    st.Ax        = ps->Ax;
    st.dense_A   = ps->dense_A;
    st.rhs       = ps->rhs;
    st.v_loc     = v_loc;

    int converged = 0;
    int iters_done = 0;
    int step_chords = 0;
    double prev_max_dv = DBL_MAX;
    double last_max_res = 0.0;
    double diag_reg = 0.0;
    int is_linear_part = (part->n_mos == 0 && part->n_dio == 0) ? 1 : 0;

    /* Lazily initialize pre-remapped BSIM4 instances & stamp cache once per active partition */
    LatPartFastCache *fc = (part->n_mos > 0) ? lat_ensure_fast_cache(ps, part) : NULL;

    /* Decide whether iter 0 can try Chord reuse of previous step's LU */
    int exact_ag0 = (ps->lu_valid && ps->lu_ag0 > 0.0 &&
                     fabs(ag[0] - ps->lu_ag0) <= 1.0e-12 * ps->lu_ag0 &&
                     ps->lu_gmin == ckt->CKTgmin);
    int can_chord_init = (cfg->use_chord && ps->lu_valid &&
                          ps->lu_ag0 > 0.0 &&
                          ps->lu_gmin == ckt->CKTgmin &&
                          ((is_linear_part && exact_ag0) ||
                           (ps->chord_count < LAT_MAX_CHORD_CROSS_STEP &&
                            fabs(ag[0] - ps->lu_ag0) <= 0.35 * ps->lu_ag0)));

    int next_use_chord = can_chord_init;

    for (int iter = 0; iter < max_iter; iter++) {
        iters_done = iter + 1;
        ps->stat_newton_iters++;

        int do_chord = (next_use_chord && ps->lu_valid &&
                        step_chords < LAT_MAX_CHORD_PER_STEP &&
                        (is_linear_part ? exact_ag0 : (ps->chord_count < LAT_MAX_CHORD_CROSS_STEP)));
        st.rhs_only = do_chord ? 1 : 0;

        int eval_rc = lat_eval_partition(ckt, &local_ckt, part, ps, fc, &st,
                                         t_target, method, ord, ag, diag_reg);
        if (eval_rc < 0) {
            if (v_loc != v_loc_stack) free(v_loc);
            out->status = LAT_STEP_FALLBACK_GLOBAL;
            return LAT_STEP_FALLBACK_GLOBAL;
        }

        if (do_chord) {
            step_chords++;
            double rmax = 0.0;
            for (int i = 0; i < n_int; i++) {
                double a = fabs(ps->rhs[i]);
                if (a > rmax) rmax = a;
            }
            last_max_res = rmax;
        }

        int solved = lat_linear_factor_and_solve(ps, !do_chord, ag[0],
                                                 ckt->CKTgmin, ps->rhs_work);
        if (!solved) {
            if (do_chord) {
                /* Retry this iteration with fresh Jacobian + LU */
                ps->lu_valid = 0;
                next_use_chord = 0;
                continue;
            }
            if (diag_reg == 0.0) {
                /* Tiny diagonal regularization retry for structurally singular/floating node */
                diag_reg = lat_max2(ckt->CKTgmin, 1.0e-12);
                ps->lu_valid = 0;
                next_use_chord = 0;
                continue;
            }
            ps->stat_steps_rejected++;
            if (v_loc != v_loc_stack) free(v_loc);
            out->status       = LAT_STEP_RETRY_SMALLER_DT;
            out->dt_next      = lat_max2(dt * 0.25, ckt->CKTdelmin);
            out->newton_iters = iters_done;
            return LAT_STEP_RETRY_SMALLER_DT;
        }

        /* Extract new iterate & check convergence */
        int all_ok = 1;
        int finite_ok = 1;
        double max_dv = 0.0;

        for (int i = 0; i < n_int; i++) {
            double v_old = v_loc[1 + i];
            double v_new = do_chord ? (v_old + ps->rhs_work[i]) : ps->rhs_work[i];
            if (!isfinite(v_new)) {
                finite_ok = 0;
                break;
            }
            double dv = fabs(v_new - v_old);
            if (dv > max_dv)
                max_dv = dv;
            double atol = vntol;
            if (part->n_vsrc > 0 && ps->stamp_map) {
                int lnode = i + 1;
                for (int d = 0; d < part->n_devs; d++) {
                    if (part->devs[d].kind == LAT_DEV_VSRC) {
                        const int *rec = ps->stamp_map + ps->stamp_map[d];
                        if (rec[2] == lnode) { atol = abstol; break; }
                    }
                }
            }
            double tol = reltol * lat_max2(fabs(v_new), fabs(v_old)) + atol;
            if (dv > tol)
                all_ok = 0;
            v_loc[1 + i] = v_new;
            pstate->v_trial[i] = v_new;
        }

        if (!finite_ok) {
            ps->lu_valid = 0;
            ps->stat_steps_rejected++;
            if (v_loc != v_loc_stack) free(v_loc);
            out->status       = LAT_STEP_RETRY_SMALLER_DT;
            out->dt_next      = lat_max2(dt * 0.25, ckt->CKTdelmin);
            out->newton_iters = iters_done;
            return LAT_STEP_RETRY_SMALLER_DT;
        }

        /* Linear-only partitions (R/C/VSRC/ISRC) are exact after 1 solve with exact matrix */
        if (is_linear_part && (!do_chord || exact_ag0)) {
            if (part->n_cap > 0) {
                /* Update s0 cap charges/currents at the exact solved voltages */
                for (int d = 0; d < part->n_devs; d++) {
                    if (part->devs[d].kind != LAT_DEV_CAP)
                        continue;
                    const CAPinstance *ch = (const CAPinstance *)part->devs[d].inst;
                    const int *rec = ps->stamp_map + ps->stamp_map[d];
                    int soff = pstate->dev_state_off[d];
                    double q0 = ch->CAPcapac * (v_loc[rec[0]] - v_loc[rec[1]]);
                    double geq_t, ceq_t;
                    double ccap = lat_integrate_charge(method, ord, ag, q0,
                                                       pstate->dev_state[1][soff],
                                                       pstate->dev_state[2][soff],
                                                       pstate->dev_state[1][soff + 1],
                                                       ch->CAPcapac, &geq_t, &ceq_t);
                    pstate->dev_state[0][soff]     = q0;
                    pstate->dev_state[0][soff + 1] = ccap;
                }
            }
            last_max_res = 0.0;
            converged = 1;
            break;
        }

        /* For full Newton, estimate KCL residual proxy from max_dv if not computed */
        if (!do_chord)
            last_max_res = max_dv;

        if (all_ok && local_ckt.CKTnoncon == 0) {
            /* If converged on iter 0 via chord with nontrivial step, verify one more iter */
            if (iter == 0 && do_chord && max_dv > 0.1 * vntol) {
                prev_max_dv = max_dv;
                next_use_chord = (max_dv < 0.05) ? 1 : 0;
                continue;
            }
            converged = 1;
            break;
        }

        /* Decide Chord vs Full LU for next iteration (Shamanskii criterion) */
        if (cfg->use_chord && local_ckt.CKTnoncon == 0 && max_dv < 0.05) {
            if (!do_chord) {
                next_use_chord = 1;
            } else if (max_dv < 0.5 * prev_max_dv &&
                       step_chords < LAT_MAX_CHORD_PER_STEP &&
                       ps->chord_count < LAT_MAX_CHORD_CROSS_STEP) {
                next_use_chord = 1;
            } else {
                next_use_chord = 0;
            }
        } else {
            next_use_chord = 0;
        }
        prev_max_dv = max_dv;
    }

    if (v_loc != v_loc_stack)
        free(v_loc);

    if (!converged) {
        ps->lu_valid = 0;
        ps->stat_steps_rejected++;
        out->status       = LAT_STEP_RETRY_SMALLER_DT;
        out->dt_next      = lat_max2(dt * 0.25, ckt->CKTdelmin);
        out->newton_iters = iters_done;
        return LAT_STEP_RETRY_SMALLER_DT;
    }

    /* Local LTE timestep estimation across all charge-storing devices in P_k */
    double dt_lte = dt * 2.0;
    double max_cap_i = 0.0;
    int have_lte_hist = (pstate->wave_count >= ord + 1 && pstate->n_dev_states > 0);

    if (have_lte_hist) {
        const double *s0 = pstate->dev_state[0];
        const double *s1 = pstate->dev_state[1];
        const double *s2 = pstate->dev_state[2];
        const double *s3 = pstate->dev_state[3];
        double chgtol = ckt->CKTchgtol;
        double trtol  = ckt->CKTtrtol;

        for (int d = 0; d < part->n_devs; d++) {
            const LatDevRef *dref = &part->devs[d];
            int soff = pstate->dev_state_off[d];

            switch (dref->kind) {
            case LAT_DEV_CAP:
                lat_terr_charge(soff, method, ord, dt, pstate->dt_old,
                                s0, s1, s2, s3, reltol, abstol, chgtol, trtol,
                                &dt_lte, &max_cap_i);
                break;

            case LAT_DEV_DIO:
                lat_terr_charge(soff + 3, method, ord, dt, pstate->dt_old,
                                s0, s1, s2, s3, reltol, abstol, chgtol, trtol,
                                &dt_lte, &max_cap_i);
                break;

            case LAT_DEV_BSIM4V5: {
                const BSIM4v5instance *h = (const BSIM4v5instance *)dref->inst;
                lat_terr_charge(soff + 11, method, ord, dt, pstate->dt_old,
                                s0, s1, s2, s3, reltol, abstol, chgtol, trtol,
                                &dt_lte, &max_cap_i); /* qb */
                lat_terr_charge(soff + 13, method, ord, dt, pstate->dt_old,
                                s0, s1, s2, s3, reltol, abstol, chgtol, trtol,
                                &dt_lte, &max_cap_i); /* qg */
                lat_terr_charge(soff + 15, method, ord, dt, pstate->dt_old,
                                s0, s1, s2, s3, reltol, abstol, chgtol, trtol,
                                &dt_lte, &max_cap_i); /* qd */
                if (h->BSIM4v5rbodyMod) {
                    lat_terr_charge(soff + 19, method, ord, dt, pstate->dt_old,
                                    s0, s1, s2, s3, reltol, abstol, chgtol, trtol,
                                    &dt_lte, &max_cap_i); /* qbs */
                    lat_terr_charge(soff + 21, method, ord, dt, pstate->dt_old,
                                    s0, s1, s2, s3, reltol, abstol, chgtol, trtol,
                                    &dt_lte, &max_cap_i); /* qbd */
                }
                break;
            }

            case LAT_DEV_BSIM4V6: {
                const BSIM4v6instance *h = (const BSIM4v6instance *)dref->inst;
                lat_terr_charge(soff + 11, method, ord, dt, pstate->dt_old,
                                s0, s1, s2, s3, reltol, abstol, chgtol, trtol,
                                &dt_lte, &max_cap_i); /* qb */
                lat_terr_charge(soff + 13, method, ord, dt, pstate->dt_old,
                                s0, s1, s2, s3, reltol, abstol, chgtol, trtol,
                                &dt_lte, &max_cap_i); /* qg */
                lat_terr_charge(soff + 15, method, ord, dt, pstate->dt_old,
                                s0, s1, s2, s3, reltol, abstol, chgtol, trtol,
                                &dt_lte, &max_cap_i); /* qd */
                if (h->BSIM4v6rbodyMod) {
                    lat_terr_charge(soff + 19, method, ord, dt, pstate->dt_old,
                                    s0, s1, s2, s3, reltol, abstol, chgtol, trtol,
                                    &dt_lte, &max_cap_i); /* qbs */
                    lat_terr_charge(soff + 21, method, ord, dt, pstate->dt_old,
                                    s0, s1, s2, s3, reltol, abstol, chgtol, trtol,
                                    &dt_lte, &max_cap_i); /* qbd */
                }
                break;
            }

            default:
                break;
            }
        }

        /* LTE step rejection check (matching DCtran 0.9*dt rule) */
        if (dt_lte < 0.9 * dt && dt > 10.0 * ckt->CKTdelmin) {
            ps->stat_steps_rejected++;
            out->status       = LAT_STEP_RETRY_SMALLER_DT;
            out->dt_next      = lat_max2(dt_lte * 0.9, ckt->CKTdelmin);
            out->newton_iters = iters_done;
            return LAT_STEP_RETRY_SMALLER_DT;
        }
    } else if (pstate->n_dev_states > 0) {
        /* Still measure max capacitive current for quietness check */
        const double *s0 = pstate->dev_state[0];
        for (int d = 0; d < part->n_devs; d++) {
            int soff = pstate->dev_state_off[d];
            switch (part->devs[d].kind) {
            case LAT_DEV_CAP: {
                double ic = fabs(s0[soff + 1]);
                if (ic > max_cap_i) max_cap_i = ic;
                break;
            }
            case LAT_DEV_DIO: {
                double ic = fabs(s0[soff + 4]);
                if (ic > max_cap_i) max_cap_i = ic;
                break;
            }
            case LAT_DEV_BSIM4V5:
            case LAT_DEV_BSIM4V6: {
                double ib = fabs(s0[soff + 12]);
                double ig = fabs(s0[soff + 14]);
                double id = fabs(s0[soff + 16]);
                if (ib > max_cap_i) max_cap_i = ib;
                if (ig > max_cap_i) max_cap_i = ig;
                if (id > max_cap_i) max_cap_i = id;
                break;
            }
            default:
                break;
            }
        }
    }

    double dt_next = lat_min2(dt_lte, 2.0 * dt);
    if (ckt->CKTmaxStep > 0.0 && dt_next > ckt->CKTmaxStep)
        dt_next = ckt->CKTmaxStep;
    if (dt_next < ckt->CKTdelmin)
        dt_next = ckt->CKTdelmin;

    /* Compute voltage deltas & quietness indicator */
    double max_step_dv = 0.0;
    double max_port_dv = 0.0;
    for (int i = 0; i < n_int; i++) {
        double dv_s = fabs(pstate->v_trial[i] - pstate->v_curr[i]);
        double dv_w = fabs(pstate->v_trial[i] - pstate->v_wake_ref[i]);
        if (dv_s > max_step_dv) max_step_dv = dv_s;
        if (dv_w > max_port_dv) max_port_dv = dv_w;
    }

    out->status       = LAT_STEP_OK;
    out->dt_next      = dt_next;
    out->max_dv       = max_step_dv;
    out->max_port_dv  = max_port_dv;
    out->max_res      = last_max_res;
    out->newton_iters = iters_done;
    out->is_quiet     = (max_step_dv <= cfg->v_lat && max_cap_i <= cfg->i_lat) ? 1 : 0;

    return LAT_STEP_OK;
}

#else /* !NGSPICE_OPT_LATENCY */

typedef int lat_subsolver_empty_tu_t;

#endif /* NGSPICE_OPT_LATENCY */
