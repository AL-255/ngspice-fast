/*
 * Tier 2 (option exp_fast=1 / NGSPICE_EXP_FAST=1):
 * L2-Resident ARM64 NEON 2D Bicubic Hermite BSIM4 LUT for Rail-Tied CMOS Digital Standard Cells.
 *
 * Ported from bsim4_lut_avx512.h and cleanly integrated with BSIM4ApplePParam,
 * BSIM4AppleJct, BSIM4AppleCheck, BSIM4AppleStamp, BSIM4AppleL2, and
 * bsim4_apple_eval_batch from bsim4_apple_core.h.
 *
 * Included in BOTH b4v5ld.c and b4v6ld.c via bsim4_apple_glue.h.
 *
 * Memory layout (function-major):
 *   pool2d[gid * geom_stride + fn * fn_stride + (ix * nd + iy) * 4 + {0..3}]
 *   where fn in {0:Id, 1:Ib, 2:Qg, 3:Qd, 4:Qb} and each knot stores:
 *     [f, dx * df/dx, dy * df/dy, dx * dy * d2f/dxdy].
 *   Adjacent y-corners (ix, iy) and (ix, iy+1) occupy a contiguous 64-byte line
 *   (8 doubles), loaded directly as 4x float64x2_t pairs [f, dx*fx] and [dy*fy, dx*dy*fxy]
 *   with zero shuffles/transposes on ARM64 NEON.
 */
#ifndef NGSPICE_BSIM4_LUT_ARM64_H
#define NGSPICE_BSIM4_LUT_ARM64_H

#include "ngspice/opt_config.h"

#if NGSPICE_OPT_APPLE

#include "ngspice/bsim4_apple_core.h"
#include "../../spicelib/devices/vsrc/vsrcdefs.h"
#include "../../spicelib/devices/isrc/isrcdefs.h"
#include <stdlib.h>
#if defined(USE_OMP) && defined(_OPENMP)
#include <omp.h>
#endif

#ifndef B4_ARM64_LUT_TYPES_DEFINED
#define B4_ARM64_LUT_TYPES_DEFINED

typedef struct {
    double            vdd;
    double            gmin;
    double            dx, inv_dx;
    int               div_xy;
    int               ng2d, nd;
    size_t            knots2d;       /* ng2d * nd */
    size_t            fn_stride;     /* knots2d * 4 */
    size_t            geom_stride;   /* knots2d * 20 */
    double            x_min2d, x_max_safe;
    double            y_max_safe;
    int               nGeoms;
    BSIM4ApplePParam *protoPPs;      /* 128B-aligned [nGeoms] prototype PParam copies */
    BSIM4AppleJct    *protoJcts;     /* 64B-aligned  [nGeoms] prototype Jct copies */
    uint8_t          *built2d;       /* [nGeoms] lazy build flag for z=0 2D table */
    double           *pool2d;        /* 64B-aligned contiguous [nGeoms * geom_stride] */
    double           *scratch_raw;   /* reusable serial build scratch buffer */
    size_t            scratch_cap;
} BSIM4Arm64LutSet;

static inline void
b4a_lut_init_grid(BSIM4Arm64LutSet *lut, double vdd, int wide_margin)
{
    int div_xy  = (vdd >= 2.2) ? 64 : 32;
    double dx   = vdd / (double)div_xy;
    int neg_pad = wide_margin ? 12 : 4;
    int pos_pad = wide_margin ? 8  : 4;

    lut->vdd         = vdd;
    lut->gmin        = -1.0;
    lut->div_xy      = div_xy;
    lut->dx          = dx;
    lut->inv_dx      = (double)div_xy / vdd;
    lut->ng2d        = div_xy + neg_pad + pos_pad + 1;
    lut->nd          = div_xy + pos_pad + 1;
    lut->knots2d     = (size_t)lut->ng2d * (size_t)lut->nd;
    lut->fn_stride   = lut->knots2d * 4u;
    lut->geom_stride = lut->fn_stride * 5u;
    lut->x_min2d     = -(double)neg_pad * dx;
    lut->x_max_safe  = (double)(div_xy + pos_pad) * dx - 1.0e-9;
    lut->y_max_safe  = (double)(div_xy + pos_pad) * dx - 1.0e-9;
}

static inline void
b4a_lut_free(void *p)
{
    BSIM4Arm64LutSet *lut = (BSIM4Arm64LutSet *)p;
    if (!lut) return;
    free(lut->scratch_raw);
    free(lut->protoPPs);
    free(lut->protoJcts);
    free(lut->built2d);
    free(lut->pool2d);
    free(lut);
}

#if NGSPICE_OPT_GENERAL
extern const void    *g_exp_rail_ckt;
extern int            g_exp_rail_len;
extern double         g_exp_rail_vdd;
extern unsigned char *g_exp_rail_flags;
extern unsigned char *exp_rail_flags_ensure(const void *ckt, int len, double vdd);
#endif

/* Discover constant DC supply rail nodes: rail_kind[u] = 1 (0V ground/VSS), 2 (VDD >= 1.2V),
 * 3 (non-rail DC bias / Isource node), 0 (other).
 * Also marks independent Vsource terminal nodes (bit 2 = 4u) in g_exp_rail_flags when single-supply. */
static inline double
b4a_lut_discover_rails(CKTcircuit *ckt, uint8_t **rail_kind_out, int *single_supply_out)
{
    if (rail_kind_out) *rail_kind_out = NULL;
    if (single_supply_out) *single_supply_out = 0;
    if (!ckt) return 0.0;

    int N = ckt->CKTmaxEqNum;
    if (N <= 1) return 0.0;

    int vsrc_type = CKTtypelook("Vsource");
    if (vsrc_type < 0 || !ckt->CKThead[vsrc_type])
        return 0.0;

    uint8_t *known = (uint8_t *)calloc((size_t)(N + 1), sizeof(uint8_t));
    double  *nv    = (double *)calloc((size_t)(N + 1), sizeof(double));
    uint8_t *rk    = (uint8_t *)calloc((size_t)(N + 1), sizeof(uint8_t));
    uint8_t *vterm = (uint8_t *)calloc((size_t)(N + 1), sizeof(uint8_t));
    if (!known || !nv || !rk || !vterm) {
        free(known); free(nv); free(rk); free(vterm);
        return 0.0;
    }
    known[0] = 1;
    nv[0] = 0.0;

    for (VSRCmodel *vm = (VSRCmodel *)ckt->CKThead[vsrc_type]; vm; vm = VSRCnextModel(vm)) {
        for (VSRCinstance *vi = VSRCinstances(vm); vi; vi = VSRCnextInstance(vi)) {
            int p = vi->VSRCposNode;
            int n = vi->VSRCnegNode;
            if (p > 0 && p <= N) vterm[p] = 1;
            if (n > 0 && n <= N) vterm[n] = 1;
        }
    }

    /* 3-pass propagation handles 0V DC sense/wrapper sources in series with rails */
    for (int pass = 0; pass < 3; pass++) {
        int changed = 0;
        for (VSRCmodel *vm = (VSRCmodel *)ckt->CKThead[vsrc_type]; vm; vm = VSRCnextModel(vm)) {
            for (VSRCinstance *vi = VSRCinstances(vm); vi; vi = VSRCnextInstance(vi)) {
                if (vi->VSRCfuncTGiven || !vi->VSRCdcGiven)
                    continue;
                int p = vi->VSRCposNode;
                int n = vi->VSRCnegNode;
                if (p < 0 || p > N || n < 0 || n > N)
                    continue;
                double dv = vi->VSRCdcValue;
                if (known[n] && !known[p]) {
                    nv[p] = nv[n] + dv;
                    known[p] = 1;
                    changed = 1;
                } else if (known[p] && !known[n]) {
                    nv[n] = nv[p] - dv;
                    known[n] = 1;
                    changed = 1;
                }
            }
        }
        if (!changed) break;
    }

    double vdd_max = 0.0, vss_min = 0.0;
    for (int u = 0; u <= N; u++) {
        if (!known[u]) continue;
        if (nv[u] > vdd_max) vdd_max = nv[u];
        if (nv[u] < vss_min) vss_min = nv[u];
    }
    if (vdd_max >= 1.2 && vdd_max <= 6.5) {
        for (int u = 0; u <= N; u++) {
            if (!known[u]) continue;
            if (fabs(nv[u]) <= 1.0e-6)
                rk[u] = 1;
            else if (fabs(nv[u] - vdd_max) <= 1.0e-3)
                rk[u] = 2;
            else
                rk[u] = 3; /* non-rail DC bias Vsource node (e.g., Vcm / Vbias / Vctrl) */
        }
        int isrc_type = CKTtypelook("Isource");
        if (isrc_type >= 0 && ckt->CKThead[isrc_type]) {
            for (ISRCmodel *im = (ISRCmodel *)ckt->CKThead[isrc_type]; im; im = ISRCnextModel(im)) {
                for (ISRCinstance *ii = ISRCinstances(im); ii; ii = ISRCnextInstance(ii)) {
                    int ip = ii->ISRCposNode;
                    int in_node = ii->ISRCnegNode;
                    if (ip > 0 && ip <= N && rk[ip] == 0) rk[ip] = 3;
                    if (in_node > 0 && in_node <= N && rk[in_node] == 0) rk[in_node] = 3;
                }
            }
        }
        if (rail_kind_out)
            *rail_kind_out = rk;
        else
            free(rk);
        int is_single = (vss_min >= -1.0e-6);
        if (single_supply_out) *single_supply_out = is_single;
#if NGSPICE_OPT_GENERAL
        if (is_single) {
            unsigned char *rfl = exp_rail_flags_ensure((const void *)ckt, N + 1, vdd_max);
            if (rfl) {
                for (int u = 1; u <= N; u++) {
                    if (vterm[u])
                        rfl[u] |= 4u;
                }
            }
        }
#endif
    } else {
        free(rk);
        vdd_max = 0.0;
    }
    free(known);
    free(nv);
    free(vterm);
    return vdd_max;
}

typedef struct {
    const void *modPtr;
    const void *pParam;
    double      vth0;
    double      vfbzb;
    double      k2ox;
    double      eta0;
    double      u0temp;
    double      vsattemp;
    double      Aseff;
    double      Pseff;
} B4ALutGeomKey;

static inline uint64_t
b4a_lut_hash_key(const B4ALutGeomKey *k)
{
    const uint64_t *w = (const uint64_t *)k;
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < sizeof(B4ALutGeomKey) / sizeof(uint64_t); i++) {
        h ^= w[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline BSIM4Arm64LutSet *
b4a_lut_create(
    double vdd,
    int wide_margin,
    int nGeoms,
    const BSIM4ApplePParam *protoPPs,
    const BSIM4AppleJct *protoJcts)
{
    if (vdd <= 0.0 || nGeoms <= 0 || !protoPPs || !protoJcts)
        return NULL;

    BSIM4Arm64LutSet *lut = (BSIM4Arm64LutSet *)calloc(1, sizeof(BSIM4Arm64LutSet));
    if (!lut) return NULL;

    b4a_lut_init_grid(lut, vdd, wide_margin);
    lut->nGeoms = nGeoms;

    size_t pp_bytes  = (size_t)nGeoms * sizeof(BSIM4ApplePParam);
    size_t jct_bytes = (size_t)nGeoms * sizeof(BSIM4AppleJct);
    if (posix_memalign((void **)&lut->protoPPs, 128, pp_bytes) != 0)
        lut->protoPPs = NULL;
    if (posix_memalign((void **)&lut->protoJcts, 64, jct_bytes) != 0)
        lut->protoJcts = NULL;
    lut->built2d = (uint8_t *)calloc((size_t)nGeoms, sizeof(uint8_t));

    if (!lut->protoPPs || !lut->protoJcts || !lut->built2d) {
        b4a_lut_free(lut);
        return NULL;
    }

    memcpy(lut->protoPPs, protoPPs, pp_bytes);
    memcpy(lut->protoJcts, protoJcts, jct_bytes);
    return lut;
}

static inline double
b4a_lut_clamp_slope(double m, double dm, double dp)
{
    if (dm * dp <= 0.0)
        return 0.0;
    if (m * dp <= 0.0)
        return 0.0;
    double ad1 = fabs(dm), ad2 = fabs(dp);
    double lim = 3.0 * ((ad1 < ad2) ? ad1 : ad2);
    if (fabs(m) > lim)
        return (dp > 0.0) ? lim : -lim;
    return m;
}

/*
 * Thread-safe inner builder: computes function-major 2D z=0 slice
 *   dst_geom[fn * fn_stride + (ix * nd + iy) * 4 + {0..3}]
 *   = [f, dx * fx, dy * fy, dx * dy * fxy]
 * at vgs = x_min2d + ix * dx, vds = iy * dx, vbs = 0.0 using caller-supplied
 * scratch buffer `raw` of size >= knots2d * 15 doubles.
 */
static inline void
b4a_lut_build_geom2d_buf(
    const BSIM4Arm64LutSet * restrict lut,
    int gid,
    double cur_gmin,
    double * restrict raw,
    double * restrict dst_geom)
{
    const BSIM4ApplePParam * restrict pp  = &lut->protoPPs[gid];
    const BSIM4AppleJct    * restrict jct = &lut->protoJcts[gid];

    const int ng = lut->ng2d;
    const int nd = lut->nd;
    const int nKnots = ng * nd;
    const double x_min = lut->x_min2d;
    const double dx = lut->dx;

    BSIM4AppleCheck tc[B4A_W];
    BSIM4AppleStamp tsp[B4A_W];
    BSIM4AppleL2    tl2[B4A_W];
    const BSIM4AppleJct *jpts[B4A_W];
    BSIM4AppleCheck     *cpts[B4A_W];
    BSIM4AppleStamp     *spts[B4A_W];
    BSIM4AppleL2        *l2pts[B4A_W];
    double dummy_s0[B4A_W * 32];
    double dummy_s1[B4A_W * 32];
    double dummy_s2[B4A_W * 32];
    double dummy_s3[B4A_W * 32];

    memset(tc, 0, sizeof(tc));
    memset(tsp, 0, sizeof(tsp));
    memset(tl2, 0, sizeof(tl2));
    memset(dummy_s0, 0, sizeof(dummy_s0));
    memset(dummy_s1, 0, sizeof(dummy_s1));
    memset(dummy_s2, 0, sizeof(dummy_s2));
    memset(dummy_s3, 0, sizeof(dummy_s3));

    for (int ln = 0; ln < B4A_W; ln++) {
        tc[ln].stateBase   = ln * 32;
        tc[ln].type        = pp->type;
        tsp[ln].m          = 1.0;
        tsp[ln].drainCond  = 0.0;
        tsp[ln].sourceCond = 0.0;
        tl2[ln].m          = 1.0;
        tl2[ln].mtype      = pp->type;
        jpts[ln]  = jct;
        cpts[ln]  = &tc[ln];
        spts[ln]  = &tsp[ln];
        l2pts[ln] = &tl2[ln];
    }

    double a_vds[B4A_W], a_vgs[B4A_W], a_vbs[B4A_W];
    for (int ln = 0; ln < B4A_W; ln++)
        a_vbs[ln] = 0.0;

    for (int base = 0; base < nKnots; base += B4A_W) {
        int chunk = nKnots - base;
        if (chunk > B4A_W) chunk = B4A_W;
        for (int ln = 0; ln < B4A_W; ln++) {
            int k = (ln < chunk) ? (base + ln) : base;
            int ix = k / nd;
            int iy = k - ix * nd;
            a_vgs[ln] = x_min + (double)ix * dx;
            a_vds[ln] = (double)iy * dx;
        }
        bsim4_apple_eval_batch(pp, jpts, cpts, spts, l2pts, chunk,
                               a_vds, a_vgs, a_vbs, cur_gmin,
                               0.0, 0.0, 0.0, 0.0,
                               0, 0, 0,
                               dummy_s0, dummy_s1, dummy_s2, dummy_s3,
                               NULL, 0, 0);

        for (int ln = 0; ln < chunk; ln++) {
            double *rk = raw + (size_t)(base + ln) * 15u;
            /* fn 0: Id (vds >= 0 forward mode: dId/dvgs = cd_g, dId/dvds = cd_d) */
            rk[0]  = tc[ln].Idtot;
            rk[1]  = tc[ln].cd_g * dx;
            rk[2]  = tc[ln].cd_d * dx;
            /* fn 1: Ib (vds >= 0 forward mode: dIb/dvgs = cb_g, dIb/dvds = cb_d) */
            rk[3]  = tc[ln].Ibtot;
            rk[4]  = tc[ln].cb_g * dx;
            rk[5]  = tc[ln].cb_d * dx;
            /* fn 2: Qg (at vbs=0: dQg/dvgs = Cggb, dQg/dvds = Cgdb) */
            rk[6]  = tl2[ln].qg_st;
            rk[7]  = tl2[ln].Cggb * dx;
            rk[8]  = tl2[ln].Cgdb * dx;
            /* fn 3: Qd (at vbs=0: dQd/dvgs = Cdgb, dQd/dvds = Cddb) */
            rk[9]  = tl2[ln].qd_st;
            rk[10] = tl2[ln].Cdgb * dx;
            rk[11] = tl2[ln].Cddb * dx;
            /* fn 4: Qb (at vbs=0: dQb/dvgs = Cbgb, dQb/dvds = Cbdb) */
            rk[12] = tl2[ln].qb_st;
            rk[13] = tl2[ln].Cbgb * dx;
            rk[14] = tl2[ln].Cbdb * dx;
        }
    }

    /* Fritsch-Carlson monotone slope clamping on exponential DC currents (fn = 0: Id, fn = 1: Ib),
     * including boundary knots ix = 0, ng - 1 and iy = 0 (vds = 0), nd - 1 so gds never overshoots < 0. */
    for (int fn = 0; fn < 2; fn++) {
        for (int ix = 0; ix < ng; ix++) {
            for (int iy = 0; iy < nd; iy++) {
                double *rc = raw + (size_t)(ix * nd + iy) * 15u + (size_t)(fn * 3);
                double dm, dp;
                if (ix == 0) {
                    const double *rp = raw + (size_t)(1 * nd + iy) * 15u + (size_t)(fn * 3);
                    dm = dp = rp[0] - rc[0];
                } else if (ix == ng - 1) {
                    const double *rm = raw + (size_t)((ng - 2) * nd + iy) * 15u + (size_t)(fn * 3);
                    dm = dp = rc[0] - rm[0];
                } else {
                    const double *rm = raw + (size_t)((ix - 1) * nd + iy) * 15u + (size_t)(fn * 3);
                    const double *rp = raw + (size_t)((ix + 1) * nd + iy) * 15u + (size_t)(fn * 3);
                    dm = rc[0] - rm[0];
                    dp = rp[0] - rc[0];
                }
                rc[1] = b4a_lut_clamp_slope(rc[1], dm, dp);
            }
        }
        for (int ix = 0; ix < ng; ix++) {
            for (int iy = 0; iy < nd; iy++) {
                double *rc = raw + (size_t)(ix * nd + iy) * 15u + (size_t)(fn * 3);
                double dm, dp;
                if (iy == 0) {
                    const double *rp = raw + (size_t)(ix * nd + 1) * 15u + (size_t)(fn * 3);
                    dm = dp = rp[0] - rc[0];
                } else if (iy == nd - 1) {
                    const double *rm = raw + (size_t)(ix * nd + (nd - 2)) * 15u + (size_t)(fn * 3);
                    dm = dp = rc[0] - rm[0];
                } else {
                    const double *rm = raw + (size_t)(ix * nd + (iy - 1)) * 15u + (size_t)(fn * 3);
                    const double *rp = raw + (size_t)(ix * nd + (iy + 1)) * 15u + (size_t)(fn * 3);
                    dm = rc[0] - rm[0];
                    dp = rp[0] - rc[0];
                }
                rc[2] = b4a_lut_clamp_slope(rc[2], dm, dp);
            }
        }
    }

    const size_t fn_stride = (size_t)nKnots * 4u;
    for (int ix = 0; ix < ng; ix++) {
        int ixm = (ix > 0) ? (ix - 1) : 0;
        int ixp = (ix + 1 < ng) ? (ix + 1) : (ng - 1);
        double sx = 1.0 / (double)(ixp - ixm);
        for (int iy = 0; iy < nd; iy++) {
            int k = ix * nd + iy;
            const double *r_c  = raw + (size_t)k * 15u;
            const double *r_xm = raw + (size_t)(ixm * nd + iy) * 15u;
            const double *r_xp = raw + (size_t)(ixp * nd + iy) * 15u;

            for (int fn = 0; fn < 5; fn++) {
                double *d = dst_geom + (size_t)fn * fn_stride + (size_t)k * 4u;
                double fxy = (r_xp[fn * 3 + 2] - r_xm[fn * 3 + 2]) * sx;
                if (fn < 2) {
                    double dfy_m = (ix > 0) ? (r_c[fn * 3 + 2] - r_xm[fn * 3 + 2])
                                            : (r_xp[fn * 3 + 2] - r_c[fn * 3 + 2]);
                    double dfy_p = (ix + 1 < ng) ? (r_xp[fn * 3 + 2] - r_c[fn * 3 + 2])
                                                 : dfy_m;
                    fxy = b4a_lut_clamp_slope(fxy, dfy_m, dfy_p);
                }
                d[0] = r_c[fn * 3 + 0];
                d[1] = r_c[fn * 3 + 1];
                d[2] = r_c[fn * 3 + 2];
                d[3] = fxy;
            }
        }
    }
}

static inline void
b4a_lut_build_geom2d(BSIM4Arm64LutSet *lut, int gid, double cur_gmin)
{
    if (!lut || gid < 0 || gid >= lut->nGeoms)
        return;

    int in_par = 0;
#if defined(USE_OMP) && defined(_OPENMP)
    in_par = omp_in_parallel();
#endif

    double *pool = __atomic_load_n(&lut->pool2d, __ATOMIC_ACQUIRE);
    if (!in_par) {
        if (lut->gmin != cur_gmin) {
            memset(lut->built2d, 0, (size_t)lut->nGeoms);
            lut->gmin = cur_gmin;
        }
        if (!pool) {
            size_t bytes = (size_t)lut->nGeoms * lut->geom_stride * sizeof(double);
            if (posix_memalign((void **)&pool, 64, bytes) == 0)
                __atomic_store_n(&lut->pool2d, pool, __ATOMIC_RELEASE);
            else
                return;
        }
        const size_t need = lut->knots2d * 15u;
        if (lut->scratch_cap < need) {
            free(lut->scratch_raw);
            lut->scratch_raw = (double *)malloc(need * sizeof(double));
            lut->scratch_cap = lut->scratch_raw ? need : 0;
        }
        if (!lut->scratch_raw) return;
        double *dst = pool + (size_t)gid * lut->geom_stride;
        b4a_lut_build_geom2d_buf(lut, gid, cur_gmin, lut->scratch_raw, dst);
        __atomic_store_n(&lut->built2d[gid], (uint8_t)1, __ATOMIC_RELEASE);
    } else {
        if (!pool) return;
        const size_t need = lut->knots2d * 15u;
        double *local_raw = (double *)malloc(need * sizeof(double));
        if (!local_raw) return;
        double *dst = pool + (size_t)gid * lut->geom_stride;
        b4a_lut_build_geom2d_buf(lut, gid, cur_gmin, local_raw, dst);
        free(local_raw);
        __atomic_store_n(&lut->built2d[gid], (uint8_t)1, __ATOMIC_RELEASE);
    }
}

/* Prebuild all 2D LUT geometries before entering hot device-load loops.
 * Thread-safe: parallelizes across geometries when outside an OpenMP parallel region
 * and nGeoms >= 2. */
static inline void
b4a_lut_prepare_all_geoms2d(BSIM4Arm64LutSet *lut, double cur_gmin)
{
    if (!lut || lut->nGeoms <= 0)
        return;

    int in_par = 0;
#if defined(USE_OMP) && defined(_OPENMP)
    in_par = omp_in_parallel();
#endif

    if (in_par) {
#if defined(USE_OMP) && defined(_OPENMP)
        #pragma omp critical(b4a_lut_prepare_all_geoms2d)
#endif
        {
            if (lut->gmin != cur_gmin) {
                memset(lut->built2d, 0, (size_t)lut->nGeoms);
                lut->gmin = cur_gmin;
            }
            double *pool = __atomic_load_n(&lut->pool2d, __ATOMIC_ACQUIRE);
            if (!pool) {
                size_t bytes = (size_t)lut->nGeoms * lut->geom_stride * sizeof(double);
                if (posix_memalign((void **)&pool, 64, bytes) == 0)
                    __atomic_store_n(&lut->pool2d, pool, __ATOMIC_RELEASE);
            }
            if (pool) {
                const size_t need = lut->knots2d * 15u;
                if (lut->scratch_cap < need) {
                    free(lut->scratch_raw);
                    lut->scratch_raw = (double *)malloc(need * sizeof(double));
                    lut->scratch_cap = lut->scratch_raw ? need : 0;
                }
                if (lut->scratch_raw) {
                    for (int gid = 0; gid < lut->nGeoms; gid++) {
                        if (!__atomic_load_n(&lut->built2d[gid], __ATOMIC_ACQUIRE)) {
                            double *dst = pool + (size_t)gid * lut->geom_stride;
                            b4a_lut_build_geom2d_buf(lut, gid, cur_gmin, lut->scratch_raw, dst);
                            __atomic_store_n(&lut->built2d[gid], (uint8_t)1, __ATOMIC_RELEASE);
                        }
                    }
                }
            }
        }
        return;
    }

    /* Fast path: already built at matching cur_gmin */
    double *pool = __atomic_load_n(&lut->pool2d, __ATOMIC_ACQUIRE);
    if (pool && lut->gmin == cur_gmin) {
        int all_built = 1;
        for (int gid = 0; gid < lut->nGeoms; gid++) {
            if (!lut->built2d[gid]) {
                all_built = 0;
                break;
            }
        }
        if (all_built)
            return;
    }

    if (lut->gmin != cur_gmin) {
        memset(lut->built2d, 0, (size_t)lut->nGeoms);
        lut->gmin = cur_gmin;
    }
    if (!pool) {
        size_t bytes = (size_t)lut->nGeoms * lut->geom_stride * sizeof(double);
        if (posix_memalign((void **)&pool, 64, bytes) != 0)
            return;
        __atomic_store_n(&lut->pool2d, pool, __ATOMIC_RELEASE);
    }

    int n_unbuilt = 0;
    for (int gid = 0; gid < lut->nGeoms; gid++) {
        if (!lut->built2d[gid])
            n_unbuilt++;
    }
    if (n_unbuilt == 0)
        return;

#if defined(USE_OMP) && defined(_OPENMP)
    int max_t = omp_get_max_threads();
    if (lut->nGeoms >= 2 && n_unbuilt >= 2 && max_t > 1) {
        int nt = (n_unbuilt < max_t) ? n_unbuilt : max_t;
        const size_t need = lut->knots2d * 15u;
        #pragma omp parallel num_threads(nt)
        {
            double *local_raw = (double *)malloc(need * sizeof(double));
            #pragma omp for schedule(dynamic, 1)
            for (int gid = 0; gid < lut->nGeoms; gid++) {
                if (local_raw && !__atomic_load_n(&lut->built2d[gid], __ATOMIC_ACQUIRE)) {
                    double *dst = pool + (size_t)gid * lut->geom_stride;
                    b4a_lut_build_geom2d_buf(lut, gid, cur_gmin, local_raw, dst);
                    __atomic_store_n(&lut->built2d[gid], (uint8_t)1, __ATOMIC_RELEASE);
                }
            }
            free(local_raw);
        }
        return;
    }
#endif

    for (int gid = 0; gid < lut->nGeoms; gid++) {
        if (!lut->built2d[gid])
            b4a_lut_build_geom2d(lut, gid, cur_gmin);
    }
}

/* ========================================================================= */
/* ARM64 NEON 2D Bicubic Hermite Kernels (zero-shuffle float64x2_t FMA)      */
/* ========================================================================= */

/* Evaluate value ONLY at cell base pointer p = &knot(ix, iy) using NEON FMA.
 * vhu0 = {hu00, hu10}, vhu1 = {hu01, hu11}, vhv0 = {hv00, hv01}, vhv1 = {hv10, hv11}. */
static inline double
b4a_lut_hermite_val(
    const double * restrict p,
    size_t row_step,
    float64x2_t vhu0, float64x2_t vhu1,
    float64x2_t vhv0, float64x2_t vhv1)
{
    const double * restrict q = p + row_step;

    float64x2_t a00 = vld1q_f64(p + 0);  /* { f00,  fx00  } */
    float64x2_t b00 = vld1q_f64(p + 2);  /* { fy00, fxy00 } */
    float64x2_t a01 = vld1q_f64(p + 4);  /* { f01,  fx01  } */
    float64x2_t b01 = vld1q_f64(p + 6);  /* { fy01, fxy01 } */

    float64x2_t a10 = vld1q_f64(q + 0);  /* { f10,  fx10  } */
    float64x2_t b10 = vld1q_f64(q + 2);  /* { fy10, fxy10 } */
    float64x2_t a11 = vld1q_f64(q + 4);  /* { f11,  fx11  } */
    float64x2_t b11 = vld1q_f64(q + 6);  /* { fy11, fxy11 } */

    /* r0 = { r00, r10 }, r1 = { r01, r11 } */
    float64x2_t r0 = vfmaq_laneq_f64(vmulq_laneq_f64(a00, vhv0, 0), a01, vhv0, 1);
    r0 = vfmaq_laneq_f64(r0, b00, vhv1, 0);
    r0 = vfmaq_laneq_f64(r0, b01, vhv1, 1);

    float64x2_t r1 = vfmaq_laneq_f64(vmulq_laneq_f64(a10, vhv0, 0), a11, vhv0, 1);
    r1 = vfmaq_laneq_f64(r1, b10, vhv1, 0);
    r1 = vfmaq_laneq_f64(r1, b11, vhv1, 1);

    return vaddvq_f64(vfmaq_f64(vmulq_f64(vhu0, r0), vhu1, r1));
}

/* Evaluate value + analytical (df/dx, df/dy) at cell base pointer p using NEON FMA. */
static inline void
b4a_lut_hermite_val_grad(
    const double * restrict p,
    size_t row_step,
    double inv_dx,
    float64x2_t vhu0,  float64x2_t vhu1,
    float64x2_t vdhu0, float64x2_t vdhu1,
    float64x2_t vhv0,  float64x2_t vhv1,
    float64x2_t vdhv0, float64x2_t vdhv1,
    double * restrict out_val,
    double * restrict out_fx,
    double * restrict out_fy)
{
    const double * restrict q = p + row_step;

    float64x2_t a00 = vld1q_f64(p + 0);
    float64x2_t b00 = vld1q_f64(p + 2);
    float64x2_t a01 = vld1q_f64(p + 4);
    float64x2_t b01 = vld1q_f64(p + 6);

    float64x2_t a10 = vld1q_f64(q + 0);
    float64x2_t b10 = vld1q_f64(q + 2);
    float64x2_t a11 = vld1q_f64(q + 4);
    float64x2_t b11 = vld1q_f64(q + 6);

    float64x2_t r0 = vfmaq_laneq_f64(vmulq_laneq_f64(a00, vhv0, 0), a01, vhv0, 1);
    r0 = vfmaq_laneq_f64(r0, b00, vhv1, 0);
    r0 = vfmaq_laneq_f64(r0, b01, vhv1, 1);

    float64x2_t r1 = vfmaq_laneq_f64(vmulq_laneq_f64(a10, vhv0, 0), a11, vhv0, 1);
    r1 = vfmaq_laneq_f64(r1, b10, vhv1, 0);
    r1 = vfmaq_laneq_f64(r1, b11, vhv1, 1);

    float64x2_t dr0 = vfmaq_laneq_f64(vmulq_laneq_f64(a00, vdhv0, 0), a01, vdhv0, 1);
    dr0 = vfmaq_laneq_f64(dr0, b00, vdhv1, 0);
    dr0 = vfmaq_laneq_f64(dr0, b01, vdhv1, 1);

    float64x2_t dr1 = vfmaq_laneq_f64(vmulq_laneq_f64(a10, vdhv0, 0), a11, vdhv0, 1);
    dr1 = vfmaq_laneq_f64(dr1, b10, vdhv1, 0);
    dr1 = vfmaq_laneq_f64(dr1, b11, vdhv1, 1);

    *out_val = vaddvq_f64(vfmaq_f64(vmulq_f64(vhu0,  r0),  vhu1,  r1));
    *out_fx  = vaddvq_f64(vfmaq_f64(vmulq_f64(vdhu0, r0),  vdhu1, r1))  * inv_dx;
    *out_fy  = vaddvq_f64(vfmaq_f64(vmulq_f64(vhu0,  dr0), vhu1,  dr1)) * inv_dx;
}

/* Compute NEON Hermite value basis vectors for (u, v) in a single 2-lane pass. */
static inline void
b4a_lut_basis_val(
    double u, double v,
    float64x2_t *vhu0, float64x2_t *vhu1,
    float64x2_t *vhv0, float64x2_t *vhv1)
{
    float64x2_t uv  = { u, v };
    float64x2_t uv2 = vmulq_f64(uv, uv);
    float64x2_t uv3 = vmulq_f64(uv2, uv);
    float64x2_t v1  = vdupq_n_f64(1.0);
    float64x2_t v3  = vdupq_n_f64(3.0);
    float64x2_t vn2 = vdupq_n_f64(-2.0);

    float64x2_t h01 = vfmaq_f64(vmulq_f64(v3, uv2), vn2, uv3); /* 3t^2 - 2t^3 */
    float64x2_t h00 = vsubq_f64(v1, h01);                      /* 1 - 3t^2 + 2t^3 */
    float64x2_t h11 = vsubq_f64(uv3, uv2);                     /* t^3 - t^2 */
    float64x2_t h10 = vaddq_f64(uv, vsubq_f64(h11, uv2));      /* t - 2t^2 + t^3 */

    *vhu0 = vzip1q_f64(h00, h10); /* { hu00, hu10 } */
    *vhu1 = vzip1q_f64(h01, h11); /* { hu01, hu11 } */
    *vhv0 = vzip2q_f64(h00, h01); /* { hv00, hv01 } */
    *vhv1 = vzip2q_f64(h10, h11); /* { hv10, hv11 } */
}

/* Compute NEON Hermite derivative basis vectors for (u, v) in a single 2-lane pass. */
static inline void
b4a_lut_basis_deriv(
    double u, double v,
    float64x2_t *vdhu0, float64x2_t *vdhu1,
    float64x2_t *vdhv0, float64x2_t *vdhv1)
{
    float64x2_t uv  = { u, v };
    float64x2_t uv2 = vmulq_f64(uv, uv);
    float64x2_t v1  = vdupq_n_f64(1.0);
    float64x2_t v3  = vdupq_n_f64(3.0);
    float64x2_t v6  = vdupq_n_f64(6.0);
    float64x2_t vn2 = vdupq_n_f64(-2.0);

    float64x2_t dh01 = vmulq_f64(v6, vsubq_f64(uv, uv2));              /* 6(t - t^2) */
    float64x2_t dh00 = vnegq_f64(dh01);                                /* 6(t^2 - t) */
    float64x2_t dh11 = vfmaq_f64(vmulq_f64(vn2, uv), v3, uv2);         /* 3t^2 - 2t */
    float64x2_t dh10 = vsubq_f64(vaddq_f64(v1, dh11), vaddq_f64(uv, uv)); /* 1 - 4t + 3t^2 */

    *vdhu0 = vzip1q_f64(dh00, dh10); /* { dhu00, dhu10 } */
    *vdhu1 = vzip1q_f64(dh01, dh11); /* { dhu01, dhu11 } */
    *vdhv0 = vzip2q_f64(dh00, dh01); /* { dhv00, dhv01 } */
    *vdhv1 = vzip2q_f64(dh10, dh11); /* { dhv10, dhv11 } */
}

/*
 * Full Newton-Raphson 2D Bicubic Hermite LUT evaluator for one rail-tied transistor.
 * Returns 1 if evaluated via LUT, 0 if out-of-bounds, non-(z==0), or unbuilt in parallel.
 */
static inline int
b4a_lut_eval_one_full(
    BSIM4Arm64LutSet *lut,
    int gid,
    uint8_t rail_flags,
    BSIM4AppleCheck * restrict c,
    BSIM4AppleStamp * restrict sp,
    BSIM4AppleL2 * restrict l2,
    double vds, double vgs, double vbs,
    double cur_gmin,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3)
{
    if (!lut || gid < 0 || gid >= lut->nGeoms)
        return 0;

    int is_rev   = (vds < 0.0);
    int is_sym   = (rail_flags & 8u) != 0;
    int sb_eq    = (rail_flags & 1u) != 0;
    int db_eq    = (rail_flags & 2u) != 0;
    int tiny_neg = (is_sym && is_rev  && vds >= -5.0e-4);
    int tiny_pos = (is_sym && !is_rev && vds <=  5.0e-4);
    if (!((sb_eq && (!is_rev || tiny_neg)) || (db_eq && (is_rev || tiny_pos))))
        return 0;

    if (!(tiny_neg || tiny_pos)) {
        double vbs_eff = is_rev ? (vbs - vds) : vbs;
        if (fabs(vbs_eff) > 1.0e-12)
            return 0;
    }

    double x = is_rev ? (vgs - vds) : vgs;
    double y = is_rev ? -vds : vds;
    if (!(x >= lut->x_min2d && x <= lut->x_max_safe && y >= 0.0 && y <= lut->y_max_safe))
        return 0;

    double *pool = __atomic_load_n(&lut->pool2d, __ATOMIC_ACQUIRE);
    if (__builtin_expect(!pool || !__atomic_load_n(&lut->built2d[gid], __ATOMIC_ACQUIRE) || lut->gmin != cur_gmin, 0)) {
#if defined(USE_OMP) && defined(_OPENMP)
        if (omp_in_parallel())
            return 0;
#endif
        b4a_lut_build_geom2d(lut, gid, cur_gmin);
        pool = __atomic_load_n(&lut->pool2d, __ATOMIC_ACQUIRE);
        if (!pool || !__atomic_load_n(&lut->built2d[gid], __ATOMIC_ACQUIRE))
            return 0;
    }

    double inv_dx = lut->inv_dx;
    double fx_idx = (x - lut->x_min2d) * inv_dx;
    double fy_idx = y * inv_dx;
    double ix_d = floor(fx_idx);
    double iy_d = floor(fy_idx);
    int ix = (int)ix_d;
    int iy = (int)iy_d;
    if (ix < 0) { ix = 0; ix_d = 0.0; }
    else if (ix > lut->ng2d - 2) { ix = lut->ng2d - 2; ix_d = (double)ix; }
    if (iy < 0) { iy = 0; iy_d = 0.0; }
    else if (iy > lut->nd - 2) { iy = lut->nd - 2; iy_d = (double)iy; }
    double u = fx_idx - ix_d;
    double v = fy_idx - iy_d;

    float64x2_t vhu0, vhu1, vhv0, vhv1;
    float64x2_t vdhu0, vdhu1, vdhv0, vdhv1;
    b4a_lut_basis_val(u, v, &vhu0, &vhu1, &vhv0, &vhv1);
    b4a_lut_basis_deriv(u, v, &vdhu0, &vdhu1, &vdhv0, &vdhv1);

    const int nd = lut->nd;
    const size_t fn_stride = lut->fn_stride;
    const size_t row_step  = (size_t)nd * 4u;
    const double *p = pool + (size_t)gid * lut->geom_stride + (size_t)(ix * nd + iy) * 4u;

    double Id, Id_g, Id_d;
    double Ib, Ib_g, Ib_d;
    double Qg, Qg_g, Qg_d;
    double Qd, Qd_g, Qd_d;
    double Qb, Qb_g, Qb_d;

    b4a_lut_hermite_val_grad(p + 0u * fn_stride, row_step, inv_dx,
                             vhu0, vhu1, vdhu0, vdhu1, vhv0, vhv1, vdhv0, vdhv1,
                             &Id, &Id_g, &Id_d);
    b4a_lut_hermite_val_grad(p + 1u * fn_stride, row_step, inv_dx,
                             vhu0, vhu1, vdhu0, vdhu1, vhv0, vhv1, vdhv0, vdhv1,
                             &Ib, &Ib_g, &Ib_d);
    b4a_lut_hermite_val_grad(p + 2u * fn_stride, row_step, inv_dx,
                             vhu0, vhu1, vdhu0, vdhu1, vhv0, vhv1, vdhv0, vdhv1,
                             &Qg, &Qg_g, &Qg_d);
    b4a_lut_hermite_val_grad(p + 3u * fn_stride, row_step, inv_dx,
                             vhu0, vhu1, vdhu0, vdhu1, vhv0, vhv1, vdhv0, vdhv1,
                             &Qd, &Qd_g, &Qd_d);
    b4a_lut_hermite_val_grad(p + 4u * fn_stride, row_step, inv_dx,
                             vhu0, vhu1, vdhu0, vdhu1, vhv0, vhv1, vdhv0, vdhv1,
                             &Qb, &Qb_g, &Qb_d);

    /* Map primed forward D/S quantities back to true terminal orientation when vds < 0.
     * Along (S==B && vds>=0) || (D==B && vds<0), dF/d(vbs') cancels identically in MNA/RHS/convTest. */
    if (is_rev) {
        double Is_p   = -(Id + Ib);
        double Is_g_p = -(Id_g + Ib_g);
        double Is_d_p = -(Id_d + Ib_d);

        Id   = Is_p;
        Id_d = -(Is_g_p + Is_d_p);
        Id_g = Is_g_p;
        Ib_d = -(Ib_g + Ib_d);

        double Qs_p   = -(Qg + Qb + Qd);
        double Qs_g_p = -(Qg_g + Qb_g + Qd_g);
        double Qs_d_p = -(Qg_d + Qb_d + Qd_d);

        Qd   = Qs_p;
        Qd_d = -(Qs_g_p + Qs_d_p);
        Qd_g = Qs_g_p;
        Qg_d = -(Qg_g + Qg_d);
        Qb_d = -(Qb_g + Qb_d);
    }

    double vbd = vbs - vds;
    double vgb = vgs - vbs;
    double vm = sp->m;
    double vm_type = vm * c->type;

    sp->von = lut->protoPPs[gid].vth0_signed;

    c->last_vds = vds;
    c->last_vgs = vgs;
    c->last_vbs = vbs;

    l2->m     = vm;
    l2->mtype = vm_type;
    l2->a_vds = vds;
    l2->a_vgs = vgs;
    l2->a_vbs = vbs;
    l2->a_vbd = vbd;
    l2->qg_st = Qg;
    l2->qd_st = Qd;
    l2->qb_st = Qb;

    double Cggb = Qg_g, Cgdb = Qg_d, Cgsb = -(Qg_g + Qg_d);
    double Cdgb = Qd_g, Cddb = Qd_d, Cdsb = -(Qd_g + Qd_d);
    double Cbgb = Qb_g, Cbdb = Qb_d, Cbsb = -(Qb_g + Qb_d);

    l2->Cggb = Cggb; l2->Cgdb = Cgdb; l2->Cgsb = Cgsb;
    l2->Cdgb = Cdgb; l2->Cddb = Cddb; l2->Cdsb = Cdsb;
    l2->Cbgb = Cbgb; l2->Cbdb = Cbdb; l2->Cbsb = Cbsb;
    l2->Csgb = -(Cggb + Cdgb + Cbgb);
    l2->Csdb = -(Cgdb + Cddb + Cbdb);
    l2->Cssb = -(Cgsb + Cdsb + Cbsb);

    l2->mdc44 = vm * (sp->drainCond + Id_d);
    l2->mdc46 = vm * Id_g;
    l2->mdc48 = 0.0;
    l2->mdc47 = vm * (Id_d + Id_g);

    l2->mdc58 = vm * Ib_d;
    l2->mdc59 = vm * Ib_g;
    l2->mdc61 = 0.0;
    l2->mdc60 = -vm * (Ib_d + Ib_g);

    l2->mdc51 = vm * (Id_d + Ib_d);
    l2->mdc52 = -vm * (Id_g + Ib_g);
    l2->mdc55 = 0.0;
    l2->mdc53 = vm * (sp->sourceCond + Id_d + Id_g + Ib_d + Ib_g);

    double rhsd = vm_type * (Id_d * vds + Id_g * vgs - Id);
    double rhsb = vm_type * (Ib_d * vds + Ib_g * vgs - Ib);
    l2->mdc_rhsd = rhsd;
    l2->mdc_rhsb = rhsb;
    l2->mdc_rhss = -(rhsd + rhsb);

    l2->q_lin_g = -Cggb * vgb + Cgdb * vbd + Cgsb * vbs;
    l2->q_lin_d = -Cdgb * vgb + Cddb * vbd + Cdsb * vbs;
    l2->q_lin_b = -Cbgb * vgb + Cbdb * vbd + Cbsb * vbs;

    c->Idtot = is_rev ? -Id : Id;
    c->cd_g  = is_rev ? -Id_g : Id_g;
    c->cd_d  = is_rev ? -Id_d : Id_d;
    c->cd_b  = 0.0;

    c->Ibtot = Ib;
    c->cb_g  = Ib_g;
    c->cb_d  = Ib_d;
    c->cb_b  = 0.0;
    l2->base_Idtot = c->Idtot;
    l2->base_Ibtot = Ib;

    if (__builtin_expect(s1 != NULL, 1)) {
        bsim4_apple_l2_assemble_one(c, l2, sp, vds, vgs, vbs, 0,
                                    ag0, ag1, ag2, ag3,
                                    is_gear3, is_gear2, is_trap2,
                                    s0, s1, s2, s3);
    } else {
        int st = c->stateBase;
        s0[st + 0]  = vbd;
        s0[st + 1]  = vbs;
        s0[st + 2]  = vgs;
        s0[st + 3]  = vds;
        s0[st + 11] = Qb;
        s0[st + 12] = 0.0;
        s0[st + 13] = Qg;
        s0[st + 14] = 0.0;
        s0[st + 15] = Qd;
        s0[st + 16] = 0.0;
        l2->base_cqb = 0.0;
        l2->base_cqg = 0.0;
        l2->base_cqd = 0.0;
        double * restrict dst = sp->st;
        dst[0]  = l2->mdc_rhsd;
        dst[1]  = 0.0;
        dst[2]  = l2->mdc_rhsb;
        dst[3]  = l2->mdc_rhss;
        dst[4]  = 0.0;
        dst[5]  = 0.0;
        dst[6]  = 0.0;
        dst[7]  = 0.0;
        dst[8]  = l2->mdc44;
        dst[9]  = l2->mdc46;
        dst[10] = l2->mdc47;
        dst[11] = l2->mdc48;
        dst[12] = l2->mdc51;
        dst[13] = l2->mdc52;
        dst[14] = l2->mdc53;
        dst[15] = l2->mdc55;
        dst[16] = l2->mdc58;
        dst[17] = l2->mdc59;
        dst[18] = l2->mdc60;
        dst[19] = l2->mdc61;
    }
    return 1;
}

/*
 * Fast RHS-Only 2D Bicubic Hermite LUT evaluator for Modified-Newton (Chord) iterations.
 * Evaluates ONLY the 5 spline values (Id, Ib, Qg, Qd, Qb) on the hot phys_valid path
 * (plus Id/Ib slopes only if !c->phys_valid), integrates charges into s0, computes exact
 * KCL residual -F_mos into out_rd/out_rg_pos/out_rb/out_rs, re-anchors l2->mdc_rhs* and
 * l2->q_lin_* if c->phys_valid, and updates c->Idtot/Ibtot.
 * Returns 1 if evaluated via LUT, 0 otherwise.
 */
static inline int
b4a_lut_eval_one_rhs_only(
    BSIM4Arm64LutSet *lut,
    int gid,
    uint8_t rail_flags,
    BSIM4AppleCheck * restrict c,
    BSIM4AppleStamp * restrict sp,
    BSIM4AppleL2 * restrict l2,
    double vds, double vgs, double vbs,
    double cur_gmin,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    int same_step,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3,
    double *out_rd,
    double *out_rg_pos,
    double *out_rb,
    double *out_rs)
{
    if (!lut || gid < 0 || gid >= lut->nGeoms)
        return 0;

    int is_rev   = (vds < 0.0);
    int is_sym   = (rail_flags & 8u) != 0;
    int sb_eq    = (rail_flags & 1u) != 0;
    int db_eq    = (rail_flags & 2u) != 0;
    int tiny_neg = (is_sym && is_rev  && vds >= -5.0e-4);
    int tiny_pos = (is_sym && !is_rev && vds <=  5.0e-4);
    if (!((sb_eq && (!is_rev || tiny_neg)) || (db_eq && (is_rev || tiny_pos))))
        return 0;

    if (!(tiny_neg || tiny_pos)) {
        double vbs_eff = is_rev ? (vbs - vds) : vbs;
        if (fabs(vbs_eff) > 1.0e-12)
            return 0;
    }

    double x = is_rev ? (vgs - vds) : vgs;
    double y = is_rev ? -vds : vds;
    if (!(x >= lut->x_min2d && x <= lut->x_max_safe && y >= 0.0 && y <= lut->y_max_safe))
        return 0;

    double *pool = __atomic_load_n(&lut->pool2d, __ATOMIC_ACQUIRE);
    if (__builtin_expect(!pool || !__atomic_load_n(&lut->built2d[gid], __ATOMIC_ACQUIRE) || lut->gmin != cur_gmin, 0)) {
#if defined(USE_OMP) && defined(_OPENMP)
        if (omp_in_parallel())
            return 0;
#endif
        b4a_lut_build_geom2d(lut, gid, cur_gmin);
        pool = __atomic_load_n(&lut->pool2d, __ATOMIC_ACQUIRE);
        if (!pool || !__atomic_load_n(&lut->built2d[gid], __ATOMIC_ACQUIRE))
            return 0;
    }

    double inv_dx = lut->inv_dx;
    double fx_idx = (x - lut->x_min2d) * inv_dx;
    double fy_idx = y * inv_dx;
    double ix_d = floor(fx_idx);
    double iy_d = floor(fy_idx);
    int ix = (int)ix_d;
    int iy = (int)iy_d;
    if (ix < 0) { ix = 0; ix_d = 0.0; }
    else if (ix > lut->ng2d - 2) { ix = lut->ng2d - 2; ix_d = (double)ix; }
    if (iy < 0) { iy = 0; iy_d = 0.0; }
    else if (iy > lut->nd - 2) { iy = lut->nd - 2; iy_d = (double)iy; }
    double u = fx_idx - ix_d;
    double v = fy_idx - iy_d;

    float64x2_t vhu0, vhu1, vhv0, vhv1;
    b4a_lut_basis_val(u, v, &vhu0, &vhu1, &vhv0, &vhv1);

    const int nd = lut->nd;
    const size_t fn_stride = lut->fn_stride;
    const size_t row_step  = (size_t)nd * 4u;
    const double *p = pool + (size_t)gid * lut->geom_stride + (size_t)(ix * nd + iy) * 4u;

    double Id, Ib, Qg, Qd, Qb;
    Qg = b4a_lut_hermite_val(p + 2u * fn_stride, row_step, vhu0, vhu1, vhv0, vhv1);
    Qd = b4a_lut_hermite_val(p + 3u * fn_stride, row_step, vhu0, vhu1, vhv0, vhv1);
    Qb = b4a_lut_hermite_val(p + 4u * fn_stride, row_step, vhu0, vhu1, vhv0, vhv1);

    if (__builtin_expect(c->phys_valid != 0, 1)) {
        Id = b4a_lut_hermite_val(p + 0u * fn_stride, row_step, vhu0, vhu1, vhv0, vhv1);
        Ib = b4a_lut_hermite_val(p + 1u * fn_stride, row_step, vhu0, vhu1, vhv0, vhv1);
        if (is_rev) {
            Id = -(Id + Ib);
            Qd = -(Qg + Qb + Qd);
        }
    } else {
        float64x2_t vdhu0, vdhu1, vdhv0, vdhv1;
        b4a_lut_basis_deriv(u, v, &vdhu0, &vdhu1, &vdhv0, &vdhv1);
        double Id_g, Id_d, Ib_g, Ib_d;
        b4a_lut_hermite_val_grad(p + 0u * fn_stride, row_step, inv_dx,
                                 vhu0, vhu1, vdhu0, vdhu1, vhv0, vhv1, vdhv0, vdhv1,
                                 &Id, &Id_g, &Id_d);
        b4a_lut_hermite_val_grad(p + 1u * fn_stride, row_step, inv_dx,
                                 vhu0, vhu1, vdhu0, vdhu1, vhv0, vhv1, vdhv0, vdhv1,
                                 &Ib, &Ib_g, &Ib_d);
        if (is_rev) {
            double Is_p   = -(Id + Ib);
            double Is_g_p = -(Id_g + Ib_g);
            double Is_d_p = -(Id_d + Ib_d);
            Id   = Is_p;
            Id_d = -(Is_g_p + Is_d_p);
            Id_g = Is_g_p;
            Ib_d = -(Ib_g + Ib_d);
            Qd   = -(Qg + Qb + Qd);
        }
        sp->von = lut->protoPPs[gid].vth0_signed;
        c->cd_g = is_rev ? -Id_g : Id_g;
        c->cd_d = is_rev ? -Id_d : Id_d;
        c->cd_b = 0.0;
        c->cb_g = Ib_g;
        c->cb_d = Ib_d;
        c->cb_b = 0.0;
    }

    int st = c->stateBase;
    double cqbody, cqgate, cqdrn;
    if (same_step && c->stamp_valid) {
        /* Reuse step history implicitly stored in l2->base_cq* - ag0 * l2->q*_st */
        cqbody = l2->base_cqb + ag0 * (Qb - l2->qb_st);
        cqgate = l2->base_cqg + ag0 * (Qg - l2->qg_st);
        cqdrn  = l2->base_cqd + ag0 * (Qd - l2->qd_st);
    } else if (__builtin_expect(s1 != NULL, 1)) {
        if (is_gear3) {
            cqbody = ag3 * s3[st + 11] + ag2 * s2[st + 11] + ag1 * s1[st + 11] + ag0 * Qb;
            cqgate = ag3 * s3[st + 13] + ag2 * s2[st + 13] + ag1 * s1[st + 13] + ag0 * Qg;
            cqdrn  = ag3 * s3[st + 15] + ag2 * s2[st + 15] + ag1 * s1[st + 15] + ag0 * Qd;
        } else if (is_gear2) {
            cqbody = ag2 * s2[st + 11] + ag1 * s1[st + 11] + ag0 * Qb;
            cqgate = ag2 * s2[st + 13] + ag1 * s1[st + 13] + ag0 * Qg;
            cqdrn  = ag2 * s2[st + 15] + ag1 * s1[st + 15] + ag0 * Qd;
        } else if (is_trap2) {
            cqbody = -s1[st + 12] * ag1 + ag0 * (Qb - s1[st + 11]);
            cqgate = -s1[st + 14] * ag1 + ag0 * (Qg - s1[st + 13]);
            cqdrn  = -s1[st + 16] * ag1 + ag0 * (Qd - s1[st + 15]);
        } else {
            cqbody = ag1 * s1[st + 11] + ag0 * Qb;
            cqgate = ag1 * s1[st + 13] + ag0 * Qg;
            cqdrn  = ag1 * s1[st + 15] + ag0 * Qd;
        }
    } else {
        cqbody = ag0 * Qb;
        cqgate = ag0 * Qg;
        cqdrn  = ag0 * Qd;
    }

    double vbd = vbs - vds;
    s0[st + 0]  = vbd;
    s0[st + 1]  = vbs;
    s0[st + 2]  = vgs;
    s0[st + 3]  = vds;
    s0[st + 11] = Qb;
    s0[st + 12] = cqbody;
    s0[st + 13] = Qg;
    s0[st + 14] = cqgate;
    s0[st + 15] = Qd;
    s0[st + 16] = cqdrn;

    l2->qb_st    = Qb;
    l2->qg_st    = Qg;
    l2->qd_st    = Qd;
    l2->base_cqb = cqbody;
    l2->base_cqg = cqgate;
    l2->base_cqd = cqdrn;
    l2->a_vds    = vds;
    l2->a_vgs    = vgs;
    l2->a_vbs    = vbs;
    l2->a_vbd    = vbd;

    c->last_vds  = vds;
    c->last_vgs  = vgs;
    c->last_vbs  = vbs;
    c->Idtot     = is_rev ? -Id : Id;
    c->Ibtot     = Ib;
    l2->base_Idtot = c->Idtot;
    l2->base_Ibtot = Ib;

    double vm_type = sp->m * c->type;
    double r_g_pos = cqgate * vm_type;
    double r_d     = -(Id + cqdrn) * vm_type;
    double r_b     = -(Ib + cqbody) * vm_type;
    double r_s     = r_g_pos - (r_d + r_b);

    if (out_rd)     *out_rd     = r_d;
    if (out_rg_pos) *out_rg_pos = r_g_pos;
    if (out_rb)     *out_rb     = r_b;
    if (out_rs)     *out_rs     = r_s;

    if (c->phys_valid) {
        /* Re-anchor cached DC & charge intercepts at (vds, vgs, vbs) so stationary cache stays valid */
        double g44   = l2->mdc44 - (c->has_dint ? sp->mgd : 0.0);
        double vds_u = vds * c->type;
        double vgs_u = vgs * c->type;
        double vbs_u = vbs * c->type;
        double vgb   = vgs - vbs;
        l2->mdc_rhsd = (-Id * vm_type) + (g44 * vds_u + l2->mdc46 * vgs_u - l2->mdc48 * vbs_u);
        l2->mdc_rhsb = (-Ib * vm_type) + (l2->mdc58 * vds_u + l2->mdc59 * vgs_u + l2->mdc61 * vbs_u);
        l2->mdc_rhss = -(l2->mdc_rhsd + l2->mdc_rhsb);
        l2->q_lin_g  = -l2->Cggb * vgb + l2->Cgdb * vbd + l2->Cgsb * vbs;
        l2->q_lin_d  = -l2->Cdgb * vgb + l2->Cddb * vbd + l2->Cdsb * vbs;
        l2->q_lin_b  = -l2->Cbgb * vgb + l2->Cbdb * vbd + l2->Cbsb * vbs;
    }
    return 1;
}

#endif /* B4_ARM64_LUT_TYPES_DEFINED */
#endif /* NGSPICE_OPT_APPLE */
#endif /* NGSPICE_BSIM4_LUT_ARM64_H */
