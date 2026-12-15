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
static __attribute__((noinline, unused)) void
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

static __attribute__((noinline, cold, unused)) void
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

typedef struct __attribute__((aligned(64))) {
    float64x2_t vhu0, vhu1, vhv0, vhv1;
} B4ALutBasisVal;

typedef struct __attribute__((aligned(64))) {
    float64x2_t vdhu0, vdhu1, vdhv0, vdhv1;
} B4ALutBasisDeriv;

/* Evaluate value + analytical (df/dx, df/dy) at cell base pointer p using NEON FMA.
 * Collapses row p before loading row q to keep live NEON registers <= 16 (0 spills). */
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

    float64x2_t r0 = vfmaq_laneq_f64(vmulq_laneq_f64(a00, vhv0, 0), a01, vhv0, 1);
    r0 = vfmaq_laneq_f64(r0, b00, vhv1, 0);
    r0 = vfmaq_laneq_f64(r0, b01, vhv1, 1);

    float64x2_t dr0 = vfmaq_laneq_f64(vmulq_laneq_f64(a00, vdhv0, 0), a01, vdhv0, 1);
    dr0 = vfmaq_laneq_f64(dr0, b00, vdhv1, 0);
    dr0 = vfmaq_laneq_f64(dr0, b01, vdhv1, 1);

    float64x2_t pv  = vmulq_f64(vhu0,  r0);
    float64x2_t pfx = vmulq_f64(vdhu0, r0);
    float64x2_t pfy = vmulq_f64(vhu0,  dr0);

    float64x2_t a10 = vld1q_f64(q + 0);
    float64x2_t b10 = vld1q_f64(q + 2);
    float64x2_t a11 = vld1q_f64(q + 4);
    float64x2_t b11 = vld1q_f64(q + 6);

    float64x2_t r1 = vfmaq_laneq_f64(vmulq_laneq_f64(a10, vhv0, 0), a11, vhv0, 1);
    r1 = vfmaq_laneq_f64(r1, b10, vhv1, 0);
    r1 = vfmaq_laneq_f64(r1, b11, vhv1, 1);

    float64x2_t dr1 = vfmaq_laneq_f64(vmulq_laneq_f64(a10, vdhv0, 0), a11, vdhv0, 1);
    dr1 = vfmaq_laneq_f64(dr1, b10, vdhv1, 0);
    dr1 = vfmaq_laneq_f64(dr1, b11, vdhv1, 1);

    *out_val = vaddvq_f64(vfmaq_f64(pv,  vhu1,  r1));
    *out_fx  = vaddvq_f64(vfmaq_f64(pfx, vdhu1, r1))  * inv_dx;
    *out_fy  = vaddvq_f64(vfmaq_f64(pfy, vhu1,  dr1)) * inv_dx;
}

/* Interleaved pair of Hermite val+grad evaluations sharing the same (u, v) basis.
 * Marked noinline so GCC allocates each pair independently (<= 20 NEON regs, 0 Q-spills)
 * while saturating X925's 6 unified FMA pipes (8-12 independent chains). */
static __attribute__((noinline, unused)) void
b4a_lut_hermite_val_grad_pair(
    const double * restrict pA,
    const double * restrict pB,
    size_t row_step,
    double inv_dx,
    const B4ALutBasisVal * restrict bv,
    const B4ALutBasisDeriv * restrict bd,
    double * restrict out6)
{
    const double * restrict qA = pA + row_step;
    const double * restrict qB = pB + row_step;

    const float64x2_t vhv0  = bv->vhv0,  vhv1  = bv->vhv1;
    const float64x2_t vdhv0 = bd->vdhv0, vdhv1 = bd->vdhv1;

    /* Row p for both functions A and B */
    float64x2_t a00A = vld1q_f64(pA + 0);
    float64x2_t a01A = vld1q_f64(pA + 4);
    float64x2_t a00B = vld1q_f64(pB + 0);
    float64x2_t a01B = vld1q_f64(pB + 4);

    float64x2_t r0A  = vfmaq_laneq_f64(vmulq_laneq_f64(a00A, vhv0,  0), a01A, vhv0,  1);
    float64x2_t dr0A = vfmaq_laneq_f64(vmulq_laneq_f64(a00A, vdhv0, 0), a01A, vdhv0, 1);
    float64x2_t r0B  = vfmaq_laneq_f64(vmulq_laneq_f64(a00B, vhv0,  0), a01B, vhv0,  1);
    float64x2_t dr0B = vfmaq_laneq_f64(vmulq_laneq_f64(a00B, vdhv0, 0), a01B, vdhv0, 1);

    float64x2_t b00A = vld1q_f64(pA + 2);
    float64x2_t b01A = vld1q_f64(pA + 6);
    float64x2_t b00B = vld1q_f64(pB + 2);
    float64x2_t b01B = vld1q_f64(pB + 6);

    r0A  = vfmaq_laneq_f64(vfmaq_laneq_f64(r0A,  b00A, vhv1,  0), b01A, vhv1,  1);
    dr0A = vfmaq_laneq_f64(vfmaq_laneq_f64(dr0A, b00A, vdhv1, 0), b01A, vdhv1, 1);
    r0B  = vfmaq_laneq_f64(vfmaq_laneq_f64(r0B,  b00B, vhv1,  0), b01B, vhv1,  1);
    dr0B = vfmaq_laneq_f64(vfmaq_laneq_f64(dr0B, b00B, vdhv1, 0), b01B, vdhv1, 1);

    float64x2_t vhu0  = bv->vhu0;
    float64x2_t vdhu0 = bd->vdhu0;
    float64x2_t pvA  = vmulq_f64(vhu0,  r0A);
    float64x2_t pfxA = vmulq_f64(vdhu0, r0A);
    float64x2_t pfyA = vmulq_f64(vhu0,  dr0A);
    float64x2_t pvB  = vmulq_f64(vhu0,  r0B);
    float64x2_t pfxB = vmulq_f64(vdhu0, r0B);
    float64x2_t pfyB = vmulq_f64(vhu0,  dr0B);

    /* Row q for both functions A and B */
    float64x2_t a10A = vld1q_f64(qA + 0);
    float64x2_t a11A = vld1q_f64(qA + 4);
    float64x2_t a10B = vld1q_f64(qB + 0);
    float64x2_t a11B = vld1q_f64(qB + 4);

    float64x2_t r1A  = vfmaq_laneq_f64(vmulq_laneq_f64(a10A, vhv0,  0), a11A, vhv0,  1);
    float64x2_t dr1A = vfmaq_laneq_f64(vmulq_laneq_f64(a10A, vdhv0, 0), a11A, vdhv0, 1);
    float64x2_t r1B  = vfmaq_laneq_f64(vmulq_laneq_f64(a10B, vhv0,  0), a11B, vhv0,  1);
    float64x2_t dr1B = vfmaq_laneq_f64(vmulq_laneq_f64(a10B, vdhv0, 0), a11B, vdhv0, 1);

    float64x2_t b10A = vld1q_f64(qA + 2);
    float64x2_t b11A = vld1q_f64(qA + 6);
    float64x2_t b10B = vld1q_f64(qB + 2);
    float64x2_t b11B = vld1q_f64(qB + 6);

    r1A  = vfmaq_laneq_f64(vfmaq_laneq_f64(r1A,  b10A, vhv1,  0), b11A, vhv1,  1);
    dr1A = vfmaq_laneq_f64(vfmaq_laneq_f64(dr1A, b10A, vdhv1, 0), b11A, vdhv1, 1);
    r1B  = vfmaq_laneq_f64(vfmaq_laneq_f64(r1B,  b10B, vhv1,  0), b11B, vhv1,  1);
    dr1B = vfmaq_laneq_f64(vfmaq_laneq_f64(dr1B, b10B, vdhv1, 0), b11B, vdhv1, 1);

    float64x2_t vhu1  = bv->vhu1;
    float64x2_t vdhu1 = bd->vdhu1;
    out6[0] = vaddvq_f64(vfmaq_f64(pvA,  vhu1,  r1A));
    out6[1] = vaddvq_f64(vfmaq_f64(pfxA, vdhu1, r1A))  * inv_dx;
    out6[2] = vaddvq_f64(vfmaq_f64(pfyA, vhu1,  dr1A)) * inv_dx;
    out6[3] = vaddvq_f64(vfmaq_f64(pvB,  vhu1,  r1B));
    out6[4] = vaddvq_f64(vfmaq_f64(pfxB, vdhu1, r1B))  * inv_dx;
    out6[5] = vaddvq_f64(vfmaq_f64(pfyB, vhu1,  dr1B)) * inv_dx;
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

/* Single-instance 5-function val+grad evaluator (interleaved pairs (0,1), (2,3) then 4).
 * Computes basis locally and keeps <= 22 NEON regs across all 5 functions -> 0 Q-spills. */
static __attribute__((noinline, unused)) void
b4a_lut_hermite5_vg_1x(
    const double * restrict p,
    size_t fn_stride,
    size_t row_step,
    double inv_dx,
    double u, double v,
    double out15[15])
{
    float64x2_t vhu0, vhu1, vhv0, vhv1;
    float64x2_t vdhu0, vdhu1, vdhv0, vdhv1;
    b4a_lut_basis_val(u, v, &vhu0, &vhu1, &vhv0, &vhv1);
    b4a_lut_basis_deriv(u, v, &vdhu0, &vdhu1, &vdhv0, &vdhv1);

    /* Interleaved pairs: (fn=0,1) then (fn=2,3) — 8-12 FMA chains, 0 spills */
    for (int fn = 0; fn < 4; fn += 2) {
        const double * restrict pA = p + (size_t)fn * fn_stride;
        const double * restrict pB = pA + fn_stride;
        const double * restrict qA = pA + row_step;
        const double * restrict qB = pB + row_step;

        float64x2_t a00A = vld1q_f64(pA + 0), a01A = vld1q_f64(pA + 4);
        float64x2_t a00B = vld1q_f64(pB + 0), a01B = vld1q_f64(pB + 4);
        float64x2_t r0A  = vfmaq_laneq_f64(vmulq_laneq_f64(a00A, vhv0,  0), a01A, vhv0,  1);
        float64x2_t dr0A = vfmaq_laneq_f64(vmulq_laneq_f64(a00A, vdhv0, 0), a01A, vdhv0, 1);
        float64x2_t r0B  = vfmaq_laneq_f64(vmulq_laneq_f64(a00B, vhv0,  0), a01B, vhv0,  1);
        float64x2_t dr0B = vfmaq_laneq_f64(vmulq_laneq_f64(a00B, vdhv0, 0), a01B, vdhv0, 1);

        float64x2_t b00A = vld1q_f64(pA + 2), b01A = vld1q_f64(pA + 6);
        float64x2_t b00B = vld1q_f64(pB + 2), b01B = vld1q_f64(pB + 6);
        r0A  = vfmaq_laneq_f64(vfmaq_laneq_f64(r0A,  b00A, vhv1,  0), b01A, vhv1,  1);
        dr0A = vfmaq_laneq_f64(vfmaq_laneq_f64(dr0A, b00A, vdhv1, 0), b01A, vdhv1, 1);
        r0B  = vfmaq_laneq_f64(vfmaq_laneq_f64(r0B,  b00B, vhv1,  0), b01B, vhv1,  1);
        dr0B = vfmaq_laneq_f64(vfmaq_laneq_f64(dr0B, b00B, vdhv1, 0), b01B, vdhv1, 1);

        float64x2_t pvA  = vmulq_f64(vhu0,  r0A);
        float64x2_t pfxA = vmulq_f64(vdhu0, r0A);
        float64x2_t pfyA = vmulq_f64(vhu0,  dr0A);
        float64x2_t pvB  = vmulq_f64(vhu0,  r0B);
        float64x2_t pfxB = vmulq_f64(vdhu0, r0B);
        float64x2_t pfyB = vmulq_f64(vhu0,  dr0B);

        float64x2_t a10A = vld1q_f64(qA + 0), a11A = vld1q_f64(qA + 4);
        float64x2_t a10B = vld1q_f64(qB + 0), a11B = vld1q_f64(qB + 4);
        float64x2_t r1A  = vfmaq_laneq_f64(vmulq_laneq_f64(a10A, vhv0,  0), a11A, vhv0,  1);
        float64x2_t dr1A = vfmaq_laneq_f64(vmulq_laneq_f64(a10A, vdhv0, 0), a11A, vdhv0, 1);
        float64x2_t r1B  = vfmaq_laneq_f64(vmulq_laneq_f64(a10B, vhv0,  0), a11B, vhv0,  1);
        float64x2_t dr1B = vfmaq_laneq_f64(vmulq_laneq_f64(a10B, vdhv0, 0), a11B, vdhv0, 1);

        float64x2_t b10A = vld1q_f64(qA + 2), b11A = vld1q_f64(qA + 6);
        float64x2_t b10B = vld1q_f64(qB + 2), b11B = vld1q_f64(qB + 6);
        r1A  = vfmaq_laneq_f64(vfmaq_laneq_f64(r1A,  b10A, vhv1,  0), b11A, vhv1,  1);
        dr1A = vfmaq_laneq_f64(vfmaq_laneq_f64(dr1A, b10A, vdhv1, 0), b11A, vdhv1, 1);
        r1B  = vfmaq_laneq_f64(vfmaq_laneq_f64(r1B,  b10B, vhv1,  0), b11B, vhv1,  1);
        dr1B = vfmaq_laneq_f64(vfmaq_laneq_f64(dr1B, b10B, vdhv1, 0), b11B, vdhv1, 1);

        double *o = out15 + fn * 3;
        o[0] = vaddvq_f64(vfmaq_f64(pvA,  vhu1,  r1A));
        o[1] = vaddvq_f64(vfmaq_f64(pfxA, vdhu1, r1A))  * inv_dx;
        o[2] = vaddvq_f64(vfmaq_f64(pfyA, vhu1,  dr1A)) * inv_dx;
        o[3] = vaddvq_f64(vfmaq_f64(pvB,  vhu1,  r1B));
        o[4] = vaddvq_f64(vfmaq_f64(pfxB, vdhu1, r1B))  * inv_dx;
        o[5] = vaddvq_f64(vfmaq_f64(pfyB, vhu1,  dr1B)) * inv_dx;
    }

    /* Function 4 (Qb) */
    b4a_lut_hermite_val_grad(
        p + 4u * fn_stride, row_step, inv_dx,
        vhu0, vhu1, vdhu0, vdhu1, vhv0, vhv1, vdhv0, vdhv1,
        &out15[12], &out15[13], &out15[14]);
}

/*
 * Full Newton-Raphson 2D Bicubic Hermite LUT evaluator for one rail-tied transistor.
 * Marked noinline to prevent bloating BSIM4v5/v6evalAppleGroupList, and uses
 * b4a_lut_hermite5_vg_1x (interleaved pairs) to eliminate NEON Q-spills completely.
 * Returns 1 if evaluated via LUT, 0 if out-of-bounds, non-(z==0), or unbuilt in parallel.
 */
static __attribute__((noinline, unused)) int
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

    const int nd = lut->nd;
    const size_t fn_stride = lut->fn_stride;
    const size_t row_step  = (size_t)nd * 4u;
    const double *p = pool + (size_t)gid * lut->geom_stride + (size_t)(ix * nd + iy) * 4u;

    double vals[15];
    b4a_lut_hermite5_vg_1x(p, fn_stride, row_step, inv_dx, u, v, vals);

    /* Pass 1: Commit DC currents (Id, Ib) */
    {
        double Id = vals[0], Id_g = vals[1], Id_d = vals[2];
        double Ib = vals[3], Ib_g = vals[4], Ib_d = vals[5];

        if (is_rev) {
            double Is_p   = -(Id + Ib);
            double Is_g_p = -(Id_g + Ib_g);
            double Is_d_p = -(Id_d + Ib_d);
            Id   = Is_p;
            Id_d = -(Is_g_p + Is_d_p);
            Id_g = Is_g_p;
            Ib_d = -(Ib_g + Ib_d);
        }

        double vm      = sp->m;
        double vm_type = vm * c->type;
        sp->von     = lut->protoPPs[gid].vth0_signed;
        c->last_vds = vds;
        c->last_vgs = vgs;
        c->last_vbs = vbs;

        l2->m     = vm;
        l2->mtype = vm_type;
        l2->a_vds = vds;
        l2->a_vgs = vgs;
        l2->a_vbs = vbs;
        l2->a_vbd = vbs - vds;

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
    }

    /* Pass 2: Commit C-V charges (Qg, Qd, Qb) */
    {
        double Qg = vals[6],  Qg_g = vals[7],  Qg_d = vals[8];
        double Qd = vals[9],  Qd_g = vals[10], Qd_d = vals[11];
        double Qb = vals[12], Qb_g = vals[13], Qb_d = vals[14];

        if (is_rev) {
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

        l2->q_lin_g = -Cggb * vgb + Cgdb * vbd + Cgsb * vbs;
        l2->q_lin_d = -Cdgb * vgb + Cddb * vbd + Cdsb * vbs;
        l2->q_lin_b = -Cbgb * vgb + Cbdb * vbd + Cbsb * vbs;
    }

    if (__builtin_expect(s1 != NULL, 1)) {
        bsim4_apple_l2_assemble_one(c, l2, sp, vds, vgs, vbs, 0,
                                    ag0, ag1, ag2, ag3,
                                    is_gear3, is_gear2, is_trap2,
                                    s0, s1, s2, s3);
    } else {
        int st = c->stateBase;
        s0[st + 0]  = vbs - vds;
        s0[st + 1]  = vbs;
        s0[st + 2]  = vgs;
        s0[st + 3]  = vds;
        s0[st + 11] = l2->qb_st;
        s0[st + 12] = 0.0;
        s0[st + 13] = l2->qg_st;
        s0[st + 14] = 0.0;
        s0[st + 15] = l2->qd_st;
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

/* Cold helper for !c->phys_valid slopes in b4a_lut_eval_one_rhs_only (keeps hot path 0-spill) */
static __attribute__((noinline, cold, unused)) void
b4a_lut_rhs_cold_slopes(
    const BSIM4Arm64LutSet * restrict lut,
    int gid,
    const double * restrict p,
    size_t fn_stride,
    size_t row_step,
    double inv_dx,
    double u, double v,
    int is_rev,
    BSIM4AppleCheck * restrict c,
    BSIM4AppleStamp * restrict sp,
    double * restrict out_Id,
    double * restrict out_Ib)
{
    B4ALutBasisVal   bv;
    B4ALutBasisDeriv bd;
    b4a_lut_basis_val(u, v, &bv.vhu0, &bv.vhu1, &bv.vhv0, &bv.vhv1);
    b4a_lut_basis_deriv(u, v, &bd.vdhu0, &bd.vdhu1, &bd.vdhv0, &bd.vdhv1);
    double dc6[6];
    b4a_lut_hermite_val_grad_pair(p + 0u * fn_stride, p + 1u * fn_stride,
                                  row_step, inv_dx, &bv, &bd, dc6);
    double Id = dc6[0], Id_g = dc6[1], Id_d = dc6[2];
    double Ib = dc6[3], Ib_g = dc6[4], Ib_d = dc6[5];
    if (is_rev) {
        double Is_p   = -(Id + Ib);
        double Is_g_p = -(Id_g + Ib_g);
        double Is_d_p = -(Id_d + Ib_d);
        Id   = Is_p;
        Id_d = -(Is_g_p + Is_d_p);
        Id_g = Is_g_p;
        Ib_d = -(Ib_g + Ib_d);
    }
    sp->von = lut->protoPPs[gid].vth0_signed;
    c->cd_g = is_rev ? -Id_g : Id_g;
    c->cd_d = is_rev ? -Id_d : Id_d;
    c->cd_b = 0.0;
    c->cb_g = Ib_g;
    c->cb_d = Ib_d;
    c->cb_b = 0.0;
    *out_Id = Id;
    *out_Ib = Ib;
}

/*
 * Fast RHS-Only 2D Bicubic Hermite LUT evaluator for Modified-Newton (Chord) iterations.
 * Marked noinline to keep callers small and spill-free.
 * Returns 1 if evaluated via LUT, 0 otherwise.
 */
static __attribute__((noinline, unused)) int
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
        b4a_lut_rhs_cold_slopes(lut, gid, p, fn_stride, row_step, inv_dx,
                                u, v, is_rev, c, sp, &Id, &Ib);
        if (is_rev)
            Qd = -(Qg + Qb + Qd);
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

/* ========================================================================= */
/* Batched 6x128-bit ARM64 NEON 2D Bicubic Hermite LUT Evaluators (Chunk=12) */
/* Tuned for NVIDIA N1X Cortex-X925 (6 unified FP/FMA pipes, 0 Q-spills)     */
/* ========================================================================= */

/* 6x128-bit vectorized grid index + Hermite value basis (and optional deriv basis)
 * for nh in [1..12] hit instances. Separates u and v passes (3 vectors each = 6 lanes)
 * to keep live NEON registers <= 20 (0 Q-spills) while saturating X925's 6 pipes. */
static __attribute__((noinline, unused)) void
b4a_lut_batch_idx_basis(
    int nh,
    const double * restrict x_arr,
    const double * restrict y_arr,
    double x_min2d,
    double inv_dx,
    int ng2d_m2,
    int nd_m2,
    int need_deriv,
    int64_t * restrict ix_arr,
    int64_t * restrict iy_arr,
    B4ALutBasisVal * restrict bv,
    B4ALutBasisDeriv * restrict bd)
{
    const float64x2_t vinvdx = vdupq_n_f64(inv_dx);
    const float64x2_t vzero  = vdupq_n_f64(0.0);
    const float64x2_t v1     = vdupq_n_f64(1.0);
    const float64x2_t v3     = vdupq_n_f64(3.0);
    const float64x2_t vn2    = vdupq_n_f64(-2.0);

    const int nv = (nh + 1) >> 1; /* 1..6 pairs = up to 12 lanes */

    /* Pass A: x -> ix, u, vhu0/vhu1 (+ optional vdhu0/vdhu1) in 2-pair (4-lane) blocks -> 0 spills */
    {
        const float64x2_t vx_min = vdupq_n_f64(x_min2d);
        const float64x2_t vng_m2 = vdupq_n_f64((double)ng2d_m2);
        int k = 0;
        for (; k + 2 <= nv; k += 2) {
            int b0 = 2 * k;
            float64x2_t fx0 = vmulq_f64(vsubq_f64(vld1q_f64(x_arr + b0 + 0), vx_min), vinvdx);
            float64x2_t fx1 = vmulq_f64(vsubq_f64(vld1q_f64(x_arr + b0 + 2), vx_min), vinvdx);

            float64x2_t ix0 = vmaxnmq_f64(vzero, vminnmq_f64(vng_m2, vrndmq_f64(fx0)));
            float64x2_t ix1 = vmaxnmq_f64(vzero, vminnmq_f64(vng_m2, vrndmq_f64(fx1)));

            vst1q_s64(ix_arr + b0 + 0, vcvtq_s64_f64(ix0));
            vst1q_s64(ix_arr + b0 + 2, vcvtq_s64_f64(ix1));

            float64x2_t u0   = vsubq_f64(fx0, ix0), u1   = vsubq_f64(fx1, ix1);
            float64x2_t u0_2 = vmulq_f64(u0, u0),   u1_2 = vmulq_f64(u1, u1);
            {
                float64x2_t u0_3  = vmulq_f64(u0_2, u0), u1_3 = vmulq_f64(u1_2, u1);
                float64x2_t h01_0 = vfmaq_f64(vmulq_f64(v3, u0_2), vn2, u0_3);
                float64x2_t h01_1 = vfmaq_f64(vmulq_f64(v3, u1_2), vn2, u1_3);
                float64x2_t h00_0 = vsubq_f64(v1, h01_0);
                float64x2_t h00_1 = vsubq_f64(v1, h01_1);
                float64x2_t h11_0 = vsubq_f64(u0_3, u0_2);
                float64x2_t h11_1 = vsubq_f64(u1_3, u1_2);
                float64x2_t h10_0 = vaddq_f64(u0, vsubq_f64(h11_0, u0_2));
                float64x2_t h10_1 = vaddq_f64(u1, vsubq_f64(h11_1, u1_2));

                bv[b0 + 0].vhu0 = vzip1q_f64(h00_0, h10_0); bv[b0 + 1].vhu0 = vzip2q_f64(h00_0, h10_0);
                bv[b0 + 0].vhu1 = vzip1q_f64(h01_0, h11_0); bv[b0 + 1].vhu1 = vzip2q_f64(h01_0, h11_0);
                bv[b0 + 2].vhu0 = vzip1q_f64(h00_1, h10_1); bv[b0 + 3].vhu0 = vzip2q_f64(h00_1, h10_1);
                bv[b0 + 2].vhu1 = vzip1q_f64(h01_1, h11_1); bv[b0 + 3].vhu1 = vzip2q_f64(h01_1, h11_1);
            }
            if (need_deriv) {
                float64x2_t v6    = vdupq_n_f64(6.0);
                float64x2_t d01_0 = vmulq_f64(v6, vsubq_f64(u0, u0_2));
                float64x2_t d01_1 = vmulq_f64(v6, vsubq_f64(u1, u1_2));
                float64x2_t d11_0 = vfmaq_f64(vmulq_f64(vn2, u0), v3, u0_2);
                float64x2_t d11_1 = vfmaq_f64(vmulq_f64(vn2, u1), v3, u1_2);
                float64x2_t d10_0 = vsubq_f64(vaddq_f64(v1, d11_0), vaddq_f64(u0, u0));
                float64x2_t d10_1 = vsubq_f64(vaddq_f64(v1, d11_1), vaddq_f64(u1, u1));

                bd[b0 + 0].vdhu0 = vzip1q_f64(vnegq_f64(d01_0), d10_0); bd[b0 + 0].vdhu1 = vzip1q_f64(d01_0, d11_0);
                bd[b0 + 1].vdhu0 = vzip2q_f64(vnegq_f64(d01_0), d10_0); bd[b0 + 1].vdhu1 = vzip2q_f64(d01_0, d11_0);
                bd[b0 + 2].vdhu0 = vzip1q_f64(vnegq_f64(d01_1), d10_1); bd[b0 + 2].vdhu1 = vzip1q_f64(d01_1, d11_1);
                bd[b0 + 3].vdhu0 = vzip2q_f64(vnegq_f64(d01_1), d10_1); bd[b0 + 3].vdhu1 = vzip2q_f64(d01_1, d11_1);
            }
        }
    for (; k < nv; k++) {
        int b0 = 2 * k;
        float64x2_t fx  = vmulq_f64(vsubq_f64(vld1q_f64(x_arr + b0), vx_min), vinvdx);
        float64x2_t ixd = vmaxnmq_f64(vzero, vminnmq_f64(vng_m2, vrndmq_f64(fx)));
        vst1q_s64(ix_arr + b0, vcvtq_s64_f64(ixd));
        float64x2_t u = vsubq_f64(fx, ixd);
        float64x2_t u2 = vmulq_f64(u, u), u3 = vmulq_f64(u2, u);
        float64x2_t h01 = vfmaq_f64(vmulq_f64(v3, u2), vn2, u3);
        float64x2_t h00 = vsubq_f64(v1, h01);
        float64x2_t h11 = vsubq_f64(u3, u2);
        float64x2_t h10 = vaddq_f64(u, vsubq_f64(h11, u2));
        bv[b0 + 0].vhu0 = vzip1q_f64(h00, h10); bv[b0 + 0].vhu1 = vzip1q_f64(h01, h11);
        bv[b0 + 1].vhu0 = vzip2q_f64(h00, h10); bv[b0 + 1].vhu1 = vzip2q_f64(h01, h11);
        if (need_deriv) {
            const float64x2_t v6 = vdupq_n_f64(6.0);
            float64x2_t d01 = vmulq_f64(v6, vsubq_f64(u, u2));
            float64x2_t d00 = vnegq_f64(d01);
            float64x2_t d11 = vfmaq_f64(vmulq_f64(vn2, u), v3, u2);
            float64x2_t d10 = vsubq_f64(vaddq_f64(v1, d11), vaddq_f64(u, u));
            bd[b0 + 0].vdhu0 = vzip1q_f64(d00, d10); bd[b0 + 0].vdhu1 = vzip1q_f64(d01, d11);
            bd[b0 + 1].vdhu0 = vzip2q_f64(d00, d10); bd[b0 + 1].vdhu1 = vzip2q_f64(d01, d11);
        }
    }
    }

    /* Pass B: y -> iy, v, vhv0/vhv1 (+ optional vdhv0/vdhv1) in 2-pair (4-lane) blocks -> 0 spills */
    {
        const float64x2_t vnd_m2 = vdupq_n_f64((double)nd_m2);
        int k = 0;
        for (; k + 2 <= nv; k += 2) {
            int b0 = 2 * k;
            float64x2_t fy0 = vmulq_f64(vld1q_f64(y_arr + b0 + 0), vinvdx);
            float64x2_t fy1 = vmulq_f64(vld1q_f64(y_arr + b0 + 2), vinvdx);

            float64x2_t iy0 = vmaxnmq_f64(vzero, vminnmq_f64(vnd_m2, vrndmq_f64(fy0)));
            float64x2_t iy1 = vmaxnmq_f64(vzero, vminnmq_f64(vnd_m2, vrndmq_f64(fy1)));

            vst1q_s64(iy_arr + b0 + 0, vcvtq_s64_f64(iy0));
            vst1q_s64(iy_arr + b0 + 2, vcvtq_s64_f64(iy1));

            float64x2_t v0   = vsubq_f64(fy0, iy0), v1v  = vsubq_f64(fy1, iy1);
            float64x2_t v0_2 = vmulq_f64(v0, v0),   v1_2 = vmulq_f64(v1v, v1v);
            {
                float64x2_t v0_3  = vmulq_f64(v0_2, v0), v1_3 = vmulq_f64(v1_2, v1v);
                float64x2_t h01_0 = vfmaq_f64(vmulq_f64(v3, v0_2), vn2, v0_3);
                float64x2_t h01_1 = vfmaq_f64(vmulq_f64(v3, v1_2), vn2, v1_3);
                float64x2_t h00_0 = vsubq_f64(v1, h01_0);
                float64x2_t h00_1 = vsubq_f64(v1, h01_1);
                float64x2_t h11_0 = vsubq_f64(v0_3, v0_2);
                float64x2_t h11_1 = vsubq_f64(v1_3, v1_2);
                float64x2_t h10_0 = vaddq_f64(v0, vsubq_f64(h11_0, v0_2));
                float64x2_t h10_1 = vaddq_f64(v1v, vsubq_f64(h11_1, v1_2));

                bv[b0 + 0].vhv0 = vzip1q_f64(h00_0, h01_0); bv[b0 + 1].vhv0 = vzip2q_f64(h00_0, h01_0);
                bv[b0 + 0].vhv1 = vzip1q_f64(h10_0, h11_0); bv[b0 + 1].vhv1 = vzip2q_f64(h10_0, h11_0);
                bv[b0 + 2].vhv0 = vzip1q_f64(h00_1, h01_1); bv[b0 + 3].vhv0 = vzip2q_f64(h00_1, h01_1);
                bv[b0 + 2].vhv1 = vzip1q_f64(h10_1, h11_1); bv[b0 + 3].vhv1 = vzip2q_f64(h10_1, h11_1);
            }
            if (need_deriv) {
                float64x2_t v6    = vdupq_n_f64(6.0);
                float64x2_t d01_0 = vmulq_f64(v6, vsubq_f64(v0, v0_2));
                float64x2_t d01_1 = vmulq_f64(v6, vsubq_f64(v1v, v1_2));
                float64x2_t d11_0 = vfmaq_f64(vmulq_f64(vn2, v0), v3, v0_2);
                float64x2_t d11_1 = vfmaq_f64(vmulq_f64(vn2, v1v), v3, v1_2);
                float64x2_t d10_0 = vsubq_f64(vaddq_f64(v1, d11_0), vaddq_f64(v0, v0));
                float64x2_t d10_1 = vsubq_f64(vaddq_f64(v1, d11_1), vaddq_f64(v1v, v1v));

                bd[b0 + 0].vdhv0 = vzip1q_f64(vnegq_f64(d01_0), d01_0); bd[b0 + 0].vdhv1 = vzip1q_f64(d10_0, d11_0);
                bd[b0 + 1].vdhv0 = vzip2q_f64(vnegq_f64(d01_0), d01_0); bd[b0 + 1].vdhv1 = vzip2q_f64(d10_0, d11_0);
                bd[b0 + 2].vdhv0 = vzip1q_f64(vnegq_f64(d01_1), d01_1); bd[b0 + 2].vdhv1 = vzip1q_f64(d10_1, d11_1);
                bd[b0 + 3].vdhv0 = vzip2q_f64(vnegq_f64(d01_1), d01_1); bd[b0 + 3].vdhv1 = vzip2q_f64(d10_1, d11_1);
            }
        }
    for (; k < nv; k++) {
        int b0 = 2 * k;
        float64x2_t fy  = vmulq_f64(vld1q_f64(y_arr + b0), vinvdx);
        float64x2_t iyd = vmaxnmq_f64(vzero, vminnmq_f64(vnd_m2, vrndmq_f64(fy)));
        vst1q_s64(iy_arr + b0, vcvtq_s64_f64(iyd));
        float64x2_t v = vsubq_f64(fy, iyd);
        float64x2_t v2 = vmulq_f64(v, v), v3v = vmulq_f64(v2, v);
        float64x2_t h01 = vfmaq_f64(vmulq_f64(v3, v2), vn2, v3v);
        float64x2_t h00 = vsubq_f64(v1, h01);
        float64x2_t h11 = vsubq_f64(v3v, v2);
        float64x2_t h10 = vaddq_f64(v, vsubq_f64(h11, v2));
        bv[b0 + 0].vhv0 = vzip1q_f64(h00, h01); bv[b0 + 0].vhv1 = vzip1q_f64(h10, h11);
        bv[b0 + 1].vhv0 = vzip2q_f64(h00, h01); bv[b0 + 1].vhv1 = vzip2q_f64(h10, h11);
        if (need_deriv) {
            const float64x2_t v6 = vdupq_n_f64(6.0);
            float64x2_t d01 = vmulq_f64(v6, vsubq_f64(v, v2));
            float64x2_t d00 = vnegq_f64(d01);
            float64x2_t d11 = vfmaq_f64(vmulq_f64(vn2, v), v3, v2);
            float64x2_t d10 = vsubq_f64(vaddq_f64(v1, d11), vaddq_f64(v, v));
            bd[b0 + 0].vdhv0 = vzip1q_f64(d00, d01); bd[b0 + 0].vdhv1 = vzip1q_f64(d10, d11);
            bd[b0 + 1].vdhv0 = vzip2q_f64(d00, d01); bd[b0 + 1].vdhv1 = vzip2q_f64(d10, d11);
        }
    }
    }
}

/* Interleaved 5-function val+grad evaluator for pairs of instances (h = 0,2,4,...) in one call.
 * Eliminates per-pair call overhead while keeping <= 22 NEON regs (0 Q-spills). */
static __attribute__((noinline, unused)) void
b4a_lut_hermite5_vg_2x_loop(
    const double * const * restrict cell_ptr,
    int nh_even,
    size_t fn_stride,
    size_t row_step,
    double inv_dx,
    const B4ALutBasisVal * restrict bv,
    const B4ALutBasisDeriv * restrict bd,
    double out_f[5][12],
    double out_fx[5][12],
    double out_fy[5][12])
{
    for (int h0 = 0; h0 < nh_even; h0 += 2) {
        const double * restrict p0 = cell_ptr[h0 + 0];
        const double * restrict p1 = cell_ptr[h0 + 1];
        const B4ALutBasisVal   * restrict bv0 = &bv[h0 + 0];
        const B4ALutBasisVal   * restrict bv1 = &bv[h0 + 1];
        const B4ALutBasisDeriv * restrict bd0 = &bd[h0 + 0];
        const B4ALutBasisDeriv * restrict bd1 = &bd[h0 + 1];

        const float64x2_t vhv0_0  = bv0->vhv0,  vhv1_0  = bv0->vhv1;
        const float64x2_t vdhv0_0 = bd0->vdhv0, vdhv1_0 = bd0->vdhv1;
        const float64x2_t vhv0_1  = bv1->vhv0,  vhv1_1  = bv1->vhv1;
        const float64x2_t vdhv0_1 = bd1->vdhv0, vdhv1_1 = bd1->vdhv1;

        for (int fn = 0; fn < 5; fn++) {
            const double * restrict a0 = p0 + (size_t)fn * fn_stride;
            const double * restrict a1 = p1 + (size_t)fn * fn_stride;
            const double * restrict q0 = a0 + row_step;
            const double * restrict q1 = a1 + row_step;

            float64x2_t x00 = vld1q_f64(a0 + 0), x01 = vld1q_f64(a0 + 4);
            float64x2_t y00 = vld1q_f64(a1 + 0), y01 = vld1q_f64(a1 + 4);
            float64x2_t r0_0  = vfmaq_laneq_f64(vmulq_laneq_f64(x00, vhv0_0,  0), x01, vhv0_0,  1);
            float64x2_t dr0_0 = vfmaq_laneq_f64(vmulq_laneq_f64(x00, vdhv0_0, 0), x01, vdhv0_0, 1);
            float64x2_t r0_1  = vfmaq_laneq_f64(vmulq_laneq_f64(y00, vhv0_1,  0), y01, vhv0_1,  1);
            float64x2_t dr0_1 = vfmaq_laneq_f64(vmulq_laneq_f64(y00, vdhv0_1, 0), y01, vdhv0_1, 1);

            float64x2_t xb0 = vld1q_f64(a0 + 2), xb1 = vld1q_f64(a0 + 6);
            float64x2_t yb0 = vld1q_f64(a1 + 2), yb1 = vld1q_f64(a1 + 6);
            r0_0  = vfmaq_laneq_f64(vfmaq_laneq_f64(r0_0,  xb0, vhv1_0,  0), xb1, vhv1_0,  1);
            dr0_0 = vfmaq_laneq_f64(vfmaq_laneq_f64(dr0_0, xb0, vdhv1_0, 0), xb1, vdhv1_0, 1);
            r0_1  = vfmaq_laneq_f64(vfmaq_laneq_f64(r0_1,  yb0, vhv1_1,  0), yb1, vhv1_1,  1);
            dr0_1 = vfmaq_laneq_f64(vfmaq_laneq_f64(dr0_1, yb0, vdhv1_1, 0), yb1, vdhv1_1, 1);

            float64x2_t u0_0 = bv0->vhu0, du0_0 = bd0->vdhu0;
            float64x2_t u0_1 = bv1->vhu0, du0_1 = bd1->vdhu0;
            float64x2_t pv0  = vmulq_f64(u0_0,  r0_0);
            float64x2_t pfx0 = vmulq_f64(du0_0, r0_0);
            float64x2_t pfy0 = vmulq_f64(u0_0,  dr0_0);
            float64x2_t pv1  = vmulq_f64(u0_1,  r0_1);
            float64x2_t pfx1 = vmulq_f64(du0_1, r0_1);
            float64x2_t pfy1 = vmulq_f64(u0_1,  dr0_1);

            float64x2_t x10 = vld1q_f64(q0 + 0), x11 = vld1q_f64(q0 + 4);
            float64x2_t y10 = vld1q_f64(q1 + 0), y11 = vld1q_f64(q1 + 4);
            float64x2_t r1_0  = vfmaq_laneq_f64(vmulq_laneq_f64(x10, vhv0_0,  0), x11, vhv0_0,  1);
            float64x2_t dr1_0 = vfmaq_laneq_f64(vmulq_laneq_f64(x10, vdhv0_0, 0), x11, vdhv0_0, 1);
            float64x2_t r1_1  = vfmaq_laneq_f64(vmulq_laneq_f64(y10, vhv0_1,  0), y11, vhv0_1,  1);
            float64x2_t dr1_1 = vfmaq_laneq_f64(vmulq_laneq_f64(y10, vdhv0_1, 0), y11, vdhv0_1, 1);

            float64x2_t xc0 = vld1q_f64(q0 + 2), xc1 = vld1q_f64(q0 + 6);
            float64x2_t yc0 = vld1q_f64(q1 + 2), yc1 = vld1q_f64(q1 + 6);
            r1_0  = vfmaq_laneq_f64(vfmaq_laneq_f64(r1_0,  xc0, vhv1_0,  0), xc1, vhv1_0,  1);
            dr1_0 = vfmaq_laneq_f64(vfmaq_laneq_f64(dr1_0, xc0, vdhv1_0, 0), xc1, vdhv1_0, 1);
            r1_1  = vfmaq_laneq_f64(vfmaq_laneq_f64(r1_1,  yc0, vhv1_1,  0), yc1, vhv1_1,  1);
            dr1_1 = vfmaq_laneq_f64(vfmaq_laneq_f64(dr1_1, yc0, vdhv1_1, 0), yc1, vdhv1_1, 1);

            float64x2_t u1_0 = bv0->vhu1, du1_0 = bd0->vdhu1;
            float64x2_t u1_1 = bv1->vhu1, du1_1 = bd1->vdhu1;
            out_f[fn][h0 + 0]  = vaddvq_f64(vfmaq_f64(pv0,  u1_0,  r1_0));
            out_fx[fn][h0 + 0] = vaddvq_f64(vfmaq_f64(pfx0, du1_0, r1_0))  * inv_dx;
            out_fy[fn][h0 + 0] = vaddvq_f64(vfmaq_f64(pfy0, u1_0,  dr1_0)) * inv_dx;
            out_f[fn][h0 + 1]  = vaddvq_f64(vfmaq_f64(pv1,  u1_1,  r1_1));
            out_fx[fn][h0 + 1] = vaddvq_f64(vfmaq_f64(pfx1, du1_1, r1_1))  * inv_dx;
            out_fy[fn][h0 + 1] = vaddvq_f64(vfmaq_f64(pfy1, u1_1,  dr1_1)) * inv_dx;
        }
    }
}

/* Helper macro for 1 row (p or q) Hermite contraction */
#define B4A_LUT_ROW_VAL(ptr, hv0, hv1) \
    vfmaq_laneq_f64( \
        vfmaq_laneq_f64( \
            vfmaq_laneq_f64(vmulq_laneq_f64(vld1q_f64((ptr) + 0), (hv0), 0), \
                            vld1q_f64((ptr) + 4), (hv0), 1), \
            vld1q_f64((ptr) + 2), (hv1), 0), \
        vld1q_f64((ptr) + 6), (hv1), 1)

/* Interleaved 5-function value-only evaluator for triples (h = 0,3,6,...) in one call (12 FMA chains, 0 spills). */
static __attribute__((noinline, unused)) void
b4a_lut_hermite5_val_3x_loop(
    const double * const * restrict cell_ptr,
    int nh_triples,
    size_t fn_stride,
    size_t row_step,
    const B4ALutBasisVal * restrict bv,
    double out_f[5][12])
{
    for (int h0 = 0; h0 < nh_triples; h0 += 3) {
        const double * restrict p0 = cell_ptr[h0 + 0];
        const double * restrict p1 = cell_ptr[h0 + 1];
        const double * restrict p2 = cell_ptr[h0 + 2];
        const B4ALutBasisVal * restrict bv0 = &bv[h0 + 0];
        const B4ALutBasisVal * restrict bv1 = &bv[h0 + 1];
        const B4ALutBasisVal * restrict bv2 = &bv[h0 + 2];

        const float64x2_t hv0_0 = bv0->vhv0, hv1_0 = bv0->vhv1;
        const float64x2_t hv0_1 = bv1->vhv0, hv1_1 = bv1->vhv1;
        const float64x2_t hv0_2 = bv2->vhv0, hv1_2 = bv2->vhv1;

        for (int fn = 0; fn < 4; fn += 2) {
            const double *a0 = p0 + (size_t)fn * fn_stride;
            const double *b0 = a0 + fn_stride;
            const double *a1 = p1 + (size_t)fn * fn_stride;
            const double *b1 = a1 + fn_stride;
            const double *a2 = p2 + (size_t)fn * fn_stride;
            const double *b2 = a2 + fn_stride;

            float64x2_t r0a0 = B4A_LUT_ROW_VAL(a0, hv0_0, hv1_0);
            float64x2_t r0b0 = B4A_LUT_ROW_VAL(b0, hv0_0, hv1_0);
            float64x2_t r0a1 = B4A_LUT_ROW_VAL(a1, hv0_1, hv1_1);
            float64x2_t r0b1 = B4A_LUT_ROW_VAL(b1, hv0_1, hv1_1);
            float64x2_t r0a2 = B4A_LUT_ROW_VAL(a2, hv0_2, hv1_2);
            float64x2_t r0b2 = B4A_LUT_ROW_VAL(b2, hv0_2, hv1_2);

            float64x2_t hu0_0 = bv0->vhu0, hu0_1 = bv1->vhu0, hu0_2 = bv2->vhu0;
            float64x2_t pa0 = vmulq_f64(hu0_0, r0a0), pb0 = vmulq_f64(hu0_0, r0b0);
            float64x2_t pa1 = vmulq_f64(hu0_1, r0a1), pb1 = vmulq_f64(hu0_1, r0b1);
            float64x2_t pa2 = vmulq_f64(hu0_2, r0a2), pb2 = vmulq_f64(hu0_2, r0b2);

            float64x2_t r1a0 = B4A_LUT_ROW_VAL(a0 + row_step, hv0_0, hv1_0);
            float64x2_t r1b0 = B4A_LUT_ROW_VAL(b0 + row_step, hv0_0, hv1_0);
            float64x2_t r1a1 = B4A_LUT_ROW_VAL(a1 + row_step, hv0_1, hv1_1);
            float64x2_t r1b1 = B4A_LUT_ROW_VAL(b1 + row_step, hv0_1, hv1_1);
            float64x2_t r1a2 = B4A_LUT_ROW_VAL(a2 + row_step, hv0_2, hv1_2);
            float64x2_t r1b2 = B4A_LUT_ROW_VAL(b2 + row_step, hv0_2, hv1_2);

            float64x2_t hu1_0 = bv0->vhu1, hu1_1 = bv1->vhu1, hu1_2 = bv2->vhu1;
            out_f[fn + 0][h0 + 0] = vaddvq_f64(vfmaq_f64(pa0, hu1_0, r1a0));
            out_f[fn + 1][h0 + 0] = vaddvq_f64(vfmaq_f64(pb0, hu1_0, r1b0));
            out_f[fn + 0][h0 + 1] = vaddvq_f64(vfmaq_f64(pa1, hu1_1, r1a1));
            out_f[fn + 1][h0 + 1] = vaddvq_f64(vfmaq_f64(pb1, hu1_1, r1b1));
            out_f[fn + 0][h0 + 2] = vaddvq_f64(vfmaq_f64(pa2, hu1_2, r1a2));
            out_f[fn + 1][h0 + 2] = vaddvq_f64(vfmaq_f64(pb2, hu1_2, r1b2));
        }

        {
            const double *a0 = p0 + 4u * fn_stride;
            const double *a1 = p1 + 4u * fn_stride;
            const double *a2 = p2 + 4u * fn_stride;
            float64x2_t r0_0 = B4A_LUT_ROW_VAL(a0, hv0_0, hv1_0);
            float64x2_t r0_1 = B4A_LUT_ROW_VAL(a1, hv0_1, hv1_1);
            float64x2_t r0_2 = B4A_LUT_ROW_VAL(a2, hv0_2, hv1_2);
            float64x2_t r1_0 = B4A_LUT_ROW_VAL(a0 + row_step, hv0_0, hv1_0);
            float64x2_t r1_1 = B4A_LUT_ROW_VAL(a1 + row_step, hv0_1, hv1_1);
            float64x2_t r1_2 = B4A_LUT_ROW_VAL(a2 + row_step, hv0_2, hv1_2);
            out_f[4][h0 + 0] = vaddvq_f64(vfmaq_f64(vmulq_f64(bv0->vhu0, r0_0), bv0->vhu1, r1_0));
            out_f[4][h0 + 1] = vaddvq_f64(vfmaq_f64(vmulq_f64(bv1->vhu0, r0_1), bv1->vhu1, r1_1));
            out_f[4][h0 + 2] = vaddvq_f64(vfmaq_f64(vmulq_f64(bv2->vhu0, r0_2), bv2->vhu1, r1_2));
        }
    }
}

/* Interleaved 5-function value-only evaluator for 2 instances (tail, 10-12 chains, 0 spills). */
static __attribute__((noinline, unused)) void
b4a_lut_hermite5_val_2x(
    const double * restrict p0,
    const double * restrict p1,
    size_t fn_stride,
    size_t row_step,
    const B4ALutBasisVal * restrict bv0,
    const B4ALutBasisVal * restrict bv1,
    double out_f[5][12],
    int h0)
{
    const float64x2_t hv0_0 = bv0->vhv0, hv1_0 = bv0->vhv1;
    const float64x2_t hv0_1 = bv1->vhv0, hv1_1 = bv1->vhv1;
    const float64x2_t hu0_0 = bv0->vhu0, hu1_0 = bv0->vhu1;
    const float64x2_t hu0_1 = bv1->vhu0, hu1_1 = bv1->vhu1;

    /* Pass 1: fn 0, 1, 2 across 2 instances (6 evals = 12 chains) */
    {
        float64x2_t r00 = B4A_LUT_ROW_VAL(p0 + 0u * fn_stride, hv0_0, hv1_0);
        float64x2_t r01 = B4A_LUT_ROW_VAL(p0 + 1u * fn_stride, hv0_0, hv1_0);
        float64x2_t r02 = B4A_LUT_ROW_VAL(p0 + 2u * fn_stride, hv0_0, hv1_0);
        float64x2_t r10 = B4A_LUT_ROW_VAL(p1 + 0u * fn_stride, hv0_1, hv1_1);
        float64x2_t r11 = B4A_LUT_ROW_VAL(p1 + 1u * fn_stride, hv0_1, hv1_1);
        float64x2_t r12 = B4A_LUT_ROW_VAL(p1 + 2u * fn_stride, hv0_1, hv1_1);

        float64x2_t p00 = vmulq_f64(hu0_0, r00), p01 = vmulq_f64(hu0_0, r01), p02 = vmulq_f64(hu0_0, r02);
        float64x2_t p10 = vmulq_f64(hu0_1, r10), p11 = vmulq_f64(hu0_1, r11), p12 = vmulq_f64(hu0_1, r12);

        float64x2_t q00 = B4A_LUT_ROW_VAL(p0 + 0u * fn_stride + row_step, hv0_0, hv1_0);
        float64x2_t q01 = B4A_LUT_ROW_VAL(p0 + 1u * fn_stride + row_step, hv0_0, hv1_0);
        float64x2_t q02 = B4A_LUT_ROW_VAL(p0 + 2u * fn_stride + row_step, hv0_0, hv1_0);
        float64x2_t q10 = B4A_LUT_ROW_VAL(p1 + 0u * fn_stride + row_step, hv0_1, hv1_1);
        float64x2_t q11 = B4A_LUT_ROW_VAL(p1 + 1u * fn_stride + row_step, hv0_1, hv1_1);
        float64x2_t q12 = B4A_LUT_ROW_VAL(p1 + 2u * fn_stride + row_step, hv0_1, hv1_1);

        out_f[0][h0 + 0] = vaddvq_f64(vfmaq_f64(p00, hu1_0, q00));
        out_f[1][h0 + 0] = vaddvq_f64(vfmaq_f64(p01, hu1_0, q01));
        out_f[2][h0 + 0] = vaddvq_f64(vfmaq_f64(p02, hu1_0, q02));
        out_f[0][h0 + 1] = vaddvq_f64(vfmaq_f64(p10, hu1_1, q10));
        out_f[1][h0 + 1] = vaddvq_f64(vfmaq_f64(p11, hu1_1, q11));
        out_f[2][h0 + 1] = vaddvq_f64(vfmaq_f64(p12, hu1_1, q12));
    }
    /* Pass 2: fn 3, 4 across 2 instances (4 evals = 8 chains) */
    {
        float64x2_t r03 = B4A_LUT_ROW_VAL(p0 + 3u * fn_stride, hv0_0, hv1_0);
        float64x2_t r04 = B4A_LUT_ROW_VAL(p0 + 4u * fn_stride, hv0_0, hv1_0);
        float64x2_t r13 = B4A_LUT_ROW_VAL(p1 + 3u * fn_stride, hv0_1, hv1_1);
        float64x2_t r14 = B4A_LUT_ROW_VAL(p1 + 4u * fn_stride, hv0_1, hv1_1);

        float64x2_t q03 = B4A_LUT_ROW_VAL(p0 + 3u * fn_stride + row_step, hv0_0, hv1_0);
        float64x2_t q04 = B4A_LUT_ROW_VAL(p0 + 4u * fn_stride + row_step, hv0_0, hv1_0);
        float64x2_t q13 = B4A_LUT_ROW_VAL(p1 + 3u * fn_stride + row_step, hv0_1, hv1_1);
        float64x2_t q14 = B4A_LUT_ROW_VAL(p1 + 4u * fn_stride + row_step, hv0_1, hv1_1);

        out_f[3][h0 + 0] = vaddvq_f64(vfmaq_f64(vmulq_f64(hu0_0, r03), hu1_0, q03));
        out_f[4][h0 + 0] = vaddvq_f64(vfmaq_f64(vmulq_f64(hu0_0, r04), hu1_0, q04));
        out_f[3][h0 + 1] = vaddvq_f64(vfmaq_f64(vmulq_f64(hu0_1, r13), hu1_1, q13));
        out_f[4][h0 + 1] = vaddvq_f64(vfmaq_f64(vmulq_f64(hu0_1, r14), hu1_1, q14));
    }
}

#undef B4A_LUT_ROW_VAL

/* Vectorized post-processing + l2_assemble across nh <= 12 hit lanes (float64x2_t pairs). */
static __attribute__((noinline, unused)) void
b4a_lut_batch_full_assemble(
    const BSIM4Arm64LutSet * restrict lut,
    int nh,
    const int * restrict h_idx,
    const int * restrict h_gid,
    const uint64_t * restrict h_rev_mask,
    BSIM4AppleCheck * const * restrict cpts,
    BSIM4AppleStamp * const * restrict spts,
    BSIM4AppleL2 * const * restrict l2pts,
    const double * restrict h_vds,
    const double * restrict h_vgs,
    const double * restrict h_vbs,
    double out_f[5][12],
    double out_fx[5][12],
    double out_fy[5][12],
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3)
{
    const float64x2_t vag0 = vdupq_n_f64(ag0);
    const float64x2_t vag1 = vdupq_n_f64(ag1);
    const float64x2_t vag2 = vdupq_n_f64(ag2);
    const float64x2_t vag3 = vdupq_n_f64(ag3);
    const int nv = (nh + 1) >> 1;

    for (int k = 0; k < nv; k++) {
        const int h0 = 2 * k;
        const int h1 = (h0 + 1 < nh) ? (h0 + 1) : h0;
        const int two_lanes = (h0 + 1 < nh);

        BSIM4AppleCheck * restrict c0  = cpts[h_idx[h0]];
        BSIM4AppleCheck * restrict c1  = cpts[h_idx[h1]];
        BSIM4AppleStamp * restrict sp0 = spts[h_idx[h0]];
        BSIM4AppleStamp * restrict sp1 = spts[h_idx[h1]];
        BSIM4AppleL2    * restrict l20 = l2pts[h_idx[h0]];
        BSIM4AppleL2    * restrict l21 = l2pts[h_idx[h1]];

        uint64x2_t mrev = vld1q_u64(h_rev_mask + h0);
        float64x2_t vds = vld1q_f64(h_vds + h0);
        float64x2_t vgs = vld1q_f64(h_vgs + h0);
        float64x2_t vbs = vld1q_f64(h_vbs + h0);
        float64x2_t vbd = vsubq_f64(vbs, vds);
        float64x2_t vgb = vsubq_f64(vgs, vbs);

        float64x2_t vm = { sp0->m, sp1->m };
        float64x2_t ctype = { c0->type, c1->type };
        float64x2_t vm_type = vmulq_f64(vm, ctype);

        /* DC currents + is_rev transform (vectorized 2-lane) */
        float64x2_t Id   = vld1q_f64(&out_f[0][h0]);
        float64x2_t Id_g = vld1q_f64(&out_fx[0][h0]);
        float64x2_t Id_d = vld1q_f64(&out_fy[0][h0]);
        float64x2_t Ib   = vld1q_f64(&out_f[1][h0]);
        float64x2_t Ib_g = vld1q_f64(&out_fx[1][h0]);
        float64x2_t Ib_d = vld1q_f64(&out_fy[1][h0]);

        {
            float64x2_t Is_p   = vnegq_f64(vaddq_f64(Id, Ib));
            float64x2_t Is_g_p = vnegq_f64(vaddq_f64(Id_g, Ib_g));
            float64x2_t Is_d_p = vnegq_f64(vaddq_f64(Id_d, Ib_d));
            Id   = vbslq_f64(mrev, Is_p, Id);
            Id_d = vbslq_f64(mrev, vnegq_f64(vaddq_f64(Is_g_p, Is_d_p)), Id_d);
            Id_g = vbslq_f64(mrev, Is_g_p, Id_g);
            Ib_d = vbslq_f64(mrev, vnegq_f64(vaddq_f64(Ib_g, Ib_d)), Ib_d);
        }

        float64x2_t dcond = { sp0->drainCond,  sp1->drainCond };
        float64x2_t scond = { sp0->sourceCond, sp1->sourceCond };
        float64x2_t Id_dg = vaddq_f64(Id_d, Id_g);
        float64x2_t Ib_dg = vaddq_f64(Ib_d, Ib_g);

        float64x2_t mdc44 = vmulq_f64(vm, vaddq_f64(dcond, Id_d));
        float64x2_t mdc46 = vmulq_f64(vm, Id_g);
        float64x2_t mdc47 = vmulq_f64(vm, Id_dg);
        float64x2_t mdc58 = vmulq_f64(vm, Ib_d);
        float64x2_t mdc59 = vmulq_f64(vm, Ib_g);
        float64x2_t mdc60 = vmulq_f64(vnegq_f64(vm), Ib_dg);
        float64x2_t mdc51 = vmulq_f64(vm, vaddq_f64(Id_d, Ib_d));
        float64x2_t mdc52 = vmulq_f64(vnegq_f64(vm), vaddq_f64(Id_g, Ib_g));
        float64x2_t mdc53 = vmulq_f64(vm, vaddq_f64(vaddq_f64(scond, Id_dg), Ib_dg));

        float64x2_t rhsd = vmulq_f64(vm_type, vsubq_f64(vaddq_f64(vmulq_f64(Id_d, vds), vmulq_f64(Id_g, vgs)), Id));
        float64x2_t rhsb = vmulq_f64(vm_type, vsubq_f64(vaddq_f64(vmulq_f64(Ib_d, vds), vmulq_f64(Ib_g, vgs)), Ib));
        float64x2_t rhss = vnegq_f64(vaddq_f64(rhsd, rhsb));

        float64x2_t c_Idtot = vbslq_f64(mrev, vnegq_f64(Id),   Id);
        float64x2_t c_cd_g  = vbslq_f64(mrev, vnegq_f64(Id_g), Id_g);
        float64x2_t c_cd_d  = vbslq_f64(mrev, vnegq_f64(Id_d), Id_d);

        /* Commit DC fields to lane 0 and (if present) lane 1 */
        sp0->von = lut->protoPPs[h_gid[h0]].vth0_signed;
        c0->last_vds = vgetq_lane_f64(vds, 0); c0->last_vgs = vgetq_lane_f64(vgs, 0); c0->last_vbs = vgetq_lane_f64(vbs, 0);
        c0->Idtot = vgetq_lane_f64(c_Idtot, 0); c0->cd_g = vgetq_lane_f64(c_cd_g, 0); c0->cd_d = vgetq_lane_f64(c_cd_d, 0); c0->cd_b = 0.0;
        c0->Ibtot = vgetq_lane_f64(Ib, 0); c0->cb_g = vgetq_lane_f64(Ib_g, 0); c0->cb_d = vgetq_lane_f64(Ib_d, 0); c0->cb_b = 0.0;
        l20->m = vgetq_lane_f64(vm, 0); l20->mtype = vgetq_lane_f64(vm_type, 0);
        l20->a_vds = vgetq_lane_f64(vds, 0); l20->a_vgs = vgetq_lane_f64(vgs, 0);
        l20->a_vbs = vgetq_lane_f64(vbs, 0); l20->a_vbd = vgetq_lane_f64(vbd, 0);
        l20->base_Idtot = c0->Idtot; l20->base_Ibtot = c0->Ibtot;
        l20->mdc44 = vgetq_lane_f64(mdc44, 0); l20->mdc46 = vgetq_lane_f64(mdc46, 0);
        l20->mdc47 = vgetq_lane_f64(mdc47, 0); l20->mdc48 = 0.0;
        l20->mdc51 = vgetq_lane_f64(mdc51, 0); l20->mdc52 = vgetq_lane_f64(mdc52, 0);
        l20->mdc53 = vgetq_lane_f64(mdc53, 0); l20->mdc55 = 0.0;
        l20->mdc58 = vgetq_lane_f64(mdc58, 0); l20->mdc59 = vgetq_lane_f64(mdc59, 0);
        l20->mdc60 = vgetq_lane_f64(mdc60, 0); l20->mdc61 = 0.0;
        l20->mdc_rhsd = vgetq_lane_f64(rhsd, 0); l20->mdc_rhsb = vgetq_lane_f64(rhsb, 0); l20->mdc_rhss = vgetq_lane_f64(rhss, 0);

        if (two_lanes) {
            sp1->von = lut->protoPPs[h_gid[h1]].vth0_signed;
            c1->last_vds = vgetq_lane_f64(vds, 1); c1->last_vgs = vgetq_lane_f64(vgs, 1); c1->last_vbs = vgetq_lane_f64(vbs, 1);
            c1->Idtot = vgetq_lane_f64(c_Idtot, 1); c1->cd_g = vgetq_lane_f64(c_cd_g, 1); c1->cd_d = vgetq_lane_f64(c_cd_d, 1); c1->cd_b = 0.0;
            c1->Ibtot = vgetq_lane_f64(Ib, 1); c1->cb_g = vgetq_lane_f64(Ib_g, 1); c1->cb_d = vgetq_lane_f64(Ib_d, 1); c1->cb_b = 0.0;
            l21->m = vgetq_lane_f64(vm, 1); l21->mtype = vgetq_lane_f64(vm_type, 1);
            l21->a_vds = vgetq_lane_f64(vds, 1); l21->a_vgs = vgetq_lane_f64(vgs, 1);
            l21->a_vbs = vgetq_lane_f64(vbs, 1); l21->a_vbd = vgetq_lane_f64(vbd, 1);
            l21->base_Idtot = c1->Idtot; l21->base_Ibtot = c1->Ibtot;
            l21->mdc44 = vgetq_lane_f64(mdc44, 1); l21->mdc46 = vgetq_lane_f64(mdc46, 1);
            l21->mdc47 = vgetq_lane_f64(mdc47, 1); l21->mdc48 = 0.0;
            l21->mdc51 = vgetq_lane_f64(mdc51, 1); l21->mdc52 = vgetq_lane_f64(mdc52, 1);
            l21->mdc53 = vgetq_lane_f64(mdc53, 1); l21->mdc55 = 0.0;
            l21->mdc58 = vgetq_lane_f64(mdc58, 1); l21->mdc59 = vgetq_lane_f64(mdc59, 1);
            l21->mdc60 = vgetq_lane_f64(mdc60, 1); l21->mdc61 = 0.0;
            l21->mdc_rhsd = vgetq_lane_f64(rhsd, 1); l21->mdc_rhsb = vgetq_lane_f64(rhsb, 1); l21->mdc_rhss = vgetq_lane_f64(rhss, 1);
        }

        /* Charges + is_rev transform + NIintegrate + l2_assemble (vectorized 2-lane) */
        float64x2_t Qg   = vld1q_f64(&out_f[2][h0]);
        float64x2_t Qg_g = vld1q_f64(&out_fx[2][h0]);
        float64x2_t Qg_d = vld1q_f64(&out_fy[2][h0]);
        float64x2_t Qd   = vld1q_f64(&out_f[3][h0]);
        float64x2_t Qd_g = vld1q_f64(&out_fx[3][h0]);
        float64x2_t Qd_d = vld1q_f64(&out_fy[3][h0]);
        float64x2_t Qb   = vld1q_f64(&out_f[4][h0]);
        float64x2_t Qb_g = vld1q_f64(&out_fx[4][h0]);
        float64x2_t Qb_d = vld1q_f64(&out_fy[4][h0]);

        {
            float64x2_t Qs_p   = vnegq_f64(vaddq_f64(vaddq_f64(Qg, Qb), Qd));
            float64x2_t Qs_g_p = vnegq_f64(vaddq_f64(vaddq_f64(Qg_g, Qb_g), Qd_g));
            float64x2_t Qs_d_p = vnegq_f64(vaddq_f64(vaddq_f64(Qg_d, Qb_d), Qd_d));
            Qd   = vbslq_f64(mrev, Qs_p, Qd);
            Qd_d = vbslq_f64(mrev, vnegq_f64(vaddq_f64(Qs_g_p, Qs_d_p)), Qd_d);
            Qd_g = vbslq_f64(mrev, Qs_g_p, Qd_g);
            Qg_d = vbslq_f64(mrev, vnegq_f64(vaddq_f64(Qg_g, Qg_d)), Qg_d);
            Qb_d = vbslq_f64(mrev, vnegq_f64(vaddq_f64(Qb_g, Qb_d)), Qb_d);
        }

        float64x2_t Cgsb = vnegq_f64(vaddq_f64(Qg_g, Qg_d));
        float64x2_t Cdsb = vnegq_f64(vaddq_f64(Qd_g, Qd_d));
        float64x2_t Cbsb = vnegq_f64(vaddq_f64(Qb_g, Qb_d));
        float64x2_t Csgb = vnegq_f64(vaddq_f64(vaddq_f64(Qg_g, Qd_g), Qb_g));
        float64x2_t Csdb = vnegq_f64(vaddq_f64(vaddq_f64(Qg_d, Qd_d), Qb_d));
        float64x2_t Cssb = vnegq_f64(vaddq_f64(vaddq_f64(Cgsb, Cdsb), Cbsb));

        float64x2_t nvgb = vnegq_f64(vgb);
        float64x2_t q_lin_g = vaddq_f64(vaddq_f64(vmulq_f64(Qg_g, nvgb), vmulq_f64(Qg_d, vbd)), vmulq_f64(Cgsb, vbs));
        float64x2_t q_lin_d = vaddq_f64(vaddq_f64(vmulq_f64(Qd_g, nvgb), vmulq_f64(Qd_d, vbd)), vmulq_f64(Cdsb, vbs));
        float64x2_t q_lin_b = vaddq_f64(vaddq_f64(vmulq_f64(Qb_g, nvgb), vmulq_f64(Qb_d, vbd)), vmulq_f64(Cbsb, vbs));

        l20->qg_st = vgetq_lane_f64(Qg, 0); l20->qd_st = vgetq_lane_f64(Qd, 0); l20->qb_st = vgetq_lane_f64(Qb, 0);
        l20->Cggb = vgetq_lane_f64(Qg_g, 0); l20->Cgdb = vgetq_lane_f64(Qg_d, 0); l20->Cgsb = vgetq_lane_f64(Cgsb, 0);
        l20->Cdgb = vgetq_lane_f64(Qd_g, 0); l20->Cddb = vgetq_lane_f64(Qd_d, 0); l20->Cdsb = vgetq_lane_f64(Cdsb, 0);
        l20->Cbgb = vgetq_lane_f64(Qb_g, 0); l20->Cbdb = vgetq_lane_f64(Qb_d, 0); l20->Cbsb = vgetq_lane_f64(Cbsb, 0);
        l20->Csgb = vgetq_lane_f64(Csgb, 0); l20->Csdb = vgetq_lane_f64(Csdb, 0); l20->Cssb = vgetq_lane_f64(Cssb, 0);
        l20->q_lin_g = vgetq_lane_f64(q_lin_g, 0); l20->q_lin_d = vgetq_lane_f64(q_lin_d, 0); l20->q_lin_b = vgetq_lane_f64(q_lin_b, 0);

        if (two_lanes) {
            l21->qg_st = vgetq_lane_f64(Qg, 1); l21->qd_st = vgetq_lane_f64(Qd, 1); l21->qb_st = vgetq_lane_f64(Qb, 1);
            l21->Cggb = vgetq_lane_f64(Qg_g, 1); l21->Cgdb = vgetq_lane_f64(Qg_d, 1); l21->Cgsb = vgetq_lane_f64(Cgsb, 1);
            l21->Cdgb = vgetq_lane_f64(Qd_g, 1); l21->Cddb = vgetq_lane_f64(Qd_d, 1); l21->Cdsb = vgetq_lane_f64(Cdsb, 1);
            l21->Cbgb = vgetq_lane_f64(Qb_g, 1); l21->Cbdb = vgetq_lane_f64(Qb_d, 1); l21->Cbsb = vgetq_lane_f64(Cbsb, 1);
            l21->Csgb = vgetq_lane_f64(Csgb, 1); l21->Csdb = vgetq_lane_f64(Csdb, 1); l21->Cssb = vgetq_lane_f64(Cssb, 1);
            l21->q_lin_g = vgetq_lane_f64(q_lin_g, 1); l21->q_lin_d = vgetq_lane_f64(q_lin_d, 1); l21->q_lin_b = vgetq_lane_f64(q_lin_b, 1);
        }

        const int st0 = c0->stateBase;
        const int st1 = c1->stateBase;
        s0[st0 + 0]  = vgetq_lane_f64(vbd, 0); s0[st0 + 1]  = vgetq_lane_f64(vbs, 0);
        s0[st0 + 2]  = vgetq_lane_f64(vgs, 0); s0[st0 + 3]  = vgetq_lane_f64(vds, 0);
        s0[st0 + 11] = vgetq_lane_f64(Qb,  0); s0[st0 + 13] = vgetq_lane_f64(Qg,  0); s0[st0 + 15] = vgetq_lane_f64(Qd,  0);
        if (two_lanes) {
            s0[st1 + 0]  = vgetq_lane_f64(vbd, 1); s0[st1 + 1]  = vgetq_lane_f64(vbs, 1);
            s0[st1 + 2]  = vgetq_lane_f64(vgs, 1); s0[st1 + 3]  = vgetq_lane_f64(vds, 1);
            s0[st1 + 11] = vgetq_lane_f64(Qb,  1); s0[st1 + 13] = vgetq_lane_f64(Qg,  1); s0[st1 + 15] = vgetq_lane_f64(Qd,  1);
        }

        if (__builtin_expect(s1 != NULL, 1)) {
            float64x2_t cqb, cqg, cqd;
            if (is_gear3) {
                float64x2_t s3b = { s3[st0 + 11], s3[st1 + 11] }, s2b = { s2[st0 + 11], s2[st1 + 11] }, s1b = { s1[st0 + 11], s1[st1 + 11] };
                float64x2_t s3g = { s3[st0 + 13], s3[st1 + 13] }, s2g = { s2[st0 + 13], s2[st1 + 13] }, s1g = { s1[st0 + 13], s1[st1 + 13] };
                float64x2_t s3d = { s3[st0 + 15], s3[st1 + 15] }, s2d = { s2[st0 + 15], s2[st1 + 15] }, s1d = { s1[st0 + 15], s1[st1 + 15] };
                cqb = vaddq_f64(vaddq_f64(vaddq_f64(vmulq_f64(vag3, s3b), vmulq_f64(vag2, s2b)), vmulq_f64(vag1, s1b)), vmulq_f64(vag0, Qb));
                cqg = vaddq_f64(vaddq_f64(vaddq_f64(vmulq_f64(vag3, s3g), vmulq_f64(vag2, s2g)), vmulq_f64(vag1, s1g)), vmulq_f64(vag0, Qg));
                cqd = vaddq_f64(vaddq_f64(vaddq_f64(vmulq_f64(vag3, s3d), vmulq_f64(vag2, s2d)), vmulq_f64(vag1, s1d)), vmulq_f64(vag0, Qd));
            } else if (is_gear2) {
                float64x2_t s2b = { s2[st0 + 11], s2[st1 + 11] }, s1b = { s1[st0 + 11], s1[st1 + 11] };
                float64x2_t s2g = { s2[st0 + 13], s2[st1 + 13] }, s1g = { s1[st0 + 13], s1[st1 + 13] };
                float64x2_t s2d = { s2[st0 + 15], s2[st1 + 15] }, s1d = { s1[st0 + 15], s1[st1 + 15] };
                cqb = vaddq_f64(vaddq_f64(vmulq_f64(vag2, s2b), vmulq_f64(vag1, s1b)), vmulq_f64(vag0, Qb));
                cqg = vaddq_f64(vaddq_f64(vmulq_f64(vag2, s2g), vmulq_f64(vag1, s1g)), vmulq_f64(vag0, Qg));
                cqd = vaddq_f64(vaddq_f64(vmulq_f64(vag2, s2d), vmulq_f64(vag1, s1d)), vmulq_f64(vag0, Qd));
            } else if (is_trap2) {
                float64x2_t s1b = { s1[st0 + 11], s1[st1 + 11] }, s1cb = { s1[st0 + 12], s1[st1 + 12] };
                float64x2_t s1g = { s1[st0 + 13], s1[st1 + 13] }, s1cg = { s1[st0 + 14], s1[st1 + 14] };
                float64x2_t s1d = { s1[st0 + 15], s1[st1 + 15] }, s1cd = { s1[st0 + 16], s1[st1 + 16] };
                cqb = vaddq_f64(vmulq_f64(vnegq_f64(s1cb), vag1), vmulq_f64(vag0, vsubq_f64(Qb, s1b)));
                cqg = vaddq_f64(vmulq_f64(vnegq_f64(s1cg), vag1), vmulq_f64(vag0, vsubq_f64(Qg, s1g)));
                cqd = vaddq_f64(vmulq_f64(vnegq_f64(s1cd), vag1), vmulq_f64(vag0, vsubq_f64(Qd, s1d)));
            } else {
                float64x2_t s1b = { s1[st0 + 11], s1[st1 + 11] };
                float64x2_t s1g = { s1[st0 + 13], s1[st1 + 13] };
                float64x2_t s1d = { s1[st0 + 15], s1[st1 + 15] };
                cqb = vaddq_f64(vmulq_f64(vag0, Qb), vmulq_f64(vag1, s1b));
                cqg = vaddq_f64(vmulq_f64(vag0, Qg), vmulq_f64(vag1, s1g));
                cqd = vaddq_f64(vmulq_f64(vag0, Qd), vmulq_f64(vag1, s1d));
            }

            l20->base_cqb = vgetq_lane_f64(cqb, 0); l20->base_cqg = vgetq_lane_f64(cqg, 0); l20->base_cqd = vgetq_lane_f64(cqd, 0);
            s0[st0 + 12] = l20->base_cqb; s0[st0 + 14] = l20->base_cqg; s0[st0 + 16] = l20->base_cqd;
            if (two_lanes) {
                l21->base_cqb = vgetq_lane_f64(cqb, 1); l21->base_cqg = vgetq_lane_f64(cqg, 1); l21->base_cqd = vgetq_lane_f64(cqd, 1);
                s0[st1 + 12] = l21->base_cqb; s0[st1 + 14] = l21->base_cqg; s0[st1 + 16] = l21->base_cqd;
            }

            float64x2_t vm_ag0 = vmulq_f64(vm, vag0);
            float64x2_t mceqqg = vmulq_f64(vaddq_f64(cqg, vmulq_f64(vag0, q_lin_g)), vm_type);
            float64x2_t mceqqd = vmulq_f64(vaddq_f64(cqd, vmulq_f64(vag0, q_lin_d)), vm_type);
            float64x2_t mceqqb = vmulq_f64(vaddq_f64(cqb, vmulq_f64(vag0, q_lin_b)), vm_type);

            /* RHS stamps [0..3] (reload L1D-hot l2->mdc* so 0 DC vectors stay live across C-V!) */
            {
                float64x2_t r_rhsd = { l20->mdc_rhsd, l21->mdc_rhsd };
                float64x2_t r_rhsb = { l20->mdc_rhsb, l21->mdc_rhsb };
                float64x2_t r_rhss = { l20->mdc_rhss, l21->mdc_rhss };
                float64x2_t d0 = vsubq_f64(r_rhsd, mceqqd);
                float64x2_t d2 = vsubq_f64(r_rhsb, mceqqb);
                float64x2_t d3 = vaddq_f64(vaddq_f64(vaddq_f64(r_rhss, mceqqg), mceqqb), mceqqd);
                double * restrict dst0 = sp0->st;
                dst0[0] = vgetq_lane_f64(d0, 0); dst0[1] = vgetq_lane_f64(mceqqg, 0);
                dst0[2] = vgetq_lane_f64(d2, 0); dst0[3] = vgetq_lane_f64(d3, 0);
                if (two_lanes) {
                    double * restrict dst1 = sp1->st;
                    dst1[0] = vgetq_lane_f64(d0, 1); dst1[1] = vgetq_lane_f64(mceqqg, 1);
                    dst1[2] = vgetq_lane_f64(d2, 1); dst1[3] = vgetq_lane_f64(d3, 1);
                }
            }

            /* Gate row [4..7] */
            {
                float64x2_t v34 = vmulq_f64(Qg_g, vm_ag0);
                float64x2_t v35 = vmulq_f64(Qg_d, vm_ag0);
                float64x2_t v36 = vmulq_f64(Cgsb, vm_ag0);
                float64x2_t v37 = vnegq_f64(vaddq_f64(vaddq_f64(v34, v35), v36));
                double * restrict dst0 = sp0->st;
                dst0[4] = vgetq_lane_f64(v34, 0); dst0[5] = vgetq_lane_f64(v35, 0);
                dst0[6] = vgetq_lane_f64(v36, 0); dst0[7] = vgetq_lane_f64(v37, 0);
                if (two_lanes) {
                    double * restrict dst1 = sp1->st;
                    dst1[4] = vgetq_lane_f64(v34, 1); dst1[5] = vgetq_lane_f64(v35, 1);
                    dst1[6] = vgetq_lane_f64(v36, 1); dst1[7] = vgetq_lane_f64(v37, 1);
                }
            }
            /* Drain row [8..11] */
            {
                float64x2_t mgcdgb = vmulq_f64(Qd_g, vm_ag0);
                float64x2_t mgcddb = vmulq_f64(Qd_d, vm_ag0);
                float64x2_t mgcdsb = vmulq_f64(Cdsb, vm_ag0);
                float64x2_t r8  = vaddq_f64((float64x2_t){ l20->mdc44, l21->mdc44 }, mgcddb);
                float64x2_t r9  = vaddq_f64((float64x2_t){ l20->mdc46, l21->mdc46 }, mgcdgb);
                float64x2_t r10 = vsubq_f64((float64x2_t){ l20->mdc47, l21->mdc47 }, mgcdsb);
                float64x2_t r11 = vaddq_f64(vaddq_f64(mgcdgb, mgcddb), mgcdsb);
                double * restrict dst0 = sp0->st;
                dst0[8]  = vgetq_lane_f64(r8,  0); dst0[9]  = vgetq_lane_f64(r9,  0);
                dst0[10] = vgetq_lane_f64(r10, 0); dst0[11] = vgetq_lane_f64(r11, 0);
                if (two_lanes) {
                    double * restrict dst1 = sp1->st;
                    dst1[8]  = vgetq_lane_f64(r8,  1); dst1[9]  = vgetq_lane_f64(r9,  1);
                    dst1[10] = vgetq_lane_f64(r10, 1); dst1[11] = vgetq_lane_f64(r11, 1);
                }
            }
            /* Source row [12..15] */
            {
                float64x2_t mgcsgb = vmulq_f64(Csgb, vm_ag0);
                float64x2_t mgcsdb = vmulq_f64(Csdb, vm_ag0);
                float64x2_t mgcssb = vmulq_f64(Cssb, vm_ag0);
                float64x2_t r12 = vsubq_f64((float64x2_t){ l20->mdc51, l21->mdc51 }, mgcsdb);
                float64x2_t r13 = vaddq_f64((float64x2_t){ l20->mdc52, l21->mdc52 }, mgcsgb);
                float64x2_t r14 = vaddq_f64((float64x2_t){ l20->mdc53, l21->mdc53 }, mgcssb);
                float64x2_t r15 = vaddq_f64(vaddq_f64(mgcsgb, mgcsdb), mgcssb);
                double * restrict dst0 = sp0->st;
                dst0[12] = vgetq_lane_f64(r12, 0); dst0[13] = vgetq_lane_f64(r13, 0);
                dst0[14] = vgetq_lane_f64(r14, 0); dst0[15] = vgetq_lane_f64(r15, 0);
                if (two_lanes) {
                    double * restrict dst1 = sp1->st;
                    dst1[12] = vgetq_lane_f64(r12, 1); dst1[13] = vgetq_lane_f64(r13, 1);
                    dst1[14] = vgetq_lane_f64(r14, 1); dst1[15] = vgetq_lane_f64(r15, 1);
                }
            }
            /* Bulk row [16..19] */
            {
                float64x2_t mgcbgb = vmulq_f64(Qb_g, vm_ag0);
                float64x2_t mgcbdb = vmulq_f64(Qb_d, vm_ag0);
                float64x2_t mgcbsb = vmulq_f64(Cbsb, vm_ag0);
                float64x2_t r16 = vaddq_f64((float64x2_t){ l20->mdc58, l21->mdc58 }, mgcbdb);
                float64x2_t r17 = vaddq_f64((float64x2_t){ l20->mdc59, l21->mdc59 }, mgcbgb);
                float64x2_t r18 = vaddq_f64((float64x2_t){ l20->mdc60, l21->mdc60 }, mgcbsb);
                float64x2_t r19 = vnegq_f64(vaddq_f64(vaddq_f64(mgcbgb, mgcbdb), mgcbsb));
                double * restrict dst0 = sp0->st;
                dst0[16] = vgetq_lane_f64(r16, 0); dst0[17] = vgetq_lane_f64(r17, 0);
                dst0[18] = vgetq_lane_f64(r18, 0); dst0[19] = vgetq_lane_f64(r19, 0);
                if (two_lanes) {
                    double * restrict dst1 = sp1->st;
                    dst1[16] = vgetq_lane_f64(r16, 1); dst1[17] = vgetq_lane_f64(r17, 1);
                    dst1[18] = vgetq_lane_f64(r18, 1); dst1[19] = vgetq_lane_f64(r19, 1);
                }
            }
        } else {
            /* DC / OP (s1 == NULL) */
            for (int lane = 0; lane < (two_lanes ? 2 : 1); lane++) {
                int st = (lane == 0) ? st0 : st1;
                BSIM4AppleL2    *l2 = (lane == 0) ? l20 : l21;
                BSIM4AppleStamp *sp = (lane == 0) ? sp0 : sp1;
                s0[st + 12] = 0.0; s0[st + 14] = 0.0; s0[st + 16] = 0.0;
                l2->base_cqb = 0.0; l2->base_cqg = 0.0; l2->base_cqd = 0.0;
                double * restrict dst = sp->st;
                dst[0] = l2->mdc_rhsd; dst[1] = 0.0; dst[2] = l2->mdc_rhsb; dst[3] = l2->mdc_rhss;
                dst[4] = 0.0; dst[5] = 0.0; dst[6] = 0.0; dst[7] = 0.0;
                dst[8]  = l2->mdc44; dst[9]  = l2->mdc46; dst[10] = l2->mdc47; dst[11] = l2->mdc48;
                dst[12] = l2->mdc51; dst[13] = l2->mdc52; dst[14] = l2->mdc53; dst[15] = l2->mdc55;
                dst[16] = l2->mdc58; dst[17] = l2->mdc59; dst[18] = l2->mdc60; dst[19] = l2->mdc61;
            }
        }
    }
}

/*
 * Batched 6x128-bit Full Newton-Raphson 2D Bicubic Hermite LUT evaluator.
 * Processes input instances in chunks of up to 12 (6x float64x2_t), computing
 * indices & Hermite basis vectors 6x128b vectorized, interleaving 5-fn Hermite
 * evaluations across pairs (8-12 FMA chains, 0 spills), and vectorizing l2_assemble.
 * Returns total number of LUT hits.
 */
static __attribute__((noinline, unused)) int
b4a_lut_eval_batch_full(
    BSIM4Arm64LutSet *lut,
    const int *gids,
    const uint8_t *rflags,
    BSIM4AppleCheck * const *cpts,
    BSIM4AppleStamp * const *spts,
    BSIM4AppleL2 * const *l2pts,
    int n,
    const double *vds_arr,
    const double *vgs_arr,
    const double *vbs_arr,
    double cur_gmin,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3,
    uint8_t *hit_mask_out)
{
    if (!lut || n <= 0) {
        if (hit_mask_out && n > 0)
            memset(hit_mask_out, 0, (size_t)n);
        return 0;
    }

    const int    nGeoms     = lut->nGeoms;
    const double x_min2d    = lut->x_min2d;
    const double x_max_safe = lut->x_max_safe;
    const double y_max_safe = lut->y_max_safe;
    const double inv_dx     = lut->inv_dx;
    const int    ng2d_m2    = lut->ng2d - 2;
    const int    nd         = lut->nd;
    const int    nd_m2      = nd - 2;
    const size_t fn_stride  = lut->fn_stride;
    const size_t geom_stride = lut->geom_stride;
    const size_t row_step   = (size_t)nd * 4u;

    int total_hits = 0;

    for (int base = 0; base < n; base += 12) {
        int m = n - base;
        if (m > 12) m = 12;

        int      h_idx[12];
        int      h_gid[12];
        uint64_t h_rev_mask[12] __attribute__((aligned(64)));
        double   h_x[12]        __attribute__((aligned(64)));
        double   h_y[12]        __attribute__((aligned(64)));
        double   h_vds[12]      __attribute__((aligned(64)));
        double   h_vgs[12]      __attribute__((aligned(64)));
        double   h_vbs[12]      __attribute__((aligned(64)));
        int      nh = 0;

        double *pool = __atomic_load_n(&lut->pool2d, __ATOMIC_ACQUIRE);

        for (int j = 0; j < m; j++) {
            int i = base + j;
            int gid = gids[i];
            if (gid < 0 || gid >= nGeoms) {
                if (hit_mask_out) hit_mask_out[i] = 0;
                continue;
            }
            double vds = vds_arr[i];
            double vgs = vgs_arr[i];
            double vbs = vbs_arr[i];
            uint8_t rf = rflags[i];

            int is_rev   = (vds < 0.0);
            int is_sym   = (rf & 8u) != 0;
            int sb_eq    = (rf & 1u) != 0;
            int db_eq    = (rf & 2u) != 0;
            int tiny_neg = (is_sym && is_rev  && vds >= -5.0e-4);
            int tiny_pos = (is_sym && !is_rev && vds <=  5.0e-4);
            if (!((sb_eq && (!is_rev || tiny_neg)) || (db_eq && (is_rev || tiny_pos)))) {
                if (hit_mask_out) hit_mask_out[i] = 0;
                continue;
            }
            if (!(tiny_neg || tiny_pos)) {
                double vbs_eff = is_rev ? (vbs - vds) : vbs;
                if (fabs(vbs_eff) > 1.0e-12) {
                    if (hit_mask_out) hit_mask_out[i] = 0;
                    continue;
                }
            }
            double x = is_rev ? (vgs - vds) : vgs;
            double y = is_rev ? -vds : vds;
            if (!(x >= x_min2d && x <= x_max_safe && y >= 0.0 && y <= y_max_safe)) {
                if (hit_mask_out) hit_mask_out[i] = 0;
                continue;
            }
            if (__builtin_expect(!pool || !__atomic_load_n(&lut->built2d[gid], __ATOMIC_ACQUIRE) || lut->gmin != cur_gmin, 0)) {
                int ok = 0;
#if defined(USE_OMP) && defined(_OPENMP)
                if (!omp_in_parallel())
#endif
                {
                    b4a_lut_build_geom2d(lut, gid, cur_gmin);
                    pool = __atomic_load_n(&lut->pool2d, __ATOMIC_ACQUIRE);
                    ok = (pool != NULL && __atomic_load_n(&lut->built2d[gid], __ATOMIC_ACQUIRE) != 0);
                }
                if (!ok) {
                    if (hit_mask_out) hit_mask_out[i] = 0;
                    continue;
                }
            }
            if (hit_mask_out) hit_mask_out[i] = 1;
            h_idx[nh]      = i;
            h_gid[nh]      = gid;
            h_rev_mask[nh] = is_rev ? ~0ULL : 0ULL;
            h_x[nh]        = x;
            h_y[nh]        = y;
            h_vds[nh]      = vds;
            h_vgs[nh]      = vgs;
            h_vbs[nh]      = vbs;
            nh++;
        }

        if (nh == 0)
            continue;
        total_hits += nh;

        /* Pad odd tail lane so 2-lane vector loads are always initialized */
        if (nh & 1) {
            h_idx[nh]      = h_idx[nh - 1];
            h_gid[nh]      = h_gid[nh - 1];
            h_rev_mask[nh] = h_rev_mask[nh - 1];
            h_x[nh]        = h_x[nh - 1];
            h_y[nh]        = h_y[nh - 1];
            h_vds[nh]      = h_vds[nh - 1];
            h_vgs[nh]      = h_vgs[nh - 1];
            h_vbs[nh]      = h_vbs[nh - 1];
        }

        int64_t          ix_arr[12] __attribute__((aligned(64)));
        int64_t          iy_arr[12] __attribute__((aligned(64)));
        B4ALutBasisVal   bv[12];
        B4ALutBasisDeriv bd[12];

        b4a_lut_batch_idx_basis(nh, h_x, h_y, x_min2d, inv_dx, ng2d_m2, nd_m2,
                                1, ix_arr, iy_arr, bv, bd);

        const double *cell_ptr[12];
        for (int h = 0; h < nh; h++) {
            cell_ptr[h] = pool + (size_t)h_gid[h] * geom_stride
                        + (size_t)(ix_arr[h] * nd + iy_arr[h]) * 4u;
        }

        double out_f[5][12]  __attribute__((aligned(64)));
        double out_fx[5][12] __attribute__((aligned(64)));
        double out_fy[5][12] __attribute__((aligned(64)));

        int h = nh & ~1;
        if (h > 0) {
            b4a_lut_hermite5_vg_2x_loop(cell_ptr, h, fn_stride, row_step, inv_dx,
                                        bv, bd, out_f, out_fx, out_fy);
        }
        if (h < nh) {
            const double *p = cell_ptr[h];
            double t6[6];
            b4a_lut_hermite_val_grad_pair(p + 0u * fn_stride, p + 1u * fn_stride,
                                          row_step, inv_dx, &bv[h], &bd[h], t6);
            out_f[0][h] = t6[0]; out_fx[0][h] = t6[1]; out_fy[0][h] = t6[2];
            out_f[1][h] = t6[3]; out_fx[1][h] = t6[4]; out_fy[1][h] = t6[5];
            b4a_lut_hermite_val_grad_pair(p + 2u * fn_stride, p + 3u * fn_stride,
                                          row_step, inv_dx, &bv[h], &bd[h], t6);
            out_f[2][h] = t6[0]; out_fx[2][h] = t6[1]; out_fy[2][h] = t6[2];
            out_f[3][h] = t6[3]; out_fx[3][h] = t6[4]; out_fy[3][h] = t6[5];
            b4a_lut_hermite_val_grad(
                p + 4u * fn_stride, row_step, inv_dx,
                bv[h].vhu0, bv[h].vhu1, bd[h].vdhu0, bd[h].vdhu1,
                bv[h].vhv0, bv[h].vhv1, bd[h].vdhv0, bd[h].vdhv1,
                &out_f[4][h], &out_fx[4][h], &out_fy[4][h]);
            /* Duplicate into odd pad lane so 2-lane vector loads are clean */
            for (int fn = 0; fn < 5; fn++) {
                out_f[fn][h + 1]  = out_f[fn][h];
                out_fx[fn][h + 1] = out_fx[fn][h];
                out_fy[fn][h + 1] = out_fy[fn][h];
            }
        }

        b4a_lut_batch_full_assemble(
            lut, nh, h_idx, h_gid, h_rev_mask, cpts, spts, l2pts,
            h_vds, h_vgs, h_vbs, out_f, out_fx, out_fy,
            ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2,
            s0, s1, s2, s3);
    }

    return total_hits;
}

/* Vectorized RHS-only post-processing + NIintegrate + residual + re-anchoring across nh <= 12 hits. */
static __attribute__((noinline, unused)) void
b4a_lut_batch_rhs_finalize(
    int nh,
    const int * restrict h_idx,
    const uint64_t * restrict h_rev_mask,
    const uint8_t * restrict h_same,
    BSIM4AppleCheck * const * restrict cpts,
    BSIM4AppleStamp * const * restrict spts,
    BSIM4AppleL2 * const * restrict l2pts,
    const double * restrict h_vds,
    const double * restrict h_vgs,
    const double * restrict h_vbs,
    double out_f[5][12],
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3,
    double *out_rd,
    double *out_rg_pos,
    double *out_rb,
    double *out_rs)
{
    const float64x2_t vag0 = vdupq_n_f64(ag0);
    const float64x2_t vag1 = vdupq_n_f64(ag1);
    const float64x2_t vag2 = vdupq_n_f64(ag2);
    const float64x2_t vag3 = vdupq_n_f64(ag3);
    const int nv = (nh + 1) >> 1;

    for (int k = 0; k < nv; k++) {
        const int h0 = 2 * k;
        const int h1 = (h0 + 1 < nh) ? (h0 + 1) : h0;
        const int two_lanes = (h0 + 1 < nh);
        const int i0 = h_idx[h0];
        const int i1 = h_idx[h1];

        BSIM4AppleCheck * restrict c0  = cpts[i0];
        BSIM4AppleCheck * restrict c1  = cpts[i1];
        BSIM4AppleStamp * restrict sp0 = spts[i0];
        BSIM4AppleStamp * restrict sp1 = spts[i1];
        BSIM4AppleL2    * restrict l20 = l2pts[i0];
        BSIM4AppleL2    * restrict l21 = l2pts[i1];

        uint64x2_t  mrev = vld1q_u64(h_rev_mask + h0);
        float64x2_t vds  = vld1q_f64(h_vds + h0);
        float64x2_t vgs  = vld1q_f64(h_vgs + h0);
        float64x2_t vbs  = vld1q_f64(h_vbs + h0);
        float64x2_t vbd  = vsubq_f64(vbs, vds);

        float64x2_t Id = vld1q_f64(&out_f[0][h0]);
        float64x2_t Ib = vld1q_f64(&out_f[1][h0]);
        float64x2_t Qg = vld1q_f64(&out_f[2][h0]);
        float64x2_t Qd = vld1q_f64(&out_f[3][h0]);
        float64x2_t Qb = vld1q_f64(&out_f[4][h0]);

        Id = vbslq_f64(mrev, vnegq_f64(vaddq_f64(Id, Ib)), Id);
        Qd = vbslq_f64(mrev, vnegq_f64(vaddq_f64(vaddq_f64(Qg, Qb), Qd)), Qd);

        const int st0 = c0->stateBase;
        const int st1 = c1->stateBase;
        const int same0 = (h_same[h0] && c0->stamp_valid);
        const int same1 = (h_same[h1] && c1->stamp_valid);

        float64x2_t cqbody, cqgate, cqdrn;
        if (same0 && same1) {
            float64x2_t b_cqb = { l20->base_cqb, l21->base_cqb };
            float64x2_t b_cqg = { l20->base_cqg, l21->base_cqg };
            float64x2_t b_cqd = { l20->base_cqd, l21->base_cqd };
            float64x2_t o_qb  = { l20->qb_st,    l21->qb_st };
            float64x2_t o_qg  = { l20->qg_st,    l21->qg_st };
            float64x2_t o_qd  = { l20->qd_st,    l21->qd_st };
            cqbody = vaddq_f64(b_cqb, vmulq_f64(vag0, vsubq_f64(Qb, o_qb)));
            cqgate = vaddq_f64(b_cqg, vmulq_f64(vag0, vsubq_f64(Qg, o_qg)));
            cqdrn  = vaddq_f64(b_cqd, vmulq_f64(vag0, vsubq_f64(Qd, o_qd)));
        } else {
            if (__builtin_expect(s1 != NULL, 1)) {
                if (is_gear3) {
                    float64x2_t s3b = { s3[st0 + 11], s3[st1 + 11] }, s2b = { s2[st0 + 11], s2[st1 + 11] }, s1b = { s1[st0 + 11], s1[st1 + 11] };
                    float64x2_t s3g = { s3[st0 + 13], s3[st1 + 13] }, s2g = { s2[st0 + 13], s2[st1 + 13] }, s1g = { s1[st0 + 13], s1[st1 + 13] };
                    float64x2_t s3d = { s3[st0 + 15], s3[st1 + 15] }, s2d = { s2[st0 + 15], s2[st1 + 15] }, s1d = { s1[st0 + 15], s1[st1 + 15] };
                    cqbody = vaddq_f64(vaddq_f64(vaddq_f64(vmulq_f64(vag3, s3b), vmulq_f64(vag2, s2b)), vmulq_f64(vag1, s1b)), vmulq_f64(vag0, Qb));
                    cqgate = vaddq_f64(vaddq_f64(vaddq_f64(vmulq_f64(vag3, s3g), vmulq_f64(vag2, s2g)), vmulq_f64(vag1, s1g)), vmulq_f64(vag0, Qg));
                    cqdrn  = vaddq_f64(vaddq_f64(vaddq_f64(vmulq_f64(vag3, s3d), vmulq_f64(vag2, s2d)), vmulq_f64(vag1, s1d)), vmulq_f64(vag0, Qd));
                } else if (is_gear2) {
                    float64x2_t s2b = { s2[st0 + 11], s2[st1 + 11] }, s1b = { s1[st0 + 11], s1[st1 + 11] };
                    float64x2_t s2g = { s2[st0 + 13], s2[st1 + 13] }, s1g = { s1[st0 + 13], s1[st1 + 13] };
                    float64x2_t s2d = { s2[st0 + 15], s2[st1 + 15] }, s1d = { s1[st0 + 15], s1[st1 + 15] };
                    cqbody = vaddq_f64(vaddq_f64(vmulq_f64(vag2, s2b), vmulq_f64(vag1, s1b)), vmulq_f64(vag0, Qb));
                    cqgate = vaddq_f64(vaddq_f64(vmulq_f64(vag2, s2g), vmulq_f64(vag1, s1g)), vmulq_f64(vag0, Qg));
                    cqdrn  = vaddq_f64(vaddq_f64(vmulq_f64(vag2, s2d), vmulq_f64(vag1, s1d)), vmulq_f64(vag0, Qd));
                } else if (is_trap2) {
                    float64x2_t s1b = { s1[st0 + 11], s1[st1 + 11] }, s1cb = { s1[st0 + 12], s1[st1 + 12] };
                    float64x2_t s1g = { s1[st0 + 13], s1[st1 + 13] }, s1cg = { s1[st0 + 14], s1[st1 + 14] };
                    float64x2_t s1d = { s1[st0 + 15], s1[st1 + 15] }, s1cd = { s1[st0 + 16], s1[st1 + 16] };
                    cqbody = vaddq_f64(vmulq_f64(vnegq_f64(s1cb), vag1), vmulq_f64(vag0, vsubq_f64(Qb, s1b)));
                    cqgate = vaddq_f64(vmulq_f64(vnegq_f64(s1cg), vag1), vmulq_f64(vag0, vsubq_f64(Qg, s1g)));
                    cqdrn  = vaddq_f64(vmulq_f64(vnegq_f64(s1cd), vag1), vmulq_f64(vag0, vsubq_f64(Qd, s1d)));
                } else {
                    float64x2_t s1b = { s1[st0 + 11], s1[st1 + 11] };
                    float64x2_t s1g = { s1[st0 + 13], s1[st1 + 13] };
                    float64x2_t s1d = { s1[st0 + 15], s1[st1 + 15] };
                    cqbody = vaddq_f64(vmulq_f64(vag1, s1b), vmulq_f64(vag0, Qb));
                    cqgate = vaddq_f64(vmulq_f64(vag1, s1g), vmulq_f64(vag0, Qg));
                    cqdrn  = vaddq_f64(vmulq_f64(vag1, s1d), vmulq_f64(vag0, Qd));
                }
            } else {
                cqbody = vmulq_f64(vag0, Qb);
                cqgate = vmulq_f64(vag0, Qg);
                cqdrn  = vmulq_f64(vag0, Qd);
            }
            if (same0 || same1) {
                uint64x2_t msame = { same0 ? ~0ULL : 0ULL, same1 ? ~0ULL : 0ULL };
                float64x2_t b_cqb = { l20->base_cqb, l21->base_cqb };
                float64x2_t b_cqg = { l20->base_cqg, l21->base_cqg };
                float64x2_t b_cqd = { l20->base_cqd, l21->base_cqd };
                float64x2_t o_qb  = { l20->qb_st,    l21->qb_st };
                float64x2_t o_qg  = { l20->qg_st,    l21->qg_st };
                float64x2_t o_qd  = { l20->qd_st,    l21->qd_st };
                cqbody = vbslq_f64(msame, vaddq_f64(b_cqb, vmulq_f64(vag0, vsubq_f64(Qb, o_qb))), cqbody);
                cqgate = vbslq_f64(msame, vaddq_f64(b_cqg, vmulq_f64(vag0, vsubq_f64(Qg, o_qg))), cqgate);
                cqdrn  = vbslq_f64(msame, vaddq_f64(b_cqd, vmulq_f64(vag0, vsubq_f64(Qd, o_qd))), cqdrn);
            }
        }

        float64x2_t vm_type = vmulq_f64((float64x2_t){ sp0->m, sp1->m }, (float64x2_t){ c0->type, c1->type });
        float64x2_t r_g_pos = vmulq_f64(cqgate, vm_type);
        float64x2_t r_d     = vmulq_f64(vnegq_f64(vaddq_f64(Id, cqdrn)),  vm_type);
        float64x2_t r_b     = vmulq_f64(vnegq_f64(vaddq_f64(Ib, cqbody)), vm_type);
        float64x2_t r_s     = vsubq_f64(r_g_pos, vaddq_f64(r_d, r_b));
        float64x2_t c_Idtot = vbslq_f64(mrev, vnegq_f64(Id), Id);

        /* Store state0, l2, check, and residual outputs */
        s0[st0 + 0]  = vgetq_lane_f64(vbd,    0); s0[st0 + 1]  = vgetq_lane_f64(vbs,    0);
        s0[st0 + 2]  = vgetq_lane_f64(vgs,    0); s0[st0 + 3]  = vgetq_lane_f64(vds,    0);
        s0[st0 + 11] = vgetq_lane_f64(Qb,     0); s0[st0 + 12] = vgetq_lane_f64(cqbody, 0);
        s0[st0 + 13] = vgetq_lane_f64(Qg,     0); s0[st0 + 14] = vgetq_lane_f64(cqgate, 0);
        s0[st0 + 15] = vgetq_lane_f64(Qd,     0); s0[st0 + 16] = vgetq_lane_f64(cqdrn,  0);
        l20->qb_st    = vgetq_lane_f64(Qb,     0); l20->qg_st    = vgetq_lane_f64(Qg,     0); l20->qd_st    = vgetq_lane_f64(Qd,     0);
        l20->base_cqb = vgetq_lane_f64(cqbody, 0); l20->base_cqg = vgetq_lane_f64(cqgate, 0); l20->base_cqd = vgetq_lane_f64(cqdrn,  0);
        l20->a_vds = vgetq_lane_f64(vds, 0); l20->a_vgs = vgetq_lane_f64(vgs, 0);
        l20->a_vbs = vgetq_lane_f64(vbs, 0); l20->a_vbd = vgetq_lane_f64(vbd, 0);
        c0->last_vds = l20->a_vds; c0->last_vgs = l20->a_vgs; c0->last_vbs = l20->a_vbs;
        c0->Idtot = vgetq_lane_f64(c_Idtot, 0); c0->Ibtot = vgetq_lane_f64(Ib, 0);
        l20->base_Idtot = c0->Idtot; l20->base_Ibtot = c0->Ibtot;
        if (out_rd)     out_rd[i0]     = vgetq_lane_f64(r_d,     0);
        if (out_rg_pos) out_rg_pos[i0] = vgetq_lane_f64(r_g_pos, 0);
        if (out_rb)     out_rb[i0]     = vgetq_lane_f64(r_b,     0);
        if (out_rs)     out_rs[i0]     = vgetq_lane_f64(r_s,     0);

        if (two_lanes) {
            s0[st1 + 0]  = vgetq_lane_f64(vbd,    1); s0[st1 + 1]  = vgetq_lane_f64(vbs,    1);
            s0[st1 + 2]  = vgetq_lane_f64(vgs,    1); s0[st1 + 3]  = vgetq_lane_f64(vds,    1);
            s0[st1 + 11] = vgetq_lane_f64(Qb,     1); s0[st1 + 12] = vgetq_lane_f64(cqbody, 1);
            s0[st1 + 13] = vgetq_lane_f64(Qg,     1); s0[st1 + 14] = vgetq_lane_f64(cqgate, 1);
            s0[st1 + 15] = vgetq_lane_f64(Qd,     1); s0[st1 + 16] = vgetq_lane_f64(cqdrn,  1);
            l21->qb_st    = vgetq_lane_f64(Qb,     1); l21->qg_st    = vgetq_lane_f64(Qg,     1); l21->qd_st    = vgetq_lane_f64(Qd,     1);
            l21->base_cqb = vgetq_lane_f64(cqbody, 1); l21->base_cqg = vgetq_lane_f64(cqgate, 1); l21->base_cqd = vgetq_lane_f64(cqdrn,  1);
            l21->a_vds = vgetq_lane_f64(vds, 1); l21->a_vgs = vgetq_lane_f64(vgs, 1);
            l21->a_vbs = vgetq_lane_f64(vbs, 1); l21->a_vbd = vgetq_lane_f64(vbd, 1);
            c1->last_vds = l21->a_vds; c1->last_vgs = l21->a_vgs; c1->last_vbs = l21->a_vbs;
            c1->Idtot = vgetq_lane_f64(c_Idtot, 1); c1->Ibtot = vgetq_lane_f64(Ib, 1);
            l21->base_Idtot = c1->Idtot; l21->base_Ibtot = c1->Ibtot;
            if (out_rd)     out_rd[i1]     = vgetq_lane_f64(r_d,     1);
            if (out_rg_pos) out_rg_pos[i1] = vgetq_lane_f64(r_g_pos, 1);
            if (out_rb)     out_rb[i1]     = vgetq_lane_f64(r_b,     1);
            if (out_rs)     out_rs[i1]     = vgetq_lane_f64(r_s,     1);
        }

        /* Re-anchor cached DC & charge intercepts when phys_valid */
        if (c0->phys_valid) {
            double id0   = vgetq_lane_f64(Id, 0);
            double ib0   = vgetq_lane_f64(Ib, 0);
            double vmt0  = vgetq_lane_f64(vm_type, 0);
            double g44   = l20->mdc44 - (c0->has_dint ? sp0->mgd : 0.0);
            double vds_u = l20->a_vds * c0->type;
            double vgs_u = l20->a_vgs * c0->type;
            double vbs_u = l20->a_vbs * c0->type;
            double vgb   = l20->a_vgs - l20->a_vbs;
            l20->mdc_rhsd = (-id0 * vmt0) + (g44 * vds_u + l20->mdc46 * vgs_u - l20->mdc48 * vbs_u);
            l20->mdc_rhsb = (-ib0 * vmt0) + (l20->mdc58 * vds_u + l20->mdc59 * vgs_u + l20->mdc61 * vbs_u);
            l20->mdc_rhss = -(l20->mdc_rhsd + l20->mdc_rhsb);
            l20->q_lin_g  = -l20->Cggb * vgb + l20->Cgdb * l20->a_vbd + l20->Cgsb * l20->a_vbs;
            l20->q_lin_d  = -l20->Cdgb * vgb + l20->Cddb * l20->a_vbd + l20->Cdsb * l20->a_vbs;
            l20->q_lin_b  = -l20->Cbgb * vgb + l20->Cbdb * l20->a_vbd + l20->Cbsb * l20->a_vbs;
        }
        if (two_lanes && c1->phys_valid) {
            double id1   = vgetq_lane_f64(Id, 1);
            double ib1   = vgetq_lane_f64(Ib, 1);
            double vmt1  = vgetq_lane_f64(vm_type, 1);
            double g44   = l21->mdc44 - (c1->has_dint ? sp1->mgd : 0.0);
            double vds_u = l21->a_vds * c1->type;
            double vgs_u = l21->a_vgs * c1->type;
            double vbs_u = l21->a_vbs * c1->type;
            double vgb   = l21->a_vgs - l21->a_vbs;
            l21->mdc_rhsd = (-id1 * vmt1) + (g44 * vds_u + l21->mdc46 * vgs_u - l21->mdc48 * vbs_u);
            l21->mdc_rhsb = (-ib1 * vmt1) + (l21->mdc58 * vds_u + l21->mdc59 * vgs_u + l21->mdc61 * vbs_u);
            l21->mdc_rhss = -(l21->mdc_rhsd + l21->mdc_rhsb);
            l21->q_lin_g  = -l21->Cggb * vgb + l21->Cgdb * l21->a_vbd + l21->Cgsb * l21->a_vbs;
            l21->q_lin_d  = -l21->Cdgb * vgb + l21->Cddb * l21->a_vbd + l21->Cdsb * l21->a_vbs;
            l21->q_lin_b  = -l21->Cbgb * vgb + l21->Cbdb * l21->a_vbd + l21->Cbsb * l21->a_vbs;
        }
    }
}

/*
 * Batched 6x128-bit RHS-Only 2D Bicubic Hermite LUT evaluator for Modified-Newton (Chord).
 * Processes chunks of up to 12 (6x float64x2_t), interleaving 5-fn Hermite value evals
 * across 3 instances (12 FMA chains, 0 spills) and vectorizing NIintegrate + -F_mos assembly.
 * Returns total number of LUT hits.
 */
static __attribute__((noinline, unused)) int
b4a_lut_eval_batch_rhs_only(
    BSIM4Arm64LutSet *lut,
    const int *gids,
    const uint8_t *rflags,
    BSIM4AppleCheck * const *cpts,
    BSIM4AppleStamp * const *spts,
    BSIM4AppleL2 * const *l2pts,
    int n,
    const double *vds_arr,
    const double *vgs_arr,
    const double *vbs_arr,
    const uint8_t *same_arr,
    double cur_gmin,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3,
    double *out_rd,
    double *out_rg_pos,
    double *out_rb,
    double *out_rs,
    uint8_t *hit_mask_out)
{
    if (!lut || n <= 0) {
        if (hit_mask_out && n > 0)
            memset(hit_mask_out, 0, (size_t)n);
        return 0;
    }

    const int    nGeoms      = lut->nGeoms;
    const double x_min2d     = lut->x_min2d;
    const double x_max_safe  = lut->x_max_safe;
    const double y_max_safe  = lut->y_max_safe;
    const double inv_dx      = lut->inv_dx;
    const int    ng2d_m2     = lut->ng2d - 2;
    const int    nd          = lut->nd;
    const int    nd_m2       = nd - 2;
    const size_t fn_stride   = lut->fn_stride;
    const size_t geom_stride = lut->geom_stride;
    const size_t row_step    = (size_t)nd * 4u;

    int total_hits = 0;

    for (int base = 0; base < n; base += 12) {
        int m = n - base;
        if (m > 12) m = 12;

        int      h_idx[12];
        int      h_gid[12];
        uint8_t  h_same[12];
        uint64_t h_rev_mask[12] __attribute__((aligned(64)));
        double   h_x[12]        __attribute__((aligned(64)));
        double   h_y[12]        __attribute__((aligned(64)));
        double   h_vds[12]      __attribute__((aligned(64)));
        double   h_vgs[12]      __attribute__((aligned(64)));
        double   h_vbs[12]      __attribute__((aligned(64)));
        uint32_t no_phys_mask   = 0u;
        int      nh = 0;

        double *pool = __atomic_load_n(&lut->pool2d, __ATOMIC_ACQUIRE);

        for (int j = 0; j < m; j++) {
            int i = base + j;
            int gid = gids[i];
            if (gid < 0 || gid >= nGeoms) {
                if (hit_mask_out) hit_mask_out[i] = 0;
                continue;
            }
            double vds = vds_arr[i];
            double vgs = vgs_arr[i];
            double vbs = vbs_arr[i];
            uint8_t rf = rflags[i];

            int is_rev   = (vds < 0.0);
            int is_sym   = (rf & 8u) != 0;
            int sb_eq    = (rf & 1u) != 0;
            int db_eq    = (rf & 2u) != 0;
            int tiny_neg = (is_sym && is_rev  && vds >= -5.0e-4);
            int tiny_pos = (is_sym && !is_rev && vds <=  5.0e-4);
            if (!((sb_eq && (!is_rev || tiny_neg)) || (db_eq && (is_rev || tiny_pos)))) {
                if (hit_mask_out) hit_mask_out[i] = 0;
                continue;
            }
            if (!(tiny_neg || tiny_pos)) {
                double vbs_eff = is_rev ? (vbs - vds) : vbs;
                if (fabs(vbs_eff) > 1.0e-12) {
                    if (hit_mask_out) hit_mask_out[i] = 0;
                    continue;
                }
            }
            double x = is_rev ? (vgs - vds) : vgs;
            double y = is_rev ? -vds : vds;
            if (!(x >= x_min2d && x <= x_max_safe && y >= 0.0 && y <= y_max_safe)) {
                if (hit_mask_out) hit_mask_out[i] = 0;
                continue;
            }
            if (__builtin_expect(!pool || !__atomic_load_n(&lut->built2d[gid], __ATOMIC_ACQUIRE) || lut->gmin != cur_gmin, 0)) {
                int ok = 0;
#if defined(USE_OMP) && defined(_OPENMP)
                if (!omp_in_parallel())
#endif
                {
                    b4a_lut_build_geom2d(lut, gid, cur_gmin);
                    pool = __atomic_load_n(&lut->pool2d, __ATOMIC_ACQUIRE);
                    ok = (pool != NULL && __atomic_load_n(&lut->built2d[gid], __ATOMIC_ACQUIRE) != 0);
                }
                if (!ok) {
                    if (hit_mask_out) hit_mask_out[i] = 0;
                    continue;
                }
            }
            if (hit_mask_out) hit_mask_out[i] = 1;
            h_idx[nh]      = i;
            h_gid[nh]      = gid;
            h_same[nh]     = same_arr ? same_arr[i] : 0u;
            h_rev_mask[nh] = is_rev ? ~0ULL : 0ULL;
            h_x[nh]        = x;
            h_y[nh]        = y;
            h_vds[nh]      = vds;
            h_vgs[nh]      = vgs;
            h_vbs[nh]      = vbs;
            if (__builtin_expect(cpts[i]->phys_valid == 0, 0))
                no_phys_mask |= (1u << nh);
            nh++;
        }

        if (nh == 0)
            continue;
        total_hits += nh;

        if (nh & 1) {
            h_idx[nh]      = h_idx[nh - 1];
            h_gid[nh]      = h_gid[nh - 1];
            h_same[nh]     = h_same[nh - 1];
            h_rev_mask[nh] = h_rev_mask[nh - 1];
            h_x[nh]        = h_x[nh - 1];
            h_y[nh]        = h_y[nh - 1];
            h_vds[nh]      = h_vds[nh - 1];
            h_vgs[nh]      = h_vgs[nh - 1];
            h_vbs[nh]      = h_vbs[nh - 1];
        }

        int64_t          ix_arr[12] __attribute__((aligned(64)));
        int64_t          iy_arr[12] __attribute__((aligned(64)));
        B4ALutBasisVal   bv[12];
        B4ALutBasisDeriv bd[12];

        b4a_lut_batch_idx_basis(nh, h_x, h_y, x_min2d, inv_dx, ng2d_m2, nd_m2,
                                (no_phys_mask != 0u), ix_arr, iy_arr, bv, bd);

        const double *cell_ptr[12];
        for (int h = 0; h < nh; h++) {
            cell_ptr[h] = pool + (size_t)h_gid[h] * geom_stride
                        + (size_t)(ix_arr[h] * nd + iy_arr[h]) * 4u;
        }

        double out_f[5][12] __attribute__((aligned(64)));

        int h = (nh / 3) * 3;
        if (h > 0) {
            b4a_lut_hermite5_val_3x_loop(cell_ptr, h, fn_stride, row_step, bv, out_f);
        }
        if (h + 2 <= nh) {
            b4a_lut_hermite5_val_2x(cell_ptr[h], cell_ptr[h + 1],
                                    fn_stride, row_step,
                                    &bv[h], &bv[h + 1],
                                    out_f, h);
            h += 2;
        }
        if (h < nh) {
            const double *p = cell_ptr[h];
            for (int fn = 0; fn < 5; fn++) {
                out_f[fn][h] = b4a_lut_hermite_val(p + (size_t)fn * fn_stride, row_step,
                                                   bv[h].vhu0, bv[h].vhu1,
                                                   bv[h].vhv0, bv[h].vhv1);
            }
        }
        if (nh & 1) {
            for (int fn = 0; fn < 5; fn++)
                out_f[fn][nh] = out_f[fn][nh - 1];
        }

        /* Cold path: compute Id/Ib slopes only for rare lanes with !c->phys_valid */
        if (__builtin_expect(no_phys_mask != 0u, 0)) {
            uint32_t m_np = no_phys_mask;
            while (m_np) {
                int l = __builtin_ctz(m_np);
                m_np &= (m_np - 1u);
                const double *p = cell_ptr[l];
                double dc6[6];
                b4a_lut_hermite_val_grad_pair(p + 0u * fn_stride, p + 1u * fn_stride,
                                              row_step, inv_dx, &bv[l], &bd[l], dc6);
                double Id_g = dc6[1], Id_d = dc6[2];
                double Ib_g = dc6[4], Ib_d = dc6[5];
                int is_rev = (h_rev_mask[l] != 0ULL);
                if (is_rev) {
                    double Is_g_p = -(Id_g + Ib_g);
                    double Is_d_p = -(Id_d + Ib_d);
                    Id_d = -(Is_g_p + Is_d_p);
                    Id_g = Is_g_p;
                    Ib_d = -(Ib_g + Ib_d);
                }
                int idx = h_idx[l];
                BSIM4AppleCheck *c  = cpts[idx];
                BSIM4AppleStamp *sp = spts[idx];
                sp->von = lut->protoPPs[h_gid[l]].vth0_signed;
                c->cd_g = is_rev ? -Id_g : Id_g;
                c->cd_d = is_rev ? -Id_d : Id_d;
                c->cd_b = 0.0;
                c->cb_g = Ib_g;
                c->cb_d = Ib_d;
                c->cb_b = 0.0;
            }
        }

        b4a_lut_batch_rhs_finalize(
            nh, h_idx, h_rev_mask, h_same, cpts, spts, l2pts,
            h_vds, h_vgs, h_vbs, out_f,
            ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2,
            s0, s1, s2, s3, out_rd, out_rg_pos, out_rb, out_rs);
    }

    return total_hits;
}

#endif /* B4_ARM64_LUT_TYPES_DEFINED */
#endif /* NGSPICE_OPT_APPLE */
#endif /* NGSPICE_BSIM4_LUT_ARM64_H */
