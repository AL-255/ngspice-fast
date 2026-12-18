/*
 * Tier 2 (option exp_fast=1 / NGSPICE_EXP_FAST=1):
 * Zero-Gather L2-Resident 8-Wide AVX-512 Bicubic Hermite BSIM4 LUT for Rail-Tied CMOS Digital Standard Cells.
 *
 * Included inside bsim4_avx512_glue.h (parameterized by B4P(x) -> BSIM4v5##x or BSIM4v6##x).
 *
 * Key mathematical & microarchitectural properties:
 * 1. Automatic topological detection of CMOS digital standard-cell MOSFETs:
 *    - Bulk tied to constant DC supply rail (0 V for NMOS, VDD >= 1.2 V for PMOS)
 *    - Unit-finger symmetric core digital cell (m == 1, nf == 1, ad == 0, as == 0,
 *      Aseff == Adeff, Pseff == Pdeff, dNode == dNodePrime, sNode == sNodePrime, !hasTrapTunnel)
 *    - Geometry multiplicity >= 8 across the circuit (keeps all analog op-amps, VCOs,
 *      comparators, switched-cap integrators, and DAC switches on 100% analytical BSIM4).
 * 2. Rail-tied z === 0 2D specialization (~82% of all digital MOSFETs, including all INV/BUF
 *    gates and 3 of 4 transistors in NAND2/NOR2) while keeping stacked floating internal nodes
 *    (z != 0) on exact analytical AVX-512 BSIM4 via active-lane compaction:
 *      x = vgs'   in [-4*dx, VDD + 4*dx],  dx = VDD / {32 or 64} (exact IEEE-754 power-of-two!)
 *      y = |vds|  in [0,     VDD + 4*dx],  dy = dx
 *    Along (S==B && vds>=0) || (D==B && vds<0), V_bs' === 0 identically and dF/d(vbs') cancels
 *    identically out of every MNA matrix entry, RHS residual, charge linearization, and convTest!
 * 3. Zero-gather function-major layout pool2d[gid][fn][ix][iy][4]:
 *    Adjacent y-corners (iy, iy+1) form a single contiguous 64-byte ZMM vector (_mm512_loadu_pd),
 *    transposed in-register via b4_transpose_8x8_u (~100 cycles/8-lane block vs ~800 cycles BSIM4,
 *    242.7 KB/geom total footprint fitting inside Zen 5's L2/L3 cache with zero DRAM traffic).
 */

#if NGSPICE_OPT_SIMD && ARCH_HAS_AVX512

#include "ngspice/bsim4_ckt_compat.h"
#include "../../spicelib/devices/vsrc/vsrcdefs.h"
#include "../../spicelib/devices/isrc/isrcdefs.h"

#ifndef B4_LUT_TYPES_DEFINED
#define B4_LUT_TYPES_DEFINED

typedef struct {
    double             vdd;
    double             gmin;
    double             dx, inv_dx;
    int                div_xy;
    int                ng2d, nd;
    size_t             knots2d;       /* ng2d * nd */
    size_t             fn_stride;     /* knots2d * 4 */
    size_t             geom_stride;   /* knots2d * 20 */
    double             x_min2d, x_max_safe;
    double             y_max_safe;
    int                nGeoms;
    BSIM4Avx512Block  *protoBlks;     /* 64B-aligned [nGeoms], lane 0..7 identical unit device */
    uint8_t           *built2d;       /* [nGeoms] lazy build flag for z=0 2D table */
    double            *pool2d;        /* contiguous [nGeoms * geom_stride] allocated on first use */
    double            *scratch_raw;   /* reusable build scratch buffer (eliminates mmap/munmap faults) */
    size_t             scratch_cap;
} BSIM4AvxLutSet;

static inline void
b4_lut_init_grid(BSIM4AvxLutSet *lut, double vdd, int wide_margin)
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
b4_free_lut_set(void *p)
{
    BSIM4AvxLutSet *lut = (BSIM4AvxLutSet *)p;
    if (!lut) return;
    free(lut->scratch_raw);
    ng_aligned_free(lut->protoBlks);
    free(lut->built2d);
    ng_aligned_free(lut->pool2d);
    free(lut);
}

/* Rail flags decoupled via bsim4_ckt_compat.h (B4_RAIL_ENSURE) */

/* Discover constant DC supply rail nodes: rail_kind[u] = 1 (0V ground/VSS), 2 (VDD >= 1.2V), 0 (other).
 * Also marks independent Vsource terminal nodes (bit 2 = 4u) in g_exp_rail_flags when single-supply. */
static inline double
b4_lut_discover_rails(CKTcircuit *ckt, uint8_t **rail_kind_out, int *single_supply_out)
{
    *rail_kind_out = NULL;
    if (single_supply_out) *single_supply_out = 0;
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
                    int in = ii->ISRCnegNode;
                    if (ip > 0 && ip <= N && rk[ip] == 0) rk[ip] = 3;
                    if (in > 0 && in <= N && rk[in] == 0) rk[in] = 3;
                }
            }
        }
        *rail_kind_out = rk;
        int is_single = (vss_min >= -1.0e-6);
        if (single_supply_out) *single_supply_out = is_single;
        if (is_single) {
            unsigned char *rfl = B4_RAIL_ENSURE(ckt, N + 1, vdd_max);
            if (rfl) {
                for (int u = 1; u <= N; u++) {
                    if (vterm[u])
                        rfl[u] |= 4u;
                }
            }
        }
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
} B4LutGeomKey;

static inline uint64_t
b4_lut_hash_key(const B4LutGeomKey *k)
{
    const uint64_t *w = (const uint64_t *)k;
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < sizeof(B4LutGeomKey) / sizeof(uint64_t); i++) {
        h ^= w[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline double
b4_lut_clamp_slope(double m, double dm, double dp)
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
 * Precompute function-major 2D z=0 slice [5][ng][nd][4] ([f, dx*fx, dy*fy, dx*dy*fxy])
 * at vgs = x_min + ix*dx, vds = iy*dx, vbs = 0.0.
 */
static void
b4_lut_build_geom2d(
    BSIM4AvxLutSet * restrict lut,
    const BSIM4Avx512Block * restrict proto,
    double gmin,
    int ng, int nd,
    double x_min, double dx,
    double * restrict dst_geom)
{
    BSIM4Avx512Dyn tdyn;
    BSIM4Avx512Out tout;
    double dummy_s[8 * 32];
    memset(&tdyn, 0, sizeof(tdyn));
    memset(dummy_s, 0, sizeof(dummy_s));
    tdyn.n_active = 8;
    tdyn.type_v = proto->type;
    for (int ln = 0; ln < 8; ln++)
        tdyn.stateBase[ln] = ln * 32;

    const int nKnots = ng * nd;
    const size_t need = (size_t)nKnots * 15u;
    if (lut->scratch_cap < need) {
        free(lut->scratch_raw);
        lut->scratch_raw = (double *)malloc(need * sizeof(double));
        lut->scratch_cap = lut->scratch_raw ? need : 0;
    }
    double *raw = lut->scratch_raw;
    if (!raw) return;

    double a_vds[8], a_vgs[8];
    const v8d vbs = v8_set1(0.0);
    const v8d v_dx = v8_set1(dx);

    for (int base = 0; base < nKnots; base += 8) {
        int chunk = nKnots - base;
        if (chunk > 8) chunk = 8;
        for (int ln = 0; ln < 8; ln++) {
            int k = (ln < chunk) ? (base + ln) : base;
            int ix = k / nd;
            int iy = k - ix * nd;
            a_vgs[ln] = x_min + (double)ix * dx;
            a_vds[ln] = (double)iy * dx;
        }
        v8d vds = v8_load(a_vds);
        v8d vgs = v8_load(a_vgs);
        bsim4_avx512_eval_block(proto, &tdyn, vds, vgs, vbs, gmin, 0,
                                0.0, 0.0, 0.0, 0.0,
                                0, 0, 0, dummy_s, dummy_s, dummy_s, dummy_s,
                                &tout, 0, 0);

        v8d fv[5]  = { tdyn.Idtot, tdyn.Ibtot, tdyn.qg_st, tdyn.qd_st, tdyn.qb_st };
        v8d dfx[5] = { tdyn.cd_g * v_dx, tdyn.cb_g * v_dx, tdyn.Cggb * v_dx, tdyn.Cdgb * v_dx, tdyn.Cbgb * v_dx };
        v8d dfy[5] = { tdyn.cd_d * v_dx, tdyn.cb_d * v_dx, tdyn.Cgdb * v_dx, tdyn.Cddb * v_dx, tdyn.Cbdb * v_dx };

        double s_f[5][8], s_fx[5][8], s_fy[5][8];
        for (int fn = 0; fn < 5; fn++) {
            v8_store(s_f[fn],  fv[fn]);
            v8_store(s_fx[fn], dfx[fn]);
            v8_store(s_fy[fn], dfy[fn]);
        }
        for (int ln = 0; ln < chunk; ln++) {
            double *rk = raw + (size_t)(base + ln) * 15u;
            for (int fn = 0; fn < 5; fn++) {
                rk[fn * 3 + 0] = s_f[fn][ln];
                rk[fn * 3 + 1] = s_fx[fn][ln];
                rk[fn * 3 + 2] = s_fy[fn][ln];
            }
        }
    }

    /* Fritsch-Carlson monotone slope clamping on exponential DC currents (fn = 0: Id, fn = 1: Ib),
     * including boundary knots ix = 0, ng - 1 and iy = 0 (vds = 0), nd - 1 so gds never overshoots < 0! */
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
                rc[1] = b4_lut_clamp_slope(rc[1], dm, dp);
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
                rc[2] = b4_lut_clamp_slope(rc[2], dm, dp);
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
                    fxy = b4_lut_clamp_slope(fxy, dfy_m, dfy_p);
                }
                d[0] = r_c[fn * 3 + 0];
                d[1] = r_c[fn * 3 + 1];
                d[2] = r_c[fn * 3 + 2];
                d[3] = fxy;
            }
        }
    }
}

static void
b4_lut_ensure_geom2d(BSIM4AvxLutSet *lut, int gid, double gmin)
{
#ifdef USE_OMP
    #pragma omp critical(b4_lut_ensure_geom2d)
#endif
    {
        if (lut->gmin != gmin) {
            memset(lut->built2d, 0, (size_t)lut->nGeoms);
            lut->gmin = gmin;
        }
        if (!lut->pool2d) {
            double *p = NULL;
            size_t bytes = (size_t)lut->nGeoms * lut->geom_stride * sizeof(double);
            if (ng_posix_memalign((void **)&p, 64, bytes) == 0) {
                __atomic_store_n(&lut->pool2d, p, __ATOMIC_RELEASE);
            }
        }
        if (lut->pool2d && !__atomic_load_n(&lut->built2d[gid], __ATOMIC_ACQUIRE)) {
            double *dst = lut->pool2d + (size_t)gid * lut->geom_stride;
            b4_lut_build_geom2d(lut, &lut->protoBlks[gid], gmin,
                                lut->ng2d, lut->nd,
                                lut->x_min2d, lut->dx, dst);
            __atomic_store_n(&lut->built2d[gid], (uint8_t)1, __ATOMIC_RELEASE);
        }
    }
}

/* Prebuild all 2D LUT geometries serially before entering an OpenMP parallel region,
 * eliminating any critical-section or lazy-init overhead in the hot device-load loop. */
static inline void
b4_lut_prepare_all_geoms2d(BSIM4AvxLutSet *lut, double gmin)
{
    if (!lut || lut->nGeoms <= 0)
        return;
    if (lut->pool2d && lut->gmin == gmin) {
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
    for (int gid = 0; gid < lut->nGeoms; gid++)
        b4_lut_ensure_geom2d(lut, gid, gmin);
}

/* Fast 8-lane topological z === 0 + 2D-domain eligibility bitmask (3 cycles!) */
static inline __mmask8
b4_lut2d_lane_mask(
    const BSIM4AvxLutSet * restrict lut,
    const BSIM4Avx512Block * restrict b,
    v8d vds, v8d vgs,
    __mmask8 active_mask)
{
    const v8d z0 = v8_set1(0.0);
    __mmask8 elig = b->m_lut_elig & active_mask;
    if (!elig) return 0;
    __mmask8 m_rev = v8_lt(vds, z0);
    __mmask8 m_tiny_neg = b->m_sym_lut & m_rev & v8_ge(vds, v8_set1(-5.0e-4));
    __mmask8 m_tiny_pos = b->m_sym_lut & (~m_rev) & v8_le(vds, v8_set1(5.0e-4));
    __mmask8 m_z0  = ((b->m_sb_eq & (~m_rev | m_tiny_neg)) |
                      (b->m_db_eq & (m_rev  | m_tiny_pos))) & elig;
    if (!m_z0) return 0;
    v8d x = v8_sel(m_rev, vgs - vds, vgs);
    v8d y = v8_abs(vds);
    return m_z0 & v8_ge(x, v8_set1(lut->x_min2d)) & v8_le(x, v8_set1(lut->x_max_safe))
                & v8_le(y, v8_set1(lut->y_max_safe));
}

/*
 * Core Zero-Gather 8-Wide AVX-512 2D Bicubic Hermite Evaluator.
 * Used both for full in-place 8-lane blocks AND for 8-lane compacted Lut2dQueue batches!
 * Preconditions: all nact = dyn->n_active lanes satisfy b4_lut2d_lane_mask (m == 1, gdpr == gspr == 0).
 */
static inline int
b4_lut2d_eval_core(
    BSIM4AvxLutSet * restrict lut,
    const int16_t gids[8],
    const BSIM4Avx512Block * restrict b_unit, /* only b_unit->m (1.0) & b_unit->type used */
    v8d v_vth0s,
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
    const v8d two = v8_set1(2.0);
    const v8d three = v8_set1(3.0);
    const v8d four = v8_set1(4.0);
    const v8d six = v8_set1(6.0);
    int nact = dyn->n_active;
    __mmask8 active_mask = (__mmask8)((1u << nact) - 1u);

    __mmask8 m_rev = v8_lt(vds, z0) & active_mask;
    v8d x = v8_sel(m_rev, vgs - vds, vgs);
    v8d y = v8_abs(vds);

    v8d v_inv_dx = v8_set1(lut->inv_dx);
    v8d fx_idx = (x - v8_set1(lut->x_min2d)) * v_inv_dx;
    v8d fy_idx = y * v_inv_dx;
    v8d ix_fl = (v8d)_mm512_roundscale_pd((__m512d)fx_idx, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    v8d iy_fl = (v8d)_mm512_roundscale_pd((__m512d)fy_idx, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    ix_fl = v8_min(v8_max(ix_fl, z0), v8_set1((double)(lut->ng2d - 2)));
    iy_fl = v8_min(v8_max(iy_fl, z0), v8_set1((double)(lut->nd - 2)));
    v8d u = fx_idx - ix_fl;
    v8d v = fy_idx - iy_fl;

    v8d u2 = u * u, u3 = u2 * u;
    v8d hu00  = one - three * u2 + two * u3;
    v8d hu10  = u - two * u2 + u3;
    v8d hu01  = three * u2 - two * u3;
    v8d hu11  = u3 - u2;
    v8d dhu00 = six * (u2 - u);
    v8d dhu10 = one - four * u + three * u2;
    v8d dhu01 = six * (u - u2);
    v8d dhu11 = three * u2 - two * u;

    v8d v2 = v * v, v3 = v2 * v;
    v8d hv00  = one - three * v2 + two * v3;
    v8d hv10  = v - two * v2 + v3;
    v8d hv01  = three * v2 - two * v3;
    v8d hv11  = v3 - v2;
    v8d dhv00 = six * (v2 - v);
    v8d dhv10 = one - four * v + three * v2;
    v8d dhv01 = six * (v - v2);
    v8d dhv11 = three * v2 - two * v;

    double d_ix[8], d_iy[8];
    v8_store(d_ix, ix_fl);
    v8_store(d_iy, iy_fl);

    const int nd = lut->nd;
    const size_t fn_stride   = lut->fn_stride;
    const size_t geom_stride = lut->geom_stride;
    const size_t row_step    = (size_t)nd * 4u;
    const double *p[8];

    for (int ln = 0; ln < nact; ln++) {
        int gid = (int)gids[ln];
        double *pool = __atomic_load_n(&lut->pool2d, __ATOMIC_ACQUIRE);
        if (__builtin_expect(!pool || !__atomic_load_n(&lut->built2d[gid], __ATOMIC_ACQUIRE) || lut->gmin != ckt_gmin, 0)) {
            b4_lut_ensure_geom2d(lut, gid, ckt_gmin);
            pool = __atomic_load_n(&lut->pool2d, __ATOMIC_ACQUIRE);
            if (!pool) return 0;
        }
        int ix = (int)d_ix[ln];
        int iy = (int)d_iy[ln];
        p[ln] = pool + (size_t)gid * geom_stride + (size_t)(ix * nd + iy) * 4u;
    }
    for (int ln = nact; ln < 8; ln++)
        p[ln] = p[0];

    v8d F_val[5], F_g_p[5], F_d_p[5];
    for (int fn = 0; fn < 5; fn++) {
        v8d c0[8], c1[8];
        /* Contiguous 64B load of corners (0,0)+(0,1) across 8 lanes -> 8x8 register transpose */
        b4_transpose_8x8_u(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], c0);
        /* Contiguous 64B load of corners (1,0)+(1,1) across 8 lanes -> 8x8 register transpose */
        b4_transpose_8x8_u(p[0] + row_step, p[1] + row_step, p[2] + row_step, p[3] + row_step,
                           p[4] + row_step, p[5] + row_step, p[6] + row_step, p[7] + row_step, c1);
        for (int ln = 0; ln < 8; ln++)
            p[ln] += fn_stride;

        v8d r00  = hv00 * c0[0] + hv01 * c0[4] + hv10 * c0[2] + hv11 * c0[6];
        v8d r10  = hv00 * c0[1] + hv01 * c0[5] + hv10 * c0[3] + hv11 * c0[7];
        v8d r01  = hv00 * c1[0] + hv01 * c1[4] + hv10 * c1[2] + hv11 * c1[6];
        v8d r11  = hv00 * c1[1] + hv01 * c1[5] + hv10 * c1[3] + hv11 * c1[7];

        v8d dr00 = dhv00 * c0[0] + dhv01 * c0[4] + dhv10 * c0[2] + dhv11 * c0[6];
        v8d dr10 = dhv00 * c0[1] + dhv01 * c0[5] + dhv10 * c0[3] + dhv11 * c0[7];
        v8d dr01 = dhv00 * c1[0] + dhv01 * c1[4] + dhv10 * c1[2] + dhv11 * c1[6];
        v8d dr11 = dhv00 * c1[1] + dhv01 * c1[5] + dhv10 * c1[3] + dhv11 * c1[7];

        F_val[fn] = hu00 * r00 + hu10 * r10 + hu01 * r01 + hu11 * r11;
        F_g_p[fn] = (dhu00 * r00 + dhu10 * r10 + dhu01 * r01 + dhu11 * r11) * v_inv_dx;
        F_d_p[fn] = (hu00 * dr00 + hu10 * dr10 + hu01 * dr01 + hu11 * dr11) * v_inv_dx;
    }

    /* Map primed forward D/S quantities back to true terminal orientation where m_rev (vds < 0).
     * Along (S==B && vds>=0) || (D==B && vds<0), F_b_p cancels identically in MNA/RHS/convTest! */
    v8d Id = F_val[0], Id_g = F_g_p[0], Id_d = F_d_p[0];
    v8d Ib = F_val[1], Ib_g = F_g_p[1], Ib_d = F_d_p[1];
    v8d Qg = F_val[2], Qg_g = F_g_p[2], Qg_d = F_d_p[2];
    v8d Qd = F_val[3], Qd_g = F_g_p[3], Qd_d = F_d_p[3];
    v8d Qb = F_val[4], Qb_g = F_g_p[4], Qb_d = F_d_p[4];

    if (m_rev) {
        v8d Is_p   = -(Id + Ib);
        v8d Is_g_p = -(Id_g + Ib_g);
        v8d Is_d_p = -(Id_d + Ib_d);

        Id   = v8_sel(m_rev, Is_p, Id);
        Id_d = v8_sel(m_rev, -(Is_g_p + Is_d_p), Id_d);
        Id_g = v8_sel(m_rev, Is_g_p, Id_g);
        Ib_d = v8_sel(m_rev, -(Ib_g + Ib_d), Ib_d);

        v8d Qs_p   = -(Qg + Qb + Qd);
        v8d Qs_g_p = -(Qg_g + Qb_g + Qd_g);
        v8d Qs_d_p = -(Qg_d + Qb_d + Qd_d);

        Qd   = v8_sel(m_rev, Qs_p, Qd);
        Qd_d = v8_sel(m_rev, -(Qs_g_p + Qs_d_p), Qd_d);
        Qd_g = v8_sel(m_rev, Qs_g_p, Qd_g);
        Qg_d = v8_sel(m_rev, -(Qg_g + Qg_d), Qg_d);
        Qb_d = v8_sel(m_rev, -(Qb_g + Qb_d), Qb_d);
    }

    v8d vbd = vbs - vds;
    v8d vgb = vgs - vbs;
    v8d vm = b_unit->m;
    v8d vm_type = vm * b_unit->type;

    dyn->von      = v_vth0s;
    dyn->base_vds = dyn->last_vds = vds;
    dyn->base_vgs = dyn->last_vgs = vgs;
    dyn->base_vbs = dyn->last_vbs = vbs;
    dyn->qg_st = Qg; dyn->qd_st = Qd; dyn->qb_st = Qb;

    v8d Cggb = Qg_g, Cgdb = Qg_d, Cgsb = -(Qg_g + Qg_d);
    v8d Cdgb = Qd_g, Cddb = Qd_d, Cdsb = -(Qd_g + Qd_d);
    v8d Cbgb = Qb_g, Cbdb = Qb_d, Cbsb = -(Qb_g + Qb_d);

    dyn->Cggb = Cggb; dyn->Cgdb = Cgdb; dyn->Cgsb = Cgsb;
    dyn->Cdgb = Cdgb; dyn->Cddb = Cddb; dyn->Cdsb = Cdsb;
    dyn->Cbgb = Cbgb; dyn->Cbdb = Cbdb; dyn->Cbsb = Cbsb;
    dyn->Csgb = -(Cggb + Cdgb + Cbgb);
    dyn->Csdb = -(Cgdb + Cddb + Cbdb);
    dyn->Cssb = -(Cgsb + Cdsb + Cbsb);

    dyn->mdc44 = vm * Id_d;
    dyn->mdc46 = vm * Id_g;
    dyn->mdc48 = z0;
    dyn->mdc47 = vm * (Id_d + Id_g);

    dyn->mdc58 = vm * Ib_d;
    dyn->mdc59 = vm * Ib_g;
    dyn->mdc61 = z0;
    dyn->mdc60 = -vm * (Ib_d + Ib_g);

    dyn->mdc51 = vm * (Id_d + Ib_d);
    dyn->mdc52 = -vm * (Id_g + Ib_g);
    dyn->mdc55 = z0;
    dyn->mdc53 = vm * (Id_d + Id_g + Ib_d + Ib_g);

    v8d rhsd = vm_type * (Id_d * vds + Id_g * vgs - Id);
    v8d rhsb = vm_type * (Ib_d * vds + Ib_g * vgs - Ib);
    dyn->mdc_rhsd = rhsd;
    dyn->mdc_rhsb = rhsb;
    dyn->mdc_rhss = -(rhsd + rhsb);

    dyn->q_lin_g = -Cggb * vgb + Cgdb * vbd + Cgsb * vbs;
    dyn->q_lin_d = -Cdgb * vgb + Cddb * vbd + Cdsb * vbs;
    dyn->q_lin_b = -Cbgb * vgb + Cbdb * vbd + Cbsb * vbs;

    dyn->Idtot = dyn->base_Idtot = v8_sel(m_rev, -Id, Id);
    dyn->cd_g  = v8_sel(m_rev, -Id_g, Id_g);
    dyn->cd_d  = v8_sel(m_rev, -Id_d, Id_d);
    dyn->cd_b  = z0;

    dyn->Ibtot = dyn->base_Ibtot = Ib;
    dyn->cb_g  = Ib_g;
    dyn->cb_d  = Ib_d;
    dyn->cb_b  = z0;

    bsim4_avx512_integrate_and_assemble(b_unit, dyn, vds, vgs, vbs, 0, reuse_hist,
                                        ag0, ag1, ag2, ag3,
                                        is_gear3, is_gear2, is_trap2, s0, s1, s2, s3);
    return 1;
}

/*
 * Fast RHS-Only Zero-Gather 8-Wide AVX-512 2D Bicubic Hermite Evaluator (exp_fast Chord iterations):
 * Populates exact dyn->C*, dyn->mdc*, dyn->cd_*, dyn->cb_*, dyn->base_*, dyn->last_* (phys_valid=1!)
 * and stores true KCL residual -F_mos(vds, vgs, vbs) in dyn->st_rhs*, skipping all 16 st_v* stores!
 */
static inline int
b4_lut2d_eval_core_rhs_only(
    BSIM4AvxLutSet * restrict lut,
    const int16_t gids[8],
    const BSIM4Avx512Block * restrict b_unit,
    v8d v_vth0s,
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
    const v8d two = v8_set1(2.0);
    const v8d three = v8_set1(3.0);
    const v8d four = v8_set1(4.0);
    const v8d six = v8_set1(6.0);
    int nact = dyn->n_active;
    __mmask8 active_mask = (__mmask8)((1u << nact) - 1u);

    __mmask8 m_rev = v8_lt(vds, z0) & active_mask;
    v8d x = v8_sel(m_rev, vgs - vds, vgs);
    v8d y = v8_abs(vds);

    v8d v_inv_dx = v8_set1(lut->inv_dx);
    v8d fx_idx = (x - v8_set1(lut->x_min2d)) * v_inv_dx;
    v8d fy_idx = y * v_inv_dx;
    v8d ix_fl = (v8d)_mm512_roundscale_pd((__m512d)fx_idx, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    v8d iy_fl = (v8d)_mm512_roundscale_pd((__m512d)fy_idx, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    ix_fl = v8_min(v8_max(ix_fl, z0), v8_set1((double)(lut->ng2d - 2)));
    iy_fl = v8_min(v8_max(iy_fl, z0), v8_set1((double)(lut->nd - 2)));
    v8d u = fx_idx - ix_fl;
    v8d v = fy_idx - iy_fl;

    v8d u2 = u * u, u3 = u2 * u;
    v8d hu00  = one - three * u2 + two * u3;
    v8d hu10  = u - two * u2 + u3;
    v8d hu01  = three * u2 - two * u3;
    v8d hu11  = u3 - u2;
    v8d dhu00 = six * (u2 - u);
    v8d dhu10 = one - four * u + three * u2;
    v8d dhu01 = six * (u - u2);
    v8d dhu11 = three * u2 - two * u;

    v8d v2 = v * v, v3 = v2 * v;
    v8d hv00  = one - three * v2 + two * v3;
    v8d hv10  = v - two * v2 + v3;
    v8d hv01  = three * v2 - two * v3;
    v8d hv11  = v3 - v2;
    v8d dhv00 = six * (v2 - v);
    v8d dhv10 = one - four * v + three * v2;
    v8d dhv01 = six * (v - v2);
    v8d dhv11 = three * v2 - two * v;

    double d_ix[8], d_iy[8];
    v8_store(d_ix, ix_fl);
    v8_store(d_iy, iy_fl);

    const int nd = lut->nd;
    const size_t fn_stride   = lut->fn_stride;
    const size_t geom_stride = lut->geom_stride;
    const size_t row_step    = (size_t)nd * 4u;
    const double *p[8];

    for (int ln = 0; ln < nact; ln++) {
        int gid = (int)gids[ln];
        double *pool = __atomic_load_n(&lut->pool2d, __ATOMIC_ACQUIRE);
        if (__builtin_expect(!pool || !__atomic_load_n(&lut->built2d[gid], __ATOMIC_ACQUIRE) || lut->gmin != ckt_gmin, 0)) {
            b4_lut_ensure_geom2d(lut, gid, ckt_gmin);
            pool = __atomic_load_n(&lut->pool2d, __ATOMIC_ACQUIRE);
            if (!pool) return 0;
        }
        int ix = (int)d_ix[ln];
        int iy = (int)d_iy[ln];
        p[ln] = pool + (size_t)gid * geom_stride + (size_t)(ix * nd + iy) * 4u;
    }
    for (int ln = nact; ln < 8; ln++)
        p[ln] = p[0];

    v8d F_val[5], F_g_p[5], F_d_p[5];
    for (int fn = 0; fn < 5; fn++) {
        v8d c0[8], c1[8];
        b4_transpose_8x8_u(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], c0);
        b4_transpose_8x8_u(p[0] + row_step, p[1] + row_step, p[2] + row_step, p[3] + row_step,
                           p[4] + row_step, p[5] + row_step, p[6] + row_step, p[7] + row_step, c1);
        for (int ln = 0; ln < 8; ln++)
            p[ln] += fn_stride;

        v8d r00  = hv00 * c0[0] + hv01 * c0[4] + hv10 * c0[2] + hv11 * c0[6];
        v8d r10  = hv00 * c0[1] + hv01 * c0[5] + hv10 * c0[3] + hv11 * c0[7];
        v8d r01  = hv00 * c1[0] + hv01 * c1[4] + hv10 * c1[2] + hv11 * c1[6];
        v8d r11  = hv00 * c1[1] + hv01 * c1[5] + hv10 * c1[3] + hv11 * c1[7];

        v8d dr00 = dhv00 * c0[0] + dhv01 * c0[4] + dhv10 * c0[2] + dhv11 * c0[6];
        v8d dr10 = dhv00 * c0[1] + dhv01 * c0[5] + dhv10 * c0[3] + dhv11 * c0[7];
        v8d dr01 = dhv00 * c1[0] + dhv01 * c1[4] + dhv10 * c1[2] + dhv11 * c1[6];
        v8d dr11 = dhv00 * c1[1] + dhv01 * c1[5] + dhv10 * c1[3] + dhv11 * c1[7];

        F_val[fn] = hu00 * r00 + hu10 * r10 + hu01 * r01 + hu11 * r11;
        F_g_p[fn] = (dhu00 * r00 + dhu10 * r10 + dhu01 * r01 + dhu11 * r11) * v_inv_dx;
        F_d_p[fn] = (hu00 * dr00 + hu10 * dr10 + hu01 * dr01 + hu11 * dr11) * v_inv_dx;
    }

    v8d Id = F_val[0], Id_g = F_g_p[0], Id_d = F_d_p[0];
    v8d Ib = F_val[1], Ib_g = F_g_p[1], Ib_d = F_d_p[1];
    v8d Qg = F_val[2], Qg_g = F_g_p[2], Qg_d = F_d_p[2];
    v8d Qd = F_val[3], Qd_g = F_g_p[3], Qd_d = F_d_p[3];
    v8d Qb = F_val[4], Qb_g = F_g_p[4], Qb_d = F_d_p[4];

    if (m_rev) {
        v8d Is_p   = -(Id + Ib);
        v8d Is_g_p = -(Id_g + Ib_g);
        v8d Is_d_p = -(Id_d + Ib_d);

        Id   = v8_sel(m_rev, Is_p, Id);
        Id_d = v8_sel(m_rev, -(Is_g_p + Is_d_p), Id_d);
        Id_g = v8_sel(m_rev, Is_g_p, Id_g);
        Ib_d = v8_sel(m_rev, -(Ib_g + Ib_d), Ib_d);

        v8d Qs_p   = -(Qg + Qb + Qd);
        v8d Qs_g_p = -(Qg_g + Qb_g + Qd_g);
        v8d Qs_d_p = -(Qg_d + Qb_d + Qd_d);

        Qd   = v8_sel(m_rev, Qs_p, Qd);
        Qd_d = v8_sel(m_rev, -(Qs_g_p + Qs_d_p), Qd_d);
        Qd_g = v8_sel(m_rev, Qs_g_p, Qd_g);
        Qg_d = v8_sel(m_rev, -(Qg_g + Qg_d), Qg_d);
        Qb_d = v8_sel(m_rev, -(Qb_g + Qb_d), Qb_d);
    }

    v8d vbd = vbs - vds;
    v8d vgb = vgs - vbs;
    v8d vm = b_unit->m;
    v8d vm_type = vm * b_unit->type;

    dyn->von      = v_vth0s;
    dyn->base_vds = dyn->last_vds = vds;
    dyn->base_vgs = dyn->last_vgs = vgs;
    dyn->base_vbs = dyn->last_vbs = vbs;
    dyn->qg_st = Qg; dyn->qd_st = Qd; dyn->qb_st = Qb;

    v8d Cggb = Qg_g, Cgdb = Qg_d, Cgsb = -(Qg_g + Qg_d);
    v8d Cdgb = Qd_g, Cddb = Qd_d, Cdsb = -(Qd_g + Qd_d);
    v8d Cbgb = Qb_g, Cbdb = Qb_d, Cbsb = -(Qb_g + Qb_d);

    dyn->Cggb = Cggb; dyn->Cgdb = Cgdb; dyn->Cgsb = Cgsb;
    dyn->Cdgb = Cdgb; dyn->Cddb = Cddb; dyn->Cdsb = Cdsb;
    dyn->Cbgb = Cbgb; dyn->Cbdb = Cbdb; dyn->Cbsb = Cbsb;
    dyn->Csgb = -(Cggb + Cdgb + Cbgb);
    dyn->Csdb = -(Cgdb + Cddb + Cbdb);
    dyn->Cssb = -(Cgsb + Cdsb + Cbsb);

    dyn->mdc44 = vm * Id_d;
    dyn->mdc46 = vm * Id_g;
    dyn->mdc48 = z0;
    dyn->mdc47 = vm * (Id_d + Id_g);

    dyn->mdc58 = vm * Ib_d;
    dyn->mdc59 = vm * Ib_g;
    dyn->mdc61 = z0;
    dyn->mdc60 = -vm * (Ib_d + Ib_g);

    dyn->mdc51 = vm * (Id_d + Ib_d);
    dyn->mdc52 = -vm * (Id_g + Ib_g);
    dyn->mdc55 = z0;
    dyn->mdc53 = vm * (Id_d + Id_g + Ib_d + Ib_g);

    v8d rhsd = vm_type * (Id_d * vds + Id_g * vgs - Id);
    v8d rhsb = vm_type * (Ib_d * vds + Ib_g * vgs - Ib);
    dyn->mdc_rhsd = rhsd;
    dyn->mdc_rhsb = rhsb;
    dyn->mdc_rhss = -(rhsd + rhsb);

    dyn->q_lin_g = -Cggb * vgb + Cgdb * vbd + Cgsb * vbs;
    dyn->q_lin_d = -Cdgb * vgb + Cddb * vbd + Cdsb * vbs;
    dyn->q_lin_b = -Cbgb * vgb + Cbdb * vbd + Cbsb * vbs;

    dyn->Idtot = dyn->base_Idtot = v8_sel(m_rev, -Id, Id);
    dyn->cd_g  = v8_sel(m_rev, -Id_g, Id_g);
    dyn->cd_d  = v8_sel(m_rev, -Id_d, Id_d);
    dyn->cd_b  = z0;

    dyn->Ibtot = dyn->base_Ibtot = Ib;
    dyn->cb_g  = Ib_g;
    dyn->cb_d  = Ib_d;
    dyn->cb_b  = z0;

    if (!reuse_hist) {
        double a_hb[8] = {0}, a_hg[8] = {0}, a_hd[8] = {0};
        if (is_gear3) {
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
    v8d cqbody = dyn->hist_b + v_ag0 * Qb;
    v8d cqgate = dyn->hist_g + v_ag0 * Qg;
    v8d cqdrn  = dyn->hist_d + v_ag0 * Qd;

    {
        double lvbd[8], lvbs[8], lvgs[8], lvds[8];
        double lqb[8], lqg[8], lqd[8];
        double lcqb[8], lcqg[8], lcqd[8];
        v8_store(lvbd, vbd); v8_store(lvbs, vbs);
        v8_store(lvgs, vgs); v8_store(lvds, vds);
        v8_store(lqb, Qb);     v8_store(lqg, Qg);     v8_store(lqd, Qd);
        v8_store(lcqb, cqbody); v8_store(lcqg, cqgate); v8_store(lcqd, cqdrn);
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

    v8d r_g_pos = cqgate * vm_type;
    v8d r_d     = -(Id + cqdrn) * vm_type;
    v8d r_b     = -(Ib + cqbody) * vm_type;
    v8d r_s     = r_g_pos - (r_d + r_b);

    v8_store(dyn->st_rhsd, r_d);
    v8_store(dyn->st_rhsg, r_g_pos);
    v8_store(dyn->st_rhsb, r_b);
    v8_store(dyn->st_rhss, r_s);
    return 1;
}

static inline int
b4_lut2d_eval_block(
    BSIM4AvxLutSet * restrict lut,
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
    int nact = dyn->n_active;
    __mmask8 active_mask = (__mmask8)((1u << nact) - 1u);
    if (b4_lut2d_lane_mask(lut, b, vds, vgs, active_mask) != active_mask)
        return 0;
    return b4_lut2d_eval_core(lut, b->lutGeomId, b, b->vth0_signed, dyn,
                              vds, vgs, vbs, ckt_gmin, reuse_hist, ag0, ag1, ag2, ag3,
                              is_gear3, is_gear2, is_trap2, s0, s1, s2, s3);
}

#endif /* B4_LUT_TYPES_DEFINED */
#endif /* NGSPICE_OPT_SIMD && ARCH_HAS_AVX512 */
