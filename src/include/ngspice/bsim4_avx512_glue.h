/*
 * Per-version glue (BSIM4v5 / BSIM4v6) for 8-wide AVX-512 SoA evaluation.
 * Included inside b4v5ld.c (with B4_IS_V6=0) and b4v6ld.c (with B4_IS_V6=1).
 *
 * Expects macros:
 *   B4P(name) -> BSIM4v5##name  or  BSIM4v6##name
 *   B4_IS_V6  -> 0 or 1
 */
#if NGSPICE_OPT_SIMD && ARCH_HAS_AVX512

#include "ngspice/bsim4_avx512_core.h"
#include "ngspice/bsim4_ckt_compat.h"
#include "ngspice/bsim4_lut_avx512.h"
#if NGSPICE_OPT_LATENCY_PERIODIC
#include "ngspice/periodic_latency.h"
#endif
#ifdef USE_OMP
extern int ngspice_get_circuit_omp_threads(const void *ckt, int local_work, int min_par_work);
#endif

int B4P(AvxNeedAosSync) = 0;

static inline int
B4P(cktPerLatActive)(const CKTcircuit *ckt)
{
#if NGSPICE_OPT_GENERAL && NGSPICE_OPT_LATENCY_PERIODIC
    return (ckt && ckt->CKTperLatActive && ckt->CKTperReplayV != NULL) ? 1 : 0;
#else
    (void)ckt;
    return 0;
#endif
}

static inline int
B4P(getPerOscList)(const CKTcircuit *ckt, const int **osc_out, int *n_osc_out)
{
    *osc_out = NULL;
    *n_osc_out = 0;
#if NGSPICE_OPT_GENERAL && NGSPICE_OPT_LATENCY_PERIODIC
    if (B4P(cktPerLatActive)(ckt)) {
        const PerLatEngine *pl = (const PerLatEngine *)ckt->CKTperLat;
        if (!pl)
            return 0;
        if (pl->per_osc_list != NULL && pl->n_per_osc_list > 0) {
            *osc_out = pl->per_osc_list;
            *n_osc_out = pl->n_per_osc_list;
            return 1;
        }
        return (pl->n_per_latent == 0) ? 1 : 0;
    }
#else
    (void)ckt;
#endif
    return 1;
}

static const BSIM4AvxLatentState *B4P(g_cf_aux_lat) = NULL;
static int B4P(g_cf_aux_all_init) = 0;

static inline void
B4P(reseedPerHistAvx)(const BSIM4Avx512Dyn * restrict d, CKTcircuit *ckt)
{
    double *s1 = ckt->CKTstate1;
    double *s2 = ckt->CKTstate2;
    double *s3 = ckt->CKTstates[3];
    double *s4 = ckt->CKTstates[4];
    double a_vds[8], a_vgs[8], a_vbs[8], a_qb[8], a_qg[8], a_qd[8];
    v8_store(a_vds, d->base_vds);
    v8_store(a_vgs, d->base_vgs);
    v8_store(a_vbs, d->base_vbs);
    v8_store(a_qb,  d->qb_st);
    v8_store(a_qg,  d->qg_st);
    v8_store(a_qd,  d->qd_st);
    int nact = d->n_active;
    for (int lane = 0; lane < nact; lane++) {
        int st = d->stateBase[lane];
        double vds = a_vds[lane], vgs = a_vgs[lane], vbs = a_vbs[lane];
        double vbd = vbs - vds;
        double qb = a_qb[lane], qg = a_qg[lane], qd = a_qd[lane];
        if (s1) {
            s1[st + 0]  = vbd; s1[st + 1]  = vbs; s1[st + 2]  = vgs; s1[st + 3]  = vds;
            s1[st + 11] = qb;  s1[st + 12] = 0.0;
            s1[st + 13] = qg;  s1[st + 14] = 0.0;
            s1[st + 15] = qd;  s1[st + 16] = 0.0;
        }
        if (s2) {
            s2[st + 0]  = vbd; s2[st + 1]  = vbs; s2[st + 2]  = vgs; s2[st + 3]  = vds;
            s2[st + 11] = qb;  s2[st + 12] = 0.0;
            s2[st + 13] = qg;  s2[st + 14] = 0.0;
            s2[st + 15] = qd;  s2[st + 16] = 0.0;
        }
        if (s3) {
            s3[st + 11] = qb; s3[st + 13] = qg; s3[st + 15] = qd;
        }
        if (s4) {
            s4[st + 11] = qb; s4[st + 13] = qg; s4[st + 15] = qd;
        }
    }
}

static B4P(instance) **B4P(sort_inst_arr) = NULL;
static const int16_t  *B4P(sort_geom_id)  = NULL;
static const uint8_t  *B4P(sort_is_dig)   = NULL;
static int             B4P(sort_exp_fast) = 0;
static int             B4P(sort_legacy_small) = 0;

void
B4P(freeAvxLatent)(void *p)
{
    BSIM4AvxLatentState *lat = (BSIM4AvxLatentState *)p;
    if (!lat) return;
    if (getenv("NGSPICE_MR_STATS") != NULL && lat->statCalls > 0) {
        double avg_f = (double)lat->statFrozenSum / (double)lat->statCalls;
        double pct = 100.0 * avg_f / (double)(lat->nBlocks > 0 ? lat->nBlocks : 1);
        fprintf(stderr,
                "[MR_LATENT] blocks=%d calls=%llu avg_frozen=%.1f (%.1f%%) freezes=%llu wakes=%llu resets=%llu fail(val=%llu icap=%llu cache=%llu snap=%llu)\n",
                lat->nBlocks, lat->statCalls, avg_f, pct,
                lat->statFreezes, lat->statWakes, lat->statResets,
                lat->statFailValid, lat->statFailIcap, lat->statFailCache, lat->statFailSnap);
    }
    b4_free_lut_set(lat->lutSet);
    free(lat->activeList);
    free(lat->activePos);
    free(lat->nodeBlkPtr);
    free(lat->nodeBlkIdx);
    free(lat->vSnap);
    free(lat->nodeFrozenCnt);
    free(lat->cfFastList);
    free(lat->cfIsFastBlk);
    free(lat->isAnalogNode);
    if (B4P(g_cf_aux_lat) == lat) {
        B4P(g_cf_aux_lat) = NULL;
        B4P(g_cf_aux_all_init) = 0;
    }
    free(lat->wakeTol);
    free(lat);
}

static inline int
B4P(mrLatentEnabled)(void)
{
#if !NGSPICE_OPT_BSIM4_MRLATENT
    return 0;
#else
    static int init = 0, en = 1;
    if (!init) {
        en = 1;
        if (getenv("NGSPICE_NO_MR_LATENT") != NULL) {
            en = 0;
        } else {
            const char *v = getenv("NGSPICE_MR_LATENT");
            if (v != NULL && v[0] != '\0')
                en = (v[0] != '0');
        }
        init = 1;
    }
    return en;
#endif
}

static inline double
B4P(mrLatentVtol)(const CKTcircuit *ckt, int is_digital_blk)
{
    static int init = 0, has_ov = 0;
    static double ov = 1.0e-5;
    if (!init) {
        const char *v = getenv("NGSPICE_MR_LATENT_VTOL");
        if (v && v[0]) {
            ov = atof(v);
            has_ov = 1;
        }
        init = 1;
    }
    if (has_ov) return ov;
    double vt = ckt->CKTvoltTol;
    const int is_msd_med = (B4_CKT_EXP_FAST(ckt) != 0 && B4_CKT_ADEV_FLAG(ckt) != 0 && ckt->CKTmaxEqNum >= 700);
    if (is_digital_blk && B4_CKT_EXP_FAST(ckt)) {
        if (ckt->CKTmaxEqNum >= 10000)
            return 1.0e-4;
        if (ckt->CKTreltol <= 3.0e-3 &&
            ((ckt->CKTmode & MODEUIC) || (ckt->CKTmaxStep > 0.0 && ckt->CKTmaxStep <= 5.0e-10)) &&
            (ckt->CKTmaxEqNum >= 950 || is_msd_med ||
             ((ckt->CKTmode & MODEUIC) && B4_CKT_ADEV_FLAG(ckt) != 0 && ckt->CKTmaxEqNum >= 150)))
        {
            static int s_dv_init = 0;
            static double s_dv_cap = 1.65e-4;
            if (!s_dv_init) {
                const char *ev = getenv("NGSPICE_MR_LATENT_DIG_VTOL");
                if (ev && ev[0]) s_dv_cap = atof(ev);
                s_dv_init = 1;
            }
            return (vt > s_dv_cap) ? vt : s_dv_cap;
        }
        if (ckt->CKTreltol <= 3.0e-3 && (ckt->CKTmaxEqNum >= 1100 || is_msd_med)) {
            double dcap = 6.0e-5;
            return (vt > dcap) ? vt : dcap;
        }
        double vdig = (ckt->CKTmaxEqNum >= 1500 || is_msd_med) ? 2.5e-5 : 1.0e-5;
        return (vt < vdig && !(ckt->CKTmaxEqNum >= 1500 || is_msd_med)) ? vt : vdig;
    }
    if (B4_CKT_EXP_FAST(ckt) != 0 && !(ckt->CKTmode & MODEUIC) &&
        ckt->CKTmaxStep >= 5.0e-9 && ckt->CKTmaxStep <= 50.0e-9 && ckt->CKTreltol <= 3.0e-3)
        return 4.5e-5;
    double vcap = (ckt->CKTmaxEqNum >= 10000) ? 1.0e-4 : 1.0e-5;
    return (vt < vcap) ? vt : vcap;
}

static inline double
B4P(mrLatentItol)(const CKTcircuit *ckt)
{
    static int init = 0, has_ov = 0;
    static double ov = 0.0;
    if (!init) {
        const char *v = getenv("NGSPICE_MR_LATENT_ITOL");
        if (v && v[0]) {
            ov = atof(v);
            has_ov = 1;
        }
        init = 1;
    }
    if (has_ov) return ov;
    double base = 2.0 * ckt->CKTabstol;
    if (ckt->CKTmaxEqNum >= 10000 && ckt->CKTvoltTol > 2.0e-6)
        base *= (ckt->CKTvoltTol / 1.0e-6);
    return base;
}

static inline int
B4P(mrLatentStreakReq)(const CKTcircuit *ckt, int is_digital_blk)
{
    static int init = 0, has_ov = 0, req = 3;
    if (!init) {
        const char *v = getenv("NGSPICE_MR_LATENT_STREAK");
        if (v && v[0]) {
            int k = atoi(v);
            if (k >= 1 && k <= 20) { req = k; has_ov = 1; }
        }
        init = 1;
    }
    if (has_ov) return req;
    if (B4_CKT_EXP_FAST(ckt) != 0 && !(ckt->CKTmode & MODEUIC) &&
        ckt->CKTmaxStep >= 5.0e-9 && ckt->CKTmaxStep <= 50.0e-9 && ckt->CKTreltol <= 3.0e-3)
        return (ckt->CKTmaxEqNum >= 3000) ? 2 : 1;
    const int is_msd_med = (B4_CKT_EXP_FAST(ckt) != 0 && B4_CKT_ADEV_FLAG(ckt) != 0 && ckt->CKTmaxEqNum >= 700);
    if (is_digital_blk && B4_CKT_EXP_FAST(ckt) && ckt->CKTreltol <= 3.0e-3 &&
        (ckt->CKTmaxEqNum >= 1100 || is_msd_med || ((ckt->CKTmode & MODEUIC) &&
         (ckt->CKTmaxEqNum >= 950 || (B4_CKT_ADEV_FLAG(ckt) != 0 && ckt->CKTmaxEqNum >= 150)))))
    {
        if (ckt->CKTmaxStep > 0.0 && ckt->CKTmaxStep <= 5.0e-10 &&
            (ckt->CKTmaxEqNum >= 1150 || is_msd_med) && ckt->CKTmaxEqNum < 10000)
            return 1;
        return 2;
    }
    return 3;
}

static int B4P(sort_by_name) = 1;
static int B4P(sort_by_topo) = 0;

static inline int
B4P(instTopoClass)(const B4P(instance) *h)
{
    int sn = h->B4P(sNodePrime);
    int bn = h->B4P(bNodePrime);
    if (sn == 0 && bn == 0) return B4_TOPO_SB_ZERO;
    if (sn == bn)           return B4_TOPO_SB_SAME;
    if (bn == 0)            return B4_TOPO_B_ZERO;
    if (sn == 0)            return B4_TOPO_S_ZERO;
    return B4_TOPO_GENERAL;
}

static int
B4P(natcmp)(const char *a, const char *b)
{
    while (*a && *b) {
        unsigned char ca = (unsigned char)*a;
        unsigned char cb = (unsigned char)*b;
        if (ca >= '0' && ca <= '9' && cb >= '0' && cb <= '9') {
            while (*a == '0') a++;
            while (*b == '0') b++;
            const char *ea = a, *eb = b;
            while (*ea >= '0' && *ea <= '9') ea++;
            while (*eb >= '0' && *eb <= '9') eb++;
            size_t la = (size_t)(ea - a), lb = (size_t)(eb - b);
            if (la != lb) return (la < lb) ? -1 : 1;
            int d = memcmp(a, b, la);
            if (d != 0) return d;
            a = ea;
            b = eb;
            continue;
        }
        if (ca != cb)
            return (int)ca - (int)cb;
        a++;
        b++;
    }
    return (int)(unsigned char)*a - (int)(unsigned char)*b;
}

static int
B4P(cmpEligIdx)(const void *pa, const void *pb)
{
    int ia = *(const int *)pa;
    int ib = *(const int *)pb;
    B4P(instance) *ha = B4P(sort_inst_arr)[ia];
    B4P(instance) *hb = B4P(sort_inst_arr)[ib];
    if (B4P(sort_legacy_small)) {
        B4P(model) *ma = B4P(modPtr)(ha);
        B4P(model) *mb = B4P(modPtr)(hb);
        if (ma != mb) {
            int mc = strcmp(ma->gen.GENmodName, mb->gen.GENmodName);
            if (mc != 0) return mc;
        }
    } else {
        if (B4P(sort_is_dig)) {
            int ida = B4P(sort_is_dig)[ia] ? 1 : 0;
            int idb = B4P(sort_is_dig)[ib] ? 1 : 0;
            if (ida != idb) return ida - idb;
        }
        if (B4P(sort_geom_id)) {
            int ga = (B4P(sort_geom_id)[ia] >= 0) ? 1 : 0;
            int gb = (B4P(sort_geom_id)[ib] >= 0) ? 1 : 0;
            if (ga != gb) return ga - gb;
            if (ga && B4P(sort_exp_fast)) {
                int ra = ((ha->B4P(sNodePrime) == ha->B4P(bNodePrime)) ||
                          (ha->B4P(dNodePrime) == ha->B4P(bNodePrime))) ? 1 : 0;
                int rb = ((hb->B4P(sNodePrime) == hb->B4P(bNodePrime)) ||
                          (hb->B4P(dNodePrime) == hb->B4P(bNodePrime))) ? 1 : 0;
                if (ra != rb) return rb - ra;
            }
        }
    }
    int ta = ha->B4P(hasTrapTunnel) ? 1 : 0;
    int tb = hb->B4P(hasTrapTunnel) ? 1 : 0;
    if (ta != tb) return ta - tb;
    int da = (ha->B4P(dNode) != ha->B4P(dNodePrime)) ? 1 : 0;
    int db = (hb->B4P(dNode) != hb->B4P(dNodePrime)) ? 1 : 0;
    if (da != db) return da - db;
    int sa = (ha->B4P(sNode) != ha->B4P(sNodePrime)) ? 1 : 0;
    int sb = (hb->B4P(sNode) != hb->B4P(sNodePrime)) ? 1 : 0;
    if (sa != sb) return sa - sb;
    if (B4P(sort_by_topo)) {
        int ca = B4P(instTopoClass)(ha);
        int cb = B4P(instTopoClass)(hb);
        if (ca != cb) return ca - cb;
        if (ha->B4P(sNodePrime) != hb->B4P(sNodePrime))
            return ha->B4P(sNodePrime) - hb->B4P(sNodePrime);
        if (ha->B4P(bNodePrime) != hb->B4P(bNodePrime))
            return ha->B4P(bNodePrime) - hb->B4P(bNodePrime);
        if (ha->B4P(gNodePrime) != hb->B4P(gNodePrime))
            return ha->B4P(gNodePrime) - hb->B4P(gNodePrime);
        if (ha->B4P(dNodePrime) != hb->B4P(dNodePrime))
            return ha->B4P(dNodePrime) - hb->B4P(dNodePrime);
    }
    if (B4P(sort_by_name) && ha->B4P(name) && hb->B4P(name)) {
        int nc = B4P(natcmp)(ha->B4P(name), hb->B4P(name));
        if (nc != 0) return nc;
    }
    return ia - ib;
}

static inline int
B4P(isAvxEligibleTran)(CKTcircuit *ckt)
{
    static int disabled = -1;
    if (disabled < 0)
        disabled = b4_env_simd_disabled();
    if (disabled)
        return 0;

    long mode = ckt->CKTmode;
    if (!(mode & MODETRAN))
        return 0;
    if (mode & (MODEINITSMSIG | MODEINITTRAN | MODEINITJCT | MODEINITFIX | MODEDCTRANCURVE | MODEDC))
        return 0;
    if ((ckt->CKTintegrateMethod != GEAR && ckt->CKTintegrateMethod != TRAPEZOIDAL) ||
        !(ckt->CKTorder == 1 || ckt->CKTorder == 2 ||
          (ckt->CKTintegrateMethod == GEAR && ckt->CKTorder == 3)))
        return 0;
    return 1;
}

static inline int
B4P(isAvxEligibleDcOp)(CKTcircuit *ckt)
{
    static int disabled = -1;
    if (disabled < 0)
        disabled = b4_env_simd_disabled();
    if (disabled)
        return 0;

    long mode = ckt->CKTmode;
    if (!(mode & (MODEDCOP | MODETRANOP)))
        return 0;
    if (!(mode & (MODEINITFLOAT | MODEINITJCT | MODEINITFIX)))
        return 0;
    if (mode & (MODEINITSMSIG | MODEINITTRAN | MODEUIC | MODEDCTRANCURVE | MODEAC | MODETRAN))
        return 0;
    return 1;
}

static const BSIM4Avx512Block *B4P(AvxF32ReadyBlocks) = NULL;

static inline int
B4P(hasSubstrCI)(const char *hay, const char *needle)
{
    if (!hay || !needle || !*needle) return 0;
    size_t nlen = strlen(needle);
    for (const char *p = hay; *p; p++) {
        size_t i = 0;
        for (; i < nlen; i++) {
            unsigned char c1 = (unsigned char)p[i];
            if (!c1) return 0;
            if (c1 >= 'A' && c1 <= 'Z') c1 = (unsigned char)(c1 - 'A' + 'a');
            if (c1 != (unsigned char)needle[i]) break;
        }
        if (i == nlen) return 1;
    }
    return 0;
}

static inline int
B4P(isAnalogInstName)(const char *name)
{
    if (!name) return 0;
    return B4P(hasSubstrCI)(name, "ota") ||
           B4P(hasSubstrCI)(name, "opamp") ||
           B4P(hasSubstrCI)(name, "opa_") ||
           B4P(hasSubstrCI)(name, ".xopa") ||
           B4P(hasSubstrCI)(name, "mirror") ||
           B4P(hasSubstrCI)(name, "cascode") ||
           B4P(hasSubstrCI)(name, "bandgap") ||
           B4P(hasSubstrCI)(name, "bgr") ||
           B4P(hasSubstrCI)(name, "ldo") ||
           B4P(hasSubstrCI)(name, ".xvco") ||
           B4P(hasSubstrCI)(name, "vco_") ||
           B4P(hasSubstrCI)(name, "cpbias") ||
           B4P(hasSubstrCI)(name, "sw_boot") ||
           B4P(hasSubstrCI)(name, "boot_dnw");
}

static void
B4P(ensureAvxPack)(B4P(model) *head, CKTcircuit *ckt)
{
    const int is_msd_med = (B4_CKT_EXP_FAST(ckt) != 0 && B4_CKT_ADEV_FLAG(ckt) != 0 && ckt->CKTmaxEqNum >= 700);
    const int want_f32 = (NGSPICE_OPT_BSIM4_FP32 && B4_CKT_EXP_FAST(ckt) != 0 &&
                          !b4_env_fp32_disabled() && (ckt->CKTmaxEqNum >= 1150 || is_msd_med));
    double *ax = NULL;
    unsigned int nz = 0;
#ifdef KLU
    if (ckt->CKTmatrix && ckt->CKTmatrix->CKTkluMODE &&
        ckt->CKTmatrix->SMPkluMatrix &&
        ckt->CKTmatrix->SMPkluMatrix->KLUmatrixIsComplex == KLUmatrixReal)
    {
        ax = ckt->CKTmatrix->SMPkluMatrix->KLUmatrixAx;
        nz = ckt->CKTmatrix->SMPkluMatrix->KLUmatrixNZ;
    }
#endif
    if (head->B4P(AvxBuilt) &&
        head->B4P(AvxBuiltTemp) == ckt->CKTtemp &&
        head->B4P(AvxKluAxBase) == ax &&
        head->B4P(AvxKluNz) == nz &&
        (!want_f32 || (head->B4P(AvxBlocks) != NULL && B4P(AvxF32ReadyBlocks) == head->B4P(AvxBlocks))))
        return;

    if (head->B4P(AvxBlocks) && head->B4P(AvxBlockCount) > 0) {
        BSIM4Avx512Block *old_blks = (BSIM4Avx512Block *)head->B4P(AvxBlocks);
        if (old_blks[0].lutSet) {
            b4_free_lut_set(old_blks[0].lutSet);
            old_blks[0].lutSet = NULL;
        }
        if (head->B4P(AvxLatent))
            ((BSIM4AvxLatentState *)head->B4P(AvxLatent))->lutSet = NULL;
    }
    if (B4P(AvxF32ReadyBlocks) == head->B4P(AvxBlocks))
        B4P(AvxF32ReadyBlocks) = NULL;
    free(head->B4P(AvxBlocks));
    head->B4P(AvxBlocks) = NULL;
    free(head->B4P(AvxDyn));
    head->B4P(AvxDyn) = NULL;
    B4P(freeAvxLatent)(head->B4P(AvxLatent));
    head->B4P(AvxLatent) = NULL;
    head->B4P(AvxDynValid) = 0;
    FREE(head->B4P(AvxFallbackIdx));
    head->B4P(AvxBlockCount) = 0;
    head->B4P(AvxFallbackCount) = 0;

    int count = head->B4P(InstCount);
    B4P(instance) **InstArray = head->B4P(InstanceArray);
    if (count <= 0) {
        head->B4P(AvxBuiltTemp) = ckt->CKTtemp;
        head->B4P(AvxKluAxBase) = ax;
        head->B4P(AvxKluNz) = nz;
        head->B4P(AvxBuilt) = 1;
        return;
    }

    int *eligIdx = TMALLOC(int, count);
    int *fbIdx   = TMALLOC(int, count);
    int nElig = 0, nFb = 0;

    for (int idx = 0; idx < count; idx++) {
        B4P(instance) *h = InstArray[idx];
        B4P(model) *m = B4P(modPtr)(h);
        int ok = (h->B4P(rgateMod) == 0 &&
                  h->B4P(rbodyMod) == 0 &&
                  m->B4P(rdsMod) == 0 &&
                  h->B4P(trnqsMod) == 0 &&
                  h->B4P(acnqsMod) == 0 &&
                  m->B4P(igcMod) == 0 &&
                  m->B4P(igbMod) == 0 &&
                  m->B4P(mobMod) == 0 &&
                  m->B4P(capMod) == 2 &&
                  m->B4P(dioMod) == 1 &&
                  m->B4P(xpart) >= 0.0 &&
                  h->B4P(off) == 0 &&
                  m->B4P(tempMod) < 2);
#if B4_IS_V6
        ok = ok && (m->B4P(mtrlMod) == 0) && (m->B4P(cvchargeMod) == 0);
#endif
        if (ok)
            eligIdx[nElig++] = idx;
        else
            fbIdx[nFb++] = idx;
    }

    /* Discover constant DC supply rails & classify repeated digital standard-cell MOSFETs
     * (only active in exp_fast mode; std mode skips rail/LUT classification completely). */
    int16_t *instGeomId = NULL;
    uint8_t *instIsDig  = NULL;
    uint8_t *instSymLut = NULL;
    int nDigGeoms = 0;
    int nDigInsts = 0;
    double lut_vdd = 0.0;
    if (NGSPICE_OPT_BSIM4_LUT && B4_CKT_EXP_FAST(ckt) != 0 && !b4_env_lut_disabled() && nElig > 32) {
        instGeomId = (int16_t *)malloc((size_t)count * sizeof(int16_t));
        instIsDig  = (uint8_t *)calloc((size_t)count, sizeof(uint8_t));
        instSymLut = (uint8_t *)calloc((size_t)count, sizeof(uint8_t));
        if (instGeomId) {
            for (int idx = 0; idx < count; idx++)
                instGeomId[idx] = -1;
        }
    }
    if (NGSPICE_OPT_BSIM4_LUT && B4_CKT_EXP_FAST(ckt) != 0 && instGeomId && nElig > 32) {
        uint8_t *rail_kind = NULL;
        int is_single_supply = 0;
        lut_vdd = b4_lut_discover_rails(ckt, &rail_kind, &is_single_supply);
        if (rail_kind && lut_vdd >= 1.2) {
            {
                unsigned char *rfl = B4_RAIL_FLAGS(ckt);
                if (is_single_supply && rfl != NULL) {
                    int max_u = B4_RAIL_LEN(ckt) - 1;
                    for (int ei = 0; ei < nElig; ei++) {
                        B4P(instance) *h = InstArray[eligIdx[ei]];
                        B4P(model) *m = B4P(modPtr)(h);
                        int bn = h->B4P(bNodePrime);
                        int want_rk = (m->B4P(type) > 0) ? 1 : 2;
                        if (bn < 0 || bn > ckt->CKTmaxEqNum || rail_kind[bn] != want_rk)
                            continue;
                        unsigned char bit_r = (want_rk == 1) ? 1u : 2u;
                        int dn = h->B4P(dNodePrime);
                        int sn = h->B4P(sNodePrime);
                        if (dn > 0 && dn <= max_u) rfl[dn] |= bit_r;
                        if (sn > 0 && sn <= max_u) rfl[sn] |= bit_r;
                    }
                }
            }
            const int nmax_eq = ckt->CKTmaxEqNum;
            uint8_t *node_mos_types = (uint8_t *)calloc((size_t)(nmax_eq + 1), sizeof(uint8_t));
            uint8_t *inst_dig_cand  = (uint8_t *)calloc((size_t)count, sizeof(uint8_t));
            /* Pass 1: mark diode-connected current-mirror bias gates (rail_kind = 3) */
            for (int ei = 0; ei < nElig; ei++) {
                B4P(instance) *h = InstArray[eligIdx[ei]];
                int gn = h->B4P(gNodePrime);
                int dn = h->B4P(dNodePrime);
                int sn = h->B4P(sNodePrime);
                if (gn > 0 && gn <= nmax_eq &&
                    ((gn == dn && sn != dn) || (gn == sn && dn != sn)) &&
                    rail_kind[gn] == 0)
                {
                    rail_kind[gn] = 3;
                }
            }
            /* Pass 2: record complementary NMOS/PMOS connectivity on non-bias signal nodes */
            if (node_mos_types) {
                for (int ei = 0; ei < nElig; ei++) {
                    B4P(instance) *h = InstArray[eligIdx[ei]];
                    B4P(model) *m = B4P(modPtr)(h);
                    int bn = h->B4P(bNodePrime);
                    int sn = h->B4P(sNodePrime);
                    int dn = h->B4P(dNodePrime);
                    int gn = h->B4P(gNodePrime);
                    int want_rk = (m->B4P(type) > 0) ? 1 : 2;
                    if (bn < 0 || bn > nmax_eq || rail_kind[bn] != want_rk)
                        continue;
                    if (gn < 0 || gn > nmax_eq || gn == dn || gn == sn || rail_kind[gn] == 3)
                        continue;
                    uint8_t tbit = (m->B4P(type) > 0) ? 1u : 2u;
                    node_mos_types[gn] |= tbit;
                    if (sn == bn && dn > 0 && dn <= nmax_eq && dn != bn)
                        node_mos_types[dn] |= tbit;
                    else if (dn == bn && sn > 0 && sn <= nmax_eq && sn != bn)
                        node_mos_types[sn] |= tbit;
                }
            }

            int hcap = 256;
            while (hcap < nElig * 2 && hcap < 262144) hcap <<= 1;
            B4LutGeomKey *hkeys = (B4LutGeomKey *)calloc((size_t)hcap, sizeof(B4LutGeomKey));
            int *hcnt  = (int *)calloc((size_t)hcap, sizeof(int));
            double *hm_sum = (double *)calloc((size_t)hcap, sizeof(double));
            uint8_t *htt = (uint8_t *)calloc((size_t)hcap, sizeof(uint8_t));
            int *hslot_of_inst = (int *)malloc((size_t)count * sizeof(int));
            if (hkeys && hcnt && hm_sum && htt && hslot_of_inst && node_mos_types && inst_dig_cand) {
                for (int idx = 0; idx < count; idx++) hslot_of_inst[idx] = -1;
                int pex_lut_min_n = 1150;
                {
                    const char *e_pl = getenv("NGSPICE_LUT_PEX_MIN_N");
                    if (e_pl && *e_pl)
                        pex_lut_min_n = atoi(e_pl);
                }
                const int is_sc_lut_skip = (B4_CKT_EXP_FAST(ckt) != 0 && !(ckt->CKTmode & MODEUIC) &&
                                            ckt->CKTmaxStep >= 5.0e-9 && ckt->CKTmaxStep <= 50.0e-9 &&
                                            ckt->CKTreltol <= 3.0e-3);
                const int allow_pex_lut = (B4_CKT_EXP_FAST(ckt) != 0 && !is_sc_lut_skip &&
                                           (ckt->CKTmaxEqNum >= pex_lut_min_n || is_msd_med));
                int hmask = hcap - 1;
                int hused = 0;
                const int hmax_used = hcap >> 1;
                for (int ei = 0; ei < nElig; ei++) {
                    int idx = eligIdx[ei];
                    B4P(instance) *h = InstArray[idx];
                    B4P(model) *m = B4P(modPtr)(h);
#if B4_IS_V6
                    struct bsim4v6SizeDependParam *p_sz = h->pParam;
#else
                    struct bsim4v5SizeDependParam *p_sz = h->pParam;
#endif
                    int bn = h->B4P(bNodePrime);
                    int sn = h->B4P(sNodePrime);
                    int dn = h->B4P(dNodePrime);
                    int gn = h->B4P(gNodePrime);
                    int only_sb_eq = (sn == bn && dn != bn);
                    int only_db_eq = (dn == bn && sn != bn);
                    int want_rk = (m->B4P(type) > 0) ? 1 : 2;
                    /* Strictly require bulk on true DC power/ground rail (VDD for PMOS, 0V for NMOS),
                     * non-diode/non-mirror/non-bias gate, unit m=1 nf=1 standard digital sizing,
                     * and non-analog hierarchy name! */
                    if (bn < 0 || bn > nmax_eq || rail_kind[bn] != want_rk)
                        continue;
                    if (gn < 0 || gn > nmax_eq || gn == dn || gn == sn || rail_kind[gn] == 3)
                        continue;
                    if (!p_sz || p_sz->B4P(leff) > 0.85e-6 || p_sz->B4P(weff) > 6.0e-6 ||
                        h->B4P(dNode) != dn ||
                        h->B4P(sNode) != sn ||
                        h->B4P(m) <= 0.0 || h->B4P(nf) != 1.0 ||
                        (ckt->CKTmaxEqNum < 700 && h->B4P(m) != 1.0) ||
                        h->B4P(drainConductance) != 0.0 || h->B4P(sourceConductance) != 0.0 ||
                        B4P(isAnalogInstName)(h->B4P(name)))
                        continue;

                    int has_cmos_comp = (node_mos_types[gn] == 3u) ||
                                        (only_sb_eq && dn > 0 && dn <= nmax_eq && node_mos_types[dn] == 3u) ||
                                        (only_db_eq && sn > 0 && sn <= nmax_eq && node_mos_types[sn] == 3u);
                    int is_pex_sb_dig = (allow_pex_lut && p_sz->B4P(leff) <= 0.31e-6 &&
                                         only_sb_eq && has_cmos_comp);
                    int is_pex_db_lut = (allow_pex_lut && p_sz->B4P(leff) <= 0.31e-6 &&
                                         only_db_eq && has_cmos_comp);
                    int has_nonzero_ad_as = (fabs(h->B4P(drainArea)) > 1.0e-30 || fabs(h->B4P(sourceArea)) > 1.0e-30);
                    if (has_nonzero_ad_as && !(is_pex_sb_dig || is_pex_db_lut))
                        continue;
                    int sym_jct = (fabs(h->B4P(Aseff) - h->B4P(Adeff)) <= 1.0e-26 &&
                                   fabs(h->B4P(Pseff) - h->B4P(Pdeff)) <= 1.0e-20 &&
                                   fabs(h->B4P(SourceSatCurrent) - h->B4P(DrainSatCurrent)) <= 1.0e-28 &&
                                   (!h->B4P(hasTrapTunnel) ||
                                    (fabs(h->B4P(SjctTempRevSatCur) - h->B4P(DjctTempRevSatCur)) <= 1.0e-28 &&
                                     fabs(h->B4P(SswTempRevSatCur) - h->B4P(DswTempRevSatCur)) <= 1.0e-28 &&
                                     fabs(h->B4P(SswgTempRevSatCur) - h->B4P(DswgTempRevSatCur)) <= 1.0e-28)));
                    int one_jct_shorted = (is_pex_sb_dig || is_pex_db_lut);
                    if (!one_jct_shorted && !sym_jct)
                        continue;
                    if (!has_cmos_comp && has_nonzero_ad_as)
                        continue;
                    if (B4_CKT_EXP_FAST(ckt) != 0 && !is_pex_db_lut)
                        inst_dig_cand[idx] = (uint8_t)((!has_nonzero_ad_as && sym_jct) ? 2 : 1);
                    if (instSymLut && sym_jct)
                        instSymLut[idx] = 1;
                    B4LutGeomKey key;
                    memset(&key, 0, sizeof(key));
                    key.modPtr   = (const void *)m;
                    key.pParam   = (const void *)h->pParam;
                    key.vth0     = h->B4P(vth0);
                    key.vfbzb    = h->B4P(vfbzb);
                    key.k2ox     = h->B4P(k2ox);
                    key.eta0     = h->B4P(eta0);
                    key.u0temp   = h->B4P(u0temp);
                    key.vsattemp = h->B4P(vsattemp);
                    key.Aseff    = only_sb_eq ? h->B4P(Adeff) : h->B4P(Aseff);
                    key.Pseff    = only_sb_eq ? h->B4P(Pdeff) : h->B4P(Pseff);
                    uint64_t hv = b4_lut_hash_key(&key);
                    int sl = (int)(hv & (uint64_t)hmask);
                    for (int pr = 0; pr < 64; pr++) {
                        if (hcnt[sl] == 0) {
                            if (hused >= hmax_used)
                                break;
                            hkeys[sl] = key;
                            hcnt[sl] = 1;
                            hm_sum[sl] = h->B4P(m);
                            htt[sl]  = (uint8_t)(h->B4P(hasTrapTunnel) != 0);
                            hslot_of_inst[idx] = sl;
                            hused++;
                            break;
                        }
                        if (memcmp(&hkeys[sl], &key, sizeof(key)) == 0) {
                            hcnt[sl]++;
                            hm_sum[sl] += h->B4P(m);
                            hslot_of_inst[idx] = sl;
                            break;
                        }
                        sl = (sl + 1) & hmask;
                    }
                }
                int *slot_gid = (int *)malloc((size_t)hcap * sizeof(int));
                if (slot_gid) {
                    const int tt_lut_allow = ((ckt->CKTmaxEqNum >= 1200 || is_msd_med) && count < 8192);
                    for (int s = 0; s < hcap; s++) {
                        if (htt[s] && !tt_lut_allow) {
                            slot_gid[s] = -1;
                            continue;
                        }
                        int min_hcnt = htt[s] ? (!(ckt->CKTmaxEqNum >= 1200 || is_msd_med) ? 12 : 32) : 8;
                        double min_hm = (allow_pex_lut && count < 2048) ? 8.0 : (htt[s] ? (!(ckt->CKTmaxEqNum >= 1200 || is_msd_med) ? 12.0 : 32.0) : 12.0);
                        int ok_geom = (hcnt[s] >= min_hcnt) ||
                                      (ckt->CKTmaxEqNum >= 700 && (count < 8192 || !htt[s]) && hcnt[s] >= 4 && hm_sum[s] >= min_hm);
                        if (ok_geom && nDigGeoms < 32000)
                            slot_gid[s] = nDigGeoms++;
                        else
                            slot_gid[s] = -1;
                    }
                    for (int ei = 0; ei < nElig; ei++) {
                        int idx = eligIdx[ei];
                        int sl = hslot_of_inst[idx];
                        if (sl >= 0 && slot_gid[sl] >= 0) {
                            instGeomId[idx] = (int16_t)slot_gid[sl];
                            if (instIsDig && inst_dig_cand[idx]) {
                                instIsDig[idx] = 1;
                                nDigInsts++;
                            }
                        }
                    }
                    free(slot_gid);
                }
            }
            free(node_mos_types);
            free(inst_dig_cand);
            free(hkeys);
            free(hcnt);
            free(hm_sum);
            free(htt);
            free(hslot_of_inst);
        }
        free(rail_kind);
    }

    if (B4_CKT_EXP_FAST(ckt) != 0 && (ckt->CKTmode & MODEUIC) &&
        ((ckt->CKTmaxEqNum >= 950 && ckt->CKTmaxEqNum < 1150) ||
         (B4_CKT_ADEV_FLAG(ckt) != 0 && ckt->CKTmaxEqNum >= 150 && ckt->CKTmaxEqNum < 1150)))
    {
        unsigned char *rfl = B4_RAIL_FLAGS(ckt);
        if (rfl && B4_RAIL_LEN(ckt) > ckt->CKTmaxEqNum)
        {
            int nmax_r = ckt->CKTmaxEqNum;
            for (int idx = 0; idx < count; idx++) {
                B4P(instance) *h = InstArray[idx];
                int is_d = (instIsDig != NULL && instIsDig[idx] != 0);
                unsigned char bit = is_d ? 8u : 16u;
                int nd[8] = {
                    h->B4P(dNode), h->B4P(gNodeExt), h->B4P(sNode), h->B4P(bNode),
                    h->B4P(dNodePrime), h->B4P(gNodePrime), h->B4P(sNodePrime), h->B4P(bNodePrime)
                };
                for (int k = 0; k < 8; k++) {
                    int u = nd[k];
                    if (u > 0 && u <= nmax_r)
                        rfl[u] |= bit;
                }
            }
        }
    }

    if (nElig > 1) {
        int tiny_ckt = (ckt->CKTmaxEqNum < 500);
        B4P(sort_inst_arr)     = InstArray;
        B4P(sort_legacy_small) = tiny_ckt;
        B4P(sort_is_dig)       = (!tiny_ckt && B4_CKT_EXP_FAST(ckt) != 0 && nDigInsts > 0) ? instIsDig : NULL;
        B4P(sort_geom_id)      = (!tiny_ckt && nDigGeoms > 0) ? instGeomId : NULL;
        B4P(sort_exp_fast)     = (!tiny_ckt && B4_CKT_EXP_FAST(ckt) != 0);
        B4P(sort_by_name)      = (!tiny_ckt && getenv("NGSPICE_NO_MR_PACK") == NULL);
        B4P(sort_by_topo)      = ((!tiny_ckt && B4_CKT_EXP_FAST(ckt) != 0 &&
                                   !(ckt->CKTmode & MODEUIC) && ckt->CKTmaxStep >= 5.0e-9 &&
                                   ckt->CKTmaxStep <= 50.0e-9 && ckt->CKTreltol <= 3.0e-3) ||
                                  getenv("NGSPICE_TOPO_SORT") != NULL);
        qsort(eligIdx, (size_t)nElig, sizeof(int), B4P(cmpEligIdx));
        B4P(sort_is_dig)       = NULL;
        B4P(sort_geom_id)      = NULL;
        B4P(sort_exp_fast)     = 0;
        B4P(sort_legacy_small) = 0;
        B4P(sort_by_topo)      = 0;
    }

    int nBlocks = (nElig + 7) / 8;
    BSIM4Avx512Block *blocks = NULL;
    BSIM4Avx512Dyn *dyn = NULL;
    BSIM4Avx512Inst *insts = NULL;
    BSIM4Avx512BlockHalfF32 *hf_blocks = NULL;
    BSIM4Avx512InstF32 *f32_insts = NULL;
    if (nBlocks > 0) {
        size_t blk_bytes = (size_t)nBlocks * sizeof(BSIM4Avx512Block);
        size_t inst_bytes = (nBlocks > 4) ? ((size_t)nBlocks * 8u * sizeof(BSIM4Avx512Inst)) : 0u;
        size_t hf_bytes = want_f32 ? ((size_t)nBlocks * sizeof(BSIM4Avx512BlockHalfF32)) : 0u;
        size_t f32_inst_bytes = (want_f32 && nBlocks > 4) ? ((size_t)nBlocks * 8u * sizeof(BSIM4Avx512InstF32)) : 0u;
        if (posix_memalign((void **)&blocks, 64, blk_bytes + inst_bytes + hf_bytes + f32_inst_bytes) != 0)
            blocks = NULL;
        if (blocks && posix_memalign((void **)&dyn, 64, (size_t)nBlocks * sizeof(BSIM4Avx512Dyn)) != 0) {
            free(blocks);
            blocks = NULL;
            dyn = NULL;
        }
        if (blocks && inst_bytes > 0)
            insts = (BSIM4Avx512Inst *)(blocks + nBlocks);
        if (blocks && hf_bytes > 0) {
            hf_blocks = (BSIM4Avx512BlockHalfF32 *)((char *)(blocks + nBlocks) + inst_bytes);
            if (f32_inst_bytes > 0)
                f32_insts = (BSIM4Avx512InstF32 *)(hf_blocks + nBlocks);
        }
        if (dyn)
            memset(dyn, 0, (size_t)nBlocks * sizeof(BSIM4Avx512Dyn));
    }
    if (nBlocks > 0 && blocks == NULL) {
        /* Fallback all if allocation failed */
        free(instSymLut);
        free(instIsDig);
        free(instGeomId);
        FREE(eligIdx);
        for (int idx = 0; idx < count; idx++) fbIdx[idx] = idx;
        head->B4P(AvxFallbackIdx) = fbIdx;
        head->B4P(AvxFallbackCount) = count;
        head->B4P(AvxBuiltTemp) = ckt->CKTtemp;
        head->B4P(AvxKluAxBase) = ax;
        head->B4P(AvxKluNz) = nz;
        head->B4P(AvxBuilt) = 1;
        return;
    }

    uintptr_t ax_addr = (uintptr_t)ax;
    size_t ax_bytes = (size_t)nz * sizeof(double);
    int inz = (int)nz;

    for (int bi = 0; bi < nBlocks; bi++) {
        BSIM4Avx512Block *blk = &blocks[bi];
        memset(blk, 0, sizeof(*blk));
        int base = bi * 8;
        int nact = nElig - base;
        if (nact > 8) nact = 8;
        blk->n_active = (uint8_t)nact;
        blk->is_v6 = B4_IS_V6;

        double t_type[8], t_m[8], t_nf[8], t_vth0s[8], t_vfbphi[8], t_vfbzb[8], t_vbsc[8];
        double t_phi[8], t_sqrtPhi[8], t_vtm[8], t_invVtm[8], t_invCoxe[8];
        double t_coxp[8], t_toxe[8], t_invToxe[8], t_invtoxctm[8];
        double t_inv2e8[8], t_link[8], t_leff[8], t_invLeff[8], t_weff[8];
        double t_CoxWL_oc[8], t_gdpr[8], t_gspr[8];
        double t_mgd[8], t_mgs[8], t_ados[8], t_bdos[8];
        double t_iNvtms[8], t_iNvtmd[8], t_Ssat[8], t_Dsat[8], t_vjsm[8], t_vjdm[8], t_IVjsm[8], t_IVjdm[8];
        double t_iNvrs[8], t_iNvrd[8], t_iNvrssw[8], t_iNvrdsw[8], t_iNvrsswg[8], t_iNvrdswg[8];
        double t_vtss[8], t_vtsd[8], t_vtssws[8], t_vtsswd[8], t_vtsswgs[8], t_vtsswgd[8];
        double t_SjRev[8], t_DjRev[8], t_SswRev[8], t_DswRev[8], t_SswgRev[8], t_DswgRev[8];
        double t_SttSum[8], t_DttSum[8];
        double t_xdep0s[8], t_ixdep0s[8], t_fac1[8], t_dvt0_V0[8], t_dvt1l[8], t_dvt2[8], t_dvt0w_V0[8], t_dvt1wwl[8], t_dvt2w[8];
        double t_k1ox[8], t_ik1ox[8], t_k1ox_lpeb[8], t_k2m3[8], t_vthC[8], t_vthVb[8];
        double t_eta0[8], t_etab[8], t_th0vb0[8], t_nfac_eps[8], t_cit[8], t_cdsc[8], t_cdscb[8], t_cdscd[8];
        double t_dvtp0[8], t_dvtp1[8], t_invPolyT1[8], t_mstar[8], t_voffcbn[8], t_coxeCdep[8];
        double t_dwg[8], t_dwb[8], t_prwg[8], t_prwb[8], t_rds0h[8], t_rdswmin[8], t_xj[8], t_a0[8];
        double t_b0wb1[8], t_agsa0[8], t_keta[8], t_abCVf[8];
        double t_ua[8], t_ub[8], t_uc[8], t_ud[8], t_u0t[8], t_iu0t[8], t_vsatt[8], t_vsat_coxe[8], t_a1[8], t_a2[8], t_ia2[8], t_delta[8];
        double t_lam[8], t_litl[8], t_fprout_sqL[8], t_pvag[8], t_ipclml[8], t_ithRout[8];
        double t_pdiblb[8], t_ipdits[8], t_pditsd[8], t_pditsl[8], t_pscbe1l[8], t_ipscbe2[8];
        double t_alpl[8], t_beta0[8], t_ivtl[8], t_vtfb2[8];
        double t_i3toxe[8], t_agidlw[8], t_bgidl[8], t_cgidl[8], t_egidl[8];
        double t_agislw[8], t_bgisl[8], t_cgisl[8], t_egisl[8];
        double t_noff[8], t_voffcv[8], t_acde[8], t_ldeb[8], t_Dendp[8], t_iDendp[8], t_T0dp[8];
        double t_cgdo_tot[8], t_cgso_tot[8], t_cgbo[8];
        double t_wcgdl[8], t_hckd[8], t_ickd[8], t_wcgsl[8], t_hcks[8], t_icks[8];
        double t_czbs[8], t_czbssw[8], t_czbsswg[8], t_czbd[8], t_czbdsw[8], t_czbdswg[8];
        double t_qcbs[8], t_qcbssw[8], t_qcbsswg[8], t_qcbd[8], t_qcbdsw[8], t_qcbdswg[8];
        double t_iPBS[8], t_iPBSWS[8], t_iPBSWGS[8], t_iPBD[8], t_iPBSWD[8], t_iPBSWGD[8];
        double t_MJS[8], t_MJSWS[8], t_MJSWGS[8], t_MJD[8], t_MJSWD[8], t_MJSWGD[8];
        double t_jSsum[8], t_jDsum[8], t_jSlin[8], t_jDlin[8];

        int all_xp_lt05 = 1, all_xp_gt05 = 1, all_xp_eq05 = 1;
        int has_ud = 0;

        for (int lane = 0; lane < 8; lane++) {
            int src_idx = (lane < nact) ? eligIdx[base + lane] : eligIdx[base];
            B4P(instance) *h = InstArray[src_idx];
            B4P(model) *m = B4P(modPtr)(h);
#if B4_IS_V6
            struct bsim4v6SizeDependParam *p = h->pParam;
#else
            struct bsim4v5SizeDependParam *p = h->pParam;
#endif
            __mmask8 bit = (__mmask8)(1u << lane);

            double leff = p->B4P(leff);
            double TempRatio = ckt->CKTtemp / m->B4P(tnom) - 1.0;
            double V0 = p->B4P(vbi) - p->B4P(phi);

            t_type[lane]     = (double)m->B4P(type);
            t_m[lane]        = h->B4P(m);
            t_nf[lane]       = h->B4P(nf);
            if (h->B4P(nf) != 1.0) blk->m_nf_ne1 |= bit;
            t_vth0s[lane]    = (double)m->B4P(type) * h->B4P(vth0);
            t_vfbphi[lane]   = h->B4P(vfb) + p->B4P(phi);
            t_vfbzb[lane]    = h->B4P(vfbzb);
            if (h->B4P(vfbzb) <= 0.0) blk->m_vfbzb_le0 |= bit;
            t_vbsc[lane]     = h->B4P(vbsc);
            t_phi[lane]      = p->B4P(phi);
            t_sqrtPhi[lane]  = p->B4P(sqrtPhi);
            t_vtm[lane]      = m->B4P(vtm);
            t_invVtm[lane]   = 1.0 / m->B4P(vtm);
            t_invCoxe[lane]  = 1.0 / m->B4P(coxe);
            t_coxp[lane]     = m->B4P(coxp);
            t_toxe[lane]     = m->B4P(toxe);
            t_invToxe[lane]  = 1.0 / m->B4P(toxe);
            t_invtoxctm[lane]= 1.0 / (1.0e8 * m->B4P(toxp));
            t_inv2e8[lane]   = 1.0 / (2.0e8 * m->B4P(toxp));
            t_link[lane]     = 1.0e-3 * m->B4P(toxp);
            t_leff[lane]     = leff;
            t_invLeff[lane]  = 1.0 / leff;
            t_weff[lane]     = p->B4P(weff);
            t_CoxWL_oc[lane] = p->B4P(weffCV) * p->B4P(leffCV) * h->B4P(nf);
            t_gdpr[lane]     = h->B4P(drainConductance);
            t_gspr[lane]     = h->B4P(sourceConductance);
            t_mgd[lane]      = h->B4P(m) * h->B4P(drainConductance);
            t_mgs[lane]      = h->B4P(m) * h->B4P(sourceConductance);
#if B4_IS_V6
            t_ados[lane]     = 1.9e-9 * m->B4P(ados);
            t_bdos[lane]     = 0.7 * m->B4P(bdos);
#else
            t_ados[lane]     = 1.9e-9;
            t_bdos[lane]     = 0.7;
#endif

            t_iNvtms[lane] = 1.0 / (m->B4P(vtm) * m->B4P(SjctEmissionCoeff));
            t_iNvtmd[lane] = 1.0 / (m->B4P(vtm) * m->B4P(DjctEmissionCoeff));
            t_Ssat[lane]   = h->B4P(SourceSatCurrent);
            t_Dsat[lane]   = h->B4P(DrainSatCurrent);
            if (h->B4P(SourceSatCurrent) > 0.0) blk->m_src_sat_pos |= bit;
            if (h->B4P(DrainSatCurrent) > 0.0)  blk->m_drn_sat_pos |= bit;
            t_vjsm[lane]   = h->B4P(vjsmFwd);
            t_vjdm[lane]   = h->B4P(vjdmFwd);
            t_IVjsm[lane]  = h->B4P(IVjsmFwd);
            t_IVjdm[lane]  = h->B4P(IVjdmFwd);

            if (h->B4P(hasTrapTunnel)) {
                blk->has_trap_tunnel = 1;
#if B4_IS_V6
                double nvs   = m->B4P(vtm0) * m->B4P(njtsstemp);
                double nvd   = m->B4P(vtm0) * m->B4P(njtsdtemp);
                double nvsws = m->B4P(vtm0) * m->B4P(njtsswstemp);
                double nvswd = m->B4P(vtm0) * m->B4P(njtsswdtemp);
                double nvswgs= m->B4P(vtm0) * m->B4P(njtsswgstemp);
                double nvswgd= m->B4P(vtm0) * m->B4P(njtsswgdtemp);
#else
                double nvs   = m->B4P(vtm0) * m->B4P(njtstemp);
                double nvd   = nvs;
                double nvsws = m->B4P(vtm0) * m->B4P(njtsswtemp);
                double nvswd = nvsws;
                double nvswgs= m->B4P(vtm0) * m->B4P(njtsswgtemp);
                double nvswgd= nvswgs;
#endif
                t_iNvrs[lane]    = (nvs != 0.0) ? (1.0 / nvs) : 0.0;
                t_iNvrd[lane]    = (nvd != 0.0) ? (1.0 / nvd) : 0.0;
                t_iNvrssw[lane]  = (nvsws != 0.0) ? (1.0 / nvsws) : 0.0;
                t_iNvrdsw[lane]  = (nvswd != 0.0) ? (1.0 / nvswd) : 0.0;
                t_iNvrsswg[lane] = (nvswgs != 0.0) ? (1.0 / nvswgs) : 0.0;
                t_iNvrdswg[lane] = (nvswgd != 0.0) ? (1.0 / nvswgd) : 0.0;
                t_vtss[lane]     = m->B4P(vtss);
                t_vtsd[lane]     = m->B4P(vtsd);
                t_vtssws[lane]   = m->B4P(vtssws);
                t_vtsswd[lane]   = m->B4P(vtsswd);
                t_vtsswgs[lane]  = m->B4P(vtsswgs);
                t_vtsswgd[lane]  = m->B4P(vtsswgd);
                t_SjRev[lane]    = h->B4P(SjctTempRevSatCur);
                t_DjRev[lane]    = h->B4P(DjctTempRevSatCur);
                t_SswRev[lane]   = h->B4P(SswTempRevSatCur);
                t_DswRev[lane]   = h->B4P(DswTempRevSatCur);
                t_SswgRev[lane]  = h->B4P(SswgTempRevSatCur);
                t_DswgRev[lane]  = h->B4P(DswgTempRevSatCur);
                t_SttSum[lane]   = t_SjRev[lane] + t_SswRev[lane] + t_SswgRev[lane];
                t_DttSum[lane]   = t_DjRev[lane] + t_DswRev[lane] + t_DswgRev[lane];
                if (t_SjRev[lane]   != 0.0) blk->m_tt_s    |= bit;
                if (t_DjRev[lane]   != 0.0) blk->m_tt_d    |= bit;
                if (t_SswRev[lane]  != 0.0) blk->m_tt_ssw  |= bit;
                if (t_DswRev[lane]  != 0.0) blk->m_tt_dsw  |= bit;
                if (t_SswgRev[lane] != 0.0) blk->m_tt_sswg |= bit;
                if (t_DswgRev[lane] != 0.0) blk->m_tt_dswg |= bit;
                int s_ok = ((t_SswRev[lane] == 0.0 || (t_vtssws[lane] == t_vtss[lane] && t_iNvrssw[lane] == t_iNvrs[lane])) &&
                            (t_SswgRev[lane] == 0.0 || (t_vtsswgs[lane] == t_vtss[lane] && t_iNvrsswg[lane] == t_iNvrs[lane])));
                int d_ok = ((t_DswRev[lane] == 0.0 || (t_vtsswd[lane] == t_vtsd[lane] && t_iNvrdsw[lane] == t_iNvrd[lane])) &&
                            (t_DswgRev[lane] == 0.0 || (t_vtsswgd[lane] == t_vtsd[lane] && t_iNvrdswg[lane] == t_iNvrd[lane])));
                if (!s_ok || !d_ok)
                    blk->m_tt_unmerged |= bit;
            } else {
                t_iNvrs[lane] = t_iNvrd[lane] = t_iNvrssw[lane] = t_iNvrdsw[lane] = 0.0;
                t_iNvrsswg[lane] = t_iNvrdswg[lane] = 0.0;
                t_vtss[lane] = t_vtsd[lane] = t_vtssws[lane] = t_vtsswd[lane] = t_vtsswgs[lane] = t_vtsswgd[lane] = 10.0;
                t_SjRev[lane] = t_DjRev[lane] = t_SswRev[lane] = t_DswRev[lane] = t_SswgRev[lane] = t_DswgRev[lane] = 0.0;
                t_SttSum[lane] = t_DttSum[lane] = 0.0;
            }

            t_xdep0s[lane]   = p->B4P(xdep0OverSqrtPhi);
            t_ixdep0s[lane]  = 1.0 / p->B4P(xdep0OverSqrtPhi);
            t_fac1[lane]     = m->B4P(factor1);
            t_dvt0_V0[lane]  = p->B4P(dvt0) * V0;
            t_dvt1l[lane]    = p->B4P(dvt1) * leff;
            t_dvt2[lane]     = p->B4P(dvt2);
            t_dvt0w_V0[lane] = p->B4P(dvt0w) * V0;
            t_dvt1wwl[lane]  = p->B4P(dvt1w) * p->B4P(weff) * leff;
            t_dvt2w[lane]    = p->B4P(dvt2w);
            if (p->B4P(dvt0w) != 0.0) blk->m_dvt0w |= bit;

            t_k1ox[lane]     = p->B4P(k1ox);
            t_ik1ox[lane]    = (p->B4P(k1ox) != 0.0) ? (1.0 / p->B4P(k1ox)) : 1.0;
            if (p->B4P(k1ox) == 0.0) blk->m_k1ox_zero |= bit;
            if (p->B4P(k1ox) <= 0.0) blk->m_k1ox_le0 |= bit;
            t_k1ox_lpeb[lane]= p->B4P(k1ox) * p->B4P(lpebFactor);
            double k3b_nw    = p->B4P(k3b) * p->B4P(vthNarrowW);
            t_k2m3[lane]     = h->B4P(k2ox) - k3b_nw;
            t_vthC[lane]     = (double)m->B4P(type) * h->B4P(vth0)
                             - p->B4P(k1) * p->B4P(sqrtPhi) * p->B4P(lpebFactor)
                             + p->B4P(k3) * p->B4P(vthNarrowW)
                             + p->B4P(k1ox) * (p->B4P(lpe0Factor) - 1.0) * p->B4P(sqrtPhi)
                             + (p->B4P(kt1) + p->B4P(kt1l) / leff) * TempRatio;
            t_vthVb[lane]    = k3b_nw - h->B4P(k2ox) + p->B4P(kt2) * TempRatio;
            t_eta0[lane]     = h->B4P(eta0);
            t_etab[lane]     = p->B4P(etab);
            t_th0vb0[lane]   = p->B4P(theta0vb0);
            t_nfac_eps[lane] = p->B4P(nfactor) * B4V_EPSSI;
            t_cit[lane]      = p->B4P(cit);
            t_cdsc[lane]     = p->B4P(cdsc);
            t_cdscb[lane]    = p->B4P(cdscb);
            t_cdscd[lane]    = p->B4P(cdscd);
            if (p->B4P(cdscb) != 0.0 || p->B4P(cdscd) != 0.0) blk->m_cdsc_bd |= bit;
            t_dvtp0[lane]    = p->B4P(dvtp0);
            t_dvtp1[lane]    = p->B4P(dvtp1);
            if (p->B4P(dvtp0) > 0.0) blk->m_dvtp0 |= bit;

            if (p->B4P(ngate) > 1.0e18 && p->B4P(ngate) < 1.0e25) {
                blk->m_ngate_valid |= bit;
                t_invPolyT1[lane] = (m->B4P(coxe) * m->B4P(coxe)) / (1.0e6 * CHARGE * EPSSI * p->B4P(ngate));
            } else {
                t_invPolyT1[lane] = 1.0;
            }
            t_mstar[lane]    = p->B4P(mstar);
            t_voffcbn[lane]  = p->B4P(voffcbn);
            t_coxeCdep[lane] = m->B4P(coxe) / p->B4P(cdep0);

            t_dwg[lane]    = p->B4P(dwg);
            t_dwb[lane]    = p->B4P(dwb);
            t_prwg[lane]   = p->B4P(prwg);
            t_prwb[lane]   = p->B4P(prwb);
            t_rds0h[lane]  = 0.5 * p->B4P(rds0);
            t_rdswmin[lane]= p->B4P(rdswmin);
            t_xj[lane]     = p->B4P(xj);
            t_a0[lane]     = p->B4P(a0);
            t_b0wb1[lane]  = p->B4P(b0) / (p->B4P(weff) + p->B4P(b1));
            t_agsa0[lane]  = p->B4P(ags) * p->B4P(a0);
            t_keta[lane]   = p->B4P(keta);
            t_abCVf[lane]  = p->B4P(abulkCVfactor);

            t_ua[lane]        = p->B4P(ua);
            t_ub[lane]        = p->B4P(ub);
            t_uc[lane]        = p->B4P(uc);
            t_ud[lane]        = p->B4P(ud);
            if (p->B4P(ud) != 0.0) has_ud = 1;
            t_u0t[lane]       = h->B4P(u0temp);
            t_iu0t[lane]      = 1.0 / h->B4P(u0temp);
            t_vsatt[lane]     = h->B4P(vsattemp);
            t_vsat_coxe[lane] = h->B4P(vsattemp) * m->B4P(coxe);
            t_a1[lane]        = p->B4P(a1);
            if (p->B4P(a1) != 0.0) blk->m_has_a1 |= bit;
            t_a2[lane]        = p->B4P(a2);
            t_ia2[lane]       = 1.0 / p->B4P(a2);
            t_delta[lane]     = p->B4P(delta);
            t_lam[lane]       = p->B4P(lambda);
            t_litl[lane]      = p->B4P(litl);
            if (m->B4P(lambdaGiven) && m->B4P(lambda) > 0.0) blk->m_lambda |= bit;
            t_fprout_sqL[lane]= p->B4P(fprout) * p->B4P(sqrtLeff);
            if (p->B4P(fprout) > 0.0) blk->m_fprout |= bit;
            t_pvag[lane]      = p->B4P(pvag);
            if (p->B4P(pvag) != 0.0) blk->m_pvag |= bit;
            if (p->B4P(pclm) > B4V_MIN_EXP) {
                blk->m_pclm |= bit;
                t_ipclml[lane] = 1.0 / (p->B4P(pclm) * p->B4P(litl));
            } else {
                t_ipclml[lane] = 0.0;
            }
            if (p->B4P(thetaRout) > B4V_MIN_EXP) {
                blk->m_thetaRout |= bit;
                t_ithRout[lane] = 1.0 / p->B4P(thetaRout);
            } else {
                t_ithRout[lane] = 0.0;
            }
            t_pdiblb[lane] = p->B4P(pdiblb);
            if (p->B4P(pdiblb) != 0.0) blk->m_pdiblb |= bit;
            t_pditsd[lane] = p->B4P(pditsd);
            if (p->B4P(pditsd) != 0.0) blk->m_pditsd |= bit;
            t_pditsl[lane] = 1.0 + m->B4P(pditsl) * leff;
            if (p->B4P(pdits) > B4V_MIN_EXP) {
                blk->m_pdits |= bit;
                t_ipdits[lane] = 1.0 / p->B4P(pdits);
            } else {
                t_ipdits[lane] = 0.0;
            }
            t_pscbe1l[lane] = p->B4P(pscbe1) * p->B4P(litl);
#if B4_IS_V6
            if (p->B4P(pscbe2) > 0.0 && p->B4P(pscbe1) >= 0.0) {
#else
            if (p->B4P(pscbe2) > 0.0) {
#endif
                blk->m_pscbe |= bit;
                t_ipscbe2[lane] = 1.0 / p->B4P(pscbe2);
            } else {
                t_ipscbe2[lane] = 0.0;
            }
            double atmp = p->B4P(alpha0) + p->B4P(alpha1) * leff;
            if (atmp > 0.0 && p->B4P(beta0) > 0.0) {
                blk->m_isub |= bit;
                t_alpl[lane] = atmp / leff;
            } else {
                t_alpl[lane] = 0.0;
            }
            t_beta0[lane] = p->B4P(beta0);
            if (m->B4P(vtlGiven) && m->B4P(vtl) > 0.0) {
                blk->m_vtl |= bit;
                t_ivtl[lane] = 1.0 / (p->B4P(vtl) * p->B4P(tfactor));
            } else {
                t_ivtl[lane] = 0.0;
            }
            t_vtfb2[lane] = h->B4P(vtfbphi2);

            t_i3toxe[lane] = 1.0 / (3.0 * m->B4P(toxe));
            t_agidlw[lane] = p->B4P(agidl) * p->B4P(weffCJ);
            t_bgidl[lane]  = p->B4P(bgidl);
            t_cgidl[lane]  = p->B4P(cgidl);
            t_egidl[lane]  = p->B4P(egidl);
            if (p->B4P(agidl) > 0.0 && p->B4P(bgidl) > 0.0 && p->B4P(cgidl) > 0.0)
                blk->m_gidl_en |= bit;
#if B4_IS_V6
            t_agislw[lane] = p->B4P(agisl) * p->B4P(weffCJ);
            t_bgisl[lane]  = p->B4P(bgisl);
            t_cgisl[lane]  = p->B4P(cgisl);
            t_egisl[lane]  = p->B4P(egisl);
            if (p->B4P(agisl) > 0.0 && p->B4P(bgisl) > 0.0 && p->B4P(cgisl) > 0.0)
                blk->m_gisl_en |= bit;
#else
            t_agislw[lane] = t_agidlw[lane];
            t_bgisl[lane]  = t_bgidl[lane];
            t_cgisl[lane]  = t_cgidl[lane];
            t_egisl[lane]  = t_egidl[lane];
            if (p->B4P(agidl) > 0.0 && p->B4P(bgidl) > 0.0 && p->B4P(cgidl) > 0.0)
                blk->m_gisl_en |= bit;
#endif

            t_noff[lane]   = p->B4P(noff);
            t_voffcv[lane] = p->B4P(voffcv);
            t_acde[lane]   = p->B4P(acde);
            t_ldeb[lane]   = p->B4P(ldeb);
            if (p->B4P(k1ox) <= 0.0) {
                t_Dendp[lane] = 0.25 * p->B4P(moin) * m->B4P(vtm);
                t_T0dp[lane]  = 0.5 * p->B4P(sqrtPhi);
            } else {
                t_Dendp[lane] = p->B4P(moin) * m->B4P(vtm) * p->B4P(k1ox) * p->B4P(k1ox);
                t_T0dp[lane]  = p->B4P(k1ox) * p->B4P(sqrtPhi);
            }
            t_iDendp[lane] = 1.0 / t_Dendp[lane];
            if (m->B4P(xpart) > 0.5) {
                blk->m_xpart_gt05 |= bit;
                all_xp_lt05 = 0; all_xp_eq05 = 0;
            } else if (m->B4P(xpart) < 0.5) {
                blk->m_xpart_lt05 |= bit;
                all_xp_gt05 = 0; all_xp_eq05 = 0;
            } else {
                all_xp_lt05 = 0; all_xp_gt05 = 0;
            }
            t_wcgdl[lane]    = p->B4P(weffCV) * p->B4P(cgdl);
            t_cgdo_tot[lane] = p->B4P(cgdo) + t_wcgdl[lane];
            t_hckd[lane]     = 0.5 * p->B4P(ckappad);
            t_ickd[lane]     = 1.0 / p->B4P(ckappad);
            t_wcgsl[lane]    = p->B4P(weffCV) * p->B4P(cgsl);
            t_cgso_tot[lane] = p->B4P(cgso) + t_wcgsl[lane];
            t_hcks[lane]     = 0.5 * p->B4P(ckappas);
            t_icks[lane]     = 1.0 / p->B4P(ckappas);
            t_cgbo[lane]     = p->B4P(cgbo);

            double czbs    = m->B4P(SunitAreaTempJctCap) * h->B4P(Aseff);
            double czbssw  = m->B4P(SunitLengthSidewallTempJctCap) * h->B4P(Pseff);
            double czbsswg = m->B4P(SunitLengthGateSidewallTempJctCap) * p->B4P(weffCJ) * h->B4P(nf);
            double czbd    = m->B4P(DunitAreaTempJctCap) * h->B4P(Adeff);
            double czbdsw  = m->B4P(DunitLengthSidewallTempJctCap) * h->B4P(Pdeff);
            double czbdswg = m->B4P(DunitLengthGateSidewallTempJctCap) * p->B4P(weffCJ) * h->B4P(nf);
            t_czbs[lane] = czbs; t_czbssw[lane] = czbssw; t_czbsswg[lane] = czbsswg;
            t_czbd[lane] = czbd; t_czbdsw[lane] = czbdsw; t_czbdswg[lane] = czbdswg;
            if (czbs > 0.0)    blk->m_czbs |= bit;
            if (czbssw > 0.0)  blk->m_czbssw |= bit;
            if (czbsswg > 0.0) blk->m_czbsswg |= bit;
            if (czbd > 0.0)    blk->m_czbd |= bit;
            if (czbdsw > 0.0)  blk->m_czbdsw |= bit;
            if (czbdswg > 0.0) blk->m_czbdswg |= bit;

            double pbs    = m->B4P(PhiBS);    t_iPBS[lane]    = 1.0 / pbs;
            double pbsws  = m->B4P(PhiBSWS);  t_iPBSWS[lane]  = 1.0 / pbsws;
            double pbswgs = m->B4P(PhiBSWGS); t_iPBSWGS[lane] = 1.0 / pbswgs;
            double pbd    = m->B4P(PhiBD);    t_iPBD[lane]    = 1.0 / pbd;
            double pbswd  = m->B4P(PhiBSWD);  t_iPBSWD[lane]  = 1.0 / pbswd;
            double pbswgd = m->B4P(PhiBSWGD); t_iPBSWGD[lane] = 1.0 / pbswgd;

            double mjs = m->B4P(SbulkJctBotGradingCoeff);
            double mjsws = m->B4P(SbulkJctSideGradingCoeff);
            double mjswgs = m->B4P(SbulkJctGateSideGradingCoeff);
            double mjd = m->B4P(DbulkJctBotGradingCoeff);
            double mjswd = m->B4P(DbulkJctSideGradingCoeff);
            double mjswgd = m->B4P(DbulkJctGateSideGradingCoeff);
            t_MJS[lane] = mjs;       t_qcbs[lane]    = pbs    * czbs    / (1.0 - mjs);
            t_MJSWS[lane] = mjsws;   t_qcbssw[lane]  = pbsws  * czbssw  / (1.0 - mjsws);
            t_MJSWGS[lane] = mjswgs; t_qcbsswg[lane] = pbswgs * czbsswg / (1.0 - mjswgs);
            t_MJD[lane] = mjd;       t_qcbd[lane]    = pbd    * czbd    / (1.0 - mjd);
            t_MJSWD[lane] = mjswd;   t_qcbdsw[lane]  = pbswd  * czbdsw  / (1.0 - mjswd);
            t_MJSWGD[lane] = mjswgd; t_qcbdswg[lane] = pbswgd * czbdswg / (1.0 - mjswgd);
            if (mjs == 0.5)    blk->m_mjs_half |= bit;
            if (mjsws == 0.5)  blk->m_mjsws_half |= bit;
            if (mjswgs == 0.5) blk->m_mjswgs_half |= bit;
            if (mjd == 0.5)    blk->m_mjd_half |= bit;
            if (mjswd == 0.5)  blk->m_mjswd_half |= bit;
            if (mjswgd == 0.5) blk->m_mjswgd_half |= bit;

            t_jSsum[lane] = czbs + czbssw + czbsswg;
            t_jDsum[lane] = czbd + czbdsw + czbdswg;
            t_jSlin[lane] = czbs * mjs * t_iPBS[lane] + czbssw * mjsws * t_iPBSWS[lane] + czbsswg * mjswgs * t_iPBSWGS[lane];
            t_jDlin[lane] = czbd * mjd * t_iPBD[lane] + czbdsw * mjswd * t_iPBSWD[lane] + czbdswg * mjswgd * t_iPBSWGD[lane];

            if (h->B4P(dNode) != h->B4P(dNodePrime)) blk->m_has_dint |= bit;
            if (h->B4P(sNode) != h->B4P(sNodePrime)) blk->m_has_sint |= bit;

            blk->vcrit[lane]      = m->B4P(vcrit);
            blk->type_s[lane]     = (double)m->B4P(type);
            blk->dNodePrime[lane] = h->B4P(dNodePrime);
            blk->gNodePrime[lane] = h->B4P(gNodePrime);
            blk->sNodePrime[lane] = h->B4P(sNodePrime);
            blk->bNodePrime[lane] = h->B4P(bNodePrime);
            blk->stateBase[lane]  = h->B4P(states);
            blk->instIdx[lane]    = src_idx;

            if (ax != NULL && nz > 0) {
                const double *ptrs[22] = {
                    h->B4P(GPgpPtr), h->B4P(GPdpPtr), h->B4P(GPspPtr), h->B4P(GPbpPtr),
                    h->B4P(DPdpPtr), h->B4P(DPgpPtr), h->B4P(DPspPtr), h->B4P(DPbpPtr),
                    h->B4P(SPdpPtr), h->B4P(SPgpPtr), h->B4P(SPspPtr), h->B4P(SPbpPtr),
                    h->B4P(BPdpPtr), h->B4P(BPgpPtr), h->B4P(BPspPtr), h->B4P(BPbpPtr),
                    h->B4P(DPdPtr),  h->B4P(DdpPtr),  h->B4P(DdPtr),
                    h->B4P(SPsPtr),  h->B4P(SspPtr),  h->B4P(SsPtr)
                };
                for (int k = 0; k < 22; k++) {
                    uintptr_t d = (uintptr_t)ptrs[k] - ax_addr;
                    blk->kluOff[lane][k] = (d < ax_bytes) ? (int)(d / sizeof(double)) : inz;
                }
            }
        }

        blk->has_ud = (uint8_t)has_ud;
        blk->xpart_mode = all_xp_lt05 ? 0 : (all_xp_gt05 ? 1 : (all_xp_eq05 ? 2 : 3));

        blk->type = v8_load(t_type); blk->m = v8_load(t_m);
        blk->vfb_plus_phi = v8_load(t_vfbphi);
        blk->vfbzb = v8_load(t_vfbzb); blk->vbsc = v8_load(t_vbsc);
        blk->phi = v8_load(t_phi); blk->sqrtPhi = v8_load(t_sqrtPhi);
        blk->vtm = v8_load(t_vtm); blk->inv_vtm = v8_load(t_invVtm); blk->invCoxe = v8_load(t_invCoxe);
        blk->coxp = v8_load(t_coxp); blk->invToxe = v8_load(t_invToxe);
        blk->inv_tox_ctm = v8_load(t_invtoxctm);
        blk->inv_2e8_toxp = v8_load(t_inv2e8); blk->link_ctm = v8_load(t_link);
        blk->leff = v8_load(t_leff); blk->invLeff = v8_load(t_invLeff);
        blk->weff = v8_load(t_weff); blk->CoxWL_ov_coxe = v8_load(t_CoxWL_oc);
        blk->drainCond = v8_load(t_gdpr); blk->sourceCond = v8_load(t_gspr);
        blk->ados1p9 = v8_load(t_ados); blk->bdos0p7 = v8_load(t_bdos);

        blk->invNvtms = v8_load(t_iNvtms); blk->invNvtmd = v8_load(t_iNvtmd);
        blk->SourceSatCurrent = v8_load(t_Ssat); blk->DrainSatCurrent = v8_load(t_Dsat);
        blk->vjsmFwd = v8_load(t_vjsm); blk->vjdmFwd = v8_load(t_vjdm);
        blk->IVjsmFwd = v8_load(t_IVjsm); blk->IVjdmFwd = v8_load(t_IVjdm);

        blk->xdep0OverSqrtPhi = v8_load(t_xdep0s); blk->inv_xdep0OverSqrtPhi = v8_load(t_ixdep0s);
        blk->factor1 = v8_load(t_fac1);
        blk->dvt0_V0 = v8_load(t_dvt0_V0); blk->dvt1_leff = v8_load(t_dvt1l); blk->dvt2 = v8_load(t_dvt2);
        blk->dvt0w_V0 = v8_load(t_dvt0w_V0); blk->dvt1w_weff_leff = v8_load(t_dvt1wwl); blk->dvt2w = v8_load(t_dvt2w);
        blk->k1ox = v8_load(t_k1ox); blk->inv_k1ox = v8_load(t_ik1ox);
        blk->k1ox_lpeb = v8_load(t_k1ox_lpeb); blk->k2ox_m_k3b = v8_load(t_k2m3);
        blk->vth_const_T1 = v8_load(t_vthC); blk->vth_vb_coeff = v8_load(t_vthVb);
        blk->eta0 = v8_load(t_eta0); blk->etab = v8_load(t_etab); blk->theta0vb0 = v8_load(t_th0vb0);
        blk->nfactor_epssi = v8_load(t_nfac_eps); blk->cit = v8_load(t_cit);
        blk->cdsc = v8_load(t_cdsc);
        blk->dvtp0 = v8_load(t_dvtp0); blk->dvtp1 = v8_load(t_dvtp1);

        blk->invPolyT1 = v8_load(t_invPolyT1); blk->mstar = v8_load(t_mstar);
        blk->voffcbn = v8_load(t_voffcbn); blk->coxe_ov_cdep0 = v8_load(t_coxeCdep);

        blk->dwg = v8_load(t_dwg); blk->dwb = v8_load(t_dwb);
        blk->prwg = v8_load(t_prwg); blk->prwb = v8_load(t_prwb);
        blk->rds0_half = v8_load(t_rds0h); blk->rdswmin = v8_load(t_rdswmin);
        blk->xj = v8_load(t_xj); blk->a0 = v8_load(t_a0);
        blk->b0_ov_wb1 = v8_load(t_b0wb1); blk->ags_a0 = v8_load(t_agsa0);
        blk->keta = v8_load(t_keta); blk->abulkCVfactor = v8_load(t_abCVf);

        blk->ua = v8_load(t_ua); blk->ub = v8_load(t_ub); blk->uc = v8_load(t_uc);
        blk->u0temp = v8_load(t_u0t); blk->inv_u0temp = v8_load(t_iu0t);
        blk->vsattemp = v8_load(t_vsatt); blk->vsattemp_coxe = v8_load(t_vsat_coxe);
        blk->a2 = v8_load(t_a2); blk->inv_a2 = v8_load(t_ia2); blk->delta = v8_load(t_delta);
        blk->fprout_sqrtLeff = v8_load(t_fprout_sqL); blk->pvag = v8_load(t_pvag);
        blk->inv_pclm_litl = v8_load(t_ipclml); blk->inv_thetaRout = v8_load(t_ithRout);
        blk->inv_pdits = v8_load(t_ipdits); blk->pditsl_term = v8_load(t_pditsl);
        blk->pscbe1_litl = v8_load(t_pscbe1l); blk->inv_pscbe2 = v8_load(t_ipscbe2);
        blk->alpha_ov_leff = v8_load(t_alpl); blk->beta0 = v8_load(t_beta0);
        blk->vtfbphi2 = v8_load(t_vtfb2);

        blk->inv_3toxe = v8_load(t_i3toxe);
        blk->agidl_weffCJ = v8_load(t_agidlw); blk->bgidl = v8_load(t_bgidl);
        blk->cgidl = v8_load(t_cgidl); blk->egidl = v8_load(t_egidl);
        blk->agisl_weffCJ = v8_load(t_agislw); blk->bgisl = v8_load(t_bgisl);
        blk->cgisl = v8_load(t_cgisl); blk->egisl = v8_load(t_egisl);

        blk->noff = v8_load(t_noff); blk->voffcv = v8_load(t_voffcv);
        blk->acde = v8_load(t_acde); blk->ldeb = v8_load(t_ldeb);
        blk->Den_dp = v8_load(t_Dendp); blk->inv_Den_dp = v8_load(t_iDendp); blk->T0_dp = v8_load(t_T0dp);
        blk->cgdo_tot = v8_load(t_cgdo_tot); blk->cgso_tot = v8_load(t_cgso_tot); blk->cgbo = v8_load(t_cgbo);
        blk->weffCV_cgdl = v8_load(t_wcgdl); blk->half_ckappad = v8_load(t_hckd); blk->inv_ckappad = v8_load(t_ickd);
        blk->weffCV_cgsl = v8_load(t_wcgsl); blk->half_ckappas = v8_load(t_hcks); blk->inv_ckappas = v8_load(t_icks);

        blk->czbs = v8_load(t_czbs); blk->czbssw = v8_load(t_czbssw); blk->czbsswg = v8_load(t_czbsswg);
        blk->czbd = v8_load(t_czbd); blk->czbdsw = v8_load(t_czbdsw); blk->czbdswg = v8_load(t_czbdswg);
        blk->qcoef_bs = v8_load(t_qcbs); blk->qcoef_bssw = v8_load(t_qcbssw); blk->qcoef_bsswg = v8_load(t_qcbsswg);
        blk->qcoef_bd = v8_load(t_qcbd); blk->qcoef_bdsw = v8_load(t_qcbdsw); blk->qcoef_bdswg = v8_load(t_qcbdswg);
        blk->invPhiBS = v8_load(t_iPBS); blk->invPhiBSWS = v8_load(t_iPBSWS); blk->invPhiBSWGS = v8_load(t_iPBSWGS);
        blk->invPhiBD = v8_load(t_iPBD); blk->invPhiBSWD = v8_load(t_iPBSWD); blk->invPhiBSWGD = v8_load(t_iPBSWGD);
        blk->MJS = v8_load(t_MJS); blk->MJSWS = v8_load(t_MJSWS); blk->MJSWGS = v8_load(t_MJSWGS);
        blk->MJD = v8_load(t_MJD); blk->MJSWD = v8_load(t_MJSWD); blk->MJSWGD = v8_load(t_MJSWGD);
        blk->jctS_sum = v8_load(t_jSsum); blk->jctD_sum = v8_load(t_jDsum);
        blk->jctS_lin = v8_load(t_jSlin); blk->jctD_lin = v8_load(t_jDlin);

        blk->nf = v8_load(t_nf);
        blk->cdscb = v8_load(t_cdscb); blk->cdscd = v8_load(t_cdscd);
        blk->a1 = v8_load(t_a1);
        blk->lambda = v8_load(t_lam); blk->litl = v8_load(t_litl);
        blk->pdiblb = v8_load(t_pdiblb); blk->pditsd = v8_load(t_pditsd);
        blk->inv_vtl_tfactor = v8_load(t_ivtl);
        blk->ud = v8_load(t_ud); blk->toxe = v8_load(t_toxe);

        blk->invNvtmrs_s = v8_load(t_iNvrs); blk->invNvtmrs_d = v8_load(t_iNvrd);
        blk->vtss = v8_load(t_vtss); blk->vtsd = v8_load(t_vtsd);
        blk->SttRevSat_sum = v8_load(t_SttSum); blk->DttRevSat_sum = v8_load(t_DttSum);

        blk->invNvtmrssw_s = v8_load(t_iNvrssw); blk->invNvtmrssw_d = v8_load(t_iNvrdsw);
        blk->invNvtmrsswg_s = v8_load(t_iNvrsswg); blk->invNvtmrsswg_d = v8_load(t_iNvrdswg);
        blk->vtssws = v8_load(t_vtssws); blk->vtsswd = v8_load(t_vtsswd);
        blk->vtsswgs = v8_load(t_vtsswgs); blk->vtsswgd = v8_load(t_vtsswgd);
        blk->SjctRevSat = v8_load(t_SjRev); blk->DjctRevSat = v8_load(t_DjRev);
        blk->SswRevSat = v8_load(t_SswRev); blk->DswRevSat = v8_load(t_DswRev);
        blk->SswgRevSat = v8_load(t_SswgRev); blk->DswgRevSat = v8_load(t_DswgRev);

        blk->vth0_signed = v8_load(t_vth0s);
        blk->mgd = v8_load(t_mgd); blk->mgs = v8_load(t_mgs);
        blk->vcrit_v = v8_load(blk->vcrit);

        /* Mirror hot read-only topology/stamp metadata into dyn[bi] so L1 hits,
         * convTest, terrBlock8, and KLU stamping never touch the 10 KiB cold block! */
        int all_dig = (nDigInsts > 0 && instIsDig != NULL) ? 1 : 0;
        for (int lane = 0; lane < 8; lane++) {
            int g_id = (instGeomId != NULL) ? (int)instGeomId[blk->instIdx[lane]] : -1;
            blk->lutGeomId[lane] = (int16_t)g_id;
            if (lane < nact) {
                if (g_id >= 0) {
                    blk->m_lut_elig |= (__mmask8)(1u << lane);
                    if (instSymLut && instSymLut[blk->instIdx[lane]])
                        blk->m_sym_lut |= (__mmask8)(1u << lane);
                }
                if (!instIsDig || !instIsDig[blk->instIdx[lane]])
                    all_dig = 0;
            }
            if (blk->sNodePrime[lane] == blk->bNodePrime[lane])
                blk->m_sb_eq |= (__mmask8)(1u << lane);
            if (blk->dNodePrime[lane] == blk->bNodePrime[lane])
                blk->m_db_eq |= (__mmask8)(1u << lane);
        }
        if ((ckt->CKTmode & MODEUIC) &&
            ((ckt->CKTmaxEqNum >= 950 && ckt->CKTmaxEqNum < 1150) ||
             (B4_CKT_EXP_FAST(ckt) != 0 && B4_CKT_ADEV_FLAG(ckt) != 0 &&
              ckt->CKTmaxEqNum >= 150 && ckt->CKTmaxEqNum < 1150)) &&
            blk->has_trap_tunnel)
            all_dig = 0;
        blk->is_digital_blk = (uint8_t)all_dig;

        dyn[bi].type_v         = blk->type;
        dyn[bi].n_active       = blk->n_active;
        dyn[bi].m_has_dint     = blk->m_has_dint;
        dyn[bi].m_has_sint     = blk->m_has_sint;
        dyn[bi].is_digital_blk = blk->is_digital_blk;
        int all_sb_zero = 1, all_sb_same = 1, all_b_zero = 1, all_s_zero = 1;
        int same_sb_rail = 1;
        int sb_rail0 = blk->sNodePrime[0];
        int sbsb_off0 = blk->kluOff[0][10];
        for (int lane = 0; lane < 8; lane++) {
            int sn = blk->sNodePrime[lane];
            int bn = blk->bNodePrime[lane];
            dyn[bi].dNodePrime[lane] = blk->dNodePrime[lane];
            dyn[bi].gNodePrime[lane] = blk->gNodePrime[lane];
            dyn[bi].sNodePrime[lane] = sn;
            dyn[bi].bNodePrime[lane] = bn;
            dyn[bi].stateBase[lane]  = blk->stateBase[lane];
            for (int k = 0; k < 16; k++)
                dyn[bi].kluOff16[lane][k] = blk->kluOff[lane][k];
            if (lane < nact) {
                if (!(sn == 0 && bn == 0)) all_sb_zero = 0;
                if (!(sn != 0 && bn == 0)) all_b_zero = 0;
                if (!(sn == 0 && bn != 0)) all_s_zero = 0;
                if (!(sn == bn && sn != 0)) {
                    all_sb_same = 0;
                    same_sb_rail = 0;
                } else {
                    if (ax != NULL && nz > 0) {
                        const int *o = blk->kluOff[lane];
                        if (!(o[2] == o[3] && o[6] == o[7] && o[8] == o[12] &&
                              o[9] == o[13] && o[10] == o[11] && o[10] == o[14] &&
                              o[10] == o[15] && o[10] < inz)) {
                            all_sb_same = 0;
                            same_sb_rail = 0;
                        }
                    }
                    if (sn != sb_rail0 || blk->kluOff[lane][10] != sbsb_off0)
                        same_sb_rail = 0;
                }
            }
        }
        if (all_sb_zero) {
            dyn[bi].topo_class = B4_TOPO_SB_ZERO;
            dyn[bi].shared_sb_node = 0;
            dyn[bi].shared_sbsb_off = 0;
        } else if (all_sb_same) {
            dyn[bi].topo_class = B4_TOPO_SB_SAME;
            if (same_sb_rail && sb_rail0 > 0) {
                dyn[bi].shared_sb_node  = sb_rail0;
                dyn[bi].shared_sbsb_off = sbsb_off0;
            } else {
                dyn[bi].shared_sb_node  = 0;
                dyn[bi].shared_sbsb_off = 0;
            }
        } else if (all_b_zero) {
            dyn[bi].topo_class = B4_TOPO_B_ZERO;
            dyn[bi].shared_sb_node = 0;
            dyn[bi].shared_sbsb_off = 0;
        } else if (all_s_zero) {
            dyn[bi].topo_class = B4_TOPO_S_ZERO;
            dyn[bi].shared_sb_node = 0;
            dyn[bi].shared_sbsb_off = 0;
        } else {
            dyn[bi].topo_class = B4_TOPO_GENERAL;
            dyn[bi].shared_sb_node = 0;
            dyn[bi].shared_sbsb_off = 0;
        }

        /* Stage 10E: populate AoS per-instance parameter table for active-lane compaction */
        if (insts) {
            const double (*bvecs)[8] = (const double (*)[8])blk;
            const uint8_t *bmasks = (const uint8_t *)&blk->m_ngate_valid;
            for (int lane = 0; lane < 8; lane++) {
                BSIM4Avx512Inst *ins = &insts[bi * 8 + lane];
                for (size_t f = 0; f < B4_NUM_PARAM_V8; f++)
                    ins->p[f] = bvecs[f][lane];
                for (size_t f = B4_NUM_PARAM_V8; f < B4_PARAM_PADDED; f++)
                    ins->p[f] = 0.0;
                uint64_t mb = 0;
                for (int mk = 0; mk < B4_NUM_MASKS; mk++) {
                    if (bmasks[mk] & (1u << lane))
                        mb |= (1ULL << mk);
                }
                if (blk->has_ud)
                    mb |= (1ULL << B4_NUM_MASKS);
                ins->mask_bits = mb;
            }
        }
        if (hf_blocks) {
            bsim4_avx512_pack_half_f32(blk, &hf_blocks[bi]);
            if (f32_insts && insts) {
                for (int lane = 0; lane < 8; lane++)
                    bsim4_avx512_pack_inst_f32(&insts[bi * 8 + lane], &f32_insts[bi * 8 + lane]);
            }
        }
    }

    /* Prepare lazy-populated Hermite LUT descriptors for digital standard-cell geometries */
    if (NGSPICE_OPT_BSIM4_LUT && !b4_env_lut_disabled() && B4_CKT_EXP_FAST(ckt) && nDigGeoms > 0 && nBlocks > 0 && lut_vdd >= 1.2) {
        BSIM4AvxLutSet *lut = (BSIM4AvxLutSet *)calloc(1, sizeof(BSIM4AvxLutSet));
        BSIM4Avx512Block *pblks = NULL;
        if (lut && posix_memalign((void **)&pblks, 64, (size_t)nDigGeoms * sizeof(BSIM4Avx512Block)) == 0) {
            memset(pblks, 0, (size_t)nDigGeoms * sizeof(BSIM4Avx512Block));
            b4_lut_init_grid(lut, lut_vdd, 0);
            lut->nGeoms     = nDigGeoms;
            lut->protoBlks  = pblks;
            lut->built2d    = (uint8_t *)calloc((size_t)nDigGeoms, sizeof(uint8_t));

            uint8_t *proto_done = (uint8_t *)calloc((size_t)nDigGeoms, sizeof(uint8_t));
            if (lut->built2d && proto_done) {
                for (int bi = 0; bi < nBlocks; bi++) {
                    const BSIM4Avx512Block *sb = &blocks[bi];
                    const double (*bvecs)[8] = (const double (*)[8])sb;
                    const uint8_t *bmasks = (const uint8_t *)&sb->m_ngate_valid;
                    for (int ln = 0; ln < sb->n_active; ln++) {
                        int gid = (int)sb->lutGeomId[ln];
                        if (gid < 0 || gid >= nDigGeoms || proto_done[gid])
                            continue;
                        BSIM4Avx512Block *pb = &pblks[gid];
                        v8d *pvecs = (v8d *)pb;
                        for (size_t f = 0; f < B4_NUM_PARAM_V8; f++)
                            pvecs[f] = v8_set1(bvecs[f][ln]);
                        pb->m = v8_set1(1.0);
                        uint8_t *pmasks = (uint8_t *)&pb->m_ngate_valid;
                        __mmask8 bit = (__mmask8)(1u << ln);
                        for (int mk = 0; mk < B4_NUM_MASKS; mk++)
                            pmasks[mk] = (bmasks[mk] & bit) ? 0xFFu : 0x00u;
                        if (sb->dNodePrime[ln] == sb->bNodePrime[ln] &&
                            sb->sNodePrime[ln] != sb->bNodePrime[ln])
                        {
                            pb->invNvtmd         = pb->invNvtms;
                            pb->DrainSatCurrent  = pb->SourceSatCurrent;
                            pb->vjdmFwd          = pb->vjsmFwd;
                            pb->IVjdmFwd         = pb->IVjsmFwd;
                            pb->agidl_weffCJ     = pb->agisl_weffCJ;
                            pb->bgidl            = pb->bgisl;
                            pb->cgidl            = pb->cgisl;
                            pb->egidl            = pb->egisl;
                            pb->cgdo_tot         = pb->cgso_tot;
                            pb->weffCV_cgdl      = pb->weffCV_cgsl;
                            pb->half_ckappad     = pb->half_ckappas;
                            pb->inv_ckappad      = pb->inv_ckappas;
                            pb->czbd             = pb->czbs;
                            pb->czbdsw           = pb->czbssw;
                            pb->czbdswg          = pb->czbsswg;
                            pb->qcoef_bd         = pb->qcoef_bs;
                            pb->qcoef_bdsw       = pb->qcoef_bssw;
                            pb->qcoef_bdswg      = pb->qcoef_bsswg;
                            pb->invPhiBD         = pb->invPhiBS;
                            pb->invPhiBSWD       = pb->invPhiBSWS;
                            pb->invPhiBSWGD      = pb->invPhiBSWGS;
                            pb->MJD              = pb->MJS;
                            pb->MJSWD            = pb->MJSWS;
                            pb->MJSWGD           = pb->MJSWGS;
                            pb->jctD_sum         = pb->jctS_sum;
                            pb->jctD_lin         = pb->jctS_lin;
                            pb->invNvtmrs_d      = pb->invNvtmrs_s;
                            pb->invNvtmrssw_d    = pb->invNvtmrssw_s;
                            pb->invNvtmrsswg_d   = pb->invNvtmrsswg_s;
                            pb->vtsd             = pb->vtss;
                            pb->vtsswd           = pb->vtssws;
                            pb->vtsswgd          = pb->vtsswgs;
                            pb->DttRevSat_sum    = pb->SttRevSat_sum;
                            pb->DjctRevSat       = pb->SjctRevSat;
                            pb->DswRevSat        = pb->SswRevSat;
                            pb->DswgRevSat       = pb->SswgRevSat;
                            pb->m_gidl_en        = pb->m_gisl_en;
                            pb->m_drn_sat_pos    = pb->m_src_sat_pos;
                            pb->m_czbd           = pb->m_czbs;
                            pb->m_czbdsw         = pb->m_czbssw;
                            pb->m_czbdswg        = pb->m_czbsswg;
                            pb->m_mjd_half       = pb->m_mjs_half;
                            pb->m_mjswd_half     = pb->m_mjsws_half;
                            pb->m_mjswgd_half    = pb->m_mjswgs_half;
                            pb->m_tt_d           = pb->m_tt_s;
                            pb->m_tt_dsw         = pb->m_tt_ssw;
                            pb->m_tt_dswg        = pb->m_tt_sswg;
                        }
                        pb->n_active = 8;
                        pb->is_v6 = sb->is_v6;
                        pb->has_ud = sb->has_ud;
                        pb->has_trap_tunnel = ((pb->m_tt_s | pb->m_tt_d | pb->m_tt_ssw |
                                                pb->m_tt_dsw | pb->m_tt_sswg | pb->m_tt_dswg) != 0) ? 1 : 0;
                        pb->xpart_mode = (pb->m_xpart_lt05 == 0xFFu) ? 0
                                       : ((pb->m_xpart_gt05 == 0xFFu) ? 1 : 2);
                        for (int k = 0; k < 8; k++) {
                            pb->vcrit[k]     = sb->vcrit[ln];
                            pb->type_s[k]    = sb->type_s[ln];
                            pb->stateBase[k] = k * 32;
                        }
                        pb->vcrit_v = v8_set1(sb->vcrit[ln]);
                        proto_done[gid] = 1;
                    }
                }
                for (int bi = 0; bi < nBlocks; bi++)
                    blocks[bi].lutSet = lut;
                BSIM4AvxLatentState *lh = (BSIM4AvxLatentState *)calloc(1, sizeof(BSIM4AvxLatentState));
                if (lh) {
                    lh->lutSet = lut;
                    head->B4P(AvxLatent) = lh;
                }
            } else {
                b4_free_lut_set(lut);
            }
            free(proto_done);
        } else {
            free(lut);
        }
    }
    free(instSymLut);
    free(instIsDig);
    free(instGeomId);
    FREE(eligIdx);
    head->B4P(AvxBlocks) = blocks;
    B4P(AvxF32ReadyBlocks) = (hf_blocks != NULL) ? blocks : NULL;
    head->B4P(AvxDyn) = dyn;
    head->B4P(AvxDynValid) = 0;
    head->B4P(AvxBlockCount) = nBlocks;
    if (nFb > 0) {
        head->B4P(AvxFallbackIdx) = fbIdx;
        head->B4P(AvxFallbackCount) = nFb;
    } else {
        FREE(fbIdx);
        head->B4P(AvxFallbackIdx) = NULL;
        head->B4P(AvxFallbackCount) = 0;
    }
    head->B4P(AvxBuiltTemp) = ckt->CKTtemp;
    head->B4P(AvxKluAxBase) = ax;
    head->B4P(AvxKluNz) = nz;
    head->B4P(AvxBuilt) = 1;
}

static inline void
B4P(syncAvxDynFromInst)(B4P(model) *head)
{
    if (head->B4P(AvxDynValid) || !head->B4P(AvxBuilt))
        return;
    const BSIM4Avx512Block *blocks = (const BSIM4Avx512Block *)head->B4P(AvxBlocks);
    BSIM4Avx512Dyn *dyn = (BSIM4Avx512Dyn *)head->B4P(AvxDyn);
    B4P(instance) **InstArray = head->B4P(InstanceArray);
    B4P(instance) **InstArray = head->B4P(InstanceArray);
    int nBlocks = head->B4P(AvxBlockCount);
    for (int bi = 0; bi < nBlocks; bi++) {
        double von_a[8];
        int nact = blocks[bi].n_active;
        for (int lane = 0; lane < nact; lane++)
            von_a[lane] = InstArray[blocks[bi].instIdx[lane]]->B4P(von);
        for (int lane = nact; lane < 8; lane++)
            von_a[lane] = von_a[0];
        dyn[bi].von = v8_load(von_a);
        dyn[bi].phys_valid = 0;
        dyn[bi].phys_mask = 0;
        dyn[bi].f32_mask = 0;
        dyn[bi].reanchor_cnt = 0;
        dyn[bi].reanchor_drift = 0.0f;
        dyn[bi].stamp_valid = 0;
        dyn[bi].last_active_step = -100;
        dyn[bi].latent_frozen = 0;
        dyn[bi].latent_streak = 0;
    }
    head->B4P(AvxDynValid) = 1;
}

static inline double
B4P(avxBypassTol)(const CKTcircuit *ckt)
{
    static int init = 0;
    static int mode = 0; /* 0=auto, 1=disabled, 2=override */
    static double override_tol = 1.5e-5;
    if (!init) {
        if (getenv("NGSPICE_NO_BLOCK_BYPASS") != NULL) {
            mode = 1;
        } else {
            const char *env = getenv("NGSPICE_AVX_BYPASS_TOL");
            if (env && env[0]) {
                override_tol = atof(env);
                mode = 2;
            }
        }
        init = 1;
    }
    if (mode == 1) return -1.0;
    if (mode == 2) return override_tol;
    if (B4_CKT_EXP_FAST(ckt) != 0 && !(ckt->CKTmode & MODEUIC) &&
        ckt->CKTmaxStep >= 5.0e-9 && ckt->CKTmaxStep <= 50.0e-9 && ckt->CKTreltol <= 3.0e-3)
        return 9.0e-5;
    double vt = ckt->CKTvoltTol;
    return (vt < 1.5e-5) ? vt : 1.5e-5;
}

static inline void
B4P(gatherRawVoltages)(
    const BSIM4Avx512Dyn * restrict d,
    const double * restrict rhsOld,
    v8d * restrict vds_out,
    v8d * restrict vgs_out,
    v8d * restrict vbs_out)
{
    int nact = d->n_active;
    double a_vds[8], a_vgs[8];
    const uint8_t tc = d->topo_class;
    if (tc == B4_TOPO_SB_ZERO) {
        for (int lane = 0; lane < nact; lane++) {
            a_vds[lane] = rhsOld[d->dNodePrime[lane]];
            a_vgs[lane] = rhsOld[d->gNodePrime[lane]];
        }
        for (int lane = nact; lane < 8; lane++) {
            a_vds[lane] = a_vds[0];
            a_vgs[lane] = a_vgs[0];
        }
        *vds_out = v8_load(a_vds) * d->type_v;
        *vgs_out = v8_load(a_vgs) * d->type_v;
        *vbs_out = v8_set1(0.0);
    } else if (tc == B4_TOPO_SB_SAME) {
        if (d->shared_sb_node > 0) {
            double vs = rhsOld[d->shared_sb_node];
            for (int lane = 0; lane < nact; lane++) {
                a_vds[lane] = rhsOld[d->dNodePrime[lane]] - vs;
                a_vgs[lane] = rhsOld[d->gNodePrime[lane]] - vs;
            }
        } else {
            for (int lane = 0; lane < nact; lane++) {
                double vs = rhsOld[d->sNodePrime[lane]];
                a_vds[lane] = rhsOld[d->dNodePrime[lane]] - vs;
                a_vgs[lane] = rhsOld[d->gNodePrime[lane]] - vs;
            }
        }
        for (int lane = nact; lane < 8; lane++) {
            a_vds[lane] = a_vds[0];
            a_vgs[lane] = a_vgs[0];
        }
        *vds_out = v8_load(a_vds) * d->type_v;
        *vgs_out = v8_load(a_vgs) * d->type_v;
        *vbs_out = v8_set1(0.0);
    } else if (tc == B4_TOPO_B_ZERO) {
        double a_vbs[8];
        for (int lane = 0; lane < nact; lane++) {
            double vs = rhsOld[d->sNodePrime[lane]];
            a_vds[lane] = rhsOld[d->dNodePrime[lane]] - vs;
            a_vgs[lane] = rhsOld[d->gNodePrime[lane]] - vs;
            a_vbs[lane] = -vs;
        }
        for (int lane = nact; lane < 8; lane++) {
            a_vds[lane] = a_vds[0];
            a_vgs[lane] = a_vgs[0];
            a_vbs[lane] = a_vbs[0];
        }
        *vds_out = v8_load(a_vds) * d->type_v;
        *vgs_out = v8_load(a_vgs) * d->type_v;
        *vbs_out = v8_load(a_vbs) * d->type_v;
    } else {
        double a_vbs[8];
        for (int lane = 0; lane < nact; lane++) {
            double vs = rhsOld[d->sNodePrime[lane]];
            a_vds[lane] = rhsOld[d->dNodePrime[lane]] - vs;
            a_vgs[lane] = rhsOld[d->gNodePrime[lane]] - vs;
            a_vbs[lane] = rhsOld[d->bNodePrime[lane]] - vs;
        }
        for (int lane = nact; lane < 8; lane++) {
            a_vds[lane] = a_vds[0];
            a_vgs[lane] = a_vgs[0];
            a_vbs[lane] = a_vbs[0];
        }
        *vds_out = v8_load(a_vds) * d->type_v;
        *vgs_out = v8_load(a_vgs) * d->type_v;
        *vbs_out = v8_load(a_vbs) * d->type_v;
    }
}

static inline __mmask8
B4P(laneCacheHitMask)(
    const BSIM4Avx512Dyn * restrict d,
    v8d vds, v8d vgs, v8d vbs,
    double vtol, double reltol, double abstol,
    double ag0, int exp_fast,
    __mmask8 active_mask,
    __mmask8 *exact_zero_step_out,
    __mmask8 *exact_zero_base_out)
{
    v8d dvds_b = vds - d->base_vds;
    v8d dvgs_b = vgs - d->base_vgs;
    v8d dvbs_b = vbs - d->base_vbs;
    v8d dv_b = v8_max(v8_abs(dvds_b), v8_max(v8_abs(dvgs_b), v8_abs(dvbs_b)));

    int dig_fast = (exp_fast && d->is_digital_blk && ag0 > 0.0 &&
                    (exp_fast >= 2 || ag0 <= 4.0e11));
    __mmask8 m_ohmic = v8_gt(d->base_vgs - d->von, v8_set1(0.35)) & v8_lt(v8_abs(d->base_vds), v8_set1(0.05));
    __mmask8 m_rail  = m_ohmic | v8_le(d->base_vgs, v8_set1(0.05));
    v8d vtol_vec;
    if (dig_fast) {
        static int s_dbt_init = 0;
        static double s_dbt_act = 3.5e-5;
        static double s_dbt_rail = 1.60e-4;
        if (!s_dbt_init) {
            const char *ea = getenv("NGSPICE_EXP_DIG_BYPASS_TOL");
            const char *er = getenv("NGSPICE_EXP_DIG_RAIL_TOL");
            if (ea && ea[0]) s_dbt_act = atof(ea);
            if (er && er[0]) s_dbt_rail = atof(er);
            s_dbt_init = 1;
        }
        vtol_vec = (exp_fast >= 2)
                 ? v8_sel(m_rail, v8_set1(s_dbt_rail), v8_set1(s_dbt_act))
                 : v8_sel(m_rail, v8_set1(8.0e-5), v8_set1(2.5e-5));
    } else {
        vtol_vec = v8_set1(vtol);
    }
    __mmask8 ok = v8_le(dv_b, vtol_vec) & active_mask;
    if (!ok) {
        *exact_zero_step_out = 0;
        *exact_zero_base_out = 0;
        return 0;
    }
    __mmask8 non_tiny = (v8_gt(v8_abs(vds), v8_set1(1.0e-11)) | v8_gt(v8_abs(d->base_vds), v8_set1(1.0e-11)));
    __mmask8 m_flip = (v8_ge(vds, v8_set1(0.0)) ^ v8_ge(d->base_vds, v8_set1(0.0))) & non_tiny & ok;
    ok &= ~m_flip;
    if (!ok) {
        *exact_zero_step_out = 0;
        *exact_zero_base_out = 0;
        return 0;
    }
    /* Bound true second-order Taylor linearization error (DC + ag0*C curvature):
     *   - strong-inversion ohmic triode (vgs - von > 0.35, |vds| < 0.05): 2.0 * G_sum * dv^2
     *   - subthreshold / saturation / analog / diode: 20.0 * G_sum * dv^2 */
    double tfac = dig_fast ? 0.15 : 0.05;
    const v8d v_rel = v8_set1(tfac * reltol);
    const v8d v_abs = v8_set1(tfac * abstol);
    v8d dv2     = dv_b * dv_b;
    v8d c_curv  = v8_sel(m_ohmic, v8_set1(2.0), v8_set1(20.0));
    v8d gd_sum  = v8_abs(d->cd_g) + v8_abs(d->cd_d) + v8_abs(d->cd_b);
    v8d gb_sum  = v8_abs(d->cb_g) + v8_abs(d->cb_d) + v8_abs(d->cb_b);
    v8d err2_d  = c_curv * gd_sum * dv2;
    if (dig_fast || (ag0 > 0.0 && reltol > 2.0e-3)) {
        v8d cap_sum = v8_abs(d->Cggb) + v8_abs(d->Cdgb) + v8_abs(d->Cddb);
        v8d c_cap   = (dig_fast && exp_fast >= 2)
                    ? v8_sel(m_rail, v8_set1(0.35 * ag0), v8_set1(2.0 * ag0))
                    : v8_set1(2.0 * ag0);
        err2_d = err2_d + c_cap * cap_sum * dv2;
    }
    v8d err2_b  = v8_set1(20.0) * gb_sum * dv2;
    v8d tol0    = v_rel * v8_abs(d->base_Idtot) + v_abs;
    v8d tol6    = v_rel * v8_abs(d->base_Ibtot) + v_abs;
    __mmask8 fail = (v8_ge(err2_d, tol0) | v8_ge(err2_b, tol6)) & ok;
    __mmask8 hit = ok & ~fail;

    v8d dv_s = v8_max(v8_abs(vds - d->last_vds),
               v8_max(v8_abs(vgs - d->last_vgs), v8_abs(vbs - d->last_vbs)));
    *exact_zero_step_out = v8_le(dv_s, v8_set1(1.0e-13)) & hit;
    *exact_zero_base_out = v8_le(dv_b, v8_set1(1.0e-13)) & hit;
    return hit;
}

static inline int
B4P(blockCacheMatch)(
    const BSIM4Avx512Dyn * restrict d,
    v8d vds, v8d vgs, v8d vbs,
    double vtol, double reltol, double abstol,
    double ag0, int exp_fast,
    __mmask8 active_mask,
    int *exact_zero_step_out,
    int *exact_zero_base_out)
{
    __mmask8 ez_step = 0, ez_base = 0;
    __mmask8 hit = B4P(laneCacheHitMask)(d, vds, vgs, vbs, vtol, reltol, abstol,
                                         ag0, exp_fast, active_mask, &ez_step, &ez_base);
    if (hit != active_mask)
        return 0;
    *exact_zero_step_out = (ez_step == active_mask);
    *exact_zero_base_out = (ez_base == active_mask);
    return 1;
}

_Static_assert(offsetof(BSIM4Avx512Dyn, st_v61) - offsetof(BSIM4Avx512Dyn, st_rhsd) ==
               offsetof(BSIM4Avx512Stamps, st_v61),
               "BSIM4Avx512Stamps layout must match BSIM4Avx512Dyn st_rhsd..st_v61");

static inline void
B4P(stampAvxStampsCore)(
    const BSIM4Avx512Dyn * restrict dyn,
    const BSIM4Avx512Stamps * restrict st,
    double * restrict my_ax,
    double * restrict my_rhs)
{
    int nact = dyn->n_active;
    const uint8_t tc = dyn->topo_class;
    if (tc == B4_TOPO_SB_ZERO) {
        /* Bottom NMOS with s == 0 && b == 0: 2 RHS + 4 matrix entries, zero branches on s/b! */
        for (int lane = 0; lane < nact; lane++) {
            const int *off = dyn->kluOff16[lane];
            int dn = dyn->dNodePrime[lane];
            int gn = dyn->gNodePrime[lane];
            if (dn) my_rhs[dn] += st->st_rhsd[lane];
            if (gn) my_rhs[gn] -= st->st_rhsg[lane];
            my_ax[off[0]] += st->st_v34[lane];
            my_ax[off[1]] += st->st_v35[lane];
            my_ax[off[4]] += st->st_v44[lane];
            my_ax[off[5]] += st->st_v46[lane];
        }
    } else if (tc == B4_TOPO_SB_SAME) {
        double gsb[8], dsb[8], sbd[8], sbg[8];
        v8_store(gsb, v8_load(st->st_v36) + v8_load(st->st_v37));
        v8_store(dsb, v8_load(st->st_v47) + v8_load(st->st_v48));
        v8_store(sbd, v8_load(st->st_v58) - v8_load(st->st_v51));
        v8_store(sbg, v8_load(st->st_v52) + v8_load(st->st_v59));
        v8d v_sbsb = (v8_load(st->st_v53) - v8_load(st->st_v55))
                   + (v8_load(st->st_v60) + v8_load(st->st_v61));
        v8d v_rsb  = v8_load(st->st_rhss) + v8_load(st->st_rhsb);

        if (dyn->shared_sb_node > 0) {
            __mmask8 am = (__mmask8)((1u << nact) - 1u);
            my_rhs[dyn->shared_sb_node] += _mm512_mask_reduce_add_pd(am, (__m512d)v_rsb);
            my_ax[dyn->shared_sbsb_off] += _mm512_mask_reduce_add_pd(am, (__m512d)v_sbsb);
            for (int lane = 0; lane < nact; lane++) {
                const int *off = dyn->kluOff16[lane];
                int dn = dyn->dNodePrime[lane];
                int gn = dyn->gNodePrime[lane];
                if (dn) my_rhs[dn] += st->st_rhsd[lane];
                if (gn) my_rhs[gn] -= st->st_rhsg[lane];
                my_ax[off[0]] += st->st_v34[lane];
                my_ax[off[1]] += st->st_v35[lane];
                my_ax[off[2]] += gsb[lane];
                my_ax[off[4]] += st->st_v44[lane];
                my_ax[off[5]] += st->st_v46[lane];
                my_ax[off[6]] -= dsb[lane];
                my_ax[off[8]] += sbd[lane];
                my_ax[off[9]] += sbg[lane];
            }
        } else {
            double sbsb[8], rsb[8];
            v8_store(sbsb, v_sbsb);
            v8_store(rsb,  v_rsb);
            for (int lane = 0; lane < nact; lane++) {
                const int *off = dyn->kluOff16[lane];
                int dn = dyn->dNodePrime[lane];
                int gn = dyn->gNodePrime[lane];
                int sn = dyn->sNodePrime[lane];
                if (dn) my_rhs[dn] += st->st_rhsd[lane];
                if (gn) my_rhs[gn] -= st->st_rhsg[lane];
                my_rhs[sn]         += rsb[lane];
                my_ax[off[0]]  += st->st_v34[lane];
                my_ax[off[1]]  += st->st_v35[lane];
                my_ax[off[2]]  += gsb[lane];
                my_ax[off[4]]  += st->st_v44[lane];
                my_ax[off[5]]  += st->st_v46[lane];
                my_ax[off[6]]  -= dsb[lane];
                my_ax[off[8]]  += sbd[lane];
                my_ax[off[9]]  += sbg[lane];
                my_ax[off[10]] += sbsb[lane];
            }
        }
    } else if (tc == B4_TOPO_B_ZERO) {
        for (int lane = 0; lane < nact; lane++) {
            const int *off = dyn->kluOff16[lane];
            int dn = dyn->dNodePrime[lane];
            int gn = dyn->gNodePrime[lane];
            int sn = dyn->sNodePrime[lane];
            if (dn) my_rhs[dn] += st->st_rhsd[lane];
            if (gn) my_rhs[gn] -= st->st_rhsg[lane];
            my_rhs[sn]         += st->st_rhss[lane];
            my_ax[off[0]]  += st->st_v34[lane];
            my_ax[off[1]]  += st->st_v35[lane];
            my_ax[off[2]]  += st->st_v36[lane];
            my_ax[off[4]]  += st->st_v44[lane];
            my_ax[off[5]]  += st->st_v46[lane];
            my_ax[off[6]]  -= st->st_v47[lane];
            my_ax[off[8]]  -= st->st_v51[lane];
            my_ax[off[9]]  += st->st_v52[lane];
            my_ax[off[10]] += st->st_v53[lane];
        }
    } else if (tc == B4_TOPO_S_ZERO) {
        for (int lane = 0; lane < nact; lane++) {
            const int *off = dyn->kluOff16[lane];
            int dn = dyn->dNodePrime[lane];
            int gn = dyn->gNodePrime[lane];
            int bn = dyn->bNodePrime[lane];
            if (dn) my_rhs[dn] += st->st_rhsd[lane];
            if (gn) my_rhs[gn] -= st->st_rhsg[lane];
            my_rhs[bn]         += st->st_rhsb[lane];
            my_ax[off[0]]  += st->st_v34[lane];
            my_ax[off[1]]  += st->st_v35[lane];
            my_ax[off[3]]  += st->st_v37[lane];
            my_ax[off[4]]  += st->st_v44[lane];
            my_ax[off[5]]  += st->st_v46[lane];
            my_ax[off[7]]  -= st->st_v48[lane];
            my_ax[off[12]] += st->st_v58[lane];
            my_ax[off[13]] += st->st_v59[lane];
            my_ax[off[15]] += st->st_v61[lane];
        }
    } else {
        for (int lane = 0; lane < nact; lane++) {
            const int *off = dyn->kluOff16[lane];
            int dn = dyn->dNodePrime[lane];
            int gn = dyn->gNodePrime[lane];
            int sn = dyn->sNodePrime[lane];
            int bn = dyn->bNodePrime[lane];
            if (dn) my_rhs[dn] += st->st_rhsd[lane];
            if (gn) my_rhs[gn] -= st->st_rhsg[lane];
            if (sn == bn) {
                if (sn) {
                    my_rhs[sn] += st->st_rhss[lane] + st->st_rhsb[lane];
                    my_ax[off[0]]  += st->st_v34[lane];
                    my_ax[off[1]]  += st->st_v35[lane];
                    my_ax[off[2]]  += st->st_v36[lane] + st->st_v37[lane];
                    my_ax[off[4]]  += st->st_v44[lane];
                    my_ax[off[5]]  += st->st_v46[lane];
                    my_ax[off[6]]  -= (st->st_v47[lane] + st->st_v48[lane]);
                    my_ax[off[8]]  += (st->st_v58[lane] - st->st_v51[lane]);
                    my_ax[off[9]]  += (st->st_v52[lane] + st->st_v59[lane]);
                    my_ax[off[10]] += (st->st_v53[lane] - st->st_v55[lane])
                                    + (st->st_v60[lane] + st->st_v61[lane]);
                } else {
                    my_ax[off[0]] += st->st_v34[lane];
                    my_ax[off[1]] += st->st_v35[lane];
                    my_ax[off[4]] += st->st_v44[lane];
                    my_ax[off[5]] += st->st_v46[lane];
                }
            } else {
                if (bn) my_rhs[bn] += st->st_rhsb[lane];
                if (sn) my_rhs[sn] += st->st_rhss[lane];
                if (sn != 0 && bn != 0) {
                    my_ax[off[0]]  += st->st_v34[lane];
                    my_ax[off[1]]  += st->st_v35[lane];
                    my_ax[off[2]]  += st->st_v36[lane];
                    my_ax[off[3]]  += st->st_v37[lane];
                    my_ax[off[4]]  += st->st_v44[lane];
                    my_ax[off[5]]  += st->st_v46[lane];
                    my_ax[off[6]]  -= st->st_v47[lane];
                    my_ax[off[7]]  -= st->st_v48[lane];
                    my_ax[off[8]]  -= st->st_v51[lane];
                    my_ax[off[9]]  += st->st_v52[lane];
                    my_ax[off[10]] += st->st_v53[lane];
                    my_ax[off[11]] -= st->st_v55[lane];
                    my_ax[off[12]] += st->st_v58[lane];
                    my_ax[off[13]] += st->st_v59[lane];
                    my_ax[off[14]] += st->st_v60[lane];
                    my_ax[off[15]] += st->st_v61[lane];
                } else if (sn != 0) {
                    my_ax[off[0]]  += st->st_v34[lane];
                    my_ax[off[1]]  += st->st_v35[lane];
                    my_ax[off[2]]  += st->st_v36[lane];
                    my_ax[off[4]]  += st->st_v44[lane];
                    my_ax[off[5]]  += st->st_v46[lane];
                    my_ax[off[6]]  -= st->st_v47[lane];
                    my_ax[off[8]]  -= st->st_v51[lane];
                    my_ax[off[9]]  += st->st_v52[lane];
                    my_ax[off[10]] += st->st_v53[lane];
                } else {
                    my_ax[off[0]]  += st->st_v34[lane];
                    my_ax[off[1]]  += st->st_v35[lane];
                    my_ax[off[3]]  += st->st_v37[lane];
                    my_ax[off[4]]  += st->st_v44[lane];
                    my_ax[off[5]]  += st->st_v46[lane];
                    my_ax[off[7]]  -= st->st_v48[lane];
                    my_ax[off[12]] += st->st_v58[lane];
                    my_ax[off[13]] += st->st_v59[lane];
                    my_ax[off[15]] += st->st_v61[lane];
                }
            }
        }
    }
}

static inline void
B4P(stampAvxLaneDelta)(
    const BSIM4Avx512Dyn * restrict dyn,
    int lane,
    const BSIM4Avx512Dyn * restrict sdyn,
    int sl,
    double * restrict my_ax,
    double * restrict my_rhs)
{
    const int *off = dyn->kluOff16[lane];
    int dn = dyn->dNodePrime[lane];
    int gn = dyn->gNodePrime[lane];
    int sn = dyn->sNodePrime[lane];
    int bn = dyn->bNodePrime[lane];

    double drd = sdyn->st_rhsd[sl] - dyn->st_rhsd[lane];
    double drg = sdyn->st_rhsg[sl] - dyn->st_rhsg[lane];
    double v34 = sdyn->st_v34[sl]  - dyn->st_v34[lane];
    double v35 = sdyn->st_v35[sl]  - dyn->st_v35[lane];
    double v44 = sdyn->st_v44[sl]  - dyn->st_v44[lane];
    double v46 = sdyn->st_v46[sl]  - dyn->st_v46[lane];

    if (dn) my_rhs[dn] += drd;
    if (gn) my_rhs[gn] -= drg;
    my_ax[off[0]] += v34;
    my_ax[off[1]] += v35;
    my_ax[off[4]] += v44;
    my_ax[off[5]] += v46;

    if (sn == 0 && bn == 0)
        return;

    double drb = sdyn->st_rhsb[sl] - dyn->st_rhsb[lane];
    double drs = sdyn->st_rhss[sl] - dyn->st_rhss[lane];
    double v36 = sdyn->st_v36[sl]  - dyn->st_v36[lane];
    double v37 = sdyn->st_v37[sl]  - dyn->st_v37[lane];
    double v47 = sdyn->st_v47[sl]  - dyn->st_v47[lane];
    double v48 = sdyn->st_v48[sl]  - dyn->st_v48[lane];
    double v51 = sdyn->st_v51[sl]  - dyn->st_v51[lane];
    double v52 = sdyn->st_v52[sl]  - dyn->st_v52[lane];
    double v53 = sdyn->st_v53[sl]  - dyn->st_v53[lane];
    double v55 = sdyn->st_v55[sl]  - dyn->st_v55[lane];
    double v58 = sdyn->st_v58[sl]  - dyn->st_v58[lane];
    double v59 = sdyn->st_v59[sl]  - dyn->st_v59[lane];
    double v60 = sdyn->st_v60[sl]  - dyn->st_v60[lane];
    double v61 = sdyn->st_v61[sl]  - dyn->st_v61[lane];

    if (sn == bn && dyn->topo_class == B4_TOPO_SB_SAME) {
        my_rhs[sn]     += drs + drb;
        my_ax[off[2]]  += v36 + v37;
        my_ax[off[6]]  -= (v47 + v48);
        my_ax[off[8]]  += (v58 - v51);
        my_ax[off[9]]  += (v52 + v59);
        my_ax[off[10]] += (v53 - v55) + (v60 + v61);
    } else {
        if (bn) my_rhs[bn] += drb;
        if (sn) my_rhs[sn] += drs;
        if (sn != 0 && bn != 0) {
            my_ax[off[2]]  += v36;
            my_ax[off[3]]  += v37;
            my_ax[off[6]]  -= v47;
            my_ax[off[7]]  -= v48;
            my_ax[off[8]]  -= v51;
            my_ax[off[9]]  += v52;
            my_ax[off[10]] += v53;
            my_ax[off[11]] -= v55;
            my_ax[off[12]] += v58;
            my_ax[off[13]] += v59;
            my_ax[off[14]] += v60;
            my_ax[off[15]] += v61;
        } else if (sn != 0) {
            my_ax[off[2]]  += v36;
            my_ax[off[6]]  -= v47;
            my_ax[off[8]]  -= v51;
            my_ax[off[9]]  += v52;
            my_ax[off[10]] += v53;
        } else {
            my_ax[off[3]]  += v37;
            my_ax[off[7]]  -= v48;
            my_ax[off[12]] += v58;
            my_ax[off[13]] += v59;
            my_ax[off[15]] += v61;
        }
    }
}

static inline void
B4P(stampAvxDynDelta)(
    const BSIM4Avx512Dyn * restrict dyn,
    const BSIM4Avx512Stamps * restrict old_st,
    double * restrict my_ax,
    double * restrict my_rhs)
{
    BSIM4Avx512Stamps del;
    const v8d * restrict nv = (const v8d *)&dyn->st_rhsd;
    const v8d * restrict ov = (const v8d *)old_st;
    v8d * restrict dv = (v8d *)&del;
    for (int f = 0; f < 20; f++)
        dv[f] = nv[f] - ov[f];
    B4P(stampAvxStampsCore)(dyn, &del, my_ax, my_rhs);
}

static inline int
B4P(stampCancelRisk)(const BSIM4Avx512Dyn * restrict d, __mmask8 active_mask)
{
    v8d gmax = v8_max(v8_abs(v8_load(d->st_v44)),
               v8_max(v8_abs(v8_load(d->st_v53)), v8_abs(v8_load(d->st_v61))));
    v8d rmax = v8_max(v8_abs(v8_load(d->st_rhsd)),
               v8_max(v8_abs(v8_load(d->st_rhss)), v8_abs(v8_load(d->st_rhsb))));
    return (((v8_gt(gmax, v8_set1(0.5)) | v8_gt(rmax, v8_set1(1.0))) & active_mask) != 0);
}

#ifdef USE_OMP
typedef struct {
    const BSIM4Avx512Block *blocks_key;
    int nz;
    int rhs_len;
    int max_threads;
    int nRailAx;
    int nRailRhs;
    size_t railAxStride;
    size_t railRhsStride;
    int *ax_slot;        /* [nz + 1]: -2=single-owner, -1=atomic, >=0=rail slot */
    int *rhs_slot;       /* [rhs_len]: -2=single-owner, -1=atomic, >=0=rail slot */
    int *rail_ax_off;    /* [nRailAx] */
    int *rail_rhs_node;  /* [nRailRhs] */
    double *rail_ax_tls; /* [max_threads * railAxStride] */
    double *rail_rhs_tls;/* [max_threads * railRhsStride] */
} B4P(DirectStampTable);

static B4P(DirectStampTable) B4P(g_direct_tbl) = {0};
static _Thread_local int B4P(tls_direct_rhs) = 0;
static _Thread_local int B4P(tls_direct_ax)  = 0;
static _Thread_local double *B4P(tls_my_rail_ax) = NULL;
static _Thread_local double *B4P(tls_my_rail_rhs) = NULL;

static inline void
B4P(atomicAddF64)(double *ptr, double val)
{
    if (val == 0.0) return;
    uint64_t old_u, new_u;
    __atomic_load((uint64_t *)ptr, &old_u, __ATOMIC_RELAXED);
    for (;;) {
        double old_d, new_d;
        memcpy(&old_d, &old_u, sizeof(double));
        new_d = old_d + val;
        memcpy(&new_u, &new_d, sizeof(double));
        if (__atomic_compare_exchange((uint64_t *)ptr, &old_u, &new_u, 1,
                                      __ATOMIC_RELAXED, __ATOMIC_RELAXED))
            break;
    }
}

static inline void
B4P(directAddAx)(double * restrict ax_main, int off, double val)
{
    if (val == 0.0 || off >= B4P(g_direct_tbl).nz) return;
    int sl = B4P(g_direct_tbl).ax_slot[off];
    if (sl == -2) {
        ax_main[off] += val;
    } else if (sl == -1) {
        B4P(atomicAddF64)(&ax_main[off], val);
    } else {
        B4P(tls_my_rail_ax)[sl] += val;
    }
}

static inline void
B4P(directAddRhs)(double * restrict rhs_main, int node, double val)
{
    if (val == 0.0 || node <= 0 || node >= B4P(g_direct_tbl).rhs_len) return;
    int sl = B4P(g_direct_tbl).rhs_slot[node];
    if (sl == -2) {
        rhs_main[node] += val;
    } else if (sl == -1) {
        B4P(atomicAddF64)(&rhs_main[node], val);
    } else {
        B4P(tls_my_rail_rhs)[sl] += val;
    }
}

static void
B4P(ensureDirectStamp)(B4P(model) *head, CKTcircuit *ckt, int nz, int rhs_len)
{
    if (!head || !head->B4P(AvxBuilt) || head->B4P(AvxFallbackCount) > 0 || nz <= 0 || rhs_len <= 1)
        return;
    const BSIM4Avx512Block *blocks = (const BSIM4Avx512Block *)head->B4P(AvxBlocks);
    const BSIM4Avx512Dyn *dyn = (const BSIM4Avx512Dyn *)head->B4P(AvxDyn);
    int nBlocks = head->B4P(AvxBlockCount);
    int max_t = omp_get_max_threads();
    if (max_t <= 1 || nBlocks <= 0)
        return;

    B4P(DirectStampTable) *t = &B4P(g_direct_tbl);
    if (t->blocks_key == blocks && t->nz == nz && t->rhs_len == rhs_len && t->max_threads >= max_t)
        return;

    free(t->ax_slot); free(t->rhs_slot);
    free(t->rail_ax_off); free(t->rail_rhs_node);
    free(t->rail_ax_tls); free(t->rail_rhs_tls);
    memset(t, 0, sizeof(*t));

    uint16_t *ax_deg  = (uint16_t *)calloc((size_t)(nz + 1), sizeof(uint16_t));
    uint16_t *rhs_deg = (uint16_t *)calloc((size_t)rhs_len, sizeof(uint16_t));
    if (!ax_deg || !rhs_deg) {
        free(ax_deg); free(rhs_deg);
        return;
    }

    /* Count how many distinct blocks touch each KLU ax offset and rhs node */
    for (int bi = 0; bi < nBlocks; bi++) {
        const BSIM4Avx512Block *blk = &blocks[bi];
        const BSIM4Avx512Dyn *d = &dyn[bi];
        int nact = d->n_active;
        for (int lane = 0; lane < nact; lane++) {
            const int *off = d->kluOff16[lane];
            for (int m = 0; m < 16; m++) {
                int o = off[m];
                if (o >= 0 && o < nz && ax_deg[o] < 65535u)
                    ax_deg[o]++;
            }
            if (d->m_has_dint & (1u << lane)) {
                for (int m = 16; m < 19; m++) {
                    int o = blk->kluOff[lane][m];
                    if (o >= 0 && o < nz && ax_deg[o] < 65535u)
                        ax_deg[o]++;
                }
            }
            if (d->m_has_sint & (1u << lane)) {
                for (int m = 19; m < 22; m++) {
                    int o = blk->kluOff[lane][m];
                    if (o >= 0 && o < nz && ax_deg[o] < 65535u)
                        ax_deg[o]++;
                }
            }
            int nodes[4] = { d->dNodePrime[lane], d->gNodePrime[lane], d->sNodePrime[lane], d->bNodePrime[lane] };
            for (int k = 0; k < 4; k++) {
                int u = nodes[k];
                if (u > 0 && u < rhs_len && rhs_deg[u] < 65535u)
                    rhs_deg[u]++;
            }
        }
    }

    int *ax_slot  = (int *)malloc((size_t)(nz + 1) * sizeof(int));
    int *rhs_slot = (int *)malloc((size_t)rhs_len * sizeof(int));
    if (!ax_slot || !rhs_slot) {
        free(ax_deg); free(rhs_deg); free(ax_slot); free(rhs_slot);
        return;
    }

    int nRailAx = 0, nRailRhs = 0;
    for (int o = 0; o < nz; o++) {
        if (ax_deg[o] <= 1u)       ax_slot[o] = -2;
        else if (ax_deg[o] <= 32u) ax_slot[o] = -1;
        else                       ax_slot[o] = nRailAx++;
    }
    ax_slot[nz] = -2;

    rhs_slot[0] = -2;
    for (int u = 1; u < rhs_len; u++) {
        if (rhs_deg[u] <= 1u)       rhs_slot[u] = -2;
        else if (rhs_deg[u] <= 32u) rhs_slot[u] = -1;
        else                        rhs_slot[u] = nRailRhs++;
    }

    int *rail_ax_off   = (int *)malloc((size_t)(nRailAx > 0 ? nRailAx : 1) * sizeof(int));
    int *rail_rhs_node = (int *)malloc((size_t)(nRailRhs > 0 ? nRailRhs : 1) * sizeof(int));
    size_t ax_stride  = ((size_t)(nRailAx + 7) & ~(size_t)7u);
    if (ax_stride < 8) ax_stride = 8;
    size_t rhs_stride = ((size_t)(nRailRhs + 7) & ~(size_t)7u);
    if (rhs_stride < 8) rhs_stride = 8;

    double *rail_ax_tls = NULL, *rail_rhs_tls = NULL;
    int ok_alloc = (rail_ax_off && rail_rhs_node &&
                    posix_memalign((void **)&rail_ax_tls, 64, (size_t)max_t * ax_stride * sizeof(double)) == 0 &&
                    posix_memalign((void **)&rail_rhs_tls, 64, (size_t)max_t * rhs_stride * sizeof(double)) == 0);
    if (!ok_alloc) {
        free(ax_deg); free(rhs_deg); free(ax_slot); free(rhs_slot);
        free(rail_ax_off); free(rail_rhs_node); free(rail_ax_tls); free(rail_rhs_tls);
        return;
    }

    for (int o = 0; o < nz; o++) {
        if (ax_slot[o] >= 0) rail_ax_off[ax_slot[o]] = o;
    }
    for (int u = 1; u < rhs_len; u++) {
        if (rhs_slot[u] >= 0) rail_rhs_node[rhs_slot[u]] = u;
    }

    free(ax_deg);
    free(rhs_deg);

    t->blocks_key    = blocks;
    t->nz            = nz;
    t->rhs_len       = rhs_len;
    t->max_threads   = max_t;
    t->nRailAx       = nRailAx;
    t->nRailRhs      = nRailRhs;
    t->railAxStride  = ax_stride;
    t->railRhsStride = rhs_stride;
    t->ax_slot       = ax_slot;
    t->rhs_slot      = rhs_slot;
    t->rail_ax_off   = rail_ax_off;
    t->rail_rhs_node = rail_rhs_node;
    t->rail_ax_tls   = rail_ax_tls;
    t->rail_rhs_tls  = rail_rhs_tls;
}

static inline void
B4P(stampAvxDynDirect)(
    const BSIM4Avx512Block * restrict blk,
    const BSIM4Avx512Dyn * restrict dyn,
    double * restrict ax_main,
    double * restrict rhs_main)
{
    int nact = dyn->n_active;
    double mgd_arr[8], mgs_arr[8];
    if (dyn->m_has_dint) v8_store(mgd_arr, blk->mgd);
    if (dyn->m_has_sint) v8_store(mgs_arr, blk->mgs);

    for (int lane = 0; lane < nact; lane++) {
        B4P(directAddRhs)(rhs_main, dyn->dNodePrime[lane],  dyn->st_rhsd[lane]);
        B4P(directAddRhs)(rhs_main, dyn->gNodePrime[lane], -dyn->st_rhsg[lane]);
        B4P(directAddRhs)(rhs_main, dyn->bNodePrime[lane],  dyn->st_rhsb[lane]);
        B4P(directAddRhs)(rhs_main, dyn->sNodePrime[lane],  dyn->st_rhss[lane]);

        const int *off = dyn->kluOff16[lane];
        B4P(directAddAx)(ax_main, off[0],   dyn->st_v34[lane]);
        B4P(directAddAx)(ax_main, off[1],   dyn->st_v35[lane]);
        B4P(directAddAx)(ax_main, off[2],   dyn->st_v36[lane]);
        B4P(directAddAx)(ax_main, off[3],   dyn->st_v37[lane]);
        B4P(directAddAx)(ax_main, off[4],   dyn->st_v44[lane]);
        B4P(directAddAx)(ax_main, off[5],   dyn->st_v46[lane]);
        B4P(directAddAx)(ax_main, off[6],  -dyn->st_v47[lane]);
        B4P(directAddAx)(ax_main, off[7],  -dyn->st_v48[lane]);
        B4P(directAddAx)(ax_main, off[8],  -dyn->st_v51[lane]);
        B4P(directAddAx)(ax_main, off[9],   dyn->st_v52[lane]);
        B4P(directAddAx)(ax_main, off[10],  dyn->st_v53[lane]);
        B4P(directAddAx)(ax_main, off[11], -dyn->st_v55[lane]);
        B4P(directAddAx)(ax_main, off[12],  dyn->st_v58[lane]);
        B4P(directAddAx)(ax_main, off[13],  dyn->st_v59[lane]);
        B4P(directAddAx)(ax_main, off[14],  dyn->st_v60[lane]);
        B4P(directAddAx)(ax_main, off[15],  dyn->st_v61[lane]);

        if (dyn->m_has_dint & (1u << lane)) {
            const int *boff = blk->kluOff[lane];
            double mgd = mgd_arr[lane];
            B4P(directAddAx)(ax_main, boff[16], -mgd);
            B4P(directAddAx)(ax_main, boff[17], -mgd);
            B4P(directAddAx)(ax_main, boff[18],  mgd);
        }
        if (dyn->m_has_sint & (1u << lane)) {
            const int *boff = blk->kluOff[lane];
            double mgs = mgs_arr[lane];
            B4P(directAddAx)(ax_main, boff[19], -mgs);
            B4P(directAddAx)(ax_main, boff[20], -mgs);
            B4P(directAddAx)(ax_main, boff[21],  mgs);
        }
    }
}
#endif

static inline void
B4P(stampAvxDyn)(
    const BSIM4Avx512Block * restrict blk,
    const BSIM4Avx512Dyn * restrict dyn,
    B4P(instance) **InstArray,
    double * restrict my_ax,
    double * restrict my_rhs,
    int stamp_mode)
{
#ifdef USE_OMP
    if (__builtin_expect(stamp_mode == 0 && B4P(tls_direct_ax) != 0, 0)) {
        B4P(stampAvxDynDirect)(blk, dyn, my_ax, my_rhs);
        return;
    }
#endif
    int nact = dyn->n_active;
    double mgd_arr[8], mgs_arr[8];
    if (dyn->m_has_dint) v8_store(mgd_arr, blk->mgd);
    if (dyn->m_has_sint) v8_store(mgs_arr, blk->mgs);

    if (stamp_mode == 0) {
        B4P(stampAvxStampsCore)(dyn, (const BSIM4Avx512Stamps *)&dyn->st_rhsd, my_ax, my_rhs);
        if (dyn->m_has_dint) {
            for (int lane = 0; lane < nact; lane++) {
                if (dyn->m_has_dint & (1u << lane)) {
                    const int *off = blk->kluOff[lane];
                    double mgd = mgd_arr[lane];
                    my_ax[off[16]] -= mgd;
                    my_ax[off[17]] -= mgd;
                    my_ax[off[18]] += mgd;
                }
            }
        }
        if (dyn->m_has_sint) {
            for (int lane = 0; lane < nact; lane++) {
                if (dyn->m_has_sint & (1u << lane)) {
                    const int *off = blk->kluOff[lane];
                    double mgs = mgs_arr[lane];
                    my_ax[off[19]] -= mgs;
                    my_ax[off[20]] -= mgs;
                    my_ax[off[21]] += mgs;
                }
            }
        }
    } else if (stamp_mode == 3 || stamp_mode == 4) {
        /* Constant series conductances off[16..21] are already present in AxStep0 / persistent Ax */
        B4P(stampAvxStampsCore)(dyn, (const BSIM4Avx512Stamps *)&dyn->st_rhsd, my_ax, my_rhs);
    } else if (stamp_mode == 1) {
        for (int lane = 0; lane < nact; lane++) {
            B4P(instance) *here = InstArray[blk->instIdx[lane]];
            __mmask8 bit = (__mmask8)(1u << lane);
            int dn = blk->dNodePrime[lane];
            int gn = blk->gNodePrime[lane];
            int sn = blk->sNodePrime[lane];
            int bn = blk->bNodePrime[lane];
            if (dn) my_rhs[dn] += dyn->st_rhsd[lane];
            if (gn) my_rhs[gn] -= dyn->st_rhsg[lane];
            if (bn) my_rhs[bn] += dyn->st_rhsb[lane];
            if (sn) my_rhs[sn] += dyn->st_rhss[lane];

            *(here->B4P(GPgpPtr)) += dyn->st_v34[lane];
            *(here->B4P(GPdpPtr)) += dyn->st_v35[lane];
            *(here->B4P(DPdpPtr)) += dyn->st_v44[lane];
            *(here->B4P(DPgpPtr)) += dyn->st_v46[lane];
            if (sn != 0 && bn != 0) {
                *(here->B4P(GPspPtr)) += dyn->st_v36[lane];
                *(here->B4P(GPbpPtr)) += dyn->st_v37[lane];
                *(here->B4P(DPspPtr)) -= dyn->st_v47[lane];
                *(here->B4P(DPbpPtr)) -= dyn->st_v48[lane];
                *(here->B4P(SPdpPtr)) -= dyn->st_v51[lane];
                *(here->B4P(SPgpPtr)) += dyn->st_v52[lane];
                *(here->B4P(SPspPtr)) += dyn->st_v53[lane];
                *(here->B4P(SPbpPtr)) -= dyn->st_v55[lane];
                *(here->B4P(BPdpPtr)) += dyn->st_v58[lane];
                *(here->B4P(BPgpPtr)) += dyn->st_v59[lane];
                *(here->B4P(BPspPtr)) += dyn->st_v60[lane];
                *(here->B4P(BPbpPtr)) += dyn->st_v61[lane];
            } else if (sn != 0) {
                *(here->B4P(GPspPtr)) += dyn->st_v36[lane];
                *(here->B4P(DPspPtr)) -= dyn->st_v47[lane];
                *(here->B4P(SPdpPtr)) -= dyn->st_v51[lane];
                *(here->B4P(SPgpPtr)) += dyn->st_v52[lane];
                *(here->B4P(SPspPtr)) += dyn->st_v53[lane];
            } else if (bn != 0) {
                *(here->B4P(GPbpPtr)) += dyn->st_v37[lane];
                *(here->B4P(DPbpPtr)) -= dyn->st_v48[lane];
                *(here->B4P(BPdpPtr)) += dyn->st_v58[lane];
                *(here->B4P(BPgpPtr)) += dyn->st_v59[lane];
                *(here->B4P(BPbpPtr)) += dyn->st_v61[lane];
            }
            if (blk->m_has_dint & bit) {
                double mgd = mgd_arr[lane];
                *(here->B4P(DPdPtr)) -= mgd;
                *(here->B4P(DdpPtr)) -= mgd;
                *(here->B4P(DdPtr))  += mgd;
            }
            if (blk->m_has_sint & bit) {
                double mgs = mgs_arr[lane];
                *(here->B4P(SPsPtr)) -= mgs;
                *(here->B4P(SspPtr)) -= mgs;
                *(here->B4P(SsPtr))  += mgs;
            }
        }
    } else {
        for (int lane = 0; lane < nact; lane++) {
            B4P(instance) *here = InstArray[blk->instIdx[lane]];
            __mmask8 bit = (__mmask8)(1u << lane);
            here->B4P(rhsdPrime) = dyn->st_rhsd[lane];
            here->B4P(rhsgPrime) = dyn->st_rhsg[lane];
            here->B4P(rhsbPrime) = dyn->st_rhsb[lane];
            here->B4P(rhssPrime) = dyn->st_rhss[lane];
            here->B4P(_34) = dyn->st_v34[lane];
            here->B4P(_35) = dyn->st_v35[lane];
            here->B4P(_36) = dyn->st_v36[lane];
            here->B4P(_37) = dyn->st_v37[lane];
            here->B4P(_44) = dyn->st_v44[lane];
            here->B4P(_46) = dyn->st_v46[lane];
            here->B4P(_47) = dyn->st_v47[lane];
            here->B4P(_48) = dyn->st_v48[lane];
            if (blk->m_has_dint & bit) {
                double mgd = mgd_arr[lane];
                here->B4P(_45) = mgd;
                here->B4P(_49) = mgd;
                here->B4P(_50) = mgd;
            }
            here->B4P(_51) = dyn->st_v51[lane];
            here->B4P(_52) = dyn->st_v52[lane];
            here->B4P(_53) = dyn->st_v53[lane];
            here->B4P(_55) = dyn->st_v55[lane];
            if (blk->m_has_sint & bit) {
                double mgs = mgs_arr[lane];
                here->B4P(_54) = mgs;
                here->B4P(_56) = mgs;
                here->B4P(_57) = mgs;
            }
            here->B4P(_58) = dyn->st_v58[lane];
            here->B4P(_59) = dyn->st_v59[lane];
            here->B4P(_60) = dyn->st_v60[lane];
            here->B4P(_61) = dyn->st_v61[lane];
        }
    }
}

/*
 * Evaluate one 8-wide block with 8-wide AVX-512 voltage limiting, two-level
 * stationary-voltage caching (Level 1 same-step stamp replay & Level 2
 * cross-step physics reuse), and direct stamping:
 *   stamp_mode == 0: KLU / TLS direct stamp into my_ax & my_rhs (zero AoS chase when !need_aos!)
 *   stamp_mode == 1: Sparse 1t direct stamp into *(here->*Ptr) & my_rhs
 *   stamp_mode == 2: Sparse OMP buffered write into here->B4P(_34.._61) & here->B4P(rhs*)
 */
static inline void
B4P(evalAvxBlock)(
    const BSIM4Avx512Block * restrict blk,
    BSIM4Avx512Dyn * restrict dyn,
    B4P(instance) **InstArray,
    CKTcircuit *ckt,
    double * restrict my_ax,
    double * restrict my_rhs,
    int stamp_mode,
    int dc_only,
    int force_aos)
{
    const double * restrict rhsOld = ckt->CKTrhsOld;
    double * restrict s0 = ckt->CKTstate0;
    const double * restrict s1 = dc_only ? NULL : ckt->CKTstate1;
    const double * restrict s2 = dc_only ? NULL : ckt->CKTstate2;
    const double * restrict s3 = dc_only ? NULL : ckt->CKTstate3;
    int is_pred = (!dc_only && (ckt->CKTmode & MODEINITPRED) != 0);
    int is_gear3 = (!dc_only && ckt->CKTintegrateMethod == GEAR && ckt->CKTorder == 3);
    int is_gear2 = (!dc_only && ckt->CKTintegrateMethod == GEAR && ckt->CKTorder == 2);
    int is_trap2 = (!dc_only && ckt->CKTintegrateMethod == TRAPEZOIDAL && ckt->CKTorder == 2);
    int int_mode = is_gear3 ? 3 : (is_gear2 ? 2 : (is_trap2 ? 1 : 0));
    int need_aos = B4P(AvxNeedAosSync) || force_aos;
    double ag0 = dc_only ? 0.0 : ckt->CKTag[0];
    double ag1 = dc_only ? 0.0 : ckt->CKTag[1];
    double ag2 = dc_only ? 0.0 : ckt->CKTag[2];
    double ag3 = dc_only ? 0.0 : ckt->CKTag[3];
    double vtol = dc_only ? -1.0 : B4P(avxBypassTol)(ckt);
    int nact = dyn->n_active;
    __mmask8 active_mask = (__mmask8)((1u << nact) - 1u);

    double a_vds[8], a_vgs[8], a_vbs[8];
    double a_s0_vds[8], a_s0_vgs[8], a_s0_vbs[8], a_s0_vbd[8];

    int same_step = (!dc_only && !is_pred && dyn->stamp_valid == 1 &&
        dyn->last_time == ckt->CKTtime &&
        dyn->last_ag0 == ag0 && dyn->last_ag1 == ag1 && dyn->last_ag2 == ag2 &&
        (!is_gear3 || dyn->last_ag3 == ag3) &&
        dyn->last_gmin == ckt->CKTgmin && dyn->last_int_mode == int_mode &&
        dyn->last_s0 == s0 && dyn->last_s1 == s1 && dyn->last_s2 == s2 &&
        (!is_gear3 || dyn->last_s3 == s3));

    /* Level-1 fast path: exact same timestep/integration & stationary voltages ->
     * skip CKTstate0 read/write, voltage limiting, physics, and integration! */
    if (same_step && !need_aos && vtol >= 0.0)
    {
        v8d vds_r, vgs_r, vbs_r;
        B4P(gatherRawVoltages)(dyn, rhsOld, &vds_r, &vgs_r, &vbs_r);
        int ez_step = 0, ez_base = 0;
        if (B4P(blockCacheMatch)(dyn, vds_r, vgs_r, vbs_r, vtol,
                                 ckt->CKTreltol, ckt->CKTabstol, ag0,
                                 B4_CKT_EXP_FAST(ckt) ? ((ckt->CKTmaxEqNum >= 1500 && ckt->CKTmaxEqNum < 15000) ? 2 : 1) : 0,
                                 active_mask, &ez_step, &ez_base)) {
            if (!ez_step) {
                bsim4_avx512_l1_sync_state(dyn, vds_r, vgs_r, vbs_r, ag0, s0);
                dyn->last_active_step = ckt->CKTstat->STATaccepted;
            }
            B4P(stampAvxDyn)(blk, dyn, InstArray, my_ax, my_rhs, stamp_mode);
            return;
        }
    }

    double xfact = is_pred ? (ckt->CKTdelta / ckt->CKTdeltaOld[1]) : 0.0;
    double one_p_xf = 1.0 + xfact;
    int is_initjct = (dc_only && (ckt->CKTmode & MODEINITJCT) != 0);

    v8d vds, vgs, vbs;
    __mmask8 chk_mask = 0;

    if (is_initjct) {
        int any_ic = 0;
        for (int lane = 0; lane < nact; lane++) {
            B4P(instance) *h = InstArray[blk->instIdx[lane]];
            if (h->B4P(icVDS) != 0.0 || h->B4P(icVGS) != 0.0 || h->B4P(icVBS) != 0.0) {
                any_ic = 1;
                break;
            }
        }
        if (!any_ic) {
            vds = v8_set1(0.1);
            vgs = blk->vth0_signed + v8_set1(0.1);
            vbs = v8_set1(0.0);
        } else {
            double t_vth0[8], t_type[8];
            v8_store(t_vth0, blk->vth0_signed);
            v8_store(t_type, blk->type);
            for (int lane = 0; lane < nact; lane++) {
                B4P(instance) *h = InstArray[blk->instIdx[lane]];
                double d = t_type[lane] * h->B4P(icVDS);
                double g = t_type[lane] * h->B4P(icVGS);
                double b = t_type[lane] * h->B4P(icVBS);
                if (d == 0.0 && g == 0.0 && b == 0.0) {
                    d = 0.1; g = t_vth0[lane] + 0.1; b = 0.0;
                }
                a_vds[lane] = d; a_vgs[lane] = g; a_vbs[lane] = b;
            }
            for (int lane = nact; lane < 8; lane++) {
                a_vds[lane] = a_vds[0]; a_vgs[lane] = a_vgs[0]; a_vbs[lane] = a_vbs[0];
            }
            vds = v8_load(a_vds);
            vgs = v8_load(a_vgs);
            vbs = v8_load(a_vbs);
        }
    } else {
#ifndef PREDICTOR
    if (is_pred) {
#if NGSPICE_OPT_GENERAL
        if (B4_CKT_TA_PRED_ACTIVE(ckt)) {
            for (int lane = 0; lane < nact; lane++) {
                int st = dyn->stateBase[lane];
                double s1_vds = s1[st + 3], s1_vgs = s1[st + 2], s1_vbs = s1[st + 1];
                double s1_vbd = s1_vbs - s1_vds;
                s0[st + 3] = a_s0_vds[lane] = s1_vds;
                s0[st + 2] = a_s0_vgs[lane] = s1_vgs;
                s0[st + 1] = a_s0_vbs[lane] = s1_vbs;
                s0[st + 0] = a_s0_vbd[lane] = s1_vbd;
            }
            for (int lane = nact; lane < 8; lane++) {
                a_s0_vbd[lane] = a_s0_vbd[0];
                a_s0_vbs[lane] = a_s0_vbs[0];
                a_s0_vgs[lane] = a_s0_vgs[0];
                a_s0_vds[lane] = a_s0_vds[0];
            }
            B4P(gatherRawVoltages)(dyn, rhsOld, &vds, &vgs, &vbs);
        } else
#endif
        {
            double ptol = ckt->CKTvoltTol;
            for (int lane = 0; lane < nact; lane++) {
                int st = dyn->stateBase[lane];
                double s1_vds = s1[st + 3], s1_vgs = s1[st + 2], s1_vbs = s1[st + 1];
                double s2_vds = s2[st + 3], s2_vgs = s2[st + 2], s2_vbs = s2[st + 1];
                double s1_vbd = s1_vbs - s1_vds;
                s0[st + 3] = a_s0_vds[lane] = s1_vds;
                s0[st + 2] = a_s0_vgs[lane] = s1_vgs;
                s0[st + 1] = a_s0_vbs[lane] = s1_vbs;
                s0[st + 0] = a_s0_vbd[lane] = s1_vbd;
                if (fabs(s1_vds - s2_vds) <= ptol &&
                    fabs(s1_vgs - s2_vgs) <= ptol &&
                    fabs(s1_vbs - s2_vbs) <= ptol) {
                    a_vds[lane] = s1_vds;
                    a_vgs[lane] = s1_vgs;
                    a_vbs[lane] = s1_vbs;
                } else {
                    a_vds[lane] = one_p_xf * s1_vds - xfact * s2_vds;
                    a_vgs[lane] = one_p_xf * s1_vgs - xfact * s2_vgs;
                    a_vbs[lane] = one_p_xf * s1_vbs - xfact * s2_vbs;
                }
            }
            for (int lane = nact; lane < 8; lane++) {
                a_vds[lane] = a_vds[0];
                a_vgs[lane] = a_vgs[0];
                a_vbs[lane] = a_vbs[0];
                a_s0_vbd[lane] = a_s0_vbd[0];
                a_s0_vbs[lane] = a_s0_vbs[0];
                a_s0_vgs[lane] = a_s0_vgs[0];
                a_s0_vds[lane] = a_s0_vds[0];
            }
            vds = v8_load(a_vds);
            vgs = v8_load(a_vgs);
            vbs = v8_load(a_vbs);
        }
    } else
#endif
    {
        for (int lane = 0; lane < nact; lane++) {
            int st = dyn->stateBase[lane];
            a_s0_vbd[lane] = s0[st + 0];
            a_s0_vbs[lane] = s0[st + 1];
            a_s0_vgs[lane] = s0[st + 2];
            a_s0_vds[lane] = s0[st + 3];
        }
        for (int lane = nact; lane < 8; lane++) {
            a_s0_vbd[lane] = a_s0_vbd[0];
            a_s0_vbs[lane] = a_s0_vbs[0];
            a_s0_vgs[lane] = a_s0_vgs[0];
            a_s0_vds[lane] = a_s0_vds[0];
        }
        B4P(gatherRawVoltages)(dyn, rhsOld, &vds, &vgs, &vbs);
    }

    if (!is_initjct) {
    v8d s0_vds = v8_load(a_s0_vds);
    v8d s0_vgs = v8_load(a_s0_vgs);
    v8d s0_vbs = v8_load(a_s0_vbs);
    v8d dv_lim = v8_max(v8_abs(vds - s0_vds),
                 v8_max(v8_abs(vgs - s0_vgs), v8_abs(vbs - s0_vbs)));
    if ((dc_only && ckt->CKTmaxEqNum < 500) ||
        (v8_le(dv_lim, v8_set1(0.025)) & active_mask) != active_mask) {
        v8d s0_vbd = v8_load(a_s0_vbd);
        v8d vgdo   = s0_vgs - s0_vds;
        v8d vbd    = vbs - vds;
        v8d vgd    = vgs - vds;
        v8d von    = dyn->von;

        /* 8-wide AVX-512 DEVfetlim + DEVlimvds */
        __mmask8 m_s0_fwd = v8_ge(s0_vds, v8_set1(0.0));
        v8d vgs_f = v8_fetlim(vgs, s0_vgs, von);
        v8d vds_f = v8_limvds(vgs_f - vgd, s0_vds);

        v8d vgd_r = v8_fetlim(vgd, vgdo, von);
        v8d vds_r = -v8_limvds(-(vgs - vgd_r), -s0_vds);
        v8d vgs_r = vgd_r + vds_r;

        vgs = v8_sel(m_s0_fwd, vgs_f, vgs_r);
        vds = v8_sel(m_s0_fwd, vds_f, vds_r);

        /* 8-wide AVX-512 DEVpnjlim */
        __mmask8 m_vds_fwd = v8_ge(vds, v8_set1(0.0));
        v8d vj_in  = v8_sel(m_vds_fwd, vbs, vbd);
        v8d vj_old = v8_sel(m_vds_fwd, s0_vbs, s0_vbd);
        v8d vj_lim = v8_pnjlim(vj_in, vj_old, CONSTvt0, blk->vcrit_v, &chk_mask);
        vbs = v8_sel(m_vds_fwd, vj_lim, vj_lim + vds);
        chk_mask &= active_mask;
        if (chk_mask) {
            int noncon_add = __builtin_popcount((unsigned int)chk_mask);
#ifdef USE_OMP
            if (omp_in_parallel()) {
                #pragma omp atomic
                ckt->CKTnoncon += noncon_add;
            } else
#endif
            {
                ckt->CKTnoncon += noncon_add;
            }
        }
    }
    }
    }

    /* Level-2 fast path: cross-timestep stationary voltages -> reuse cached DC+C+Q
     * physics and only run charge integration + ag0 stamp assembly! */
    if (!dc_only && !need_aos && !chk_mask && vtol >= 0.0 && dyn->phys_valid &&
        dyn->last_gmin == ckt->CKTgmin)
    {
        int ez_step = 0, ez_base = 0;
        if (B4P(blockCacheMatch)(dyn, vds, vgs, vbs, vtol,
                                 ckt->CKTreltol, ckt->CKTabstol, ag0,
                                 B4_CKT_EXP_FAST(ckt) ? ((ckt->CKTmaxEqNum >= 1500 && ckt->CKTmaxEqNum < 15000) ? 2 : 1) : 0,
                                 active_mask, &ez_step, &ez_base)) {
            bsim4_avx512_integrate_and_assemble(blk, dyn, vds, vgs, vbs, !(ez_step && ez_base), same_step,
                                                ag0, ag1, ag2, ag3,
                                                is_gear3, is_gear2, is_trap2, s0, s1, s2, s3);
            if (!ez_step)
                dyn->last_active_step = ckt->CKTstat->STATaccepted;
            dyn->last_time = ckt->CKTtime;
            dyn->last_ag0 = ag0; dyn->last_ag1 = ag1; dyn->last_ag2 = ag2; dyn->last_ag3 = ag3;
            dyn->last_int_mode = int_mode;
            dyn->last_s0 = s0; dyn->last_s1 = s1; dyn->last_s2 = s2; dyn->last_s3 = s3;
            dyn->stamp_valid = 1;
            B4P(stampAvxDyn)(blk, dyn, InstArray, my_ax, my_rhs, stamp_mode);
            return;
        }
    }

    /* Tier 2 (exp_fast): evaluate rail-tied z=0 digital standard-cell block via zero-gather 2D Hermite LUT */
    int want_per_reseed = (!dc_only && dyn->last_time == -2.0) ? 1 : 0;
    if (!dc_only && !need_aos && B4_CKT_EXP_FAST(ckt) && blk->m_lut_elig && blk->lutSet) {
        if (b4_lut2d_eval_block((BSIM4AvxLutSet *)blk->lutSet, blk, dyn, vds, vgs, vbs,
                                ckt->CKTgmin, same_step, ag0, ag1, ag2, ag3,
                                is_gear3, is_gear2, is_trap2, s0, s1, s2, s3)) {
            if (__builtin_expect(want_per_reseed, 0)) {
                B4P(reseedPerHistAvx)(dyn, ckt);
                bsim4_avx512_integrate_and_assemble(blk, dyn, vds, vgs, vbs, 0, same_step,
                                                    ag0, ag1, ag2, ag3,
                                                    is_gear3, is_gear2, is_trap2, s0, s1, s2, s3);
            }
            dyn->last_time = ckt->CKTtime;
            dyn->last_ag0 = ag0; dyn->last_ag1 = ag1; dyn->last_ag2 = ag2; dyn->last_ag3 = ag3;
            dyn->last_gmin = ckt->CKTgmin;
            dyn->last_int_mode = int_mode;
            dyn->last_s0 = s0; dyn->last_s1 = s1; dyn->last_s2 = s2; dyn->last_s3 = s3;
            dyn->last_active_step = ckt->CKTstat->STATaccepted;
            dyn->phys_valid = 1;
            dyn->phys_mask = (uint8_t)active_mask;
            dyn->f32_mask = 0;
            dyn->reanchor_cnt = 0;
            dyn->reanchor_drift = 0.0f;
            dyn->stamp_valid = 1;
            B4P(stampAvxDyn)(blk, dyn, InstArray, my_ax, my_rhs, stamp_mode);
            return;
        }
    }

    BSIM4Avx512Out out;
    bsim4_avx512_eval_block(blk, dyn, vds, vgs, vbs,
                            ckt->CKTgmin, same_step, ag0, ag1, ag2, ag3,
                            is_gear3, is_gear2, is_trap2, s0, s1, s2, s3, &out, need_aos, dc_only);

    if (dc_only) {
        dyn->phys_valid = 0;
        dyn->phys_mask = 0;
        dyn->f32_mask = 0;
        dyn->reanchor_cnt = 0;
        dyn->reanchor_drift = 0.0f;
        dyn->stamp_valid = 0;
        if (!need_aos) {
            for (int lane = 0; lane < nact; lane++)
                InstArray[blk->instIdx[lane]]->B4P(von) = out.von[lane];
        }
    } else {
        if (__builtin_expect(want_per_reseed, 0)) {
            B4P(reseedPerHistAvx)(dyn, ckt);
            bsim4_avx512_integrate_and_assemble(blk, dyn, vds, vgs, vbs, 0, same_step,
                                                ag0, ag1, ag2, ag3,
                                                is_gear3, is_gear2, is_trap2, s0, s1, s2, s3);
        }
        dyn->last_time = ckt->CKTtime;
        dyn->last_ag0 = ag0; dyn->last_ag1 = ag1; dyn->last_ag2 = ag2; dyn->last_ag3 = ag3;
        dyn->last_gmin = ckt->CKTgmin;
        dyn->last_int_mode = int_mode;
        dyn->last_s0 = s0; dyn->last_s1 = s1; dyn->last_s2 = s2; dyn->last_s3 = s3;
        dyn->last_active_step = ckt->CKTstat->STATaccepted;
        dyn->phys_valid = 1;
        dyn->phys_mask = (uint8_t)active_mask;
        dyn->f32_mask = 0;
        dyn->reanchor_cnt = 0;
        dyn->reanchor_drift = 0.0f;
        dyn->stamp_valid = !need_aos;
    }

    if (need_aos) {
        for (int lane = 0; lane < nact; lane++) {
            B4P(instance) *here = InstArray[blk->instIdx[lane]];
            here->B4P(von)    = out.von[lane];
            here->B4P(mode)   = out.mode[lane];
            here->B4P(cd)     = out.cd[lane];
            here->B4P(gds)    = out.gds[lane];
            here->B4P(gm)     = out.gm[lane];
            here->B4P(gmbs)   = out.gmbs[lane];
            here->B4P(gbd)    = out.gbd[lane];
            here->B4P(gbs)    = out.gbs[lane];
            here->B4P(cbs)    = out.cbs[lane];
            here->B4P(cbd)    = out.cbd[lane];
            here->B4P(csub)   = out.csub[lane];
            here->B4P(gbds)   = out.gbds[lane];
            here->B4P(gbgs)   = out.gbgs[lane];
            here->B4P(gbbs)   = out.gbbs[lane];
            here->B4P(Igidl)  = out.Igidl[lane];
            here->B4P(ggidld) = out.ggidld[lane];
            here->B4P(ggidlg) = out.ggidlg[lane];
            here->B4P(ggidlb) = out.ggidlb[lane];
            here->B4P(ggidls) = -(out.ggidld[lane] + out.ggidlg[lane] + out.ggidlb[lane]);
            here->B4P(Igisl)  = out.Igisl[lane];
            here->B4P(ggisls) = out.ggisls[lane];
            here->B4P(ggislg) = out.ggislg[lane];
            here->B4P(ggislb) = out.ggislb[lane];
            here->B4P(ggisld) = -(out.ggisls[lane] + out.ggislg[lane] + out.ggislb[lane]);
        }
    }

    B4P(stampAvxDyn)(blk, dyn, InstArray, my_ax, my_rhs, stamp_mode);
}

/*
 * Stage 10E: Dynamic Active-Lane SIMD Compaction (Stream Compaction for BSIM4 AVX-512).
 * When a transient block has 1..compact_max moving lanes and >=1 stationary lanes,
 * stationary lanes take their exact L1/L2 bypass path while moving lanes are packed
 * across blocks into dense 8-wide AVX-512 batches (using 8x8 in-register AVX-512
 * transpose of BSIM4Avx512Inst rows + vptestmq mask packing) before calling
 * bsim4_avx512_eval_block once per 8 active transistors.
 * Runtime toggles:
 *   NGSPICE_NO_LANE_COMPACT=1   disable compaction (fall back to evalAvxBlock)
 */
typedef struct {
    int     len;
    int     src_bi[8];
    uint8_t src_lane[8];
    uint8_t hist_mask;
    uint8_t delta_mask;
    double  vds[8];
    double  vgs[8];
    double  vbs[8];
    double  hb[8];
    double  hg[8];
    double  hd[8];
} B4P(CompactQueue);

typedef struct {
    int     len;
    int     src_bi[8];
    uint8_t src_lane[8];
    uint8_t hist_mask;
    uint8_t delta_mask;
    int16_t gid[8];
    double  vds[8];
    double  vgs[8];
    double  vbs[8];
    double  hb[8];
    double  hg[8];
    double  hd[8];
} B4P(Lut2dQueue);

static inline void
B4P(flushLut2dQueue)(
    B4P(Lut2dQueue) * restrict q,
    BSIM4AvxLutSet * restrict lut,
    const BSIM4Avx512Block * restrict blocks,
    BSIM4Avx512Dyn * restrict dyn,
    BSIM4Avx512Block * restrict sblk,
    BSIM4Avx512Dyn * restrict sdyn,
    B4P(instance) **InstArray,
    CKTcircuit *ckt,
    double * restrict my_ax,
    double * restrict my_rhs,
    int stamp_mode,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2, int int_mode,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3)
{
    const int qlen = q->len;
    if (qlen <= 0)
        return;

    double a_m[8], a_type[8], a_vth0s[8];
    for (int k = 0; k < qlen; k++) {
        int bi = q->src_bi[k];
        int ln = (int)q->src_lane[k];
        int gid = (int)q->gid[k];
        const BSIM4Avx512Block *pb = &lut->protoBlks[gid];
        a_m[k]     = ((const double *)&blocks[bi].m)[ln];
        a_type[k]  = pb->type_s[0];
        a_vth0s[k] = ((const double *)&pb->vth0_signed)[0];
        sdyn->stateBase[k] = dyn[bi].stateBase[ln];
    }
    for (int k = qlen; k < 8; k++) {
        q->gid[k] = q->gid[0];
        q->vds[k] = q->vds[0];
        q->vgs[k] = q->vgs[0];
        q->vbs[k] = q->vbs[0];
        a_m[k] = a_m[0];
        a_type[k] = a_type[0];
        a_vth0s[k] = a_vth0s[0];
        sdyn->stateBase[k] = sdyn->stateBase[0];
    }
    sblk->m = v8_load(a_m);
    sblk->type = v8_load(a_type);
    sdyn->n_active = (uint8_t)qlen;

    __mmask8 q_mask = (__mmask8)((1u << qlen) - 1u);
    int reuse_hist = ((q->hist_mask & q_mask) == q_mask);
    if (reuse_hist) {
        for (int k = qlen; k < 8; k++) {
            q->hb[k] = q->hb[0];
            q->hg[k] = q->hg[0];
            q->hd[k] = q->hd[0];
        }
        sdyn->hist_b = v8_load(q->hb);
        sdyn->hist_g = v8_load(q->hg);
        sdyn->hist_d = v8_load(q->hd);
    }

    b4_lut2d_eval_core(lut, q->gid, sblk, v8_load(a_vth0s), sdyn,
                       v8_load(q->vds), v8_load(q->vgs), v8_load(q->vbs),
                       ckt->CKTgmin, reuse_hist, ag0, ag1, ag2, ag3,
                       is_gear3, is_gear2, is_trap2, s0, s1, s2, s3);

    const double (*src1)[8] = (const double (*)[8])&sdyn->von;
    const double (*src2)[8] = (const double (*)[8])&sdyn->hist_b;
    int k = 0;
    while (k < qlen) {
        int bi = q->src_bi[k];
        BSIM4Avx512Dyn *d = &dyn[bi];
        double (*dst1)[8] = (double (*)[8])&d->von;
        double (*dst2)[8] = (double (*)[8])&d->hist_b;
        int k_end = k + 1;
        while (k_end < qlen && q->src_bi[k_end] == bi)
            k_end++;
        int cnt = k_end - k;
        if (stamp_mode == 3) {
            for (int j = k; j < k_end; j++) {
                if (q->delta_mask & (uint8_t)(1u << j))
                    B4P(stampAvxLaneDelta)(d, (int)q->src_lane[j], sdyn, j, my_ax, my_rhs);
            }
        }
        for (int f = 0; f < B4_DYN_R1_VECS; f++) {
            for (int j = k; j < k_end; j++)
                dst1[f][q->src_lane[j]] = src1[f][j];
        }
        for (int f = 0; f < B4_DYN_R2_VECS; f++) {
            for (int j = k; j < k_end; j++)
                dst2[f][q->src_lane[j]] = src2[f][j];
        }
        for (int j = k; j < k_end; j++)
            d->f32_mask &= (uint8_t)~(1u << q->src_lane[j]);
        if (cnt == d->n_active) {
            d->reanchor_cnt = 0;
            d->reanchor_drift = 0.0f;
        }
        d->pending_lanes = (uint8_t)(d->pending_lanes - (uint8_t)cnt);
        if (d->pending_lanes == 0) {
            d->last_time = ckt->CKTtime;
            d->last_ag0 = ag0; d->last_ag1 = ag1; d->last_ag2 = ag2; d->last_ag3 = ag3;
            d->last_gmin = ckt->CKTgmin;
            d->last_int_mode = int_mode;
            d->last_s0 = s0; d->last_s1 = s1; d->last_s2 = s2; d->last_s3 = s3;
            d->last_active_step = ckt->CKTstat->STATaccepted;
            d->phys_valid = 1;
            d->phys_mask = (uint8_t)((1u << d->n_active) - 1u);
            d->stamp_valid = 1;
            if (stamp_mode == 0)
                B4P(stampAvxDyn)(&blocks[bi], d, InstArray, my_ax, my_rhs, stamp_mode);
        }
        k = k_end;
    }
    q->len = 0;
    q->hist_mask = 0;
    q->delta_mask = 0;
}

static inline void
B4P(flushCompactQueue)(
    B4P(CompactQueue) * restrict q,
    int has_trap_tunnel,
    const BSIM4Avx512Block * restrict blocks,
    const BSIM4Avx512Inst * restrict insts,
    BSIM4Avx512Dyn * restrict dyn,
    BSIM4Avx512Block * restrict sblk,
    BSIM4Avx512Dyn * restrict sdyn,
    B4P(instance) **InstArray,
    CKTcircuit *ckt,
    double * restrict my_ax,
    double * restrict my_rhs,
    int stamp_mode,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2, int int_mode,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3)
{
    const int qlen = q->len;
    if (qlen <= 0)
        return;

    const BSIM4Avx512Inst *rows[8];
    for (int k = 0; k < qlen; k++) {
        int bi = q->src_bi[k];
        int ln = (int)q->src_lane[k];
        rows[k] = &insts[bi * 8 + ln];
        sdyn->stateBase[k] = dyn[bi].stateBase[ln];
    }
    for (int k = qlen; k < 8; k++) {
        rows[k] = rows[0];
        q->vds[k] = q->vds[0];
        q->vgs[k] = q->vgs[0];
        q->vbs[k] = q->vbs[0];
        sdyn->stateBase[k] = sdyn->stateBase[0];
    }

    /* Pack all B4_NUM_MASKS per-lane bitmasks + has_ud FIRST so we know exact transpose length! */
    __m512i v_mb = _mm512_set_epi64(
        (long long)rows[7]->mask_bits, (long long)rows[6]->mask_bits,
        (long long)rows[5]->mask_bits, (long long)rows[4]->mask_bits,
        (long long)rows[3]->mask_bits, (long long)rows[2]->mask_bits,
        (long long)rows[1]->mask_bits, (long long)rows[0]->mask_bits);
    const __m512i v_one = _mm512_set1_epi64(1LL);
    uint8_t *dst_m = (uint8_t *)&sblk->m_ngate_valid;
    for (int mk = 0; mk < B4_NUM_MASKS; mk++) {
        dst_m[mk] = (uint8_t)_mm512_test_epi64_mask(v_mb, v_one);
        v_mb = _mm512_srli_epi64(v_mb, 1);
    }
    sblk->has_ud = (_mm512_test_epi64_mask(v_mb, v_one) != 0) ? 1 : 0;
    sblk->n_active = (uint8_t)qlen;
    sdyn->n_active = (uint8_t)qlen;
    sblk->has_trap_tunnel = (uint8_t)has_trap_tunnel;
    {
        __mmask8 m_lt = sblk->m_xpart_lt05;
        __mmask8 m_gt = sblk->m_xpart_gt05;
        if (m_lt == 0xFF) sblk->xpart_mode = 0;
        else if (m_gt == 0xFF) sblk->xpart_mode = 1;
        else if ((m_lt | m_gt) == 0) sblk->xpart_mode = 2;
        else sblk->xpart_mode = 3;
    }

    /* 8x8 AVX-512 in-register transpose of ONLY the active AoS params -> SoA sblk */
    int has_opt_dc = sblk->has_ud ||
                     ((sblk->m_nf_ne1 | sblk->m_cdsc_bd | sblk->m_has_a1 | sblk->m_lambda |
                       sblk->m_pdiblb | sblk->m_pditsd | sblk->m_vtl) != 0);
    size_t n_params = !has_trap_tunnel ? (has_opt_dc ? B4_NUM_PARAM_NO_TT : B4_NUM_PARAM_FAST)
                    : (sblk->m_tt_unmerged ? B4_NUM_PARAM_V8 : B4_NUM_PARAM_TT_MERGED);
    v8d *dst_v = (v8d *)sblk;
    const double *p0 = rows[0]->p, *p1 = rows[1]->p, *p2 = rows[2]->p, *p3 = rows[3]->p;
    const double *p4 = rows[4]->p, *p5 = rows[5]->p, *p6 = rows[6]->p, *p7 = rows[7]->p;
    size_t g = 0;
    for (; g + 8 <= n_params; g += 8) {
        b4_transpose_8x8(p0 + g, p1 + g, p2 + g, p3 + g,
                         p4 + g, p5 + g, p6 + g, p7 + g,
                         dst_v + g);
    }
    if (g < n_params) {
        v8d tmp[8];
        b4_transpose_8x8(p0 + g, p1 + g, p2 + g, p3 + g,
                         p4 + g, p5 + g, p6 + g, p7 + g,
                         tmp);
        size_t rem = n_params - g;
        for (size_t i = 0; i < rem; i++)
            dst_v[g + i] = tmp[i];
    }

    __mmask8 q_mask = (__mmask8)((1u << qlen) - 1u);
    int reuse_hist = ((q->hist_mask & q_mask) == q_mask);
    if (reuse_hist) {
        for (int k = qlen; k < 8; k++) {
            q->hb[k] = q->hb[0];
            q->hg[k] = q->hg[0];
            q->hd[k] = q->hd[0];
        }
        sdyn->hist_b = v8_load(q->hb);
        sdyn->hist_g = v8_load(q->hg);
        sdyn->hist_d = v8_load(q->hd);
    }

    BSIM4Avx512Out out;
    bsim4_avx512_eval_block(sblk, sdyn,
                            v8_load(q->vds), v8_load(q->vgs), v8_load(q->vbs),
                            ckt->CKTgmin, reuse_hist, ag0, ag1, ag2, ag3,
                            is_gear3, is_gear2, is_trap2, s0, s1, s2, s3, &out, 0, 0);

    /* Scatter all 68 updated per-lane dyn fields back to each source block,
     * coalescing consecutive queue entries from the same source block into a
     * single cacheline sweep over d! */
    const double (*src1)[8] = (const double (*)[8])&sdyn->von;
    const double (*src2)[8] = (const double (*)[8])&sdyn->hist_b;
    int k = 0;
    while (k < qlen) {
        int bi = q->src_bi[k];
        BSIM4Avx512Dyn *d = &dyn[bi];
        double (*dst1)[8] = (double (*)[8])&d->von;
        double (*dst2)[8] = (double (*)[8])&d->hist_b;
        int k_end = k + 1;
        while (k_end < qlen && q->src_bi[k_end] == bi)
            k_end++;
        int cnt = k_end - k;
        if (stamp_mode == 3) {
            for (int j = k; j < k_end; j++) {
                if (q->delta_mask & (uint8_t)(1u << j))
                    B4P(stampAvxLaneDelta)(d, (int)q->src_lane[j], sdyn, j, my_ax, my_rhs);
            }
        }
        if (cnt == 1) {
            int dl0 = (int)q->src_lane[k];
            for (int f = 0; f < B4_DYN_R1_VECS; f++)
                dst1[f][dl0] = src1[f][k];
            for (int f = 0; f < B4_DYN_R2_VECS; f++)
                dst2[f][dl0] = src2[f][k];
        } else if (cnt == 2) {
            int dl0 = (int)q->src_lane[k], dl1 = (int)q->src_lane[k + 1];
            for (int f = 0; f < B4_DYN_R1_VECS; f++) {
                dst1[f][dl0] = src1[f][k];
                dst1[f][dl1] = src1[f][k + 1];
            }
            for (int f = 0; f < B4_DYN_R2_VECS; f++) {
                dst2[f][dl0] = src2[f][k];
                dst2[f][dl1] = src2[f][k + 1];
            }
        } else {
            for (int f = 0; f < B4_DYN_R1_VECS; f++) {
                for (int j = k; j < k_end; j++)
                    dst1[f][q->src_lane[j]] = src1[f][j];
            }
            for (int f = 0; f < B4_DYN_R2_VECS; f++) {
                for (int j = k; j < k_end; j++)
                    dst2[f][q->src_lane[j]] = src2[f][j];
            }
        }
        for (int j = k; j < k_end; j++)
            d->f32_mask &= (uint8_t)~(1u << q->src_lane[j]);
        if (cnt == d->n_active) {
            d->reanchor_cnt = 0;
            d->reanchor_drift = 0.0f;
        }
        d->pending_lanes = (uint8_t)(d->pending_lanes - (uint8_t)cnt);
        if (d->pending_lanes == 0) {
            d->last_time = ckt->CKTtime;
            d->last_ag0 = ag0; d->last_ag1 = ag1; d->last_ag2 = ag2; d->last_ag3 = ag3;
            d->last_gmin = ckt->CKTgmin;
            d->last_int_mode = int_mode;
            d->last_s0 = s0; d->last_s1 = s1; d->last_s2 = s2; d->last_s3 = s3;
            d->last_active_step = ckt->CKTstat->STATaccepted;
            d->phys_valid = 1;
            d->phys_mask = (uint8_t)((1u << d->n_active) - 1u);
            d->stamp_valid = 1;
            if (stamp_mode == 0)
                B4P(stampAvxDyn)(&blocks[bi], d, InstArray, my_ax, my_rhs, stamp_mode);
        }
        k = k_end;
    }
    q->len = 0;
    q->hist_mask = 0;
    q->delta_mask = 0;
}

/*
 * 16-lane single-precision active-lane compaction queue & helpers for exp_fast mode.
 * Packs up to 16 moving lanes across partial-miss blocks into two 8-lane fp32 halves
 * (shf0, shf1), evaluates all 16 lanes in ONE bsim4_avx512_eval_pair16_f32 call,
 * and scatters coalesced fp64 companion/cache updates back to source blocks.
 */
typedef struct __attribute__((aligned(64))) {
    int      len;
    int      src_bi[16];
    uint8_t  src_lane[16];
    uint8_t  is_last[16];
    uint16_t hist_mask;
    uint16_t delta_mask;
    double   vds[16];
    double   vgs[16];
    double   vbs[16];
    double   hb[16];
    double   hg[16];
    double   hd[16];
} B4P(CompactQueue16);

static inline void
B4P(packCompactHalfF32)(
    const B4P(CompactQueue16) * restrict q,
    int off, int nhalf, int has_trap_tunnel,
    const BSIM4Avx512Inst * restrict insts,
    const BSIM4Avx512InstF32 * restrict f32_insts,
    const BSIM4Avx512Dyn * restrict dyn,
    BSIM4Avx512BlockHalfF32 * restrict shf,
    BSIM4Avx512Block * restrict sblk_min,
    BSIM4Avx512Dyn * restrict sdyn)
{
    const BSIM4Avx512InstF32 *rows[8];
    int inst_idx[8];
    for (int k = 0; k < nhalf; k++) {
        int bi = q->src_bi[off + k];
        int ln = (int)q->src_lane[off + k];
        int idx = bi * 8 + ln;
        rows[k] = &f32_insts[idx];
        inst_idx[k] = idx;
        sdyn->stateBase[k] = dyn[bi].stateBase[ln];
    }
    for (int k = nhalf; k < 8; k++) {
        rows[k] = rows[0];
        inst_idx[k] = inst_idx[0];
        sdyn->stateBase[k] = sdyn->stateBase[0];
    }

    __m512i v_mb = _mm512_set_epi64(
        (long long)rows[7]->mask_bits, (long long)rows[6]->mask_bits,
        (long long)rows[5]->mask_bits, (long long)rows[4]->mask_bits,
        (long long)rows[3]->mask_bits, (long long)rows[2]->mask_bits,
        (long long)rows[1]->mask_bits, (long long)rows[0]->mask_bits);
    const __m512i v_one = _mm512_set1_epi64(1LL);
    uint8_t *dst_m = (uint8_t *)&shf->m_ngate_valid;
    for (int mk = 0; mk < B4_NUM_MASKS; mk++) {
        dst_m[mk] = (uint8_t)_mm512_test_epi64_mask(v_mb, v_one);
        v_mb = _mm512_srli_epi64(v_mb, 1);
    }
    shf->has_ud = (_mm512_test_epi64_mask(v_mb, v_one) != 0) ? 1 : 0;
    shf->n_active = (uint8_t)nhalf;
    shf->is_v6 = B4_IS_V6;
    shf->has_trap_tunnel = (uint8_t)has_trap_tunnel;
    sdyn->n_active = (uint8_t)nhalf;
    sdyn->m_has_dint = shf->m_has_dint;
    sdyn->m_has_sint = shf->m_has_sint;
    {
        __mmask8 m_lt = shf->m_xpart_lt05;
        __mmask8 m_gt = shf->m_xpart_gt05;
        if (m_lt == 0xFF) shf->xpart_mode = 0;
        else if (m_gt == 0xFF) shf->xpart_mode = 1;
        else if ((m_lt | m_gt) == 0) shf->xpart_mode = 2;
        else shf->xpart_mode = 3;
    }

    int has_opt_dc = shf->has_ud ||
                     ((shf->m_nf_ne1 | shf->m_cdsc_bd | shf->m_has_a1 | shf->m_lambda |
                       shf->m_pdiblb | shf->m_pditsd | shf->m_vtl) != 0);
    size_t n_params = !has_trap_tunnel ? (has_opt_dc ? B4_NUM_PARAM_NO_TT : B4_NUM_PARAM_FAST)
                    : (shf->m_tt_unmerged ? B4_NUM_PARAM_V8 : B4_NUM_PARAM_TT_MERGED);
    v8f *dst_v = (v8f *)shf;
    const float *p0 = rows[0]->p, *p1 = rows[1]->p, *p2 = rows[2]->p, *p3 = rows[3]->p;
    const float *p4 = rows[4]->p, *p5 = rows[5]->p, *p6 = rows[6]->p, *p7 = rows[7]->p;
    size_t g = 0;
    for (; g + 8 <= n_params; g += 8) {
        b4_transpose_8x8_f32(p0 + g, p1 + g, p2 + g, p3 + g,
                             p4 + g, p5 + g, p6 + g, p7 + g,
                             dst_v + g);
    }
    if (g < n_params) {
        v8f tmp[8];
        b4_transpose_8x8_f32(p0 + g, p1 + g, p2 + g, p3 + g,
                             p4 + g, p5 + g, p6 + g, p7 + g,
                             tmp);
        size_t rem = n_params - g;
        for (size_t i = 0; i < rem; i++)
            dst_v[g + i] = tmp[i];
    }

    sblk_min->n_active = (uint8_t)nhalf;
    sblk_min->type = (v8d)_mm512_cvtps_pd((__m256)shf->type);
    if (!(shf->m_has_dint | shf->m_has_sint)) {
        sblk_min->m          = (v8d)_mm512_cvtps_pd((__m256)shf->m);
        sblk_min->drainCond  = v8_set1(0.0);
        sblk_min->sourceCond = v8_set1(0.0);
    } else {
        const size_t idx_m  = offsetof(BSIM4Avx512Block, m) / sizeof(v8d);
        const size_t idx_dc = offsetof(BSIM4Avx512Block, drainCond) / sizeof(v8d);
        const size_t idx_sc = offsetof(BSIM4Avx512Block, sourceCond) / sizeof(v8d);
        double am[8], adc[8], asc[8];
        for (int k = 0; k < 8; k++) {
            const BSIM4Avx512Inst *in64 = &insts[inst_idx[k]];
            am[k]  = in64->p[idx_m];
            adc[k] = in64->p[idx_dc];
            asc[k] = in64->p[idx_sc];
        }
        sblk_min->m          = v8_load(am);
        sblk_min->drainCond  = v8_load(adc);
        sblk_min->sourceCond = v8_load(asc);
    }
}

static inline void
B4P(scatterCompactHalfDyn)(
    const B4P(CompactQueue16) * restrict q,
    int off, int nhalf,
    const BSIM4Avx512Block * restrict blocks,
    BSIM4Avx512Dyn * restrict dyn,
    const BSIM4Avx512Dyn * restrict sdyn,
    B4P(instance) **InstArray,
    CKTcircuit *ckt,
    double * restrict my_ax,
    double * restrict my_rhs,
    int stamp_mode,
    double ag0, double ag1, double ag2, double ag3,
    int int_mode,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3)
{
    const double (*src1)[8] = (const double (*)[8])&sdyn->von;
    const double (*src2)[8] = (const double (*)[8])&sdyn->hist_b;
    int k = 0;
    while (k < nhalf) {
        int bi = q->src_bi[off + k];
        BSIM4Avx512Dyn *d = &dyn[bi];
        double (*dst1)[8] = (double (*)[8])&d->von;
        double (*dst2)[8] = (double (*)[8])&d->hist_b;
        int k_end = k + 1;
        while (k_end < nhalf && q->src_bi[off + k_end] == bi)
            k_end++;
        int cnt = k_end - k;
        if (stamp_mode == 3) {
            for (int j = k; j < k_end; j++) {
                if (q->delta_mask & (uint16_t)(1u << (off + j)))
                    B4P(stampAvxLaneDelta)(d, (int)q->src_lane[off + j], sdyn, j, my_ax, my_rhs);
            }
        }
        if (cnt == 1) {
            int dl0 = (int)q->src_lane[off + k];
            for (int f = 0; f < B4_DYN_R1_VECS; f++)
                dst1[f][dl0] = src1[f][k];
            for (int f = 0; f < B4_DYN_R2_VECS; f++)
                dst2[f][dl0] = src2[f][k];
        } else if (cnt == 2) {
            int dl0 = (int)q->src_lane[off + k], dl1 = (int)q->src_lane[off + k + 1];
            for (int f = 0; f < B4_DYN_R1_VECS; f++) {
                dst1[f][dl0] = src1[f][k];
                dst1[f][dl1] = src1[f][k + 1];
            }
            for (int f = 0; f < B4_DYN_R2_VECS; f++) {
                dst2[f][dl0] = src2[f][k];
                dst2[f][dl1] = src2[f][k + 1];
            }
        } else {
            for (int f = 0; f < B4_DYN_R1_VECS; f++) {
                for (int j = k; j < k_end; j++)
                    dst1[f][q->src_lane[off + j]] = src1[f][j];
            }
            for (int f = 0; f < B4_DYN_R2_VECS; f++) {
                for (int j = k; j < k_end; j++)
                    dst2[f][q->src_lane[off + j]] = src2[f][j];
            }
        }
        for (int j = k; j < k_end; j++)
            d->f32_mask |= (uint8_t)(1u << q->src_lane[off + j]);
        if (cnt == d->n_active) {
            d->reanchor_cnt = 0;
            d->reanchor_drift = 0.0f;
        }
        d->pending_lanes = (uint8_t)(d->pending_lanes - (uint8_t)cnt);
        if (d->pending_lanes == 0) {
            d->last_time = ckt->CKTtime;
            d->last_ag0 = ag0; d->last_ag1 = ag1; d->last_ag2 = ag2; d->last_ag3 = ag3;
            d->last_gmin = ckt->CKTgmin;
            d->last_int_mode = int_mode;
            d->last_s0 = s0; d->last_s1 = s1; d->last_s2 = s2; d->last_s3 = s3;
            d->last_active_step = ckt->CKTstat->STATaccepted;
            d->phys_valid = 1;
            d->phys_mask = (uint8_t)((1u << d->n_active) - 1u);
            d->stamp_valid = 1;
            if (stamp_mode == 0)
                B4P(stampAvxDyn)(&blocks[bi], d, InstArray, my_ax, my_rhs, stamp_mode);
        }
        k = k_end;
    }
}

static inline void
B4P(flushCompactQueue16)(
    B4P(CompactQueue16) * restrict q,
    int has_trap_tunnel,
    const BSIM4Avx512Block * restrict blocks,
    const BSIM4Avx512Inst * restrict insts,
    const BSIM4Avx512InstF32 * restrict f32_insts,
    BSIM4Avx512Dyn * restrict dyn,
    B4P(instance) **InstArray,
    CKTcircuit *ckt,
    double * restrict my_ax,
    double * restrict my_rhs,
    int stamp_mode,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2, int int_mode,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3)
{
    const int qlen = q->len;
    if (qlen <= 0)
        return;

    BSIM4Avx512BlockHalfF32 shf0, shf1;
    BSIM4Avx512Block sblk0, sblk1;
    BSIM4Avx512Dyn sdyn0, sdyn1;

    int n0 = (qlen <= 8) ? qlen : 8;
    for (int k = n0; k < 8; k++) {
        q->vds[k] = q->vds[0];
        q->vgs[k] = q->vgs[0];
        q->vbs[k] = q->vbs[0];
    }
    B4P(packCompactHalfF32)(q, 0, n0, has_trap_tunnel, insts, f32_insts, dyn,
                            &shf0, &sblk0, &sdyn0);
    uint16_t m0_mask = (uint16_t)((1u << n0) - 1u);
    int reuse0 = ((q->hist_mask & m0_mask) == m0_mask);
    if (reuse0) {
        for (int k = n0; k < 8; k++) {
            q->hb[k] = q->hb[0];
            q->hg[k] = q->hg[0];
            q->hd[k] = q->hd[0];
        }
        sdyn0.hist_b = v8_load(q->hb);
        sdyn0.hist_g = v8_load(q->hg);
        sdyn0.hist_d = v8_load(q->hd);
    }

    if (qlen <= 8) {
        v8d vds0 = v8_load(q->vds), vgs0 = v8_load(q->vgs), vbs0 = v8_load(q->vbs);
        bsim4_avx512_eval_pair16_f32(
            &sblk0, &sblk0, &shf0, &shf0, &sdyn0, &sdyn0,
            vds0, vgs0, vbs0, vds0, vgs0, vbs0,
            ckt->CKTgmin, reuse0, reuse0,
            ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2, s0, s1, s2, s3);
        B4P(scatterCompactHalfDyn)(q, 0, n0, blocks, dyn, &sdyn0, InstArray, ckt,
                                   my_ax, my_rhs, stamp_mode, ag0, ag1, ag2, ag3,
                                   int_mode, s0, s1, s2, s3);
    } else {
        int n1 = qlen - 8;
        for (int k = 8 + n1; k < 16; k++) {
            q->vds[k] = q->vds[8];
            q->vgs[k] = q->vgs[8];
            q->vbs[k] = q->vbs[8];
        }
        B4P(packCompactHalfF32)(q, 8, n1, has_trap_tunnel, insts, f32_insts, dyn,
                                &shf1, &sblk1, &sdyn1);
        uint16_t m1_mask = (uint16_t)(((1u << n1) - 1u) << 8);
        int reuse1 = ((q->hist_mask & m1_mask) == m1_mask);
        if (reuse1) {
            for (int k = 8 + n1; k < 16; k++) {
                q->hb[k] = q->hb[8];
                q->hg[k] = q->hg[8];
                q->hd[k] = q->hd[8];
            }
            sdyn1.hist_b = v8_load(q->hb + 8);
            sdyn1.hist_g = v8_load(q->hg + 8);
            sdyn1.hist_d = v8_load(q->hd + 8);
        }

        bsim4_avx512_eval_pair16_f32(
            &sblk0, &sblk1, &shf0, &shf1, &sdyn0, &sdyn1,
            v8_load(q->vds),     v8_load(q->vgs),     v8_load(q->vbs),
            v8_load(q->vds + 8), v8_load(q->vgs + 8), v8_load(q->vbs + 8),
            ckt->CKTgmin, reuse0, reuse1,
            ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2, s0, s1, s2, s3);

        B4P(scatterCompactHalfDyn)(q, 0, 8, blocks, dyn, &sdyn0, InstArray, ckt,
                                   my_ax, my_rhs, stamp_mode, ag0, ag1, ag2, ag3,
                                   int_mode, s0, s1, s2, s3);
        B4P(scatterCompactHalfDyn)(q, 8, n1, blocks, dyn, &sdyn1, InstArray, ckt,
                                   my_ax, my_rhs, stamp_mode, ag0, ag1, ag2, ag3,
                                   int_mode, s0, s1, s2, s3);
    }

    q->len = 0;
    q->hist_mask = 0;
    q->delta_mask = 0;
}

#ifdef KLU
static inline int
B4P(collectUniqueNodes)(const BSIM4Avx512Block * restrict blk,
                        const BSIM4Avx512Dyn * restrict d,
                        B4P(instance) * const *InstArray, int N, int out[48])
{
    int nu = 0;
    int nact = d->n_active;
    for (int lane = 0; lane < nact; lane++) {
        int nd[6] = {
            d->dNodePrime[lane], d->gNodePrime[lane],
            d->sNodePrime[lane], d->bNodePrime[lane], 0, 0
        };
        int n_cand = 4;
        if (blk && InstArray) {
            const B4P(instance) *h = InstArray[blk->instIdx[lane]];
            if (h->B4P(dNode) != d->dNodePrime[lane]) nd[n_cand++] = h->B4P(dNode);
            if (h->B4P(sNode) != d->sNodePrime[lane]) nd[n_cand++] = h->B4P(sNode);
        }
        for (int t = 0; t < n_cand; t++) {
            int u = nd[t];
            if (u <= 0 || u >= N) continue;
            int dup = 0;
            for (int k = 0; k < nu; k++) {
                if (out[k] == u) { dup = 1; break; }
            }
            if (!dup) out[nu++] = u;
        }
    }
    return nu;
}

static inline void
B4P(stampFrozenDelta)(
    const BSIM4Avx512Block * restrict blk,
    const BSIM4Avx512Dyn * restrict d,
    KLUmatrix *km,
    double ag0,
    double sign)
{
    int nact = d->n_active;
    int inz = (int)km->KLUmatrixNZ;
    double * restrict ldc  = km->KLUmatrixAxLatentDC;
    double * restrict lcap = km->KLUmatrixAxLatentCap;
    double * restrict rdc  = km->KLUmatrixRhsLatentDC;
    double * restrict rcap = km->KLUmatrixRhsLatentCap;
    int upd_rcb = (km->KLUmatrixResCapValid && km->KLUmatrixResCapHasLatent &&
                   km->KLUmatrixResCapAg0 == ag0 && km->KLUmatrixAxResCapBase != NULL);
    if (!upd_rcb)
        km->KLUmatrixResCapValid = 0;
    double * restrict rcb = upd_rcb ? km->KLUmatrixAxResCapBase : NULL;

    v8d vs = v8_set1(sign);
    v8d vm = blk->m * vs;
    v8d mtype = vm * blk->type;

    v8d u_ceqqg = d->q_lin_g * mtype;
    v8d u_ceqqd = d->q_lin_d * mtype;
    v8d u_ceqqb = d->q_lin_b * mtype;

    double drhsd[8], drhsb[8], drhss[8];
    double crhsd[8], crhsg[8], crhsb[8], crhss[8];
    v8_store(drhsd, d->mdc_rhsd * vs);
    v8_store(drhsb, d->mdc_rhsb * vs);
    v8_store(drhss, d->mdc_rhss * vs);
    v8_store(crhsd, -u_ceqqd);
    v8_store(crhsg, -u_ceqqg);
    v8_store(crhsb, -u_ceqqb);
    v8_store(crhss, u_ceqqg + u_ceqqb + u_ceqqd);

    double c34[8], c35[8], c36[8], c37[8];
    double c44[8], c46[8], c47[8], c48[8];
    double c51[8], c52[8], c53[8], c55[8];
    double c58[8], c59[8], c60[8], c61[8];
    v8d vc34 = d->Cggb * vm, vc35 = d->Cgdb * vm, vc36 = d->Cgsb * vm;
    v8_store(c34, vc34); v8_store(c35, vc35); v8_store(c36, vc36);
    v8_store(c37, -(vc34 + vc35 + vc36));
    v8d vc44 = d->Cddb * vm, vc46 = d->Cdgb * vm, vc47 = d->Cdsb * vm;
    v8_store(c44, vc44); v8_store(c46, vc46); v8_store(c47, vc47);
    v8_store(c48, -(vc46 + vc44 + vc47));
    v8d vc51 = d->Csdb * vm, vc52 = d->Csgb * vm, vc53 = d->Cssb * vm;
    v8_store(c51, vc51); v8_store(c52, vc52); v8_store(c53, vc53);
    v8_store(c55, -(vc52 + vc51 + vc53));
    v8d vc58 = d->Cbdb * vm, vc59 = d->Cbgb * vm, vc60 = d->Cbsb * vm;
    v8_store(c58, vc58); v8_store(c59, vc59); v8_store(c60, vc60);
    v8_store(c61, -(vc59 + vc58 + vc60));

    double d44[8], d46[8], d47[8], d48[8];
    double d51[8], d52[8], d53[8], d55[8];
    double d58[8], d59[8], d60[8], d61[8];
    v8_store(d44,  d->mdc44 * vs); v8_store(d46,  d->mdc46 * vs);
    v8_store(d47, -d->mdc47 * vs); v8_store(d48, -d->mdc48 * vs);
    v8_store(d51, -d->mdc51 * vs); v8_store(d52,  d->mdc52 * vs);
    v8_store(d53,  d->mdc53 * vs); v8_store(d55, -d->mdc55 * vs);
    v8_store(d58,  d->mdc58 * vs); v8_store(d59,  d->mdc59 * vs);
    v8_store(d60,  d->mdc60 * vs); v8_store(d61,  d->mdc61 * vs);

#define B4_LAT_ADD_CAP(o, cv) do { \
    int _o = (o); \
    if (_o < inz) { \
        lcap[_o] += (cv); \
        if (upd_rcb) rcb[_o] += ag0 * (cv); \
    } \
} while (0)

#define B4_LAT_ADD_BOTH(o, dv, cv) do { \
    int _o = (o); \
    if (_o < inz) { \
        ldc[_o]  += (dv); \
        lcap[_o] += (cv); \
        if (upd_rcb) rcb[_o] += (dv) + ag0 * (cv); \
    } \
} while (0)

    for (int lane = 0; lane < nact; lane++) {
        const int *off = d->kluOff16[lane];
        int dn = d->dNodePrime[lane];
        int gn = d->gNodePrime[lane];
        int sn = d->sNodePrime[lane];
        int bn = d->bNodePrime[lane];
        if (dn) { rdc[dn] += drhsd[lane]; rcap[dn] += crhsd[lane]; }
        if (gn) { rcap[gn] += crhsg[lane]; }
        if (bn) { rdc[bn] += drhsb[lane]; rcap[bn] += crhsb[lane]; }
        if (sn) { rdc[sn] += drhss[lane]; rcap[sn] += crhss[lane]; }

        B4_LAT_ADD_CAP(off[0], c34[lane]);
        B4_LAT_ADD_CAP(off[1], c35[lane]);
        B4_LAT_ADD_BOTH(off[4], d44[lane], c44[lane]);
        B4_LAT_ADD_BOTH(off[5], d46[lane], c46[lane]);
        if (sn != 0 && bn != 0) {
            B4_LAT_ADD_CAP(off[2], c36[lane]);
            B4_LAT_ADD_CAP(off[3], c37[lane]);
            B4_LAT_ADD_BOTH(off[6],  d47[lane], c47[lane]);
            B4_LAT_ADD_BOTH(off[7],  d48[lane], c48[lane]);
            B4_LAT_ADD_BOTH(off[8],  d51[lane], c51[lane]);
            B4_LAT_ADD_BOTH(off[9],  d52[lane], c52[lane]);
            B4_LAT_ADD_BOTH(off[10], d53[lane], c53[lane]);
            B4_LAT_ADD_BOTH(off[11], d55[lane], c55[lane]);
            B4_LAT_ADD_BOTH(off[12], d58[lane], c58[lane]);
            B4_LAT_ADD_BOTH(off[13], d59[lane], c59[lane]);
            B4_LAT_ADD_BOTH(off[14], d60[lane], c60[lane]);
            B4_LAT_ADD_BOTH(off[15], d61[lane], c61[lane]);
        } else if (sn != 0) {
            B4_LAT_ADD_CAP(off[2], c36[lane]);
            B4_LAT_ADD_BOTH(off[6],  d47[lane], c47[lane]);
            B4_LAT_ADD_BOTH(off[8],  d51[lane], c51[lane]);
            B4_LAT_ADD_BOTH(off[9],  d52[lane], c52[lane]);
            B4_LAT_ADD_BOTH(off[10], d53[lane], c53[lane]);
        } else if (bn != 0) {
            B4_LAT_ADD_CAP(off[3], c37[lane]);
            B4_LAT_ADD_BOTH(off[7],  d48[lane], c48[lane]);
            B4_LAT_ADD_BOTH(off[12], d58[lane], c58[lane]);
            B4_LAT_ADD_BOTH(off[13], d59[lane], c59[lane]);
            B4_LAT_ADD_BOTH(off[15], d61[lane], c61[lane]);
        }
    }
    if (d->m_has_dint) {
        double mgd_arr[8];
        v8_store(mgd_arr, blk->mgd * vs);
        for (int lane = 0; lane < nact; lane++) {
            if (d->m_has_dint & (1u << lane)) {
                const int *off = blk->kluOff[lane];
                double mgd = mgd_arr[lane];
                if (off[16] < inz) { ldc[off[16]] -= mgd; if (upd_rcb) rcb[off[16]] -= mgd; }
                if (off[17] < inz) { ldc[off[17]] -= mgd; if (upd_rcb) rcb[off[17]] -= mgd; }
                if (off[18] < inz) { ldc[off[18]] += mgd; if (upd_rcb) rcb[off[18]] += mgd; }
            }
        }
    }
    if (d->m_has_sint) {
        double mgs_arr[8];
        v8_store(mgs_arr, blk->mgs * vs);
        for (int lane = 0; lane < nact; lane++) {
            if (d->m_has_sint & (1u << lane)) {
                const int *off = blk->kluOff[lane];
                double mgs = mgs_arr[lane];
                if (off[19] < inz) { ldc[off[19]] -= mgs; if (upd_rcb) rcb[off[19]] -= mgs; }
                if (off[20] < inz) { ldc[off[20]] -= mgs; if (upd_rcb) rcb[off[20]] -= mgs; }
                if (off[21] < inz) { ldc[off[21]] += mgs; if (upd_rcb) rcb[off[21]] += mgs; }
            }
        }
    }
#undef B4_LAT_ADD_CAP
#undef B4_LAT_ADD_BOTH
    km->KLUmatrixLatentOps++;
}

static inline void
B4P(syncFrozenStateOnWake)(const BSIM4Avx512Dyn * restrict d, CKTcircuit *ckt, int sync_s0)
{
    double *s0 = ckt->CKTstate0;
    double *s1 = ckt->CKTstate1;
    double *s2 = ckt->CKTstate2;
    double *s3 = ckt->CKTstates[3];
    double *s4 = ckt->CKTstates[4];
    const double *pvds = (const double *)&d->last_vds;
    const double *pvgs = (const double *)&d->last_vgs;
    const double *pvbs = (const double *)&d->last_vbs;
    const double *pqb  = (const double *)&d->qb_st;
    const double *pqg  = (const double *)&d->qg_st;
    const double *pqd  = (const double *)&d->qd_st;
    int nact = d->n_active;
    for (int lane = 0; lane < nact; lane++) {
        int st = d->stateBase[lane];
        double vds = pvds[lane], vgs = pvgs[lane], vbs = pvbs[lane], vbd = vbs - vds;
        double qb  = pqb[lane],  qg  = pqg[lane],  qd  = pqd[lane];
        if (s1) {
            s1[st + 0]  = vbd; s1[st + 1]  = vbs; s1[st + 2]  = vgs; s1[st + 3]  = vds;
            s1[st + 11] = qb;  s1[st + 12] = 0.0;
            s1[st + 13] = qg;  s1[st + 14] = 0.0;
            s1[st + 15] = qd;  s1[st + 16] = 0.0;
        }
        if (s2) {
            s2[st + 0]  = vbd; s2[st + 1]  = vbs; s2[st + 2]  = vgs; s2[st + 3]  = vds;
            s2[st + 11] = qb;  s2[st + 12] = 0.0;
            s2[st + 13] = qg;  s2[st + 14] = 0.0;
            s2[st + 15] = qd;  s2[st + 16] = 0.0;
        }
        if (s3) {
            s3[st + 11] = qb; s3[st + 13] = qg; s3[st + 15] = qd;
        }
        if (s4) {
            s4[st + 11] = qb; s4[st + 13] = qg; s4[st + 15] = qd;
        }
        if (sync_s0 && s0) {
            s0[st + 0]  = vbd; s0[st + 1]  = vbs; s0[st + 2]  = vgs; s0[st + 3]  = vds;
            s0[st + 11] = qb;  s0[st + 12] = 0.0;
            s0[st + 13] = qg;  s0[st + 14] = 0.0;
            s0[st + 15] = qd;  s0[st + 16] = 0.0;
        }
    }
}

static inline void
B4P(clearStaleReanchorOnWake)(BSIM4Avx512Dyn * restrict d, double vtol_b)
{
    if (d->reanchor_cnt >= 4 || (double)d->reanchor_drift > 2.5 * vtol_b) {
        d->phys_valid = 0;
        d->phys_mask = 0;
        d->reanchor_cnt = 0;
        d->reanchor_drift = 0.0f;
    }
}

static void
B4P(latentUnfreezeAll)(B4P(model) *head, CKTcircuit *ckt, KLUmatrix *km)
{
    BSIM4AvxLatentState *lat = (BSIM4AvxLatentState *)head->B4P(AvxLatent);
    if (!lat || lat->nFrozen == 0)
        return;
    const BSIM4Avx512Block *blocks = (const BSIM4Avx512Block *)head->B4P(AvxBlocks);
    BSIM4Avx512Dyn *dyn = (BSIM4Avx512Dyn *)head->B4P(AvxDyn);
    B4P(instance) **InstArray = head->B4P(InstanceArray);
    int nBlocks = lat->nBlocks;
    int sync_s0 = ((ckt->CKTmode & MODETRAN) && !(ckt->CKTmode & MODEINITPRED));
    double ag0 = ckt->CKTag[0];
    double vtol_ana = B4P(mrLatentVtol)(ckt, 0);
    double vtol_dig = B4P(mrLatentVtol)(ckt, 1);
    int all_mine = (km && km->KLUmatrixLatentCount == lat->nFrozen);

    for (int bi = 0; bi < nBlocks; bi++) {
        if (dyn[bi].latent_frozen) {
            if (!all_mine && km && km->KLUmatrixAxLatentDC)
                B4P(stampFrozenDelta)(&blocks[bi], &dyn[bi], km, ag0, -1.0);
            if (ckt->CKTmode & MODETRAN)
                B4P(syncFrozenStateOnWake)(&dyn[bi], ckt, sync_s0);
            B4P(clearStaleReanchorOnWake)(&dyn[bi], (B4_CKT_EXP_FAST(ckt) && dyn[bi].is_digital_blk) ? vtol_dig : vtol_ana);
            dyn[bi].latent_frozen = 0;
            dyn[bi].latent_streak = 0;
            dyn[bi].stamp_valid = 0;
            dyn[bi].last_time = -1.0;
            dyn[bi].last_active_step = ckt->CKTstat->STATaccepted;
        }
        lat->activeList[bi] = bi;
        lat->activePos[bi] = bi;
    }
    if (km) {
        km->KLUmatrixStep0Valid = 0;
        km->KLUmatrixLatentCount -= lat->nFrozen;
        if (km->KLUmatrixLatentCount <= 0) {
            km->KLUmatrixLatentCount = 0;
            km->KLUmatrixLatentOps = 0;
            km->KLUmatrixResCapValid = 0;
            if (km->KLUmatrixAxLatentDC)
                memset(km->KLUmatrixAxLatentDC, 0, ((size_t)km->KLUmatrixNZ + 1) * sizeof(double));
            if (km->KLUmatrixAxLatentCap)
                memset(km->KLUmatrixAxLatentCap, 0, ((size_t)km->KLUmatrixNZ + 1) * sizeof(double));
            if (km->KLUmatrixRhsLatentDC && km->KLUmatrixRhsLatentLen > 0)
                memset(km->KLUmatrixRhsLatentDC, 0, (size_t)km->KLUmatrixRhsLatentLen * sizeof(double));
            if (km->KLUmatrixRhsLatentCap && km->KLUmatrixRhsLatentLen > 0)
                memset(km->KLUmatrixRhsLatentCap, 0, (size_t)km->KLUmatrixRhsLatentLen * sizeof(double));
        }
    }
    memset(lat->nodeFrozenCnt, 0, (size_t)(lat->nNodes + 1) * sizeof(int));
    if (lat->wakeTol) {
        for (int i = 0; i <= lat->nNodes + 8; i++)
            lat->wakeTol[i] = 1.0e30;
    }
    lat->nActive = nBlocks;
    lat->nFrozen = 0;
}

static int
B4P(ensureLatentBuffers)(KLUmatrix *km, int rhs_len)
{
    int nz = (int)km->KLUmatrixNZ;
    if (!km->KLUmatrixAxLatentDC) {
        if (posix_memalign((void **)&km->KLUmatrixAxLatentDC, 128, ((size_t)nz + 1) * sizeof(double)) != 0)
            km->KLUmatrixAxLatentDC = NULL;
        else
            memset(km->KLUmatrixAxLatentDC, 0, ((size_t)nz + 1) * sizeof(double));
    }
    if (!km->KLUmatrixAxLatentCap) {
        if (posix_memalign((void **)&km->KLUmatrixAxLatentCap, 128, ((size_t)nz + 1) * sizeof(double)) != 0)
            km->KLUmatrixAxLatentCap = NULL;
        else
            memset(km->KLUmatrixAxLatentCap, 0, ((size_t)nz + 1) * sizeof(double));
    }
    if (km->KLUmatrixRhsLatentLen < rhs_len || !km->KLUmatrixRhsLatentDC || !km->KLUmatrixRhsLatentCap) {
        free(km->KLUmatrixRhsLatentDC);
        free(km->KLUmatrixRhsLatentCap);
        km->KLUmatrixRhsLatentDC = NULL;
        km->KLUmatrixRhsLatentCap = NULL;
        km->KLUmatrixRhsLatentLen = 0;
        if (posix_memalign((void **)&km->KLUmatrixRhsLatentDC, 128, (size_t)rhs_len * sizeof(double)) == 0 &&
            posix_memalign((void **)&km->KLUmatrixRhsLatentCap, 128, (size_t)rhs_len * sizeof(double)) == 0)
        {
            memset(km->KLUmatrixRhsLatentDC, 0, (size_t)rhs_len * sizeof(double));
            memset(km->KLUmatrixRhsLatentCap, 0, (size_t)rhs_len * sizeof(double));
            km->KLUmatrixRhsLatentLen = rhs_len;
        }
    }
    return (km->KLUmatrixAxLatentDC && km->KLUmatrixAxLatentCap &&
            km->KLUmatrixRhsLatentDC && km->KLUmatrixRhsLatentCap);
}

static BSIM4AvxLatentState *
B4P(ensureLatentState)(B4P(model) *head, CKTcircuit *ckt)
{
    int nBlocks = head->B4P(AvxBlockCount);
    int N = ckt->CKTmaxEqNum;
    BSIM4AvxLatentState *lat = (BSIM4AvxLatentState *)head->B4P(AvxLatent);
    if (lat && lat->nBlocks == nBlocks && lat->nNodes == N)
        return lat;

    if (lat)
        lat->lutSet = NULL; /* owned by blocks[0].lutSet until final free */
    B4P(freeAvxLatent)(lat);
    head->B4P(AvxLatent) = NULL;
    if (nBlocks <= 4 || N <= 1)
        return NULL;

    lat = (BSIM4AvxLatentState *)calloc(1, sizeof(BSIM4AvxLatentState));
    if (!lat) return NULL;
    lat->nBlocks = nBlocks;
    lat->nNodes = N;
    lat->nActive = nBlocks;
    lat->nFrozen = 0;
    lat->lastAccepted = -1;
    lat->lastGmin = ckt->CKTgmin;
    if (head->B4P(AvxBlocks))
        lat->lutSet = ((BSIM4Avx512Block *)head->B4P(AvxBlocks))[0].lutSet;

    lat->activeList    = (int *)malloc((size_t)nBlocks * sizeof(int));
    lat->activePos     = (int *)malloc((size_t)nBlocks * sizeof(int));
    lat->nodeBlkPtr    = (int *)calloc((size_t)(N + 2), sizeof(int));
    lat->vSnap         = (double *)calloc((size_t)(N + 9), sizeof(double));
    lat->nodeFrozenCnt = (int *)calloc((size_t)(N + 1), sizeof(int));
    lat->cfFastList    = (int *)malloc((size_t)nBlocks * sizeof(int));
    lat->cfIsFastBlk   = (unsigned char *)calloc((size_t)nBlocks, sizeof(unsigned char));
    lat->isAnalogNode  = (unsigned char *)calloc((size_t)(N + 1), sizeof(unsigned char));
    lat->wakeTol       = (double *)malloc((size_t)(N + 9) * sizeof(double));
    lat->lastWakeAna   = -1.0;
    lat->lastWakeDig   = -1.0;
    if (lat->wakeTol) {
        for (int i = 0; i <= N + 8; i++)
            lat->wakeTol[i] = 1.0e30;
    }

    const BSIM4Avx512Block *blocks = (const BSIM4Avx512Block *)head->B4P(AvxBlocks);
    const BSIM4Avx512Dyn *dyn = (const BSIM4Avx512Dyn *)head->B4P(AvxDyn);
    B4P(instance) **InstArray = head->B4P(InstanceArray);
    int uniq[48];
    for (int bi = 0; bi < nBlocks; bi++) {
        lat->activeList[bi] = bi;
        lat->activePos[bi] = bi;
        int nu = B4P(collectUniqueNodes)(blocks ? &blocks[bi] : NULL, &dyn[bi], InstArray, N, uniq);
        int is_ana = !dyn[bi].is_digital_blk;
        for (int k = 0; k < nu; k++) {
            lat->nodeBlkPtr[uniq[k] + 1]++;
            if (is_ana)
                lat->isAnalogNode[uniq[k]] = 1;
        }
    }
    for (int i = 1; i <= N; i++)
        lat->nodeBlkPtr[i] += lat->nodeBlkPtr[i - 1];
    int total = lat->nodeBlkPtr[N];
    lat->nodeBlkIdx = (int *)malloc((size_t)(total > 0 ? total : 1) * sizeof(int));
    int *cur = (int *)malloc((size_t)(N + 1) * sizeof(int));
    memcpy(cur, lat->nodeBlkPtr, (size_t)(N + 1) * sizeof(int));
    for (int bi = 0; bi < nBlocks; bi++) {
        int nu = B4P(collectUniqueNodes)(blocks ? &blocks[bi] : NULL, &dyn[bi], InstArray, N, uniq);
        for (int k = 0; k < nu; k++)
            lat->nodeBlkIdx[cur[uniq[k]]++] = bi;
    }
    free(cur);

    head->B4P(AvxLatent) = lat;
    return lat;
}

static void
B4P(latentSync)(B4P(model) *head, CKTcircuit *ckt, KLUmatrix *km)
{
    int lat_en = B4P(mrLatentEnabled)();
    int cf_active = B4_CKT_MR_SUB_ACTIVE(ckt);
    BSIM4AvxLatentState *lat_cur = (BSIM4AvxLatentState *)head->B4P(AvxLatent);

    /* Restore slow unfrozen BSIM4 blocks' states when returning from a compound-fast micro-burst */
    int cf_just_synced = 0;
    if (!cf_active && lat_cur && lat_cur->cfNeedsSync) {
        BSIM4Avx512Dyn *dyn = (BSIM4Avx512Dyn *)head->B4P(AvxDyn);
        int nBlocks = lat_cur->nBlocks;
        int sync_s0 = ((ckt->CKTmode & MODETRAN) && !(ckt->CKTmode & MODEINITPRED));
        int was_periodic = (lat_cur->cfNeedsSync == 2);
        int acc_wake = ckt->CKTstat->STATaccepted;
        double cf_vtol_ana = B4P(mrLatentVtol)(ckt, 0);
        double cf_vtol_dig = B4P(mrLatentVtol)(ckt, 1);
        if (was_periodic) {
#if NGSPICE_OPT_GENERAL
            const double * restrict v1 = (ckt->CKTmrVprev1 != NULL) ? ckt->CKTmrVprev1 : ckt->CKTrhsOld;
            const double * restrict v2 = (ckt->CKTmrVprev2 != NULL) ? ckt->CKTmrVprev2 : v1;
#else
            const double * restrict v1 = ckt->CKTrhsOld;
            const double * restrict v2 = ckt->CKTrhsOld;
#endif
            double *s0 = ckt->CKTstate0;
            double *s1 = ckt->CKTstate1;
            double *s2 = ckt->CKTstate2;
            int is_tran = ((ckt->CKTmode & MODETRAN) != 0);
#ifdef USE_OMP
            #pragma omp parallel for schedule(static) if(nBlocks >= 4096 && !omp_in_parallel())
#endif
            for (int bi = 0; bi < nBlocks; bi++) {
                if (!lat_cur->cfIsFastBlk[bi] && !dyn[bi].latent_frozen) {
                    BSIM4Avx512Dyn *d = &dyn[bi];
                    int nact = d->n_active;
                    __mmask8 active_mask = (__mmask8)((1u << nact) - 1u);
                    v8d vds1, vgs1, vbs1;
                    B4P(gatherRawVoltages)(d, v1, &vds1, &vgs1, &vbs1);
                    int near_pre = 0;
                    if (d->phys_valid) {
                        v8d dv = v8_max(v8_abs(vds1 - d->base_vds),
                                 v8_max(v8_abs(vgs1 - d->base_vgs), v8_abs(vbs1 - d->base_vbs)));
                        if ((v8_le(dv, v8_set1(1.0e-3)) & active_mask) == active_mask)
                            near_pre = 1;
                    }
                    if (near_pre) {
                        if (is_tran)
                            B4P(syncFrozenStateOnWake)(d, ckt, sync_s0);
                        B4P(clearStaleReanchorOnWake)(d, (B4_CKT_EXP_FAST(ckt) && d->is_digital_blk) ? cf_vtol_dig : cf_vtol_ana);
                        d->last_time = -1.0;
                    } else {
                        if (is_tran) {
                            double a_vds1[8], a_vgs1[8], a_vbs1[8];
                            double a_vds2[8], a_vgs2[8], a_vbs2[8];
                            v8_store(a_vds1, vds1); v8_store(a_vgs1, vgs1); v8_store(a_vbs1, vbs1);
                            if (s2) {
                                v8d vds2, vgs2, vbs2;
                                B4P(gatherRawVoltages)(d, v2, &vds2, &vgs2, &vbs2);
                                v8_store(a_vds2, vds2); v8_store(a_vgs2, vgs2); v8_store(a_vbs2, vbs2);
                            }
                            for (int lane = 0; lane < nact; lane++) {
                                int st = d->stateBase[lane];
                                double vbd1 = a_vbs1[lane] - a_vds1[lane];
                                if (s1) {
                                    s1[st + 0] = vbd1;         s1[st + 1] = a_vbs1[lane];
                                    s1[st + 2] = a_vgs1[lane]; s1[st + 3] = a_vds1[lane];
                                }
                                if (s2) {
                                    s2[st + 0] = a_vbs2[lane] - a_vds2[lane];
                                    s2[st + 1] = a_vbs2[lane];
                                    s2[st + 2] = a_vgs2[lane];
                                    s2[st + 3] = a_vds2[lane];
                                }
                                if (sync_s0 && s0) {
                                    s0[st + 0] = vbd1;         s0[st + 1] = a_vbs1[lane];
                                    s0[st + 2] = a_vgs1[lane]; s0[st + 3] = a_vds1[lane];
                                }
                            }
                        }
                        d->phys_valid = 0;
                        d->phys_mask = 0;
                        d->stamp_valid = 0;
                        d->f32_mask = 0;
                        d->reanchor_cnt = 0;
                        d->reanchor_drift = 0.0f;
                        d->last_active_step = acc_wake;
                        d->last_time = is_tran ? -2.0 : -1.0;
                    }
                }
            }
        } else {
#ifdef USE_OMP
            #pragma omp parallel for schedule(static) if(nBlocks >= 4096 && !omp_in_parallel())
#endif
            for (int bi = 0; bi < nBlocks; bi++) {
                if (!lat_cur->cfIsFastBlk[bi] && !dyn[bi].latent_frozen && dyn[bi].phys_valid) {
                    if (ckt->CKTmode & MODETRAN)
                        B4P(syncFrozenStateOnWake)(&dyn[bi], ckt, sync_s0);
                    B4P(clearStaleReanchorOnWake)(&dyn[bi], (B4_CKT_EXP_FAST(ckt) && dyn[bi].is_digital_blk) ? cf_vtol_dig : cf_vtol_ana);
                    dyn[bi].last_time = -1.0;
                }
            }
        }
        lat_cur->cfNeedsSync = 0;
        cf_just_synced = 1;
    }

    if (!lat_en && !cf_active)
        return;
    if (B4_CKT_EXP_FAST(ckt) != 0 && !cf_active && !(ckt->CKTmode & MODEUIC) &&
        ckt->CKTmaxStep >= 5.0e-9 && ckt->CKTmaxStep <= 50.0e-9 && ckt->CKTreltol <= 3.0e-3 &&
        getenv("NGSPICE_MR_LATENT") == NULL)
    {
        /* Switched-capacitor periodic sampling: Step0Delta already skips intra-step stationary
         * blocks in 0 writes without cross-step freeze/wake LatentDC/Cap restamp thrashing! */
        return;
    }

    int nBlocks = head->B4P(AvxBlockCount);
    int nFb = head->B4P(AvxFallbackCount);
    int nthreads = 1;
#ifdef USE_OMP
    nthreads = omp_get_max_threads();
#endif
    int eligible = (head->B4P(AvxBuilt) && head->B4P(AvxDynValid) &&
                    B4P(isAvxEligibleTran)(ckt) && !B4P(AvxNeedAosSync) &&
                    nBlocks > 4 && nFb == 0 &&
                    ckt->CKTtime > 0.0 && ckt->CKTsenInfo == NULL);
    if (!eligible) {
        if (lat_en)
            B4P(latentUnfreezeAll)(head, ckt, km);
        return;
    }

    BSIM4AvxLatentState *lat = B4P(ensureLatentState)(head, ckt);
    if (!lat) return;

    const BSIM4Avx512Block *blocks = (const BSIM4Avx512Block *)head->B4P(AvxBlocks);
    BSIM4Avx512Dyn *dyn = (BSIM4Avx512Dyn *)head->B4P(AvxDyn);
    B4P(instance) **InstArray = head->B4P(InstanceArray);
    int N = lat->nNodes;
    int acc = ckt->CKTstat->STATaccepted;
    double ag0 = ckt->CKTag[0];

    if (lat_en) {
        int rhs_len = (int)km->KLUmatrixNrhs + 1;
        if (rhs_len < ckt->CKTmaxEqNum + 1) rhs_len = ckt->CKTmaxEqNum + 1;
        if (!B4P(ensureLatentBuffers)(km, rhs_len))
            goto build_cf_list;

        double vtol_ana = B4P(mrLatentVtol)(ckt, 0);
        double vtol_dig = B4P(mrLatentVtol)(ckt, 1);
        if (vtol_ana < 0.0) {
            B4P(latentUnfreezeAll)(head, ckt, km);
            goto build_cf_list;
        }

        long long max_lat_ops = (long long)nBlocks * 4LL;
        if (max_lat_ops < 65536LL) max_lat_ops = 65536LL;
        if (ckt->CKTgmin != lat->lastGmin || km->KLUmatrixLatentOps > max_lat_ops || acc < lat->lastAccepted) {
            if (lat->nFrozen > 0)
                lat->statResets++;
            B4P(latentUnfreezeAll)(head, ckt, km);
            lat->lastGmin = ckt->CKTgmin;
            lat->lastAccepted = acc;
            lat->cfEpoch = 0;
        }

        const double * restrict rhsOld = ckt->CKTrhsOld;
        int is_pred = ((ckt->CKTmode & MODEINITPRED) != 0);
        double half_wake_ana = 0.5 * vtol_ana;
        double half_wake_dig = 0.5 * vtol_dig;
        if (lat->wakeTol && (half_wake_ana != lat->lastWakeAna || half_wake_dig != lat->lastWakeDig)) {
            if (lat->nFrozen > 0) {
                for (int u = 1; u < N; u++) {
                    lat->wakeTol[u] = (lat->nodeFrozenCnt[u] > 0)
                        ? (lat->isAnalogNode[u] ? half_wake_ana : half_wake_dig)
                        : 1.0e30;
                }
            }
            lat->lastWakeAna = half_wake_ana;
            lat->lastWakeDig = half_wake_dig;
        }

        /* 1. Exact node-based wake-up pass (8-wide AVX-512 wakeTol scan on full steps; fast nodes on micro-steps!) */
        if (lat->nFrozen > 0) {
            const unsigned char * restrict is_ana_node = lat->isAnalogNode;
            const int * restrict fcnt = lat->nodeFrozenCnt;
            double * restrict vsnap = lat->vSnap;
            double * restrict wtol = lat->wakeTol;
            const int * restrict nbptr = lat->nodeBlkPtr;
            const int * restrict nbidx = lat->nodeBlkIdx;
            int uniq[48];
            int woke_any = 0;

            /* Keep O(nF + n_osc) sub_only scan even during CKTperLatActive using per_osc_list! */
            const int *per_osc = NULL;
            int n_per_osc = 0;
            int osc_ok = B4P(getPerOscList)(ckt, &per_osc, &n_per_osc);
            int sub_only = (cf_active && osc_ok &&
                            B4_CKT_MR_FAST_NODES(ckt) && B4_CKT_MR_SUB_NFAST(ckt) > 0);
            if (!sub_only && wtol != NULL) {
                const __m512i v_abs_mask = _mm512_set1_epi64(0x7FFFFFFFFFFFFFFFLL);
                int u = 1;
                for (; u + 8 <= N; u += 8) {
                    __m512d vn = _mm512_loadu_pd(rhsOld + u);
                    __m512d vs = _mm512_loadu_pd(vsnap + u);
                    __m512d wt = _mm512_loadu_pd(wtol + u);
                    __m512d dv = (__m512d)_mm512_and_epi64(_mm512_castpd_si512(_mm512_sub_pd(vn, vs)), v_abs_mask);
                    __mmask8 mw = _mm512_cmp_pd_mask(dv, wt, _CMP_GT_OQ);
                    if (__builtin_expect(mw != 0, 0)) {
                        unsigned int m = (unsigned int)mw;
                        while (m) {
                            int lane = __builtin_ctz(m);
                            m &= m - 1u;
                            int node = u + lane;
                            if (fcnt[node] == 0) continue;
                            vsnap[node] = rhsOld[node];
                            int p0 = nbptr[node], p1 = nbptr[node + 1];
                            for (int p = p0; p < p1; p++) {
                                int bi = nbidx[p];
                                BSIM4Avx512Dyn *d = &dyn[bi];
                                if (!d->latent_frozen) continue;
                                B4P(stampFrozenDelta)(&blocks[bi], d, km, ag0, -1.0);
                                int nu = B4P(collectUniqueNodes)(&blocks[bi], d, InstArray, N, uniq);
                                for (int k = 0; k < nu; k++) {
                                    int uk = uniq[k];
                                    if (--lat->nodeFrozenCnt[uk] == 0)
                                        wtol[uk] = 1.0e30;
                                }
                                B4P(syncFrozenStateOnWake)(d, ckt, !is_pred);
                                B4P(clearStaleReanchorOnWake)(d, (B4_CKT_EXP_FAST(ckt) && d->is_digital_blk) ? vtol_dig : vtol_ana);
                                d->latent_frozen = 0;
                                d->latent_streak = 0;
                                d->stamp_valid = 0;
                                d->last_time = -1.0;
                                d->last_active_step = acc;
                                lat->activePos[bi] = lat->nActive;
                                lat->activeList[lat->nActive++] = bi;
                                lat->nFrozen--;
                                km->KLUmatrixLatentCount--;
                                lat->statWakes++;
                                woke_any = 1;
                            }
                        }
                    }
                }
                for (; u < N; u++) {
                    if (fcnt[u] == 0) continue;
                    double vnow = rhsOld[u];
                    if (fabs(vnow - vsnap[u]) <= wtol[u]) continue;
                    vsnap[u] = vnow;
                    int p0 = nbptr[u], p1 = nbptr[u + 1];
                    for (int p = p0; p < p1; p++) {
                        int bi = nbidx[p];
                        BSIM4Avx512Dyn *d = &dyn[bi];
                        if (!d->latent_frozen) continue;
                        B4P(stampFrozenDelta)(&blocks[bi], d, km, ag0, -1.0);
                        int nu = B4P(collectUniqueNodes)(&blocks[bi], d, InstArray, N, uniq);
                        for (int k = 0; k < nu; k++) {
                            int uk = uniq[k];
                            if (--lat->nodeFrozenCnt[uk] == 0)
                                wtol[uk] = 1.0e30;
                        }
                        B4P(syncFrozenStateOnWake)(d, ckt, !is_pred);
                        B4P(clearStaleReanchorOnWake)(d, (B4_CKT_EXP_FAST(ckt) && d->is_digital_blk) ? vtol_dig : vtol_ana);
                        d->latent_frozen = 0;
                        d->latent_streak = 0;
                        d->stamp_valid = 0;
                        d->last_time = -1.0;
                        d->last_active_step = acc;
                        lat->activePos[bi] = lat->nActive;
                        lat->activeList[lat->nActive++] = bi;
                        lat->nFrozen--;
                        km->KLUmatrixLatentCount--;
                        lat->statWakes++;
                        woke_any = 1;
                    }
                }
            } else {
                int mr_nfast = B4_CKT_MR_SUB_NFAST(ckt);
                const int *mr_fn = B4_CKT_MR_FAST_NODES(ckt);
                int n_loop = sub_only ? (mr_nfast + n_per_osc) : (N - 1);
                for (int li = 0; li < n_loop; li++) {
                    int node = sub_only
                        ? ((li < mr_nfast) ? mr_fn[li] : per_osc[li - mr_nfast])
                        : (li + 1);
                    if (node <= 0 || node >= N || fcnt[node] == 0) continue;
                    double vnow = rhsOld[node];
                    double hw = is_ana_node[node] ? half_wake_ana : half_wake_dig;
                    if (fabs(vnow - vsnap[node]) <= hw) continue;
                    vsnap[node] = vnow;
                    int p0 = nbptr[node], p1 = nbptr[node + 1];
                    for (int p = p0; p < p1; p++) {
                        int bi = nbidx[p];
                        BSIM4Avx512Dyn *d = &dyn[bi];
                        if (!d->latent_frozen) continue;
                        B4P(stampFrozenDelta)(&blocks[bi], d, km, ag0, -1.0);
                        int nu = B4P(collectUniqueNodes)(&blocks[bi], d, InstArray, N, uniq);
                        for (int k = 0; k < nu; k++) {
                            int uk = uniq[k];
                            if (--lat->nodeFrozenCnt[uk] == 0 && wtol)
                                wtol[uk] = 1.0e30;
                        }
                        B4P(syncFrozenStateOnWake)(d, ckt, !is_pred);
                        B4P(clearStaleReanchorOnWake)(d, (B4_CKT_EXP_FAST(ckt) && d->is_digital_blk) ? vtol_dig : vtol_ana);
                        d->latent_frozen = 0;
                        d->latent_streak = 0;
                        d->stamp_valid = 0;
                        d->last_time = -1.0;
                        d->last_active_step = acc;
                        lat->activePos[bi] = lat->nActive;
                        lat->activeList[lat->nActive++] = bi;
                        lat->nFrozen--;
                        km->KLUmatrixLatentCount--;
                        lat->statWakes++;
                        woke_any = 1;
                    }
                }
            }
            if (woke_any) {
                lat->cfEpoch = 0;
                km->KLUmatrixStep0Valid = 0;
            }
            if (km->KLUmatrixLatentCount <= 0) {
                km->KLUmatrixLatentCount = 0;
                km->KLUmatrixLatentOps = 0;
                km->KLUmatrixResCapValid = 0;
                memset(km->KLUmatrixAxLatentDC, 0, ((size_t)km->KLUmatrixNZ + 1) * sizeof(double));
                memset(km->KLUmatrixAxLatentCap, 0, ((size_t)km->KLUmatrixNZ + 1) * sizeof(double));
                memset(km->KLUmatrixRhsLatentDC, 0, (size_t)km->KLUmatrixRhsLatentLen * sizeof(double));
                memset(km->KLUmatrixRhsLatentCap, 0, (size_t)km->KLUmatrixRhsLatentLen * sizeof(double));
            }
        }

        /* 2. Freeze pass: only on full-circuit steps (not during compound-fast micro-bursts) */
        if (!cf_active && acc > lat->lastAccepted && acc >= 3 && is_pred) {
            const double * restrict v_acc =
                (B4_CKT_TA_PRED_ACTIVE(ckt) && B4_CKT_TA_SOL(ckt, 0)) ? B4_CKT_TA_SOL(ckt, 0) : rhsOld;
            const double * restrict v_prev =
                (B4_CKT_TA_PRED_ACTIVE(ckt) && B4_CKT_TA_SOL(ckt, 0) && B4_CKT_TA_SOL(ckt, 1)) ? B4_CKT_TA_SOL(ckt, 1) : NULL;
            int prev_acc = lat->lastAccepted;
            int delta_acc = (prev_acc >= 0) ? (acc - prev_acc) : 1;
            if (delta_acc < 1) delta_acc = 1;
            lat->lastAccepted = acc;
            int streak_req_ana = B4P(mrLatentStreakReq)(ckt, 0);
            int streak_req_dig = B4P(mrLatentStreakReq)(ckt, 1);
            const double * restrict s1 = ckt->CKTstate1;
            const double * restrict s2 = ckt->CKTstate2;
            const double * restrict s3 = ckt->CKTstate3;
            const int is_gear3 = (ckt->CKTintegrateMethod == GEAR && ckt->CKTorder == 3);
            const int is_gear2 = (ckt->CKTintegrateMethod == GEAR && ckt->CKTorder == 2);
            const int is_trap2 = (ckt->CKTintegrateMethod == TRAPEZOIDAL && ckt->CKTorder == 2);
            const double ag1 = ckt->CKTag[1];
            const double ag2 = ckt->CKTag[2];
            const double ag3 = ckt->CKTag[3];
            double reltol = ckt->CKTreltol;
            double abstol = ckt->CKTabstol;
            double icap_floor_ana = B4P(mrLatentItol)(ckt);
            const int is_msd_med = (B4_CKT_EXP_FAST(ckt) != 0 && B4_CKT_ADEV_FLAG(ckt) != 0 && ckt->CKTmaxEqNum >= 700);
            double dig_mult = (ckt->CKTmaxEqNum >= 1500 || is_msd_med) ? 15.0 : 5.0;
            double icap_floor_dig = B4_CKT_EXP_FAST(ckt) ? MAX(icap_floor_ana, dig_mult * abstol) : icap_floor_ana;
            if (B4_CKT_EXP_FAST(ckt) && ckt->CKTreltol <= 3.0e-3 &&
                (ckt->CKTmaxEqNum >= 1100 || is_msd_med || ((ckt->CKTmode & MODEUIC) &&
                 (ckt->CKTmaxEqNum >= 950 || (B4_CKT_ADEV_FLAG(ckt) != 0 && ckt->CKTmaxEqNum >= 150)))) &&
                ckt->CKTmaxEqNum < 10000)
            {
                static int s_dit_init = 0;
                static double s_dit_fl = 8.0e-10;
                if (!s_dit_init) {
                    const char *ed = getenv("NGSPICE_MR_LATENT_DIG_ITOL");
                    if (ed && ed[0]) s_dit_fl = atof(ed);
                    s_dit_init = 1;
                }
                if (icap_floor_dig < s_dit_fl)
                    icap_floor_dig = s_dit_fl;
            }
            int uniq[48];
            int froze_any = 0;

            for (int ai = lat->nActive - 1; ai >= 0; ai--) {
                int bi = lat->activeList[ai];
                if (cf_just_synced && !lat->cfIsFastBlk[bi])
                    continue;
                BSIM4Avx512Dyn *d = &dyn[bi];
                if (!d->phys_valid || !d->stamp_valid || d->last_gmin != ckt->CKTgmin) {
                    d->latent_streak = 0;
                    lat->statFailValid++;
                    continue;
                }
                int is_dig = (B4_CKT_EXP_FAST(ckt) != 0) ? (int)d->is_digital_blk : 0;
                const int is_sub500p_ms = (B4_CKT_EXP_FAST(ckt) != 0 &&
                                           ckt->CKTmaxStep > 0.0 && ckt->CKTmaxStep <= 5.0e-10 &&
                                           (ckt->CKTmaxEqNum >= 1150 || is_msd_med) && ckt->CKTmaxEqNum < 10000);
                const int can_reanchor = (B4_CKT_EXP_FAST(ckt) != 0 && d->is_digital_blk != 0 &&
                                          (ckt->CKTmaxEqNum >= 6000 || is_sub500p_ms ||
                                           ((ckt->CKTmode & MODEUIC) &&
                                            (ckt->CKTmaxEqNum >= 950 || (B4_CKT_ADEV_FLAG(ckt) != 0 && ckt->CKTmaxEqNum >= 150)))));
                double vtol_b = is_dig ? vtol_dig : vtol_ana;
                int streak_req = is_dig ? streak_req_dig : streak_req_ana;
                double icap_floor = is_dig ? icap_floor_dig : icap_floor_ana;
                int nact = d->n_active;
                __mmask8 active_mask = (__mmask8)((1u << nact) - 1u);

                v8d vds_r, vgs_r, vbs_r;
                B4P(gatherRawVoltages)(d, v_acc, &vds_r, &vgs_r, &vbs_r);
                int ez_s = 0, ez_b = 0;
                int lat_ef = (is_dig &&
                              (is_sub500p_ms ||
                               ((ckt->CKTmode & MODEUIC) &&
                                ((ckt->CKTmaxEqNum >= 950 && ckt->CKTmaxEqNum < 1150) ||
                                 (B4_CKT_ADEV_FLAG(ckt) != 0 && ckt->CKTmaxEqNum >= 150 && ckt->CKTmaxEqNum < 1150))))) ? 2 : 0;
                if (!B4P(blockCacheMatch)(d, vds_r, vgs_r, vbs_r, vtol_b, reltol, abstol,
                                          ag0, lat_ef, active_mask, &ez_s, &ez_b)) {
                    d->latent_streak = 0;
                    lat->statFailCache++;
                    continue;
                }

                /* On large mixed-signal digital subtrees (N >= 3000, e.g. ti_cal_mux_m3 / picorv32),
                 * re-anchor linear charge at v_acc so quiescent blocks inside an L1/L2 cache window freeze! */
                v8d qb_now = d->qb_st, qg_now = d->qg_st, qd_now = d->qd_st;
                if (can_reanchor && !ez_b) {
                    v8d dvds_c = vds_r - d->base_vds;
                    v8d dvgs_c = vgs_r - d->base_vgs;
                    v8d dvbs_c = vbs_r - d->base_vbs;
                    v8d dvgb_c = dvgs_c - dvbs_c;
                    v8d dvbd_c = dvbs_c - dvds_c;
                    qb_now = qb_now + (d->Cbgb * dvgb_c - d->Cbdb * dvbd_c - d->Cbsb * dvbs_c);
                    qg_now = qg_now + (d->Cggb * dvgb_c - d->Cgdb * dvbd_c - d->Cgsb * dvbs_c);
                    qd_now = qd_now + (d->Cdgb * dvgb_c - d->Cddb * dvbd_c - d->Cdsb * dvbs_c);
                }
                double id_arr[8], pqb[8], pqg[8], pqd[8];
                v8_store(id_arr, d->Idtot);
                v8_store(pqb, qb_now);
                v8_store(pqg, qg_now);
                v8_store(pqd, qd_now);
                int icap_ok = 1;
                for (int lane = 0; lane < nact; lane++) {
                    int st = d->stateBase[lane];
                    double tol_i = 0.1 * (reltol * fabs(id_arr[lane]) + abstol);
                    if (tol_i < icap_floor) tol_i = icap_floor;
                    if (!is_dig &&
                        (fabs(s1[st + 12]) > tol_i ||
                         fabs(s1[st + 14]) > tol_i ||
                         fabs(s1[st + 16]) > tol_i))
                    {
                        icap_ok = 0;
                        break;
                    }
                    double cqb, cqg, cqd;
                    if (is_gear3) {
                        cqb = ag0 * pqb[lane] + ag1 * s1[st + 11] + ag2 * s2[st + 11] + ag3 * s3[st + 11];
                        cqg = ag0 * pqg[lane] + ag1 * s1[st + 13] + ag2 * s2[st + 13] + ag3 * s3[st + 13];
                        cqd = ag0 * pqd[lane] + ag1 * s1[st + 15] + ag2 * s2[st + 15] + ag3 * s3[st + 15];
                    } else if (is_gear2) {
                        cqb = ag0 * pqb[lane] + ag1 * s1[st + 11] + ag2 * s2[st + 11];
                        cqg = ag0 * pqg[lane] + ag1 * s1[st + 13] + ag2 * s2[st + 13];
                        cqd = ag0 * pqd[lane] + ag1 * s1[st + 15] + ag2 * s2[st + 15];
                    } else if (is_trap2) {
                        if (fabs(s1[st + 12]) > tol_i || fabs(s1[st + 14]) > tol_i || fabs(s1[st + 16]) > tol_i) {
                            icap_ok = 0;
                            break;
                        }
                        cqb = -ag1 * s1[st + 12] + ag0 * (pqb[lane] - s1[st + 11]);
                        cqg = -ag1 * s1[st + 14] + ag0 * (pqg[lane] - s1[st + 13]);
                        cqd = -ag1 * s1[st + 16] + ag0 * (pqd[lane] - s1[st + 15]);
                    } else {
                        cqb = ag0 * pqb[lane] + ag1 * s1[st + 11];
                        cqg = ag0 * pqg[lane] + ag1 * s1[st + 13];
                        cqd = ag0 * pqd[lane] + ag1 * s1[st + 15];
                    }
                    if (fabs(cqb) > tol_i || fabs(cqg) > tol_i || fabs(cqd) > tol_i) {
                        icap_ok = 0;
                        break;
                    }
                }
                if (!icap_ok) {
                    d->latent_streak = 0;
                    lat->statFailIcap++;
                    continue;
                }
                int inc = (d->last_active_step <= prev_acc) ? delta_acc : 1;
                int ns = (int)d->latent_streak + inc;
                d->latent_streak = (uint8_t)(ns > 255 ? 255 : ns);
                if ((int)d->latent_streak < streak_req)
                    continue;

                int nu = B4P(collectUniqueNodes)(&blocks[bi], d, InstArray, N, uniq);
                int slew_ok = 1, snap_ok = 1;
                const int check_slew = can_reanchor;
                const double slew_fac = (lat_ef == 2) ? 0.30 : 0.20;
                for (int k = 0; k < nu; k++) {
                    int u = uniq[k];
                    double vtol_u = lat->isAnalogNode[u] ? vtol_ana : vtol_dig;
                    double vu = v_acc[u];
                    if (check_slew) {
                        if (v_prev != NULL && fabs(vu - v_prev[u]) > slew_fac * vtol_u) {
                            slew_ok = 0;
                            break;
                        }
                        if (fabs(rhsOld[u] - vu) > slew_fac * vtol_u) {
                            slew_ok = 0;
                            break;
                        }
                    }
                    if (lat->nodeFrozenCnt[u] > 0) {
                        double vs = lat->vSnap[u];
                        if (fabs(vu - vs) > 0.40 * vtol_u ||
                            (check_slew && fabs(rhsOld[u] - vs) > 0.35 * vtol_u))
                        {
                            snap_ok = 0;
                        }
                    }
                }
                if (!slew_ok) {
                    d->latent_streak = 0;
                    lat->statFailCache++;
                    continue;
                }
                if (!snap_ok) {
                    lat->statFailSnap++;
                    continue;
                }

                if (can_reanchor) {
                    if (!ez_b) {
                        v8d dv_ra = v8_max(v8_abs(vds_r - d->base_vds),
                                    v8_max(v8_abs(vgs_r - d->base_vgs), v8_abs(vbs_r - d->base_vbs)));
                        double step_drift = _mm512_mask_reduce_max_pd(active_mask, (__m512d)dv_ra);
                        if (d->reanchor_cnt >= 4 || (double)d->reanchor_drift + step_drift > 2.5 * vtol_b) {
                            /* Cap cumulative linear re-anchoring drift: force a real physics eval! */
                            d->phys_valid = 0;
                            d->phys_mask = 0;
                            d->reanchor_cnt = 0;
                            d->reanchor_drift = 0.0f;
                            d->latent_streak = 0;
                            lat->statFailCache++;
                            continue;
                        }
                        d->reanchor_cnt++;
                        d->reanchor_drift += (float)step_drift;
                        v8d vgb_r = vgs_r - vbs_r;
                        v8d vbd_r = vbs_r - vds_r;
                        bsim4_avx512_update_conv_lin_mask(d, vds_r, vgs_r, vbs_r, active_mask);
                        d->base_vds = vds_r;
                        d->base_vgs = vgs_r;
                        d->base_vbs = vbs_r;
                        d->base_Idtot = d->Idtot;
                        d->base_Ibtot = d->Ibtot;
                        d->qb_st = qb_now;
                        d->qg_st = qg_now;
                        d->qd_st = qd_now;
                        d->q_lin_g = -d->Cggb * vgb_r + d->Cgdb * vbd_r + d->Cgsb * vbs_r;
                        d->q_lin_d = -d->Cdgb * vgb_r + d->Cddb * vbd_r + d->Cdsb * vbs_r;
                        d->q_lin_b = -d->Cbgb * vgb_r + d->Cbdb * vbd_r + d->Cbsb * vbs_r;
                    } else {
                        d->last_vds = vds_r;
                        d->last_vgs = vgs_r;
                        d->last_vbs = vbs_r;
                    }
                }

                for (int k = 0; k < nu; k++) {
                    int u = uniq[k];
                    if (lat->nodeFrozenCnt[u] == 0) {
                        lat->vSnap[u] = v_acc[u];
                        if (lat->wakeTol)
                            lat->wakeTol[u] = lat->isAnalogNode[u] ? half_wake_ana : half_wake_dig;
                    }
                    lat->nodeFrozenCnt[u]++;
                }
                B4P(stampFrozenDelta)(&blocks[bi], d, km, ag0, +1.0);
                d->latent_frozen = 1;
                int last_bi = lat->activeList[--lat->nActive];
                lat->activeList[ai] = last_bi;
                lat->activePos[last_bi] = ai;
                lat->activePos[bi] = -1;
                lat->nFrozen++;
                km->KLUmatrixLatentCount++;
                lat->statFreezes++;
                froze_any = 1;
            }
            if (froze_any)
                km->KLUmatrixStep0Valid = 0;
        }
        lat->statCalls++;
        lat->statFrozenSum += (unsigned long long)lat->nFrozen;
    }

build_cf_list:
    if (cf_active && B4_CKT_MR_FAST_NODES(ckt) && B4_CKT_MR_SUB_NFAST(ckt) > 0 &&
        lat->cfEpoch != B4_CKT_MR_SUB_EPOCH(ckt))
    {
        if (B4P(g_cf_aux_lat) != lat) {
            B4P(g_cf_aux_lat) = lat;
            B4P(g_cf_aux_all_init) = 0;
        }
        if (lat->cfEpoch != 0 && lat->nFrozen == 0 && lat->cfNFast >= 0 && lat->cfNFast < (nBlocks >> 3)) {
            const int * restrict prev_fl = lat->cfFastList;
            int prev_nf = lat->cfNFast;
            for (int k = 0; k < prev_nf; k++)
                lat->cfIsFastBlk[prev_fl[k]] = 0;
        } else {
            memset(lat->cfIsFastBlk, 0, (size_t)nBlocks);
        }
        const int * restrict fn = B4_CKT_MR_FAST_NODES(ckt);
        int nF = B4_CKT_MR_SUB_NFAST(ckt);
        const int * restrict nbptr = lat->nodeBlkPtr;
        const int * restrict nbidx = lat->nodeBlkIdx;
        int n_fast_blk = 0;
        for (int fi = 0; fi < nF; fi++) {
            int node = fn[fi];
            if (node <= 0 || node >= N) continue;
            int p0 = nbptr[node], p1 = nbptr[node + 1];
            for (int p = p0; p < p1; p++) {
                int bi = nbidx[p];
                if (!lat->cfIsFastBlk[bi]) {
                    lat->cfIsFastBlk[bi] = 1;
                    if (!dyn[bi].latent_frozen)
                        lat->cfFastList[n_fast_blk++] = bi;
                }
            }
        }
        /* Include any non-frozen block that has never been evaluated yet (skipped once all_init==1) */
        if (!B4P(g_cf_aux_all_init)) {
            int uninit_cnt = 0;
            for (int bi = 0; bi < nBlocks; bi++) {
                if (dyn[bi].last_s0 == NULL) {
                    uninit_cnt++;
                    if (!lat->cfIsFastBlk[bi] && !dyn[bi].latent_frozen) {
                        lat->cfIsFastBlk[bi] = 1;
                        lat->cfFastList[n_fast_blk++] = bi;
                    }
                }
            }
            if (uninit_cnt == 0)
                B4P(g_cf_aux_all_init) = 1;
        }
        lat->cfNFast = n_fast_blk;
        lat->cfEpoch = B4_CKT_MR_SUB_EPOCH(ckt);
        if (n_fast_blk < nBlocks - lat->nFrozen) {
            int want_sync = B4P(cktPerLatActive)(ckt) ? 2 : 1;
            if (want_sync > lat->cfNeedsSync)
                lat->cfNeedsSync = want_sync;
        }
    } else if (cf_active && B4P(cktPerLatActive)(ckt) && lat->cfNeedsSync == 1) {
        lat->cfNeedsSync = 2;
    }
}
#endif /* KLU */

static inline void
B4P(evalAvxRangeListEx)(
    const BSIM4Avx512Block * restrict blocks,
    BSIM4Avx512Dyn * restrict dyn,
    int nBlocks,
    const int * restrict active_list,
    int n_iter_blks,
    B4P(instance) **InstArray,
    CKTcircuit *ckt,
    double * restrict my_ax,
    double * restrict my_rhs,
    int stamp_mode,
    int dc_only,
    int force_aos,
    int * restrict cancel_risk_out)
{
    static _Thread_local int compact_init = 0;
    static _Thread_local int compact_max_ov = -1;
    static _Thread_local int f32_allow = 1;
    if (!compact_init) {
        if (getenv("NGSPICE_NO_LANE_COMPACT") != NULL) {
            compact_max_ov = 0;
        } else {
            const char *cm = getenv("NGSPICE_AVX_COMPACT_MAX");
            if (cm && cm[0]) {
                int v = atoi(cm);
                if (v >= 0 && v <= 7) compact_max_ov = v;
            }
        }
        if (b4_env_fp32_disabled())
            f32_allow = 0;
        compact_init = 1;
    }
    const int is_sc_coarse = (B4_CKT_EXP_FAST(ckt) != 0 && !(ckt->CKTmode & MODEUIC) &&
                              ckt->CKTmaxStep >= 5.0e-9 && ckt->CKTmaxStep <= 50.0e-9 &&
                              ckt->CKTreltol <= 3.0e-3);
    const int is_uic_ms = (B4_CKT_EXP_FAST(ckt) != 0 && (ckt->CKTmode & MODEUIC) &&
                           ((ckt->CKTmaxEqNum >= 950 && ckt->CKTmaxEqNum < 1150) ||
                            (B4_CKT_ADEV_FLAG(ckt) != 0 && ckt->CKTmaxEqNum >= 150 && ckt->CKTmaxEqNum < 1150)));
    const int is_msd_med = (B4_CKT_EXP_FAST(ckt) != 0 && B4_CKT_ADEV_FLAG(ckt) != 0 && ckt->CKTmaxEqNum >= 700);
    const int is_sub500p_compact = (B4_CKT_EXP_FAST(ckt) != 0 &&
                                    ckt->CKTmaxStep > 0.0 && ckt->CKTmaxStep <= 5.0e-10 &&
                                    (ckt->CKTmaxEqNum >= 1150 || is_msd_med));
    const int compact_max = (compact_max_ov >= 0) ? compact_max_ov : (is_sc_coarse ? 3 : ((nBlocks > 200 || is_uic_ms || is_sub500p_compact) ? 5 : 3));

    int need_aos = B4P(AvxNeedAosSync) || force_aos;
    double vtol = dc_only ? -1.0 : B4P(avxBypassTol)(ckt);
    const int is_pred = ((ckt->CKTmode & MODEINITPRED) != 0);
    static _Thread_local const BSIM4Avx512Block *s_iter_blks = NULL;
    static _Thread_local double s_iter_time = -1.0;
    static _Thread_local double s_iter_ag0  = -1.0;
    static _Thread_local long   s_iter_acc  = -1;
    static _Thread_local int    s_step_iter = 0;
    if (!dc_only) {
        long acc = ckt->CKTstat ? ckt->CKTstat->STATaccepted : 0;
        if (is_pred || s_iter_blks != blocks ||
            s_iter_time != ckt->CKTtime || s_iter_ag0 != ckt->CKTag[0] || s_iter_acc != acc)
        {
            s_iter_blks = blocks;
            s_iter_time = ckt->CKTtime;
            s_iter_ag0  = ckt->CKTag[0];
            s_iter_acc  = acc;
            s_step_iter = 0;
        } else {
            s_step_iter++;
        }
    }
    /* Use 16-wide fp32 on normal transient NR steps (iter < 4, dt >= ~1 ps -> ag0 <= 1.5e12);
     * automatically polish in exact fp64 on sub-ps breakpoint seed steps or NR iter >= 4! */
    static _Thread_local int f32_max_it_ov = -1;
    static _Thread_local int f32_dig_only = 1;
    if (f32_max_it_ov < 0) {
        const char *ef = getenv("NGSPICE_SC_FP32_ITERS");
        f32_max_it_ov = (ef && *ef) ? atoi(ef) : 0;
        const char *ea = getenv("NGSPICE_FP32_ALLOW_ANA");
        if (ea && ea[0] == '1')
            f32_dig_only = 0;
    }
    const int eff_f32_it = (f32_max_it_ov > 0) ? f32_max_it_ov : (is_sc_coarse ? 12 : 4);
    const int use_f32x16 = (NGSPICE_OPT_BSIM4_FP32 && !dc_only && !need_aos && B4_CKT_EXP_FAST(ckt) != 0 &&
                            (ckt->CKTmaxEqNum >= 1150 || is_msd_med) && nBlocks >= 16 && f32_allow && blocks != NULL &&
                            B4P(AvxF32ReadyBlocks) == blocks &&
                            s_step_iter < eff_f32_it && ckt->CKTag[0] <= 1.5e12);
    if (dc_only || need_aos || (stamp_mode < 3 && !use_f32x16 && (nBlocks <= 4 || vtol < 0.0 || compact_max <= 0))) {
        if (stamp_mode >= 3) {
            if (cancel_risk_out) *cancel_risk_out = 1;
            return;
        }
        int i_start = 0, i_end = n_iter_blks;
#ifdef USE_OMP
    if (omp_in_parallel()) {
        int nt = omp_get_num_threads();
        int tid = omp_get_thread_num();
        i_start = (int)(((long long)tid * n_iter_blks) / nt);
        i_end   = (int)(((long long)(tid + 1) * n_iter_blks) / nt);
    }
#endif
    for (int ii = i_start; ii < i_end; ii++) {
            int bi = active_list ? active_list[ii] : ii;
            B4P(evalAvxBlock)(&blocks[bi], &dyn[bi], InstArray, ckt,
                              my_ax, my_rhs, stamp_mode, dc_only, force_aos);
        }
        return;
    }

    const int eff_compact = (nBlocks <= 4 || vtol < 0.0) ? 0 : compact_max;
    const size_t inst_bytes = (nBlocks > 4) ? ((size_t)nBlocks * 8u * sizeof(BSIM4Avx512Inst)) : 0u;
    const BSIM4Avx512Inst * restrict insts = (const BSIM4Avx512Inst *)(blocks + nBlocks);
    const BSIM4Avx512BlockHalfF32 * restrict hf_blocks =
        use_f32x16 ? (const BSIM4Avx512BlockHalfF32 *)((const char *)(blocks + nBlocks) + inst_bytes) : NULL;
    const BSIM4Avx512InstF32 * restrict f32_insts =
        (use_f32x16 && nBlocks > 4) ? (const BSIM4Avx512InstF32 *)(hf_blocks + nBlocks) : NULL;
    const double * restrict rhsOld = ckt->CKTrhsOld;
    double * restrict s0 = ckt->CKTstate0;
    const double * restrict s1 = ckt->CKTstate1;
    const double * restrict s2 = ckt->CKTstate2;
    const double * restrict s3 = ckt->CKTstate3;
    const int is_gear3 = (ckt->CKTintegrateMethod == GEAR && ckt->CKTorder == 3);
    const int is_gear2 = (ckt->CKTintegrateMethod == GEAR && ckt->CKTorder == 2);
    const int is_trap2 = (ckt->CKTintegrateMethod == TRAPEZOIDAL && ckt->CKTorder == 2);
    const int int_mode = is_gear3 ? 3 : (is_gear2 ? 2 : (is_trap2 ? 1 : 0));
    const double ag0 = ckt->CKTag[0];
    const double ag1 = ckt->CKTag[1];
    const double ag2 = ckt->CKTag[2];
    const double ag3 = ckt->CKTag[3];
    const double reltol = ckt->CKTreltol;
    const double abstol = ckt->CKTabstol;
    const int exp_fast_mode = B4_CKT_EXP_FAST(ckt) ? (((ckt->CKTmaxEqNum >= 1150 || is_msd_med || is_uic_ms) && nBlocks < 1024) ? 2 : 1) : 0;
    const double xfact = is_pred ? (ckt->CKTdelta / ckt->CKTdeltaOld[1]) : 0.0;
    const double one_p_xf = 1.0 + xfact;

    B4P(CompactQueue) q[2];
    q[0].len = 0; q[0].hist_mask = 0; q[0].delta_mask = 0;
    q[1].len = 0; q[1].hist_mask = 0; q[1].delta_mask = 0;
    B4P(Lut2dQueue) qlut;
    qlut.len = 0; qlut.hist_mask = 0; qlut.delta_mask = 0;
    BSIM4AvxLutSet *lut_set = (B4_CKT_EXP_FAST(ckt) && nBlocks > 0)
                            ? (BSIM4AvxLutSet *)blocks[0].lutSet : NULL;
    B4P(CompactQueue16) q16[2];
    q16[0].len = 0; q16[0].hist_mask = 0; q16[0].delta_mask = 0;
    q16[1].len = 0; q16[1].hist_mask = 0; q16[1].delta_mask = 0;
    struct {
        int bi;
        int same_step;
        int do_delta;
        v8d vds, vgs, vbs;
        BSIM4Avx512Stamps old_st;
    } pend[2];
    pend[0].bi = -1;
    pend[1].bi = -1;
    BSIM4Avx512Block sblk;
    BSIM4Avx512Dyn sdyn;
    sblk.is_v6 = B4_IS_V6;

    int i_start = 0, i_end = n_iter_blks;
#ifdef USE_OMP
    if (omp_in_parallel()) {
        int nt = omp_get_num_threads();
        int tid = omp_get_thread_num();
        i_start = (int)(((long long)tid * n_iter_blks) / nt);
        i_end   = (int)(((long long)(tid + 1) * n_iter_blks) / nt);
    }
#endif
    for (int ii = i_start; ii < i_end; ii++) {
        int bi = active_list ? active_list[ii] : ii;
        const BSIM4Avx512Block * restrict blk = &blocks[bi];
        BSIM4Avx512Dyn * restrict d = &dyn[bi];
        const int nact = d->n_active;
        const __mmask8 active_mask = (__mmask8)((1u << nact) - 1u);
        const int blk_use_f32 = (use_f32x16 && (!f32_dig_only || d->is_digital_blk != 0));
        const double blk_vtol = (blk_use_f32 && vtol > 0.0 && vtol < 1.0e-5) ? 1.0e-5 : vtol;
        const __mmask8 f32_reject = blk_use_f32 ? 0 : (__mmask8)d->f32_mask;

        double a_vds[8], a_vgs[8], a_vbs[8];
        double a_s0_vds[8], a_s0_vgs[8], a_s0_vbs[8], a_s0_vbd[8];
        v8d vds, vgs, vbs;
        v8d s0_vds, s0_vgs, s0_vbs, s0_vbd;
        __mmask8 chk_mask = 0;
        __mmask8 pre_hm = 0, pre_ez_step = 0, pre_ez_base = 0;
        int have_pre_hm = 0;

        int same_step = (!is_pred && d->stamp_valid == 1 &&
            d->last_time == ckt->CKTtime &&
            d->last_ag0 == ag0 && d->last_ag1 == ag1 && d->last_ag2 == ag2 &&
            (!is_gear3 || d->last_ag3 == ag3) &&
            d->last_gmin == ckt->CKTgmin && d->last_int_mode == int_mode &&
            d->last_s0 == s0 && d->last_s1 == s1 && d->last_s2 == s2 &&
            (!is_gear3 || d->last_s3 == s3));
        const int do_delta = (stamp_mode == 3 && same_step);
        if (__builtin_expect(stamp_mode == 3 && !same_step, 0)) {
            if (cancel_risk_out)
                *cancel_risk_out = 1;
        }

        if (same_step) {
            B4P(gatherRawVoltages)(d, rhsOld, &vds, &vgs, &vbs);
            pre_hm = B4P(laneCacheHitMask)(d, vds, vgs, vbs, blk_vtol,
                                           reltol, abstol, ag0, exp_fast_mode,
                                           active_mask, &pre_ez_step, &pre_ez_base);
            pre_hm &= (__mmask8)~f32_reject;
            if (pre_hm == active_mask) {
                if (pre_ez_step != active_mask) {
                    bsim4_avx512_l1_sync_state(d, vds, vgs, vbs, ag0, s0);
                    d->last_active_step = ckt->CKTstat->STATaccepted;
                }
                if (stamp_mode == 0)
                    B4P(stampAvxDyn)(blk, d, InstArray, my_ax, my_rhs, stamp_mode);
                continue;
            }
            /* L1 missed on >=1 lane: s0[st+0..3] is bit-identical to d->last_v*! */
            s0_vds = d->last_vds;
            s0_vgs = d->last_vgs;
            s0_vbs = d->last_vbs;
            s0_vbd = s0_vbs - s0_vds;
            have_pre_hm = 1;
        } else {
#ifndef PREDICTOR
            if (is_pred) {
#if NGSPICE_OPT_GENERAL
                if (B4_CKT_TA_PRED_ACTIVE(ckt)) {
                    if (d->stamp_valid && d->last_s0 == s1 && d->last_s1 == s2 &&
                        fabs((ckt->CKTtime - ckt->CKTdelta) - d->last_time) <= 0.25 * ckt->CKTdelta) {
                        /* Zero-state-chase predictor: s1[st+1..3] == d->last_v*, and every
                         * active lane overwrites s0[st+0..3] during integration/eval below! */
                        s0_vds = d->last_vds;
                        s0_vgs = d->last_vgs;
                        s0_vbs = d->last_vbs;
                        s0_vbd = s0_vbs - s0_vds;
                    } else {
                        for (int lane = 0; lane < nact; lane++) {
                            int st = d->stateBase[lane];
                            double s1_vds = s1[st + 3], s1_vgs = s1[st + 2], s1_vbs = s1[st + 1];
                            double s1_vbd = s1_vbs - s1_vds;
                            s0[st + 3] = a_s0_vds[lane] = s1_vds;
                            s0[st + 2] = a_s0_vgs[lane] = s1_vgs;
                            s0[st + 1] = a_s0_vbs[lane] = s1_vbs;
                            s0[st + 0] = a_s0_vbd[lane] = s1_vbd;
                        }
                        for (int lane = nact; lane < 8; lane++) {
                            a_s0_vbd[lane] = a_s0_vbd[0];
                            a_s0_vbs[lane] = a_s0_vbs[0];
                            a_s0_vgs[lane] = a_s0_vgs[0];
                            a_s0_vds[lane] = a_s0_vds[0];
                        }
                        s0_vds = v8_load(a_s0_vds);
                        s0_vgs = v8_load(a_s0_vgs);
                        s0_vbs = v8_load(a_s0_vbs);
                        s0_vbd = v8_load(a_s0_vbd);
                    }
                    B4P(gatherRawVoltages)(d, rhsOld, &vds, &vgs, &vbs);
                } else
#endif
                {
                    double ptol = ckt->CKTvoltTol;
                    for (int lane = 0; lane < nact; lane++) {
                        int st = d->stateBase[lane];
                        double s1_vds = s1[st + 3], s1_vgs = s1[st + 2], s1_vbs = s1[st + 1];
                        double s2_vds = s2[st + 3], s2_vgs = s2[st + 2], s2_vbs = s2[st + 1];
                        double s1_vbd = s1_vbs - s1_vds;
                        s0[st + 3] = a_s0_vds[lane] = s1_vds;
                        s0[st + 2] = a_s0_vgs[lane] = s1_vgs;
                        s0[st + 1] = a_s0_vbs[lane] = s1_vbs;
                        s0[st + 0] = a_s0_vbd[lane] = s1_vbd;
                        if (fabs(s1_vds - s2_vds) <= ptol &&
                            fabs(s1_vgs - s2_vgs) <= ptol &&
                            fabs(s1_vbs - s2_vbs) <= ptol) {
                            a_vds[lane] = s1_vds;
                            a_vgs[lane] = s1_vgs;
                            a_vbs[lane] = s1_vbs;
                        } else {
                            a_vds[lane] = one_p_xf * s1_vds - xfact * s2_vds;
                            a_vgs[lane] = one_p_xf * s1_vgs - xfact * s2_vgs;
                            a_vbs[lane] = one_p_xf * s1_vbs - xfact * s2_vbs;
                        }
                    }
                    for (int lane = nact; lane < 8; lane++) {
                        a_vds[lane] = a_vds[0];
                        a_vgs[lane] = a_vgs[0];
                        a_vbs[lane] = a_vbs[0];
                        a_s0_vbd[lane] = a_s0_vbd[0];
                        a_s0_vbs[lane] = a_s0_vbs[0];
                        a_s0_vgs[lane] = a_s0_vgs[0];
                        a_s0_vds[lane] = a_s0_vds[0];
                    }
                    vds = v8_load(a_vds);
                    vgs = v8_load(a_vgs);
                    vbs = v8_load(a_vbs);
                    s0_vds = v8_load(a_s0_vds);
                    s0_vgs = v8_load(a_s0_vgs);
                    s0_vbs = v8_load(a_s0_vbs);
                    s0_vbd = v8_load(a_s0_vbd);
                }
            } else
#endif
            {
                for (int lane = 0; lane < nact; lane++) {
                    int st = d->stateBase[lane];
                    a_s0_vbd[lane] = s0[st + 0];
                    a_s0_vbs[lane] = s0[st + 1];
                    a_s0_vgs[lane] = s0[st + 2];
                    a_s0_vds[lane] = s0[st + 3];
                }
                for (int lane = nact; lane < 8; lane++) {
                    a_s0_vbd[lane] = a_s0_vbd[0];
                    a_s0_vbs[lane] = a_s0_vbs[0];
                    a_s0_vgs[lane] = a_s0_vgs[0];
                    a_s0_vds[lane] = a_s0_vds[0];
                }
                s0_vds = v8_load(a_s0_vds);
                s0_vgs = v8_load(a_s0_vgs);
                s0_vbs = v8_load(a_s0_vbs);
                s0_vbd = v8_load(a_s0_vbd);
                B4P(gatherRawVoltages)(d, rhsOld, &vds, &vgs, &vbs);
            }
        }

        /* 8-wide AVX-512 DEVfetlim + DEVlimvds + DEVpnjlim (skip when dv <= 25 mV: exact identity!) */
        {
            v8d dv_lim = v8_max(v8_abs(vds - s0_vds),
                         v8_max(v8_abs(vgs - s0_vgs), v8_abs(vbs - s0_vbs)));
            if ((dc_only && ckt->CKTmaxEqNum < 500) ||
                (v8_le(dv_lim, v8_set1(0.025)) & active_mask) != active_mask) {
                have_pre_hm = 0;
                v8d vgdo   = s0_vgs - s0_vds;
                v8d vbd    = vbs - vds;
                v8d vgd    = vgs - vds;
                v8d von    = d->von;

                __mmask8 m_s0_fwd = v8_ge(s0_vds, v8_set1(0.0));
                v8d vgs_f = v8_fetlim(vgs, s0_vgs, von);
                v8d vds_f = v8_limvds(vgs_f - vgd, s0_vds);

                v8d vgd_r = v8_fetlim(vgd, vgdo, von);
                v8d vds_r = -v8_limvds(-(vgs - vgd_r), -s0_vds);
                v8d vgs_r = vgd_r + vds_r;

                vgs = v8_sel(m_s0_fwd, vgs_f, vgs_r);
                vds = v8_sel(m_s0_fwd, vds_f, vds_r);

                __mmask8 m_vds_fwd = v8_ge(vds, v8_set1(0.0));
                v8d vj_in  = v8_sel(m_vds_fwd, vbs, vbd);
                v8d vj_old = v8_sel(m_vds_fwd, s0_vbs, s0_vbd);
                v8d vj_lim = v8_pnjlim(vj_in, vj_old, CONSTvt0, blk->vcrit_v, &chk_mask);
                vbs = v8_sel(m_vds_fwd, vj_lim, vj_lim + vds);
                chk_mask &= active_mask;
                if (chk_mask) {
                    int noncon_add = __builtin_popcount((unsigned int)chk_mask);
#ifdef USE_OMP
                    if (omp_in_parallel()) {
                        #pragma omp atomic
                        ckt->CKTnoncon += noncon_add;
                    } else
#endif
                    {
                        ckt->CKTnoncon += noncon_add;
                    }
                }
            }
        }

        __mmask8 hit_mask = 0, ez_step_mask = 0, ez_base_mask = 0;
        if (have_pre_hm) {
            hit_mask     = pre_hm;
            ez_step_mask = pre_ez_step;
            ez_base_mask = pre_ez_base;
        } else if (!chk_mask && d->phys_valid && d->last_gmin == ckt->CKTgmin) {
            hit_mask = B4P(laneCacheHitMask)(d, vds, vgs, vbs, blk_vtol,
                                             reltol, abstol, ag0, exp_fast_mode,
                                             active_mask, &ez_step_mask, &ez_base_mask);
            hit_mask &= (__mmask8)~f32_reject;
            if (hit_mask == active_mask) {
                /* Full L2 (or post-limit L1) hit */
                if (same_step) {
                    if (ez_step_mask != active_mask) {
                        bsim4_avx512_l1_sync_state(d, vds, vgs, vbs, ag0, s0);
                        d->last_active_step = ckt->CKTstat->STATaccepted;
                    }
                } else {
                    bsim4_avx512_integrate_and_assemble(blk, d, vds, vgs, vbs,
                                                        !(ez_step_mask == active_mask && ez_base_mask == active_mask), 0,
                                                        ag0, ag1, ag2, ag3,
                                                        is_gear3, is_gear2, is_trap2,
                                                        s0, s1, s2, s3);
                    if (ez_step_mask != active_mask)
                        d->last_active_step = ckt->CKTstat->STATaccepted;
                    d->last_time = ckt->CKTtime;
                    d->last_ag0 = ag0; d->last_ag1 = ag1; d->last_ag2 = ag2; d->last_ag3 = ag3;
                    d->last_int_mode = int_mode;
                    d->last_s0 = s0; d->last_s1 = s1; d->last_s2 = s2; d->last_s3 = s3;
                    d->stamp_valid = 1;
                }
                if (stamp_mode == 0)
                    B4P(stampAvxDyn)(blk, d, InstArray, my_ax, my_rhs, stamp_mode);
                continue;
            }
        }

        __mmask8 miss_mask = active_mask & ~hit_mask;
        int n_miss = __builtin_popcount((unsigned int)miss_mask);
        if (do_delta && cancel_risk_out && !(*cancel_risk_out) &&
            B4P(stampCancelRisk)(d, active_mask))
        {
            *cancel_risk_out = 1;
        }
        __mmask8 full_lut_m = (lut_set && blk->m_lut_elig)
                            ? b4_lut2d_lane_mask(lut_set, blk, vds, vgs, active_mask)
                            : 0;

        /* Fast full-block in-place 2D Hermite LUT (~100 cyc for all 8 lanes, zero queue scatter!):
         * beats partial-miss compaction + 75-field scalar scatter whenever >= 2 lanes moved! */
        if (full_lut_m == active_mask && n_miss >= 2) {
            BSIM4Avx512Stamps old_st;
            if (do_delta)
                old_st = *(const BSIM4Avx512Stamps *)&d->st_rhsd;
            b4_lut2d_eval_core(lut_set, blk->lutGeomId, blk, blk->vth0_signed, d,
                               vds, vgs, vbs, ckt->CKTgmin, same_step, ag0, ag1, ag2, ag3,
                               is_gear3, is_gear2, is_trap2, s0, s1, s2, s3);
            d->last_time = ckt->CKTtime;
            d->last_ag0 = ag0; d->last_ag1 = ag1; d->last_ag2 = ag2; d->last_ag3 = ag3;
            d->last_gmin = ckt->CKTgmin;
            d->last_int_mode = int_mode;
            d->last_s0 = s0; d->last_s1 = s1; d->last_s2 = s2; d->last_s3 = s3;
            d->last_active_step = ckt->CKTstat->STATaccepted;
            d->phys_valid = 1;
            d->phys_mask = (uint8_t)active_mask;
            d->f32_mask = 0;
            d->reanchor_cnt = 0;
            d->reanchor_drift = 0.0f;
            d->stamp_valid = 1;
            if (stamp_mode == 0)
                B4P(stampAvxDyn)(blk, d, InstArray, my_ax, my_rhs, stamp_mode);
            else if (do_delta)
                B4P(stampAvxDynDelta)(d, &old_st, my_ax, my_rhs);
            continue;
        }

        __mmask8 lut_m = full_lut_m & miss_mask;
        if ((hit_mask && n_miss <= eff_compact) ||
            (nBlocks > 4 && lut_m && __builtin_popcount((unsigned int)lut_m) >= 4)) {
            /* Service any stationary lanes in-place, then route moving z=0 digital lanes
             * to zero-gather qlut (~14 cyc/lane) and stacked/analog lanes to BSIM4 q16/q!
             * In stamp_mode == 3, moving lanes apply per-lane (new - old) delta stamps on flush! */
            if (hit_mask) {
                if (same_step) {
                    __mmask8 sync_m = hit_mask & ~ez_step_mask;
                    if (sync_m)
                        bsim4_avx512_l1_sync_state_mask(d, vds, vgs, vbs, ag0, s0, sync_m);
                } else {
                    bsim4_avx512_integrate_and_assemble_mask(blk, d, vds, vgs, vbs, 1, 0,
                                                             ag0, ag1, ag2, ag3,
                                                             is_gear3, is_gear2, is_trap2,
                                                             s0, s1, s2, s3, hit_mask);
                }
            }

            d->pending_lanes = (uint8_t)n_miss;
            double lvds[8], lvgs[8], lvbs[8];
            v8_store(lvds, vds);
            v8_store(lvgs, vgs);
            v8_store(lvbs, vbs);
            const double *phb = (const double *)&d->hist_b;
            const double *phg = (const double *)&d->hist_g;
            const double *phd = (const double *)&d->hist_d;

            unsigned int ml = (unsigned int)lut_m;
            while (ml) {
                int lane = __builtin_ctz(ml);
                ml &= ml - 1u;
                int pos = qlut.len++;
                qlut.src_bi[pos]   = bi;
                qlut.src_lane[pos] = (uint8_t)lane;
                qlut.gid[pos]      = blk->lutGeomId[lane];
                qlut.vds[pos]      = lvds[lane];
                qlut.vgs[pos]      = lvgs[lane];
                qlut.vbs[pos]      = lvbs[lane];
                if (do_delta)
                    qlut.delta_mask |= (uint8_t)(1u << pos);
                if (same_step) {
                    qlut.hist_mask |= (uint8_t)(1u << pos);
                    qlut.hb[pos] = phb[lane];
                    qlut.hg[pos] = phg[lane];
                    qlut.hd[pos] = phd[lane];
                }
                if (qlut.len == 8) {
                    B4P(flushLut2dQueue)(&qlut, lut_set, blocks, dyn, &sblk, &sdyn,
                                         InstArray, ckt, my_ax, my_rhs, stamp_mode,
                                         ag0, ag1, ag2, ag3,
                                         is_gear3, is_gear2, is_trap2, int_mode,
                                         s0, s1, s2, s3);
                }
            }

            unsigned int mb = (unsigned int)(miss_mask & ~lut_m);
            if (mb) {
                int t = blk->has_trap_tunnel ? 1 : 0;
                if (blk_use_f32) {
                    B4P(CompactQueue16) *qt16 = &q16[t];
                    while (mb) {
                        int lane = __builtin_ctz(mb);
                        mb &= mb - 1u;
                        int pos = qt16->len++;
                        qt16->src_bi[pos]   = bi;
                        qt16->src_lane[pos] = (uint8_t)lane;
                        qt16->is_last[pos]  = 0;
                        qt16->vds[pos]      = lvds[lane];
                        qt16->vgs[pos]      = lvgs[lane];
                        qt16->vbs[pos]      = lvbs[lane];
                        if (do_delta)
                            qt16->delta_mask |= (uint16_t)(1u << pos);
                        if (same_step) {
                            qt16->hist_mask |= (uint16_t)(1u << pos);
                            qt16->hb[pos] = phb[lane];
                            qt16->hg[pos] = phg[lane];
                            qt16->hd[pos] = phd[lane];
                        }
                        if (qt16->len == 16) {
                            B4P(flushCompactQueue16)(qt16, t, blocks, insts, f32_insts, dyn,
                                                     InstArray, ckt, my_ax, my_rhs, stamp_mode,
                                                     ag0, ag1, ag2, ag3,
                                                     is_gear3, is_gear2, is_trap2, int_mode,
                                                     s0, s1, s2, s3);
                        }
                    }
                } else {
                    B4P(CompactQueue) *qt = &q[t];
                    while (mb) {
                        int lane = __builtin_ctz(mb);
                        mb &= mb - 1u;
                        int pos = qt->len++;
                        qt->src_bi[pos]   = bi;
                        qt->src_lane[pos] = (uint8_t)lane;
                        qt->vds[pos]      = lvds[lane];
                        qt->vgs[pos]      = lvgs[lane];
                        qt->vbs[pos]      = lvbs[lane];
                        if (do_delta)
                            qt->delta_mask |= (uint8_t)(1u << pos);
                        if (same_step) {
                            qt->hist_mask |= (uint8_t)(1u << pos);
                            qt->hb[pos] = phb[lane];
                            qt->hg[pos] = phg[lane];
                            qt->hd[pos] = phd[lane];
                        }
                        if (qt->len == 8) {
                            B4P(flushCompactQueue)(qt, t, blocks, insts, dyn, &sblk, &sdyn,
                                                   InstArray, ckt, my_ax, my_rhs, stamp_mode,
                                                   ag0, ag1, ag2, ag3,
                                                   is_gear3, is_gear2, is_trap2, int_mode,
                                                   s0, s1, s2, s3);
                        }
                    }
                }
            }
            continue;
        }

        /* Full or heavy non-LUT miss: evaluate block in-place directly (16-lane paired in exp_fast!) */
        if (blk_use_f32) {
            int t = blk->has_trap_tunnel ? 1 : 0;
            if (pend[t].bi < 0) {
                pend[t].bi        = bi;
                pend[t].same_step = same_step;
                pend[t].do_delta  = do_delta;
                if (do_delta)
                    pend[t].old_st = *(const BSIM4Avx512Stamps *)&d->st_rhsd;
                pend[t].vds       = vds;
                pend[t].vgs       = vgs;
                pend[t].vbs       = vbs;
            } else {
                int bi0 = pend[t].bi;
                int delta0 = pend[t].do_delta;
                BSIM4Avx512Stamps old_st1;
                if (do_delta)
                    old_st1 = *(const BSIM4Avx512Stamps *)&d->st_rhsd;
                pend[t].bi = -1;
                BSIM4Avx512Dyn * restrict d0 = &dyn[bi0];
                bsim4_avx512_eval_pair16_f32(
                    &blocks[bi0], blk, &hf_blocks[bi0], &hf_blocks[bi], d0, d,
                    pend[t].vds, pend[t].vgs, pend[t].vbs, vds, vgs, vbs,
                    ckt->CKTgmin, pend[t].same_step, same_step,
                    ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2, s0, s1, s2, s3);
                d0->last_time = ckt->CKTtime;
                d0->last_ag0 = ag0; d0->last_ag1 = ag1; d0->last_ag2 = ag2; d0->last_ag3 = ag3;
                d0->last_gmin = ckt->CKTgmin;
                d0->last_int_mode = int_mode;
                d0->last_s0 = s0; d0->last_s1 = s1; d0->last_s2 = s2; d0->last_s3 = s3;
                d0->last_active_step = ckt->CKTstat->STATaccepted;
                d0->phys_valid = 1;
                d0->phys_mask = (uint8_t)((1u << d0->n_active) - 1u);
                d0->f32_mask = d0->phys_mask;
                d0->reanchor_cnt = 0;
                d0->reanchor_drift = 0.0f;
                d0->stamp_valid = 1;
                if (stamp_mode == 0)
                    B4P(stampAvxDyn)(&blocks[bi0], d0, InstArray, my_ax, my_rhs, stamp_mode);
                else if (delta0)
                    B4P(stampAvxDynDelta)(d0, &pend[t].old_st, my_ax, my_rhs);

                d->last_time = ckt->CKTtime;
                d->last_ag0 = ag0; d->last_ag1 = ag1; d->last_ag2 = ag2; d->last_ag3 = ag3;
                d->last_gmin = ckt->CKTgmin;
                d->last_int_mode = int_mode;
                d->last_s0 = s0; d->last_s1 = s1; d->last_s2 = s2; d->last_s3 = s3;
                d->last_active_step = ckt->CKTstat->STATaccepted;
                d->phys_valid = 1;
                d->phys_mask = (uint8_t)active_mask;
                d->f32_mask = (uint8_t)active_mask;
                d->reanchor_cnt = 0;
                d->reanchor_drift = 0.0f;
                d->stamp_valid = 1;
                if (stamp_mode == 0)
                    B4P(stampAvxDyn)(blk, d, InstArray, my_ax, my_rhs, stamp_mode);
                else if (do_delta)
                    B4P(stampAvxDynDelta)(d, &old_st1, my_ax, my_rhs);
            }
            continue;
        }
        BSIM4Avx512Stamps old_st;
        if (do_delta)
            old_st = *(const BSIM4Avx512Stamps *)&d->st_rhsd;
        BSIM4Avx512Out out;
        bsim4_avx512_eval_block(blk, d, vds, vgs, vbs,
                                ckt->CKTgmin, same_step, ag0, ag1, ag2, ag3,
                                is_gear3, is_gear2, is_trap2, s0, s1, s2, s3, &out, 0, 0);
        d->last_time = ckt->CKTtime;
        d->last_ag0 = ag0; d->last_ag1 = ag1; d->last_ag2 = ag2; d->last_ag3 = ag3;
        d->last_gmin = ckt->CKTgmin;
        d->last_int_mode = int_mode;
        d->last_s0 = s0; d->last_s1 = s1; d->last_s2 = s2; d->last_s3 = s3;
        d->last_active_step = ckt->CKTstat->STATaccepted;
        d->phys_valid = 1;
        d->phys_mask = (uint8_t)active_mask;
        d->f32_mask = 0;
        d->reanchor_cnt = 0;
        d->reanchor_drift = 0.0f;
        d->stamp_valid = 1;
        if (stamp_mode == 0)
            B4P(stampAvxDyn)(blk, d, InstArray, my_ax, my_rhs, stamp_mode);
        else if (do_delta)
            B4P(stampAvxDynDelta)(d, &old_st, my_ax, my_rhs);
    }

    if (qlut.len > 0) {
        B4P(flushLut2dQueue)(&qlut, lut_set, blocks, dyn, &sblk, &sdyn,
                             InstArray, ckt, my_ax, my_rhs, stamp_mode,
                             ag0, ag1, ag2, ag3,
                             is_gear3, is_gear2, is_trap2, int_mode,
                             s0, s1, s2, s3);
    }

    if (use_f32x16) {
        if (pend[0].bi >= 0 && pend[1].bi >= 0) {
            int bi0 = pend[0].bi, bi1 = pend[1].bi;
            BSIM4Avx512Dyn * restrict d0 = &dyn[bi0];
            BSIM4Avx512Dyn * restrict d1 = &dyn[bi1];
            bsim4_avx512_eval_pair16_f32(
                &blocks[bi0], &blocks[bi1], &hf_blocks[bi0], &hf_blocks[bi1], d0, d1,
                pend[0].vds, pend[0].vgs, pend[0].vbs,
                pend[1].vds, pend[1].vgs, pend[1].vbs,
                ckt->CKTgmin, pend[0].same_step, pend[1].same_step,
                ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2, s0, s1, s2, s3);
            d0->last_time = ckt->CKTtime;
            d0->last_ag0 = ag0; d0->last_ag1 = ag1; d0->last_ag2 = ag2; d0->last_ag3 = ag3;
            d0->last_gmin = ckt->CKTgmin;
            d0->last_int_mode = int_mode;
            d0->last_s0 = s0; d0->last_s1 = s1; d0->last_s2 = s2; d0->last_s3 = s3;
            d0->last_active_step = ckt->CKTstat->STATaccepted;
            d0->phys_valid = 1;
            d0->phys_mask = (uint8_t)((1u << d0->n_active) - 1u);
            d0->f32_mask = d0->phys_mask;
            d0->reanchor_cnt = 0;
            d0->reanchor_drift = 0.0f;
            d0->stamp_valid = 1;
            if (stamp_mode == 0)
                B4P(stampAvxDyn)(&blocks[bi0], d0, InstArray, my_ax, my_rhs, stamp_mode);
            else if (pend[0].do_delta)
                B4P(stampAvxDynDelta)(d0, &pend[0].old_st, my_ax, my_rhs);

            d1->last_time = ckt->CKTtime;
            d1->last_ag0 = ag0; d1->last_ag1 = ag1; d1->last_ag2 = ag2; d1->last_ag3 = ag3;
            d1->last_gmin = ckt->CKTgmin;
            d1->last_int_mode = int_mode;
            d1->last_s0 = s0; d1->last_s1 = s1; d1->last_s2 = s2; d1->last_s3 = s3;
            d1->last_active_step = ckt->CKTstat->STATaccepted;
            d1->phys_valid = 1;
            d1->phys_mask = (uint8_t)((1u << d1->n_active) - 1u);
            d1->f32_mask = d1->phys_mask;
            d1->reanchor_cnt = 0;
            d1->reanchor_drift = 0.0f;
            d1->stamp_valid = 1;
            if (stamp_mode == 0)
                B4P(stampAvxDyn)(&blocks[bi1], d1, InstArray, my_ax, my_rhs, stamp_mode);
            else if (pend[1].do_delta)
                B4P(stampAvxDynDelta)(d1, &pend[1].old_st, my_ax, my_rhs);
        } else {
            for (int t = 0; t < 2; t++) {
                if (pend[t].bi >= 0) {
                    int bi0 = pend[t].bi;
                    BSIM4Avx512Dyn * restrict d0 = &dyn[bi0];
                    bsim4_avx512_eval_pair16_f32(
                        &blocks[bi0], &blocks[bi0], &hf_blocks[bi0], &hf_blocks[bi0], d0, d0,
                        pend[t].vds, pend[t].vgs, pend[t].vbs,
                        pend[t].vds, pend[t].vgs, pend[t].vbs,
                        ckt->CKTgmin, pend[t].same_step, pend[t].same_step,
                        ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2, s0, s1, s2, s3);
                    d0->last_time = ckt->CKTtime;
                    d0->last_ag0 = ag0; d0->last_ag1 = ag1; d0->last_ag2 = ag2; d0->last_ag3 = ag3;
                    d0->last_gmin = ckt->CKTgmin;
                    d0->last_int_mode = int_mode;
                    d0->last_s0 = s0; d0->last_s1 = s1; d0->last_s2 = s2; d0->last_s3 = s3;
                    d0->last_active_step = ckt->CKTstat->STATaccepted;
                    d0->phys_valid = 1;
                    d0->phys_mask = (uint8_t)((1u << d0->n_active) - 1u);
                    d0->f32_mask = d0->phys_mask;
                    d0->reanchor_cnt = 0;
                    d0->reanchor_drift = 0.0f;
                    d0->stamp_valid = 1;
                    if (stamp_mode == 0)
                        B4P(stampAvxDyn)(&blocks[bi0], d0, InstArray, my_ax, my_rhs, stamp_mode);
                    else if (pend[t].do_delta)
                        B4P(stampAvxDynDelta)(d0, &pend[t].old_st, my_ax, my_rhs);
                }
            }
        }
        if (q16[0].len > 0) {
            B4P(flushCompactQueue16)(&q16[0], 0, blocks, insts, f32_insts, dyn,
                                     InstArray, ckt, my_ax, my_rhs, stamp_mode,
                                     ag0, ag1, ag2, ag3,
                                     is_gear3, is_gear2, is_trap2, int_mode,
                                     s0, s1, s2, s3);
        }
        if (q16[1].len > 0) {
            B4P(flushCompactQueue16)(&q16[1], 1, blocks, insts, f32_insts, dyn,
                                     InstArray, ckt, my_ax, my_rhs, stamp_mode,
                                     ag0, ag1, ag2, ag3,
                                     is_gear3, is_gear2, is_trap2, int_mode,
                                     s0, s1, s2, s3);
        }
    }
    if (q[0].len > 0) {
        B4P(flushCompactQueue)(&q[0], 0, blocks, insts, dyn, &sblk, &sdyn,
                               InstArray, ckt, my_ax, my_rhs, stamp_mode,
                               ag0, ag1, ag2, ag3,
                               is_gear3, is_gear2, is_trap2, int_mode,
                               s0, s1, s2, s3);
    }
    if (q[1].len > 0) {
        B4P(flushCompactQueue)(&q[1], 1, blocks, insts, dyn, &sblk, &sdyn,
                               InstArray, ckt, my_ax, my_rhs, stamp_mode,
                               ag0, ag1, ag2, ag3,
                               is_gear3, is_gear2, is_trap2, int_mode,
                               s0, s1, s2, s3);
    }
    if (stamp_mode == 1 || stamp_mode == 2) {
        for (int bi = 0; bi < nBlocks; bi++)
            B4P(stampAvxDyn)(&blocks[bi], &dyn[bi], InstArray, my_ax, my_rhs, stamp_mode);
    }
}

static inline void
B4P(evalAvxRangeList)(
    const BSIM4Avx512Block * restrict blocks,
    BSIM4Avx512Dyn * restrict dyn,
    int nBlocks,
    const int * restrict active_list,
    int n_iter_blks,
    B4P(instance) **InstArray,
    CKTcircuit *ckt,
    double * restrict my_ax,
    double * restrict my_rhs,
    int stamp_mode,
    int dc_only,
    int force_aos)
{
    B4P(evalAvxRangeListEx)(blocks, dyn, nBlocks, active_list, n_iter_blks,
                            InstArray, ckt, my_ax, my_rhs,
                            stamp_mode, dc_only, force_aos, NULL);
}

int
B4P(canStep0Delta)(GENmodel *inModel, CKTcircuit *ckt)
{
    B4P(model) *head = (B4P(model) *)inModel;
    if (!head || !head->B4P(AvxBuilt) || !head->B4P(AvxDynValid))
        return 0;
    if (head->B4P(AvxFallbackCount) != 0 || head->B4P(AvxBlockCount) <= 0)
        return 0;
    if (B4P(AvxNeedAosSync) || !B4P(isAvxEligibleTran)(ckt))
        return 0;
    if (B4P(avxBypassTol)(ckt) < 0.0)
        return 0;
    return 1;
}

int
B4P(loadKluParStep0Delta)(GENmodel *inModel, CKTcircuit *ckt,
                          double *my_ax, double *my_rhs, int *cancel_risk_out)
{
    B4P(model) *head = (B4P(model) *)inModel;
    const BSIM4Avx512Block *blocks = (const BSIM4Avx512Block *)head->B4P(AvxBlocks);
    BSIM4Avx512Dyn *dyn = (BSIM4Avx512Dyn *)head->B4P(AvxDyn);
    B4P(instance) **InstArray = head->B4P(InstanceArray);
    int nBlocks = head->B4P(AvxBlockCount);
    B4P(instance) **InstArray = head->B4P(InstanceArray);
    const int *act_list = NULL;
    int n_iter = nBlocks;
#ifdef KLU
    const BSIM4AvxLatentState *lat = (const BSIM4AvxLatentState *)head->B4P(AvxLatent);
    if (lat && lat->nFrozen > 0) {
        act_list = lat->activeList;
        n_iter = lat->nActive;
    }
#endif
    B4P(evalAvxRangeListEx)(blocks, dyn, nBlocks, act_list, n_iter, InstArray, ckt,
                            my_ax, my_rhs, 3, 0, 0, cancel_risk_out);
    return 0;
}

void
B4P(restampAvxStep0)(GENmodel *inModel, CKTcircuit *ckt, double *my_ax, double *my_rhs)
{
    B4P(model) *head = (B4P(model) *)inModel;
    const BSIM4Avx512Block *blocks = (const BSIM4Avx512Block *)head->B4P(AvxBlocks);
    const BSIM4Avx512Dyn *dyn = (const BSIM4Avx512Dyn *)head->B4P(AvxDyn);
    B4P(instance) **InstArray = head->B4P(InstanceArray);
    int nBlocks = head->B4P(AvxBlockCount);
    const int *act_list = NULL;
    int n_iter = nBlocks;
#ifdef KLU
    const BSIM4AvxLatentState *lat = (const BSIM4AvxLatentState *)head->B4P(AvxLatent);
    if (lat && lat->nFrozen > 0) {
        act_list = lat->activeList;
        n_iter = lat->nActive;
    }
#endif
    (void)ckt;
    for (int ii = 0; ii < n_iter; ii++) {
        int bi = act_list ? act_list[ii] : ii;
        B4P(stampAvxDyn)(&blocks[bi], &dyn[bi], InstArray, my_ax, my_rhs, 0);
    }
}

/*
 * Stamp ONLY the 4 nodal residual entries (-F_mos) from out_rhs* (+ optional
 * internal drain/source series conductance) into my_rhs, touching zero matrix entries,
 * with Track 5 topological fast paths (B4_TOPO_SB_ZERO / B4_TOPO_SB_SAME).
 */
static inline void
B4P(stampAvxRhsOnly)(
    const BSIM4Avx512Block * restrict blk,
    const BSIM4Avx512Dyn * restrict dyn,
    B4P(instance) **InstArray,
    const double * restrict rhsOld,
    double * restrict my_rhs,
    const double * restrict rd,
    const double * restrict rg_pos,
    const double * restrict rb,
    const double * restrict rs)
{
    int nact = dyn->n_active;
#ifdef USE_OMP
    if (__builtin_expect(B4P(tls_direct_rhs) != 0, 0)) {
        for (int lane = 0; lane < nact; lane++) {
            B4P(directAddRhs)(my_rhs, dyn->dNodePrime[lane],  rd[lane]);
            B4P(directAddRhs)(my_rhs, dyn->gNodePrime[lane], -rg_pos[lane]);
            B4P(directAddRhs)(my_rhs, dyn->bNodePrime[lane],  rb[lane]);
            B4P(directAddRhs)(my_rhs, dyn->sNodePrime[lane],  rs[lane]);
        }
        if (dyn->m_has_dint) {
            double mgd_arr[8];
            v8_store(mgd_arr, blk->mgd);
            for (int lane = 0; lane < nact; lane++) {
                if (dyn->m_has_dint & (1u << lane)) {
                    B4P(instance) *here = InstArray[blk->instIdx[lane]];
                    int d_ext = here->B4P(dNode);
                    int dn = dyn->dNodePrime[lane];
                    double id_ser = mgd_arr[lane] * (rhsOld[d_ext] - rhsOld[dn]);
                    B4P(directAddRhs)(my_rhs, d_ext, -id_ser);
                    B4P(directAddRhs)(my_rhs, dn,     id_ser);
                }
            }
        }
        if (dyn->m_has_sint) {
            double mgs_arr[8];
            v8_store(mgs_arr, blk->mgs);
            for (int lane = 0; lane < nact; lane++) {
                if (dyn->m_has_sint & (1u << lane)) {
                    B4P(instance) *here = InstArray[blk->instIdx[lane]];
                    int s_ext = here->B4P(sNode);
                    int sn = dyn->sNodePrime[lane];
                    double is_ser = mgs_arr[lane] * (rhsOld[s_ext] - rhsOld[sn]);
                    B4P(directAddRhs)(my_rhs, s_ext, -is_ser);
                    B4P(directAddRhs)(my_rhs, sn,     is_ser);
                }
            }
        }
        return;
    }
#endif
    const uint8_t tc = dyn->topo_class;
    if (tc == B4_TOPO_SB_ZERO) {
        for (int lane = 0; lane < nact; lane++) {
            int dn = dyn->dNodePrime[lane];
            int gn = dyn->gNodePrime[lane];
            if (dn) my_rhs[dn] += rd[lane];
            if (gn) my_rhs[gn] -= rg_pos[lane];
        }
    } else if (tc == B4_TOPO_SB_SAME && dyn->shared_sb_node > 0) {
        __mmask8 am = (__mmask8)((1u << nact) - 1u);
        v8d v_rsb = v8_load(rs) + v8_load(rb);
        my_rhs[dyn->shared_sb_node] += _mm512_mask_reduce_add_pd(am, (__m512d)v_rsb);
        for (int lane = 0; lane < nact; lane++) {
            int dn = dyn->dNodePrime[lane];
            int gn = dyn->gNodePrime[lane];
            if (dn) my_rhs[dn] += rd[lane];
            if (gn) my_rhs[gn] -= rg_pos[lane];
        }
    } else if (tc == B4_TOPO_B_ZERO) {
        for (int lane = 0; lane < nact; lane++) {
            int dn = dyn->dNodePrime[lane];
            int gn = dyn->gNodePrime[lane];
            int sn = dyn->sNodePrime[lane];
            if (dn) my_rhs[dn] += rd[lane];
            if (gn) my_rhs[gn] -= rg_pos[lane];
            my_rhs[sn]         += rs[lane];
        }
    } else {
        for (int lane = 0; lane < nact; lane++) {
            int dn = dyn->dNodePrime[lane];
            int gn = dyn->gNodePrime[lane];
            int sn = dyn->sNodePrime[lane];
            int bn = dyn->bNodePrime[lane];
            if (dn) my_rhs[dn] += rd[lane];
            if (gn) my_rhs[gn] -= rg_pos[lane];
            if (bn) my_rhs[bn] += rb[lane];
            if (sn) my_rhs[sn] += rs[lane];
        }
    }
    if (dyn->m_has_dint) {
        double mgd_arr[8];
        v8_store(mgd_arr, blk->mgd);
        for (int lane = 0; lane < nact; lane++) {
            if (dyn->m_has_dint & (1u << lane)) {
                B4P(instance) *here = InstArray[blk->instIdx[lane]];
                int d_ext = here->B4P(dNode);
                int dn = dyn->dNodePrime[lane];
                double id_ser = mgd_arr[lane] * (rhsOld[d_ext] - rhsOld[dn]);
                if (d_ext) my_rhs[d_ext] -= id_ser;
                if (dn)    my_rhs[dn]    += id_ser;
            }
        }
    }
    if (dyn->m_has_sint) {
        double mgs_arr[8];
        v8_store(mgs_arr, blk->mgs);
        for (int lane = 0; lane < nact; lane++) {
            if (dyn->m_has_sint & (1u << lane)) {
                B4P(instance) *here = InstArray[blk->instIdx[lane]];
                int s_ext = here->B4P(sNode);
                int sn = dyn->sNodePrime[lane];
                double is_ser = mgs_arr[lane] * (rhsOld[s_ext] - rhsOld[sn]);
                if (s_ext) my_rhs[s_ext] -= is_ser;
                if (sn)    my_rhs[sn]    += is_ser;
            }
        }
    }
}

static inline void
B4P(stampAvxRhsOnlyMask)(
    const BSIM4Avx512Block * restrict blk,
    const BSIM4Avx512Dyn * restrict dyn,
    B4P(instance) **InstArray,
    const double * restrict rhsOld,
    double * restrict my_rhs,
    __mmask8 lane_mask,
    const double * restrict rd,
    const double * restrict rg_pos,
    const double * restrict rb,
    const double * restrict rs)
{
    unsigned int m = (unsigned int)lane_mask;
#ifdef USE_OMP
    if (__builtin_expect(B4P(tls_direct_rhs) != 0, 0)) {
        while (m) {
            int lane = __builtin_ctz(m);
            m &= m - 1u;
            B4P(directAddRhs)(my_rhs, dyn->dNodePrime[lane],  rd[lane]);
            B4P(directAddRhs)(my_rhs, dyn->gNodePrime[lane], -rg_pos[lane]);
            B4P(directAddRhs)(my_rhs, dyn->bNodePrime[lane],  rb[lane]);
            B4P(directAddRhs)(my_rhs, dyn->sNodePrime[lane],  rs[lane]);
        }
        if (dyn->m_has_dint & lane_mask) {
            double mgd_arr[8];
            v8_store(mgd_arr, blk->mgd);
            unsigned int md = (unsigned int)(dyn->m_has_dint & lane_mask);
            while (md) {
                int lane = __builtin_ctz(md);
                md &= md - 1u;
                B4P(instance) *here = InstArray[blk->instIdx[lane]];
                int d_ext = here->B4P(dNode);
                int dn = dyn->dNodePrime[lane];
                double id_ser = mgd_arr[lane] * (rhsOld[d_ext] - rhsOld[dn]);
                B4P(directAddRhs)(my_rhs, d_ext, -id_ser);
                B4P(directAddRhs)(my_rhs, dn,     id_ser);
            }
        }
        if (dyn->m_has_sint & lane_mask) {
            double mgs_arr[8];
            v8_store(mgs_arr, blk->mgs);
            unsigned int ms = (unsigned int)(dyn->m_has_sint & lane_mask);
            while (ms) {
                int lane = __builtin_ctz(ms);
                ms &= ms - 1u;
                B4P(instance) *here = InstArray[blk->instIdx[lane]];
                int s_ext = here->B4P(sNode);
                int sn = dyn->sNodePrime[lane];
                double is_ser = mgs_arr[lane] * (rhsOld[s_ext] - rhsOld[sn]);
                B4P(directAddRhs)(my_rhs, s_ext, -is_ser);
                B4P(directAddRhs)(my_rhs, sn,     is_ser);
            }
        }
        return;
    }
#endif
    while (m) {
        int lane = __builtin_ctz(m);
        m &= m - 1u;
        int dn = dyn->dNodePrime[lane];
        int gn = dyn->gNodePrime[lane];
        int sn = dyn->sNodePrime[lane];
        int bn = dyn->bNodePrime[lane];
        if (dn) my_rhs[dn] += rd[lane];
        if (gn) my_rhs[gn] -= rg_pos[lane];
        if (bn) my_rhs[bn] += rb[lane];
        if (sn) my_rhs[sn] += rs[lane];
        if (dyn->m_has_dint & (1u << lane)) {
            B4P(instance) *here = InstArray[blk->instIdx[lane]];
            int d_ext = here->B4P(dNode);
            double mgd = ((const double *)&blk->mgd)[lane];
            double id_ser = mgd * (rhsOld[d_ext] - rhsOld[dn]);
            if (d_ext) my_rhs[d_ext] -= id_ser;
            if (dn)    my_rhs[dn]    += id_ser;
        }
        if (dyn->m_has_sint & (1u << lane)) {
            B4P(instance) *here = InstArray[blk->instIdx[lane]];
            int s_ext = here->B4P(sNode);
            double mgs = ((const double *)&blk->mgs)[lane];
            double is_ser = mgs * (rhsOld[s_ext] - rhsOld[sn]);
            if (s_ext) my_rhs[s_ext] -= is_ser;
            if (sn)    my_rhs[sn]    += is_ser;
        }
    }
}

static inline void
B4P(flushLut2dQueueRhsOnly)(
    B4P(Lut2dQueue) * restrict q,
    BSIM4AvxLutSet * restrict lut,
    const BSIM4Avx512Block * restrict blocks,
    BSIM4Avx512Dyn * restrict dyn,
    BSIM4Avx512Block * restrict sblk,
    BSIM4Avx512Dyn * restrict sdyn,
    CKTcircuit *ckt,
    double * restrict my_rhs,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2, int int_mode,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3)
{
    const int qlen = q->len;
    if (qlen <= 0)
        return;

    double a_m[8], a_type[8], a_vth0s[8];
    for (int k = 0; k < qlen; k++) {
        int bi = q->src_bi[k];
        int ln = (int)q->src_lane[k];
        int gid = (int)q->gid[k];
        const BSIM4Avx512Block *pb = &lut->protoBlks[gid];
        a_m[k]     = ((const double *)&blocks[bi].m)[ln];
        a_type[k]  = pb->type_s[0];
        a_vth0s[k] = ((const double *)&pb->vth0_signed)[0];
        sdyn->stateBase[k] = dyn[bi].stateBase[ln];
    }
    for (int k = qlen; k < 8; k++) {
        q->gid[k] = q->gid[0];
        q->vds[k] = q->vds[0];
        q->vgs[k] = q->vgs[0];
        q->vbs[k] = q->vbs[0];
        a_m[k] = a_m[0];
        a_type[k] = a_type[0];
        a_vth0s[k] = a_vth0s[0];
        sdyn->stateBase[k] = sdyn->stateBase[0];
    }
    sblk->m = v8_load(a_m);
    sblk->type = v8_load(a_type);
    sdyn->n_active = (uint8_t)qlen;

    __mmask8 q_mask = (__mmask8)((1u << qlen) - 1u);
    int reuse_hist = ((q->hist_mask & q_mask) == q_mask);
    if (reuse_hist) {
        for (int k = qlen; k < 8; k++) {
            q->hb[k] = q->hb[0];
            q->hg[k] = q->hg[0];
            q->hd[k] = q->hd[0];
        }
        sdyn->hist_b = v8_load(q->hb);
        sdyn->hist_g = v8_load(q->hg);
        sdyn->hist_d = v8_load(q->hd);
    }

    b4_lut2d_eval_core_rhs_only(lut, q->gid, sblk, v8_load(a_vth0s), sdyn,
                                v8_load(q->vds), v8_load(q->vgs), v8_load(q->vbs),
                                ckt->CKTgmin, reuse_hist, ag0, ag1, ag2, ag3,
                                is_gear3, is_gear2, is_trap2, s0, s1, s2, s3);

    /* Scatter Region 1 (up to st_rhss, 21 vecs, skipping st_v34..st_v61!) + Region 2 & stamp RHS */
    const int r1_ro_vecs = (int)((offsetof(BSIM4Avx512Dyn, st_v34) - offsetof(BSIM4Avx512Dyn, von)) / 64);
    const double (*src1)[8] = (const double (*)[8])&sdyn->von;
    const double (*src2)[8] = (const double (*)[8])&sdyn->hist_b;
    for (int k = 0; k < qlen; k++) {
        int bi = q->src_bi[k];
        int dl = (int)q->src_lane[k];
        BSIM4Avx512Dyn *d = &dyn[bi];
        int dn = d->dNodePrime[dl];
        int gn = d->gNodePrime[dl];
        int sn = d->sNodePrime[dl];
        int bn = d->bNodePrime[dl];
        if (dn) my_rhs[dn] += sdyn->st_rhsd[k];
        if (gn) my_rhs[gn] -= sdyn->st_rhsg[k];
        if (bn) my_rhs[bn] += sdyn->st_rhsb[k];
        if (sn) my_rhs[sn] += sdyn->st_rhss[k];

        double (*dst1)[8] = (double (*)[8])&d->von;
        double (*dst2)[8] = (double (*)[8])&d->hist_b;
        for (int f = 0; f < r1_ro_vecs; f++)
            dst1[f][dl] = src1[f][k];
        for (int f = 0; f < B4_DYN_R2_VECS; f++)
            dst2[f][dl] = src2[f][k];

        d->phys_mask |= (uint8_t)(1u << dl);
        d->f32_mask &= (uint8_t)~(1u << dl);
        d->pending_lanes--;
        if (d->pending_lanes == 0) {
            d->last_time = ckt->CKTtime;
            d->last_ag0 = ag0; d->last_ag1 = ag1; d->last_ag2 = ag2; d->last_ag3 = ag3;
            d->last_gmin = ckt->CKTgmin;
            d->last_int_mode = int_mode;
            d->last_s0 = s0; d->last_s1 = s1; d->last_s2 = s2; d->last_s3 = s3;
            d->last_active_step = ckt->CKTstat->STATaccepted;
            d->phys_valid = (d->phys_mask == (uint8_t)((1u << d->n_active) - 1u)) ? 1 : 0;
            d->stamp_valid = 2;
        }
    }
    q->len = 0;
    q->hist_mask = 0;
}

static void
B4P(flushCompactQueueRhsOnly)(
    B4P(CompactQueue) * restrict q,
    int has_trap_tunnel,
    const BSIM4Avx512Block * restrict blocks,
    const BSIM4Avx512Inst * restrict insts,
    BSIM4Avx512Dyn * restrict dyn,
    BSIM4Avx512Block * restrict sblk,
    BSIM4Avx512Dyn * restrict sdyn,
    B4P(instance) **InstArray,
    CKTcircuit *ckt,
    double * restrict my_rhs,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2, int int_mode,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3)
{
    const int qlen = q->len;
    if (qlen <= 0)
        return;

    const BSIM4Avx512Inst *rows[8];
    for (int k = 0; k < qlen; k++) {
        int bi = q->src_bi[k];
        int ln = (int)q->src_lane[k];
        rows[k] = &insts[bi * 8 + ln];
        sdyn->stateBase[k] = dyn[bi].stateBase[ln];
    }
    for (int k = qlen; k < 8; k++) {
        rows[k] = rows[0];
        q->vds[k] = q->vds[0];
        q->vgs[k] = q->vgs[0];
        q->vbs[k] = q->vbs[0];
        sdyn->stateBase[k] = sdyn->stateBase[0];
    }

    __m512i v_mb = _mm512_set_epi64(
        (long long)rows[7]->mask_bits, (long long)rows[6]->mask_bits,
        (long long)rows[5]->mask_bits, (long long)rows[4]->mask_bits,
        (long long)rows[3]->mask_bits, (long long)rows[2]->mask_bits,
        (long long)rows[1]->mask_bits, (long long)rows[0]->mask_bits);
    const __m512i v_one = _mm512_set1_epi64(1LL);
    uint8_t *dst_m = (uint8_t *)&sblk->m_ngate_valid;
    for (int mk = 0; mk < B4_NUM_MASKS; mk++) {
        dst_m[mk] = (uint8_t)_mm512_test_epi64_mask(v_mb, v_one);
        v_mb = _mm512_srli_epi64(v_mb, 1);
    }
    sblk->has_ud = (_mm512_test_epi64_mask(v_mb, v_one) != 0) ? 1 : 0;
    sblk->n_active = (uint8_t)qlen;
    sdyn->n_active = (uint8_t)qlen;
    sdyn->phys_valid = 0;
    sdyn->m_has_dint = 0;
    sdyn->m_has_sint = 0;
    sblk->has_trap_tunnel = (uint8_t)has_trap_tunnel;
    {
        __mmask8 m_lt = sblk->m_xpart_lt05;
        __mmask8 m_gt = sblk->m_xpart_gt05;
        if (m_lt == 0xFF) sblk->xpart_mode = 0;
        else if (m_gt == 0xFF) sblk->xpart_mode = 1;
        else if ((m_lt | m_gt) == 0) sblk->xpart_mode = 2;
        else sblk->xpart_mode = 3;
    }

    int has_opt_dc = sblk->has_ud ||
                     ((sblk->m_nf_ne1 | sblk->m_cdsc_bd | sblk->m_has_a1 | sblk->m_lambda |
                       sblk->m_pdiblb | sblk->m_pditsd | sblk->m_vtl) != 0);
    size_t n_params = !has_trap_tunnel ? (has_opt_dc ? B4_NUM_PARAM_NO_TT : B4_NUM_PARAM_FAST)
                    : (sblk->m_tt_unmerged ? B4_NUM_PARAM_V8 : B4_NUM_PARAM_TT_MERGED);
    v8d *dst_v = (v8d *)sblk;
    const double *p0 = rows[0]->p, *p1 = rows[1]->p, *p2 = rows[2]->p, *p3 = rows[3]->p;
    const double *p4 = rows[4]->p, *p5 = rows[5]->p, *p6 = rows[6]->p, *p7 = rows[7]->p;
    size_t g = 0;
    for (; g + 8 <= n_params; g += 8) {
        b4_transpose_8x8(p0 + g, p1 + g, p2 + g, p3 + g,
                         p4 + g, p5 + g, p6 + g, p7 + g,
                         dst_v + g);
    }
    if (g < n_params) {
        v8d tmp[8];
        b4_transpose_8x8(p0 + g, p1 + g, p2 + g, p3 + g,
                         p4 + g, p5 + g, p6 + g, p7 + g,
                         tmp);
        size_t rem = n_params - g;
        for (size_t i = 0; i < rem; i++)
            dst_v[g + i] = tmp[i];
    }

    __mmask8 q_mask = (__mmask8)((1u << qlen) - 1u);
    int reuse_hist = ((q->hist_mask & q_mask) == q_mask);
    if (reuse_hist) {
        for (int k = qlen; k < 8; k++) {
            q->hb[k] = q->hb[0];
            q->hg[k] = q->hg[0];
            q->hd[k] = q->hd[0];
        }
        sdyn->hist_b = v8_load(q->hb);
        sdyn->hist_g = v8_load(q->hg);
        sdyn->hist_d = v8_load(q->hd);
    }

    bsim4_avx512_eval_block_rhs_only(sblk, sdyn,
                                     v8_load(q->vds), v8_load(q->vgs), v8_load(q->vbs),
                                     ckt->CKTgmin, reuse_hist, ag0, ag1, ag2, ag3,
                                     is_gear3, is_gear2, is_trap2, s0, s1, s2, s3);

    const double * restrict rhsOld = ckt->CKTrhsOld;
    for (int k = 0; k < qlen; k++) {
        int bi = q->src_bi[k];
        int dl = (int)q->src_lane[k];
        const BSIM4Avx512Block * restrict blk = &blocks[bi];
        BSIM4Avx512Dyn * restrict d = &dyn[bi];

        double rd_k = sdyn->st_rhsd[k];
        double rg_k = sdyn->st_rhsg[k];
        double rb_k = sdyn->st_rhsb[k];
        double rs_k = sdyn->st_rhss[k];
        int dn = d->dNodePrime[dl];
        int gn = d->gNodePrime[dl];
        int sn = d->sNodePrime[dl];
        int bn = d->bNodePrime[dl];
        if (dn) my_rhs[dn] += rd_k;
        if (gn) my_rhs[gn] -= rg_k;
        if (bn) my_rhs[bn] += rb_k;
        if (sn) my_rhs[sn] += rs_k;
        if (d->m_has_dint & (1u << dl)) {
            B4P(instance) *here = InstArray[blk->instIdx[dl]];
            int d_ext = here->B4P(dNode);
            double mgd = ((const double *)&blk->mgd)[dl];
            double id_ser = mgd * (rhsOld[d_ext] - rhsOld[dn]);
            if (d_ext) my_rhs[d_ext] -= id_ser;
            if (dn)    my_rhs[dn]    += id_ser;
        }
        if (d->m_has_sint & (1u << dl)) {
            B4P(instance) *here = InstArray[blk->instIdx[dl]];
            int s_ext = here->B4P(sNode);
            double mgs = ((const double *)&blk->mgs)[dl];
            double is_ser = mgs * (rhsOld[s_ext] - rhsOld[sn]);
            if (s_ext) my_rhs[s_ext] -= is_ser;
            if (sn)    my_rhs[sn]    += is_ser;
        }

        double vds_k = q->vds[k], vgs_k = q->vgs[k], vbs_k = q->vbs[k];

        ((double *)&d->von)[dl]        = ((const double *)&sdyn->von)[k];
        ((double *)&d->base_vds)[dl]   = ((double *)&d->last_vds)[dl] = vds_k;
        ((double *)&d->base_vgs)[dl]   = ((double *)&d->last_vgs)[dl] = vgs_k;
        ((double *)&d->base_vbs)[dl]   = ((double *)&d->last_vbs)[dl] = vbs_k;
        ((double *)&d->base_Idtot)[dl] = ((double *)&d->Idtot)[dl]    = ((const double *)&sdyn->Idtot)[k];
        ((double *)&d->base_Ibtot)[dl] = ((double *)&d->Ibtot)[dl]    = ((const double *)&sdyn->Ibtot)[k];

        double qb_k = ((const double *)&sdyn->qb_st)[k];
        double qg_k = ((const double *)&sdyn->qg_st)[k];
        double qd_k = ((const double *)&sdyn->qd_st)[k];
        double hb_k = ((const double *)&sdyn->hist_b)[k];
        double hg_k = ((const double *)&sdyn->hist_g)[k];
        double hd_k = ((const double *)&sdyn->hist_d)[k];
        ((double *)&d->qb_st)[dl]  = qb_k;
        ((double *)&d->qg_st)[dl]  = qg_k;
        ((double *)&d->qd_st)[dl]  = qd_k;
        ((double *)&d->hist_b)[dl] = hb_k;
        ((double *)&d->hist_g)[dl] = hg_k;
        ((double *)&d->hist_d)[dl] = hd_k;
        d->st_rhsd[dl] = rd_k;
        d->st_rhsg[dl] = rg_k;
        d->st_rhsb[dl] = rb_k;
        d->st_rhss[dl] = rs_k;

        /* Analytical RHS-only did not update Gm/Gds/Cggb: update convTestAvx slopes
         * and mark phys_valid = 0 so the next full CKTload computes fresh derivatives. */
        ((double *)&d->cd_g)[dl] = ((const double *)&sdyn->cd_g)[k];
        ((double *)&d->cd_d)[dl] = ((const double *)&sdyn->cd_d)[k];
        ((double *)&d->cd_b)[dl] = ((const double *)&sdyn->cd_b)[k];
        ((double *)&d->cb_g)[dl] = ((const double *)&sdyn->cb_g)[k];
        ((double *)&d->cb_d)[dl] = ((const double *)&sdyn->cb_d)[k];
        ((double *)&d->cb_b)[dl] = ((const double *)&sdyn->cb_b)[k];
        d->phys_mask &= (uint8_t)~(1u << dl);
        d->f32_mask &= (uint8_t)~(1u << dl);
        d->phys_valid = 0;

        d->pending_lanes--;
        if (d->pending_lanes == 0) {
            d->last_time = ckt->CKTtime;
            d->last_ag0 = ag0; d->last_ag1 = ag1; d->last_ag2 = ag2; d->last_ag3 = ag3;
            d->last_gmin = ckt->CKTgmin;
            d->last_int_mode = int_mode;
            d->last_s0 = s0; d->last_s1 = s1; d->last_s2 = s2; d->last_s3 = s3;
            d->last_active_step = ckt->CKTstat->STATaccepted;
            d->stamp_valid = 2;
        }
    }
    q->len = 0;
    q->hist_mask = 0;
}

static inline void
B4P(scatterCompactHalfDynRhsOnly)(
    const B4P(CompactQueue16) * restrict q,
    int off, int nhalf,
    const BSIM4Avx512Block * restrict blocks,
    BSIM4Avx512Dyn * restrict dyn,
    const BSIM4Avx512Dyn * restrict sdyn,
    B4P(instance) **InstArray,
    CKTcircuit *ckt,
    double * restrict my_rhs,
    double ag0, double ag1, double ag2, double ag3,
    int int_mode,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3)
{
    const int r1_ro_vecs = (int)((offsetof(BSIM4Avx512Dyn, st_v34) - offsetof(BSIM4Avx512Dyn, von)) / 64);
    const double (*src1)[8] = (const double (*)[8])&sdyn->von;
    const double (*src2)[8] = (const double (*)[8])&sdyn->hist_b;
    const double * restrict rhsOld = ckt->CKTrhsOld;

    for (int k = 0; k < nhalf; k++) {
        int bi = q->src_bi[off + k];
        int dl = (int)q->src_lane[off + k];
        const BSIM4Avx512Block * restrict blk = &blocks[bi];
        BSIM4Avx512Dyn * restrict d = &dyn[bi];

        int dn = d->dNodePrime[dl];
        int gn = d->gNodePrime[dl];
        int sn = d->sNodePrime[dl];
        int bn = d->bNodePrime[dl];
        if (dn) my_rhs[dn] += sdyn->st_rhsd[k];
        if (gn) my_rhs[gn] -= sdyn->st_rhsg[k];
        if (bn) my_rhs[bn] += sdyn->st_rhsb[k];
        if (sn) my_rhs[sn] += sdyn->st_rhss[k];
        if (d->m_has_dint & (1u << dl)) {
            B4P(instance) *here = InstArray[blk->instIdx[dl]];
            int d_ext = here->B4P(dNode);
            double mgd = ((const double *)&blk->mgd)[dl];
            double id_ser = mgd * (rhsOld[d_ext] - rhsOld[dn]);
            if (d_ext) my_rhs[d_ext] -= id_ser;
            if (dn)    my_rhs[dn]    += id_ser;
        }
        if (d->m_has_sint & (1u << dl)) {
            B4P(instance) *here = InstArray[blk->instIdx[dl]];
            int s_ext = here->B4P(sNode);
            double mgs = ((const double *)&blk->mgs)[dl];
            double is_ser = mgs * (rhsOld[s_ext] - rhsOld[sn]);
            if (s_ext) my_rhs[s_ext] -= is_ser;
            if (sn)    my_rhs[sn]    += is_ser;
        }

        double (*dst1)[8] = (double (*)[8])&d->von;
        double (*dst2)[8] = (double (*)[8])&d->hist_b;
        for (int f = 0; f < r1_ro_vecs; f++)
            dst1[f][dl] = src1[f][k];
        for (int f = 0; f < B4_DYN_R2_VECS; f++)
            dst2[f][dl] = src2[f][k];

        d->phys_mask |= (uint8_t)(1u << dl);
        d->f32_mask |= (uint8_t)(1u << dl);
        d->pending_lanes--;
        if (d->pending_lanes == 0) {
            d->last_time = ckt->CKTtime;
            d->last_ag0 = ag0; d->last_ag1 = ag1; d->last_ag2 = ag2; d->last_ag3 = ag3;
            d->last_gmin = ckt->CKTgmin;
            d->last_int_mode = int_mode;
            d->last_s0 = s0; d->last_s1 = s1; d->last_s2 = s2; d->last_s3 = s3;
            d->last_active_step = ckt->CKTstat->STATaccepted;
            d->phys_valid = (d->phys_mask == (uint8_t)((1u << d->n_active) - 1u)) ? 1 : 0;
            d->stamp_valid = 2;
        }
    }
}

static inline void
B4P(flushCompactQueue16RhsOnly)(
    B4P(CompactQueue16) * restrict q,
    int has_trap_tunnel,
    const BSIM4Avx512Block * restrict blocks,
    const BSIM4Avx512Inst * restrict insts,
    const BSIM4Avx512InstF32 * restrict f32_insts,
    BSIM4Avx512Dyn * restrict dyn,
    B4P(instance) **InstArray,
    CKTcircuit *ckt,
    double * restrict my_rhs,
    double ag0, double ag1, double ag2, double ag3,
    int is_gear3, int is_gear2, int is_trap2, int int_mode,
    double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3)
{
    const int qlen = q->len;
    if (qlen <= 0)
        return;

    BSIM4Avx512BlockHalfF32 shf0, shf1;
    BSIM4Avx512Block sblk0, sblk1;
    BSIM4Avx512Dyn sdyn0, sdyn1;

    int n0 = (qlen <= 8) ? qlen : 8;
    for (int k = n0; k < 8; k++) {
        q->vds[k] = q->vds[0];
        q->vgs[k] = q->vgs[0];
        q->vbs[k] = q->vbs[0];
    }
    B4P(packCompactHalfF32)(q, 0, n0, has_trap_tunnel, insts, f32_insts, dyn,
                            &shf0, &sblk0, &sdyn0);
    uint16_t m0_mask = (uint16_t)((1u << n0) - 1u);
    int reuse0 = ((q->hist_mask & m0_mask) == m0_mask);
    if (reuse0) {
        for (int k = n0; k < 8; k++) {
            q->hb[k] = q->hb[0];
            q->hg[k] = q->hg[0];
            q->hd[k] = q->hd[0];
        }
        sdyn0.hist_b = v8_load(q->hb);
        sdyn0.hist_g = v8_load(q->hg);
        sdyn0.hist_d = v8_load(q->hd);
    }

    if (qlen <= 8) {
        v8d vds0 = v8_load(q->vds), vgs0 = v8_load(q->vgs), vbs0 = v8_load(q->vbs);
        bsim4_avx512_eval_pair16_f32_rhs_only(
            &sblk0, &sblk0, &shf0, &shf0, &sdyn0, &sdyn0,
            vds0, vgs0, vbs0, vds0, vgs0, vbs0,
            ckt->CKTgmin, reuse0, reuse0,
            ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2, s0, s1, s2, s3);
        B4P(scatterCompactHalfDynRhsOnly)(q, 0, n0, blocks, dyn, &sdyn0, InstArray, ckt,
                                          my_rhs, ag0, ag1, ag2, ag3,
                                          int_mode, s0, s1, s2, s3);
    } else {
        int n1 = qlen - 8;
        for (int k = 8 + n1; k < 16; k++) {
            q->vds[k] = q->vds[8];
            q->vgs[k] = q->vgs[8];
            q->vbs[k] = q->vbs[8];
        }
        B4P(packCompactHalfF32)(q, 8, n1, has_trap_tunnel, insts, f32_insts, dyn,
                                &shf1, &sblk1, &sdyn1);
        uint16_t m1_mask = (uint16_t)(((1u << n1) - 1u) << 8);
        int reuse1 = ((q->hist_mask & m1_mask) == m1_mask);
        if (reuse1) {
            for (int k = 8 + n1; k < 16; k++) {
                q->hb[k] = q->hb[8];
                q->hg[k] = q->hg[8];
                q->hd[k] = q->hd[8];
            }
            sdyn1.hist_b = v8_load(q->hb + 8);
            sdyn1.hist_g = v8_load(q->hg + 8);
            sdyn1.hist_d = v8_load(q->hd + 8);
        }

        bsim4_avx512_eval_pair16_f32_rhs_only(
            &sblk0, &sblk1, &shf0, &shf1, &sdyn0, &sdyn1,
            v8_load(q->vds), v8_load(q->vgs), v8_load(q->vbs),
            v8_load(q->vds + 8), v8_load(q->vgs + 8), v8_load(q->vbs + 8),
            ckt->CKTgmin, reuse0, reuse1,
            ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2, s0, s1, s2, s3);
        B4P(scatterCompactHalfDynRhsOnly)(q, 0, 8, blocks, dyn, &sdyn0, InstArray, ckt,
                                          my_rhs, ag0, ag1, ag2, ag3,
                                          int_mode, s0, s1, s2, s3);
        B4P(scatterCompactHalfDynRhsOnly)(q, 8, n1, blocks, dyn, &sdyn1, InstArray, ckt,
                                          my_rhs, ag0, ag1, ag2, ag3,
                                          int_mode, s0, s1, s2, s3);
    }
    q->len = 0;
    q->hist_mask = 0;
}

/*
 * Second-order curvature hit mask for RHS-Only Delta-Chord BSIM4 evaluation:
 * Because bsim4_avx512_cached_rhs_only already evaluates the exact 1st-order Taylor
 * expansion I(V0) + G*(V - base_V) and Q(V0) + C*(V - base_V), the residual error is
 * purely 2nd-order (~16 * G * dv^2 and ~2.5 * ag0 * C * dv^2). Bound both well below reltol/abstol!
 */
static inline __mmask8
B4P(roLaneCacheHitMask)(
    const BSIM4Avx512Dyn * restrict d,
    v8d vds, v8d vgs, v8d vbs,
    double dv_cap,
    double ag0,
    double reltol,
    double abstol,
    __mmask8 active_mask,
    __mmask8 * exact_zero_step_out)
{
    v8d dvds_b = v8_abs(vds - d->base_vds);
    v8d dvgs_b = v8_abs(vgs - d->base_vgs);
    v8d dvbs_b = v8_abs(vbs - d->base_vbs);
    v8d dv_b   = v8_max(dvds_b, v8_max(dvgs_b, dvbs_b));

    v8d dv_s = v8_max(v8_abs(vds - d->last_vds),
               v8_max(v8_abs(vgs - d->last_vgs), v8_abs(vbs - d->last_vbs)));
    __mmask8 ez = v8_le(dv_s, v8_set1(1.0e-13)) & v8_le(dv_b, v8_set1(dv_cap)) & active_mask;
    if (ez == active_mask && (v8_le(dv_b, v8_set1(1.0e-13)) & active_mask) == active_mask) {
        *exact_zero_step_out = ez;
        return ez;
    }

    __mmask8 m_box = v8_le(dv_b, v8_set1(dv_cap)) & active_mask;
    if (!m_box) {
        *exact_zero_step_out = 0;
        return 0;
    }
    __mmask8 non_tiny = (v8_gt(v8_abs(vds), v8_set1(1.0e-11)) | v8_gt(v8_abs(d->base_vds), v8_set1(1.0e-11)));
    __mmask8 m_flip = (v8_ge(vds, v8_set1(0.0)) ^ v8_ge(d->base_vds, v8_set1(0.0))) & non_tiny & m_box;
    m_box &= ~m_flip;
    if (!m_box) {
        *exact_zero_step_out = 0;
        return 0;
    }

    v8d dv2 = dv_b * dv_b;
    v8d g_sum = v8_abs(d->cd_g) + v8_abs(d->cd_d) + v8_abs(d->cd_b)
              + v8_abs(d->cb_g) + v8_abs(d->cb_d) + v8_abs(d->cb_b);
    v8d c_sum = v8_abs(d->Cggb) + v8_abs(d->Cgdb) + v8_abs(d->Cgsb)
              + v8_abs(d->Cdgb) + v8_abs(d->Cddb) + v8_abs(d->Cdsb);
    v8d err2 = (v8_set1(16.0) * g_sum + v8_set1(2.5 * ag0) * c_sum) * dv2;
    v8d i_ref = v8_max(v8_abs(d->base_Idtot), v8_abs(d->base_Ibtot));
    v8d tol_i = v8_set1(0.12 * reltol) * i_ref + v8_set1(0.25 * abstol);
    __mmask8 hit = m_box & v8_le(err2, tol_i);
    *exact_zero_step_out = v8_le(dv_s, v8_set1(1.0e-13)) & hit;
    return hit;
}

/*
 * RHS-Only 8-wide AVX-512 BSIM4 range evaluator for Delta-Form Chord iterations:
 * Accumulates exact nodal KCL residual -F_mos(CKTrhsOld) into my_rhs without
 * evaluating partial derivatives or scattering any matrix entries into KLUmatrixAx,
 * while dispatching exp_fast digital cells to zero-gather 2D Hermite LUT!
 */
static inline int
B4P(evalAvxRangeListRhsOnly)(
    const BSIM4Avx512Block * restrict blocks,
    BSIM4Avx512Dyn * restrict dyn,
    int nBlocks,
    const int * restrict active_list,
    int n_iter_blks,
    B4P(instance) **InstArray,
    CKTcircuit *ckt,
    double * restrict my_rhs)
{
    static _Thread_local int ro_compact_init = 0;
    static _Thread_local int ro_compact_max = 6;
    static _Thread_local int ro_f32_allow = 1;
    static _Thread_local int ro_f32_max_it_ov = 0;
    static _Thread_local int ro_f32_dig_only = 1;
    if (!ro_compact_init) {
        if (getenv("NGSPICE_NO_LANE_COMPACT") != NULL)
            ro_compact_max = 0;
        if (b4_env_fp32_disabled())
            ro_f32_allow = 0;
        const char *ef = getenv("NGSPICE_SC_FP32_ITERS");
        ro_f32_max_it_ov = (ef && *ef) ? atoi(ef) : 0;
        const char *ea = getenv("NGSPICE_FP32_ALLOW_ANA");
        if (ea && ea[0] == '1')
            ro_f32_dig_only = 0;
        ro_compact_init = 1;
    }

    const double * restrict rhsOld = ckt->CKTrhsOld;
    double * restrict s0 = ckt->CKTstate0;
    const double * restrict s1 = ckt->CKTstate1;
    const double * restrict s2 = ckt->CKTstate2;
    const double * restrict s3 = ckt->CKTstate3;
    const int is_pred  = ((ckt->CKTmode & MODEINITPRED) != 0);
    const int is_gear3 = (ckt->CKTintegrateMethod == GEAR && ckt->CKTorder == 3);
    const int is_gear2 = (ckt->CKTintegrateMethod == GEAR && ckt->CKTorder == 2);
    const int is_trap2 = (ckt->CKTintegrateMethod == TRAPEZOIDAL && ckt->CKTorder == 2);
    const int int_mode = is_gear3 ? 3 : (is_gear2 ? 2 : (is_trap2 ? 1 : 0));
    const double ag0 = ckt->CKTag[0];
    const double ag1 = ckt->CKTag[1];
    const double ag2 = ckt->CKTag[2];
    const double ag3 = ckt->CKTag[3];
    const double vtol = B4P(avxBypassTol)(ckt);
    const double ro_dv_cap_dig = (B4_CKT_EXP_FAST(ckt) && ckt->CKTreltol <= 2.0e-3) ? 2.0e-3 : 1.0e-3;
    const double ro_dv_cap_ana = 1.0e-3;
    const double reltol = ckt->CKTreltol;
    const double abstol = ckt->CKTabstol;
    const int is_msd_med = (B4_CKT_EXP_FAST(ckt) != 0 && B4_CKT_ADEV_FLAG(ckt) != 0 && ckt->CKTmaxEqNum >= 700);
    const int exp_fast_mode = B4_CKT_EXP_FAST(ckt) ? (((ckt->CKTmaxEqNum >= 1150 || is_msd_med) && nBlocks < 1024) ? 2 : 1) : 0;
    const double xfact = is_pred ? (ckt->CKTdelta / ckt->CKTdeltaOld[1]) : 0.0;
    const double one_p_xf = 1.0 + xfact;

    static _Thread_local const BSIM4Avx512Block *s_ro_blks = NULL;
    static _Thread_local double s_ro_time = -1.0;
    static _Thread_local double s_ro_ag0  = -1.0;
    static _Thread_local long   s_ro_acc  = -1;
    static _Thread_local int    s_ro_iter = 0;
    {
        long acc = ckt->CKTstat ? ckt->CKTstat->STATaccepted : 0;
        if (is_pred || s_ro_blks != blocks || s_ro_time != ckt->CKTtime || s_ro_ag0 != ag0 || s_ro_acc != acc) {
            s_ro_blks = blocks;
            s_ro_time = ckt->CKTtime;
            s_ro_ag0  = ag0;
            s_ro_acc  = acc;
            s_ro_iter = 0;
        } else {
            s_ro_iter++;
        }
    }
    const int is_sc_coarse = (B4_CKT_EXP_FAST(ckt) != 0 && !(ckt->CKTmode & MODEUIC) &&
                              ckt->CKTmaxStep >= 5.0e-9 && ckt->CKTmaxStep <= 50.0e-9 &&
                              ckt->CKTreltol <= 3.0e-3);
    const int eff_f32_it = (ro_f32_max_it_ov > 0) ? ro_f32_max_it_ov : (is_sc_coarse ? 12 : 4);
    const int use_f32x16 = (NGSPICE_OPT_BSIM4_FP32 && B4_CKT_EXP_FAST(ckt) != 0 && (ckt->CKTmaxEqNum >= 1150 || is_msd_med) && nBlocks >= 16 &&
                            ro_f32_allow && blocks != NULL &&
                            B4P(AvxF32ReadyBlocks) == blocks &&
                            s_ro_iter < eff_f32_it && ag0 <= 1.5e12);
    const size_t inst_bytes = (nBlocks > 4) ? ((size_t)nBlocks * 8u * sizeof(BSIM4Avx512Inst)) : 0u;
    const BSIM4Avx512Inst * restrict insts = (const BSIM4Avx512Inst *)(blocks + nBlocks);
    const BSIM4Avx512BlockHalfF32 * restrict hf_blocks =
        use_f32x16 ? (const BSIM4Avx512BlockHalfF32 *)((const char *)(blocks + nBlocks) + inst_bytes) : NULL;
    const BSIM4Avx512InstF32 * restrict f32_insts =
        (use_f32x16 && nBlocks > 4) ? (const BSIM4Avx512InstF32 *)(hf_blocks + nBlocks) : NULL;

    B4P(CompactQueue) q[2];
    q[0].len = 0; q[0].hist_mask = 0;
    q[1].len = 0; q[1].hist_mask = 0;
    B4P(CompactQueue16) q16[2];
    q16[0].len = 0; q16[0].hist_mask = 0;
    q16[1].len = 0; q16[1].hist_mask = 0;
    struct {
        int bi;
        int same_step;
        v8d vds, vgs, vbs;
    } pend[2];
    pend[0].bi = -1;
    pend[1].bi = -1;
    B4P(Lut2dQueue) qlut;
    qlut.len = 0; qlut.hist_mask = 0;
    BSIM4AvxLutSet *lut_set = (B4_CKT_EXP_FAST(ckt) && nBlocks > 0)
                            ? (BSIM4AvxLutSet *)blocks[0].lutSet : NULL;
    BSIM4Avx512Block sblk;
    BSIM4Avx512Dyn sdyn;
    sblk.is_v6 = B4_IS_V6;

    int i_start = 0, i_end = n_iter_blks;
#ifdef USE_OMP
    if (omp_in_parallel()) {
        int nt = omp_get_num_threads();
        int tid = omp_get_thread_num();
        i_start = (int)(((long long)tid * n_iter_blks) / nt);
        i_end   = (int)(((long long)(tid + 1) * n_iter_blks) / nt);
    }
#endif
    for (int ii = i_start; ii < i_end; ii++) {
        int bi = active_list ? active_list[ii] : ii;
        const BSIM4Avx512Block * restrict blk = &blocks[bi];
        BSIM4Avx512Dyn * restrict d = &dyn[bi];
        const int nact = d->n_active;
        const __mmask8 active_mask = (__mmask8)((1u << nact) - 1u);
        const int blk_use_f32 = (use_f32x16 && (!ro_f32_dig_only || d->is_digital_blk != 0));
        const double blk_vtol = (blk_use_f32 && vtol > 0.0 && vtol < 1.0e-5) ? 1.0e-5 : vtol;
        const __mmask8 f32_reject = blk_use_f32 ? 0 : (__mmask8)d->f32_mask;

        double a_vds[8], a_vgs[8], a_vbs[8];
        double a_s0_vds[8], a_s0_vgs[8], a_s0_vbs[8], a_s0_vbd[8];
        v8d vds, vgs, vbs, vds_raw, vgs_raw, vbs_raw;
        v8d s0_vds, s0_vgs, s0_vbs, s0_vbd;
        __mmask8 chk_mask = 0;

        int same_step = (!is_pred && (d->stamp_valid != 0) &&
            d->last_time == ckt->CKTtime &&
            d->last_ag0 == ag0 && d->last_ag1 == ag1 && d->last_ag2 == ag2 &&
            (!is_gear3 || d->last_ag3 == ag3) &&
            d->last_gmin == ckt->CKTgmin && d->last_int_mode == int_mode &&
            d->last_s0 == s0 && d->last_s1 == s1 && d->last_s2 == s2 &&
            (!is_gear3 || d->last_s3 == s3));

        B4P(gatherRawVoltages)(d, rhsOld, &vds_raw, &vgs_raw, &vbs_raw);

        /* Fast same-step stationary / small-dv bypass (skips CKTstate0 read & BSIM4 physics!) */
        const double ro_dv_cap = d->is_digital_blk ? ro_dv_cap_dig : ro_dv_cap_ana;
        if (same_step && vtol >= 0.0) {
            if ((d->phys_mask & active_mask) == active_mask && (f32_reject & active_mask) == 0) {
                __mmask8 ez_mask = 0;
                __mmask8 hm = B4P(roLaneCacheHitMask)(d, vds_raw, vgs_raw, vbs_raw,
                                                      ro_dv_cap, ag0, reltol, abstol,
                                                      active_mask, &ez_mask);
                if (hm == active_mask) {
                    double trd[8], trg[8], trb[8], trs[8];
                    bsim4_avx512_cached_rhs_only(blk, d, vds_raw, vgs_raw, vbs_raw,
                                                 1, (ez_mask != active_mask),
                                                 ag0, ag1, ag2, ag3,
                                                 is_gear3, is_gear2, is_trap2,
                                                 s0, s1, s2, s3,
                                                 trd, trg, trb, trs);
                    if (ez_mask != active_mask)
                        d->last_active_step = ckt->CKTstat->STATaccepted;
                    B4P(stampAvxRhsOnly)(blk, d, InstArray, rhsOld, my_rhs, trd, trg, trb, trs);
                    continue;
                }
            } else if (d->stamp_valid == 2 && d->phys_mask == 0) {
                v8d dv_s = v8_max(v8_abs(vds_raw - d->last_vds),
                           v8_max(v8_abs(vgs_raw - d->last_vgs), v8_abs(vbs_raw - d->last_vbs)));
                if ((v8_le(dv_s, v8_set1(1.0e-13)) & active_mask) == active_mask) {
                    B4P(stampAvxRhsOnly)(blk, d, InstArray, rhsOld, my_rhs,
                                         d->st_rhsd, d->st_rhsg, d->st_rhsb, d->st_rhss);
                    continue;
                }
            }
        }

        if (same_step) {
            /* Zero-state-chase: on same_step, s0[st+0..3] is bit-identical to d->last_v*! */
            s0_vds = d->last_vds;
            s0_vgs = d->last_vgs;
            s0_vbs = d->last_vbs;
            s0_vbd = s0_vbs - s0_vds;
            vds = vds_raw;
            vgs = vgs_raw;
            vbs = vbs_raw;
        } else
#ifndef PREDICTOR
        if (is_pred && !B4_CKT_TA_PRED_ACTIVE(ckt)) {
            double ptol = ckt->CKTvoltTol;
            for (int lane = 0; lane < nact; lane++) {
                int st = d->stateBase[lane];
                double s1_vds = s1[st + 3], s1_vgs = s1[st + 2], s1_vbs = s1[st + 1];
                double s2_vds = s2[st + 3], s2_vgs = s2[st + 2], s2_vbs = s2[st + 1];
                double s1_vbd = s1_vbs - s1_vds;
                s0[st + 3] = a_s0_vds[lane] = s1_vds;
                s0[st + 2] = a_s0_vgs[lane] = s1_vgs;
                s0[st + 1] = a_s0_vbs[lane] = s1_vbs;
                s0[st + 0] = a_s0_vbd[lane] = s1_vbd;
                if (fabs(s1_vds - s2_vds) <= ptol &&
                    fabs(s1_vgs - s2_vgs) <= ptol &&
                    fabs(s1_vbs - s2_vbs) <= ptol) {
                    a_vds[lane] = s1_vds;
                    a_vgs[lane] = s1_vgs;
                    a_vbs[lane] = s1_vbs;
                } else {
                    a_vds[lane] = one_p_xf * s1_vds - xfact * s2_vds;
                    a_vgs[lane] = one_p_xf * s1_vgs - xfact * s2_vgs;
                    a_vbs[lane] = one_p_xf * s1_vbs - xfact * s2_vbs;
                }
            }
            for (int lane = nact; lane < 8; lane++) {
                a_vds[lane] = a_vds[0];
                a_vgs[lane] = a_vgs[0];
                a_vbs[lane] = a_vbs[0];
                a_s0_vbd[lane] = a_s0_vbd[0];
                a_s0_vbs[lane] = a_s0_vbs[0];
                a_s0_vgs[lane] = a_s0_vgs[0];
                a_s0_vds[lane] = a_s0_vds[0];
            }
            vds = v8_load(a_vds);
            vgs = v8_load(a_vgs);
            vbs = v8_load(a_vbs);
            s0_vds = v8_load(a_s0_vds);
            s0_vgs = v8_load(a_s0_vgs);
            s0_vbs = v8_load(a_s0_vbs);
            s0_vbd = v8_load(a_s0_vbd);
        } else
#endif
        if (is_pred) {
            if (d->stamp_valid && d->last_s0 == s1 && d->last_s1 == s2 &&
                fabs((ckt->CKTtime - ckt->CKTdelta) - d->last_time) <= 0.25 * ckt->CKTdelta) {
                s0_vds = d->last_vds;
                s0_vgs = d->last_vgs;
                s0_vbs = d->last_vbs;
                s0_vbd = s0_vbs - s0_vds;
            } else {
                for (int lane = 0; lane < nact; lane++) {
                    int st = d->stateBase[lane];
                    double s1_vds = s1[st + 3], s1_vgs = s1[st + 2], s1_vbs = s1[st + 1];
                    double s1_vbd = s1_vbs - s1_vds;
                    s0[st + 3] = a_s0_vds[lane] = s1_vds;
                    s0[st + 2] = a_s0_vgs[lane] = s1_vgs;
                    s0[st + 1] = a_s0_vbs[lane] = s1_vbs;
                    s0[st + 0] = a_s0_vbd[lane] = s1_vbd;
                }
                for (int lane = nact; lane < 8; lane++) {
                    a_s0_vbd[lane] = a_s0_vbd[0];
                    a_s0_vbs[lane] = a_s0_vbs[0];
                    a_s0_vgs[lane] = a_s0_vgs[0];
                    a_s0_vds[lane] = a_s0_vds[0];
                }
                s0_vds = v8_load(a_s0_vds);
                s0_vgs = v8_load(a_s0_vgs);
                s0_vbs = v8_load(a_s0_vbs);
                s0_vbd = v8_load(a_s0_vbd);
            }
            vds = vds_raw;
            vgs = vgs_raw;
            vbs = vbs_raw;
        } else {
            for (int lane = 0; lane < nact; lane++) {
                int st = d->stateBase[lane];
                a_s0_vbd[lane] = s0[st + 0];
                a_s0_vbs[lane] = s0[st + 1];
                a_s0_vgs[lane] = s0[st + 2];
                a_s0_vds[lane] = s0[st + 3];
            }
            for (int lane = nact; lane < 8; lane++) {
                a_s0_vbd[lane] = a_s0_vbd[0];
                a_s0_vbs[lane] = a_s0_vbs[0];
                a_s0_vgs[lane] = a_s0_vgs[0];
                a_s0_vds[lane] = a_s0_vds[0];
            }
            s0_vds = v8_load(a_s0_vds);
            s0_vgs = v8_load(a_s0_vgs);
            s0_vbs = v8_load(a_s0_vbs);
            s0_vbd = v8_load(a_s0_vbd);
            vds = vds_raw;
            vgs = vgs_raw;
            vbs = vbs_raw;
        }

        /* 8-wide AVX-512 DEVfetlim + DEVlimvds + DEVpnjlim (skip when dv <= 25 mV: exact identity!) */
        {
            v8d dv_lim = v8_max(v8_abs(vds - s0_vds),
                         v8_max(v8_abs(vgs - s0_vgs), v8_abs(vbs - s0_vbs)));
            if ((v8_le(dv_lim, v8_set1(0.025)) & active_mask) != active_mask) {
                v8d vgdo   = s0_vgs - s0_vds;
                v8d vbd    = vbs - vds;
                v8d vgd    = vgs - vds;
                v8d von    = d->von;

                __mmask8 m_s0_fwd = v8_ge(s0_vds, v8_set1(0.0));
                v8d vgs_f = v8_fetlim(vgs, s0_vgs, von);
                v8d vds_f = v8_limvds(vgs_f - vgd, s0_vds);

                v8d vgd_r = v8_fetlim(vgd, vgdo, von);
                v8d vds_r = -v8_limvds(-(vgs - vgd_r), -s0_vds);
                v8d vgs_r = vgd_r + vds_r;

                vgs = v8_sel(m_s0_fwd, vgs_f, vgs_r);
                vds = v8_sel(m_s0_fwd, vds_f, vds_r);

                __mmask8 m_vds_fwd = v8_ge(vds, v8_set1(0.0));
                v8d vj_in  = v8_sel(m_vds_fwd, vbs, vbd);
                v8d vj_old = v8_sel(m_vds_fwd, s0_vbs, s0_vbd);
                v8d vj_lim = v8_pnjlim(vj_in, vj_old, CONSTvt0, blk->vcrit_v, &chk_mask);
                vbs = v8_sel(m_vds_fwd, vj_lim, vj_lim + vds);
                chk_mask &= active_mask;
                if (chk_mask) {
                    int noncon_add = __builtin_popcount((unsigned int)chk_mask);
#ifdef USE_OMP
                    if (omp_in_parallel()) {
                        #pragma omp atomic
                        ckt->CKTnoncon += noncon_add;
                    } else
#endif
                    {
                        ckt->CKTnoncon += noncon_add;
                    }
                }
            }
        }

        __mmask8 any_lim = chk_mask
            | (((~v8_eq(vds, vds_raw)) | (~v8_eq(vgs, vgs_raw)) | (~v8_eq(vbs, vbs_raw))) & active_mask);

        if (__builtin_expect(any_lim != 0, 0)) {
            /* Rare limited block: evaluate full linearized block at v_lim and emit RHS - J_blk * V_raw */
            BSIM4Avx512Out out;
            bsim4_avx512_eval_block(blk, d, vds, vgs, vbs,
                                    ckt->CKTgmin, same_step, ag0, ag1, ag2, ag3,
                                    is_gear3, is_gear2, is_trap2, s0, s1, s2, s3, &out, 0, 0);
            d->last_time = ckt->CKTtime;
            d->last_ag0 = ag0; d->last_ag1 = ag1; d->last_ag2 = ag2; d->last_ag3 = ag3;
            d->last_gmin = ckt->CKTgmin;
            d->last_int_mode = int_mode;
            d->last_s0 = s0; d->last_s1 = s1; d->last_s2 = s2; d->last_s3 = s3;
            d->last_active_step = ckt->CKTstat->STATaccepted;
            d->phys_valid = 1;
            d->phys_mask = (uint8_t)active_mask;
            d->f32_mask = 0;
            d->reanchor_cnt = 0;
            d->reanchor_drift = 0.0f;
            d->stamp_valid = 1;

            double mgd_arr[8], mgs_arr[8];
            if (d->m_has_dint) v8_store(mgd_arr, blk->mgd);
            if (d->m_has_sint) v8_store(mgs_arr, blk->mgs);
            for (int lane = 0; lane < nact; lane++) {
                int dn = d->dNodePrime[lane];
                int gn = d->gNodePrime[lane];
                int sn = d->sNodePrime[lane];
                int bn = d->bNodePrime[lane];
                double vdp = rhsOld[dn], vgp = rhsOld[gn], vsp = rhsOld[sn], vbp = rhsOld[bn];
                double rd = d->st_rhsd[lane] - (d->st_v44[lane]*vdp + d->st_v46[lane]*vgp - d->st_v47[lane]*vsp - d->st_v48[lane]*vbp);
                double rg = -d->st_rhsg[lane] - (d->st_v34[lane]*vgp + d->st_v35[lane]*vdp + d->st_v36[lane]*vsp + d->st_v37[lane]*vbp);
                double rb = d->st_rhsb[lane] - (d->st_v58[lane]*vdp + d->st_v59[lane]*vgp + d->st_v60[lane]*vsp + d->st_v61[lane]*vbp);
                double rs = d->st_rhss[lane] - (-d->st_v51[lane]*vdp + d->st_v52[lane]*vgp + d->st_v53[lane]*vsp - d->st_v55[lane]*vbp);
                if (d->m_has_dint & (1u << lane)) {
                    B4P(instance) *here = InstArray[blk->instIdx[lane]];
                    int d_ext = here->B4P(dNode);
                    double vd_ext = rhsOld[d_ext];
                    double mgd = mgd_arr[lane];
                    rd += mgd * vd_ext;
                    if (d_ext) my_rhs[d_ext] -= mgd * (vd_ext - vdp);
                }
                if (d->m_has_sint & (1u << lane)) {
                    B4P(instance) *here = InstArray[blk->instIdx[lane]];
                    int s_ext = here->B4P(sNode);
                    double vs_ext = rhsOld[s_ext];
                    double mgs = mgs_arr[lane];
                    rs += mgs * vs_ext;
                    if (s_ext) my_rhs[s_ext] -= mgs * (vs_ext - vsp);
                }
                if (dn) my_rhs[dn] += rd;
                if (gn) my_rhs[gn] += rg;
                if (bn) my_rhs[bn] += rb;
                if (sn) my_rhs[sn] += rs;
            }
            continue;
        }

        __mmask8 hm_phys = 0, ez_no_pm = 0, ez_step_mask = 0, ez_base_mask = 0;
        if (vtol >= 0.0 && d->last_gmin == ckt->CKTgmin) {
            if (same_step) {
                __mmask8 pm = (__mmask8)(active_mask & d->phys_mask & ~f32_reject);
                if (pm)
                    hm_phys = B4P(roLaneCacheHitMask)(d, vds, vgs, vbs, ro_dv_cap, ag0, reltol, abstol, pm, &ez_step_mask);
                __mmask8 no_pm = (__mmask8)(active_mask & ~(active_mask & d->phys_mask));
                if (no_pm && d->stamp_valid == 2) {
                    v8d dv_s = v8_max(v8_abs(vds - d->last_vds),
                               v8_max(v8_abs(vgs - d->last_vgs), v8_abs(vbs - d->last_vbs)));
                    ez_no_pm = v8_le(dv_s, v8_set1(1.0e-13)) & no_pm;
                }
            } else if (d->phys_valid) {
                hm_phys = B4P(laneCacheHitMask)(d, vds, vgs, vbs, blk_vtol, reltol, abstol, ag0, exp_fast_mode, active_mask, &ez_step_mask, &ez_base_mask);
                hm_phys &= (__mmask8)~f32_reject;
            } else if (d->stamp_valid == 2 && d->phys_mask == 0) {
                v8d dv_s = v8_max(v8_abs(vds - d->last_vds),
                           v8_max(v8_abs(vgs - d->last_vgs), v8_abs(vbs - d->last_vbs)));
                v8d dv_b = v8_max(v8_abs(vds - d->base_vds),
                           v8_max(v8_abs(vgs - d->base_vgs), v8_abs(vbs - d->base_vbs)));
                __mmask8 ez_all = v8_le(dv_s, v8_set1(1.0e-13)) & v8_le(dv_b, v8_set1(1.0e-13)) & active_mask;
                if (ez_all == active_mask)
                    ez_no_pm = ez_all;
            }
            if ((hm_phys | ez_no_pm) == active_mask) {
                if (hm_phys == active_mask) {
                    double trd[8], trg[8], trb[8], trs[8];
                    bsim4_avx512_cached_rhs_only(blk, d, vds, vgs, vbs,
                                                 same_step, (ez_step_mask != active_mask),
                                                 ag0, ag1, ag2, ag3,
                                                 is_gear3, is_gear2, is_trap2,
                                                 s0, s1, s2, s3,
                                                 trd, trg, trb, trs);
                    B4P(stampAvxRhsOnly)(blk, d, InstArray, rhsOld, my_rhs, trd, trg, trb, trs);
                } else {
                    if (hm_phys) {
                        double trd[8], trg[8], trb[8], trs[8];
                        bsim4_avx512_cached_rhs_only_mask(blk, d, vds, vgs, vbs,
                                                          same_step, ((hm_phys & ~ez_step_mask) != 0),
                                                          ag0, ag1, ag2, ag3,
                                                          is_gear3, is_gear2, is_trap2,
                                                          s0, s1, s2, s3, hm_phys,
                                                          trd, trg, trb, trs);
                        B4P(stampAvxRhsOnlyMask)(blk, d, InstArray, rhsOld, my_rhs, hm_phys, trd, trg, trb, trs);
                    }
                    if (ez_no_pm) {
                        if (same_step) {
                            B4P(stampAvxRhsOnlyMask)(blk, d, InstArray, rhsOld, my_rhs, ez_no_pm,
                                                     d->st_rhsd, d->st_rhsg, d->st_rhsb, d->st_rhss);
                        } else {
                            double trd2[8], trg2[8], trb2[8], trs2[8];
                            bsim4_avx512_ro_zero_step_cross_mask(blk, d, ag0, ag1, ag2, ag3,
                                                                 is_gear3, is_gear2, is_trap2,
                                                                 s0, s1, s2, s3, ez_no_pm,
                                                                 trd2, trg2, trb2, trs2);
                            B4P(stampAvxRhsOnly)(blk, d, InstArray, rhsOld, my_rhs,
                                                 trd2, trg2, trb2, trs2);
                        }
                    }
                }
                if ((hm_phys & ~ez_step_mask) != 0)
                    d->last_active_step = ckt->CKTstat->STATaccepted;
                if (!same_step) {
                    d->last_time = ckt->CKTtime;
                    d->last_ag0 = ag0; d->last_ag1 = ag1; d->last_ag2 = ag2; d->last_ag3 = ag3;
                    d->last_int_mode = int_mode;
                    d->last_s0 = s0; d->last_s1 = s1; d->last_s2 = s2; d->last_s3 = s3;
                    d->stamp_valid = 2;
                }
                continue;
            }
        }
        __mmask8 hm = (__mmask8)(hm_phys | ez_no_pm);

        __mmask8 miss_mask = active_mask & ~hm;
        int n_miss = __builtin_popcount((unsigned int)miss_mask);
        __mmask8 full_lut_m = (lut_set && blk->m_lut_elig)
                            ? b4_lut2d_lane_mask(lut_set, blk, vds, vgs, active_mask)
                            : 0;

        /* Fast full-block in-place RHS-only 2D Hermite LUT (~85 cyc for 8 lanes, zero matrix scatter!) */
        if (full_lut_m == active_mask && n_miss >= 2) {
            if (b4_lut2d_eval_core_rhs_only(lut_set, blk->lutGeomId, blk, blk->vth0_signed, d,
                                            vds, vgs, vbs, ckt->CKTgmin, same_step, ag0, ag1, ag2, ag3,
                                            is_gear3, is_gear2, is_trap2, s0, s1, s2, s3)) {
                d->last_time = ckt->CKTtime;
                d->last_ag0 = ag0; d->last_ag1 = ag1; d->last_ag2 = ag2; d->last_ag3 = ag3;
                d->last_gmin = ckt->CKTgmin;
                d->last_int_mode = int_mode;
                d->last_s0 = s0; d->last_s1 = s1; d->last_s2 = s2; d->last_s3 = s3;
                d->last_active_step = ckt->CKTstat->STATaccepted;
                d->phys_valid = 1;
                d->phys_mask = (uint8_t)active_mask;
                d->f32_mask = 0;
                d->reanchor_cnt = 0;
                d->reanchor_drift = 0.0f;
                d->stamp_valid = 2;
                B4P(stampAvxRhsOnly)(blk, d, InstArray, rhsOld, my_rhs,
                                     d->st_rhsd, d->st_rhsg, d->st_rhsb, d->st_rhss);
                continue;
            }
        }

        __mmask8 lut_m = full_lut_m & miss_mask;
        const int blk_ro_compact = (nBlocks > 4 && ro_compact_max > 0) ? (blk_use_f32 ? 3 : ro_compact_max) : 0;
        if ((hm && n_miss <= blk_ro_compact) ||
            (lut_m && __builtin_popcount((unsigned int)lut_m) >= 4)) {
            if (hm_phys) {
                double trd[8], trg[8], trb[8], trs[8];
                bsim4_avx512_cached_rhs_only_mask(blk, d, vds, vgs, vbs,
                                                  same_step, ((hm_phys & ~ez_step_mask) != 0),
                                                  ag0, ag1, ag2, ag3,
                                                  is_gear3, is_gear2, is_trap2,
                                                  s0, s1, s2, s3, hm_phys,
                                                  trd, trg, trb, trs);
                B4P(stampAvxRhsOnlyMask)(blk, d, InstArray, rhsOld, my_rhs, hm_phys, trd, trg, trb, trs);
            }
            if (ez_no_pm) {
                B4P(stampAvxRhsOnlyMask)(blk, d, InstArray, rhsOld, my_rhs, ez_no_pm,
                                         d->st_rhsd, d->st_rhsg, d->st_rhsb, d->st_rhss);
            }

            d->pending_lanes = (uint8_t)n_miss;
            double lvds[8], lvgs[8], lvbs[8];
            v8_store(lvds, vds);
            v8_store(lvgs, vgs);
            v8_store(lvbs, vbs);
            const double *phb = (const double *)&d->hist_b;
            const double *phg = (const double *)&d->hist_g;
            const double *phd = (const double *)&d->hist_d;

            unsigned int ml = (unsigned int)lut_m;
            while (ml) {
                int lane = __builtin_ctz(ml);
                ml &= ml - 1u;
                int pos = qlut.len++;
                qlut.src_bi[pos]   = bi;
                qlut.src_lane[pos] = (uint8_t)lane;
                qlut.gid[pos]      = blk->lutGeomId[lane];
                qlut.vds[pos]      = lvds[lane];
                qlut.vgs[pos]      = lvgs[lane];
                qlut.vbs[pos]      = lvbs[lane];
                if (same_step) {
                    qlut.hist_mask |= (uint8_t)(1u << pos);
                    qlut.hb[pos] = phb[lane];
                    qlut.hg[pos] = phg[lane];
                    qlut.hd[pos] = phd[lane];
                }
                if (qlut.len == 8) {
                    B4P(flushLut2dQueueRhsOnly)(&qlut, lut_set, blocks, dyn, &sblk, &sdyn,
                                                ckt, my_rhs,
                                                ag0, ag1, ag2, ag3,
                                                is_gear3, is_gear2, is_trap2, int_mode,
                                                s0, s1, s2, s3);
                }
            }

            unsigned int mb = (unsigned int)(miss_mask & ~lut_m);
            if (mb) {
                int t = blk->has_trap_tunnel ? 1 : 0;
                if (blk_use_f32) {
                    B4P(CompactQueue16) *qt16 = &q16[t];
                    while (mb) {
                        int lane = __builtin_ctz(mb);
                        mb &= mb - 1u;
                        int pos = qt16->len++;
                        qt16->src_bi[pos]   = bi;
                        qt16->src_lane[pos] = (uint8_t)lane;
                        qt16->vds[pos]      = lvds[lane];
                        qt16->vgs[pos]      = lvgs[lane];
                        qt16->vbs[pos]      = lvbs[lane];
                        if (same_step) {
                            qt16->hist_mask |= (uint16_t)(1u << pos);
                            qt16->hb[pos] = phb[lane];
                            qt16->hg[pos] = phg[lane];
                            qt16->hd[pos] = phd[lane];
                        }
                        if (qt16->len == 16) {
                            B4P(flushCompactQueue16RhsOnly)(qt16, t, blocks, insts, f32_insts, dyn,
                                                            InstArray, ckt, my_rhs,
                                                            ag0, ag1, ag2, ag3,
                                                            is_gear3, is_gear2, is_trap2, int_mode,
                                                            s0, s1, s2, s3);
                        }
                    }
                } else {
                    B4P(CompactQueue) *qt = &q[t];
                    while (mb) {
                        int lane = __builtin_ctz(mb);
                        mb &= mb - 1u;
                        int pos = qt->len++;
                        qt->src_bi[pos]   = bi;
                        qt->src_lane[pos] = (uint8_t)lane;
                        qt->vds[pos]      = lvds[lane];
                        qt->vgs[pos]      = lvgs[lane];
                        qt->vbs[pos]      = lvbs[lane];
                        if (same_step) {
                            qt->hist_mask |= (uint8_t)(1u << pos);
                            qt->hb[pos] = phb[lane];
                            qt->hg[pos] = phg[lane];
                            qt->hd[pos] = phd[lane];
                        }
                        if (qt->len == 8) {
                            B4P(flushCompactQueueRhsOnly)(qt, t, blocks, insts, dyn, &sblk, &sdyn,
                                                          InstArray, ckt, my_rhs,
                                                          ag0, ag1, ag2, ag3,
                                                          is_gear3, is_gear2, is_trap2, int_mode,
                                                          s0, s1, s2, s3);
                        }
                    }
                }
            }
            continue;
        }

        if (blk_use_f32) {
            int t = blk->has_trap_tunnel ? 1 : 0;
            if (pend[t].bi < 0) {
                pend[t].bi = bi;
                pend[t].same_step = same_step;
                pend[t].vds = vds;
                pend[t].vgs = vgs;
                pend[t].vbs = vbs;
            } else {
                int bi0 = pend[t].bi;
                BSIM4Avx512Dyn * restrict d0 = &dyn[bi0];
                bsim4_avx512_eval_pair16_f32_rhs_only(
                    &blocks[bi0], blk, &hf_blocks[bi0], &hf_blocks[bi], d0, d,
                    pend[t].vds, pend[t].vgs, pend[t].vbs,
                    vds, vgs, vbs,
                    ckt->CKTgmin, pend[t].same_step, same_step,
                    ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2, s0, s1, s2, s3);

                d0->last_time = ckt->CKTtime;
                d0->last_ag0 = ag0; d0->last_ag1 = ag1; d0->last_ag2 = ag2; d0->last_ag3 = ag3;
                d0->last_gmin = ckt->CKTgmin;
                d0->last_int_mode = int_mode;
                d0->last_s0 = s0; d0->last_s1 = s1; d0->last_s2 = s2; d0->last_s3 = s3;
                d0->last_active_step = ckt->CKTstat->STATaccepted;
                d0->phys_valid = 1;
                d0->phys_mask = (uint8_t)((1u << d0->n_active) - 1u);
                d0->f32_mask = d0->phys_mask;
                d0->reanchor_cnt = 0;
                d0->reanchor_drift = 0.0f;
                d0->stamp_valid = 2;
                B4P(stampAvxRhsOnly)(&blocks[bi0], d0, InstArray, rhsOld, my_rhs,
                                     d0->st_rhsd, d0->st_rhsg, d0->st_rhsb, d0->st_rhss);

                d->last_time = ckt->CKTtime;
                d->last_ag0 = ag0; d->last_ag1 = ag1; d->last_ag2 = ag2; d->last_ag3 = ag3;
                d->last_gmin = ckt->CKTgmin;
                d->last_int_mode = int_mode;
                d->last_s0 = s0; d->last_s1 = s1; d->last_s2 = s2; d->last_s3 = s3;
                d->last_active_step = ckt->CKTstat->STATaccepted;
                d->phys_valid = 1;
                d->phys_mask = (uint8_t)active_mask;
                d->f32_mask = (uint8_t)active_mask;
                d->reanchor_cnt = 0;
                d->reanchor_drift = 0.0f;
                d->stamp_valid = 2;
                B4P(stampAvxRhsOnly)(blk, d, InstArray, rhsOld, my_rhs,
                                     d->st_rhsd, d->st_rhsg, d->st_rhsb, d->st_rhss);

                pend[t].bi = -1;
            }
            continue;
        }

        d->phys_valid = 0;
        d->phys_mask = 0;
        d->f32_mask = 0;
        d->reanchor_cnt = 0;
        d->reanchor_drift = 0.0f;

        /* Fast zero-derivative, zero-matrix-scatter BSIM4 I-V + Q-V evaluation */
        bsim4_avx512_eval_block_rhs_only(blk, d, vds, vgs, vbs,
                                         ckt->CKTgmin, same_step, ag0, ag1, ag2, ag3,
                                         is_gear3, is_gear2, is_trap2,
                                         s0, s1, s2, s3);
        d->last_time = ckt->CKTtime;
        d->last_ag0 = ag0; d->last_ag1 = ag1; d->last_ag2 = ag2; d->last_ag3 = ag3;
        d->last_gmin = ckt->CKTgmin;
        d->last_int_mode = int_mode;
        d->last_s0 = s0; d->last_s1 = s1; d->last_s2 = s2; d->last_s3 = s3;
        d->last_active_step = ckt->CKTstat->STATaccepted;
        d->stamp_valid = 2;
        B4P(stampAvxRhsOnly)(blk, d, InstArray, rhsOld, my_rhs,
                             d->st_rhsd, d->st_rhsg, d->st_rhsb, d->st_rhss);
    }

    if (qlut.len > 0) {
        B4P(flushLut2dQueueRhsOnly)(&qlut, lut_set, blocks, dyn, &sblk, &sdyn,
                                    ckt, my_rhs,
                                    ag0, ag1, ag2, ag3,
                                    is_gear3, is_gear2, is_trap2, int_mode,
                                    s0, s1, s2, s3);
    }
    if (use_f32x16) {
        if (q16[0].len > 0) {
            B4P(flushCompactQueue16RhsOnly)(&q16[0], 0, blocks, insts, f32_insts, dyn,
                                            InstArray, ckt, my_rhs,
                                            ag0, ag1, ag2, ag3,
                                            is_gear3, is_gear2, is_trap2, int_mode,
                                            s0, s1, s2, s3);
        }
        if (q16[1].len > 0) {
            B4P(flushCompactQueue16RhsOnly)(&q16[1], 1, blocks, insts, f32_insts, dyn,
                                            InstArray, ckt, my_rhs,
                                            ag0, ag1, ag2, ag3,
                                            is_gear3, is_gear2, is_trap2, int_mode,
                                            s0, s1, s2, s3);
        }
        if (pend[0].bi >= 0 && pend[1].bi >= 0) {
            int bi0 = pend[0].bi, bi1 = pend[1].bi;
            BSIM4Avx512Dyn * restrict d0 = &dyn[bi0];
            BSIM4Avx512Dyn * restrict d1 = &dyn[bi1];
            bsim4_avx512_eval_pair16_f32_rhs_only(
                &blocks[bi0], &blocks[bi1], &hf_blocks[bi0], &hf_blocks[bi1], d0, d1,
                pend[0].vds, pend[0].vgs, pend[0].vbs,
                pend[1].vds, pend[1].vgs, pend[1].vbs,
                ckt->CKTgmin, pend[0].same_step, pend[1].same_step,
                ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2, s0, s1, s2, s3);

            d0->last_time = ckt->CKTtime;
            d0->last_ag0 = ag0; d0->last_ag1 = ag1; d0->last_ag2 = ag2; d0->last_ag3 = ag3;
            d0->last_gmin = ckt->CKTgmin;
            d0->last_int_mode = int_mode;
            d0->last_s0 = s0; d0->last_s1 = s1; d0->last_s2 = s2; d0->last_s3 = s3;
            d0->last_active_step = ckt->CKTstat->STATaccepted;
            d0->phys_valid = 1;
            d0->phys_mask = (uint8_t)((1u << d0->n_active) - 1u);
            d0->f32_mask = d0->phys_mask;
            d0->reanchor_cnt = 0;
            d0->reanchor_drift = 0.0f;
            d0->stamp_valid = 2;
            B4P(stampAvxRhsOnly)(&blocks[bi0], d0, InstArray, rhsOld, my_rhs,
                                 d0->st_rhsd, d0->st_rhsg, d0->st_rhsb, d0->st_rhss);

            d1->last_time = ckt->CKTtime;
            d1->last_ag0 = ag0; d1->last_ag1 = ag1; d1->last_ag2 = ag2; d1->last_ag3 = ag3;
            d1->last_gmin = ckt->CKTgmin;
            d1->last_int_mode = int_mode;
            d1->last_s0 = s0; d1->last_s1 = s1; d1->last_s2 = s2; d1->last_s3 = s3;
            d1->last_active_step = ckt->CKTstat->STATaccepted;
            d1->phys_valid = 1;
            d1->phys_mask = (uint8_t)((1u << d1->n_active) - 1u);
            d1->f32_mask = d1->phys_mask;
            d1->reanchor_cnt = 0;
            d1->reanchor_drift = 0.0f;
            d1->stamp_valid = 2;
            B4P(stampAvxRhsOnly)(&blocks[bi1], d1, InstArray, rhsOld, my_rhs,
                                 d1->st_rhsd, d1->st_rhsg, d1->st_rhsb, d1->st_rhss);
        } else {
            for (int t = 0; t < 2; t++) {
                if (pend[t].bi >= 0) {
                    int bi0 = pend[t].bi;
                    BSIM4Avx512Dyn * restrict d0 = &dyn[bi0];
                    bsim4_avx512_eval_pair16_f32_rhs_only(
                        &blocks[bi0], &blocks[bi0], &hf_blocks[bi0], &hf_blocks[bi0], d0, d0,
                        pend[t].vds, pend[t].vgs, pend[t].vbs,
                        pend[t].vds, pend[t].vgs, pend[t].vbs,
                        ckt->CKTgmin, pend[t].same_step, pend[t].same_step,
                        ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2, s0, s1, s2, s3);

                    d0->last_time = ckt->CKTtime;
                    d0->last_ag0 = ag0; d0->last_ag1 = ag1; d0->last_ag2 = ag2; d0->last_ag3 = ag3;
                    d0->last_gmin = ckt->CKTgmin;
                    d0->last_int_mode = int_mode;
                    d0->last_s0 = s0; d0->last_s1 = s1; d0->last_s2 = s2; d0->last_s3 = s3;
                    d0->last_active_step = ckt->CKTstat->STATaccepted;
                    d0->phys_valid = 1;
                    d0->phys_mask = (uint8_t)((1u << d0->n_active) - 1u);
                    d0->f32_mask = d0->phys_mask;
                    d0->reanchor_cnt = 0;
                    d0->reanchor_drift = 0.0f;
                    d0->stamp_valid = 2;
                    B4P(stampAvxRhsOnly)(&blocks[bi0], d0, InstArray, rhsOld, my_rhs,
                                         d0->st_rhsd, d0->st_rhsg, d0->st_rhsb, d0->st_rhss);
                }
            }
        }
    }
    if (q[0].len > 0) {
        B4P(flushCompactQueueRhsOnly)(&q[0], 0, blocks, insts, dyn, &sblk, &sdyn,
                                      InstArray, ckt, my_rhs,
                                      ag0, ag1, ag2, ag3,
                                      is_gear3, is_gear2, is_trap2, int_mode,
                                      s0, s1, s2, s3);
    }
    if (q[1].len > 0) {
        B4P(flushCompactQueueRhsOnly)(&q[1], 1, blocks, insts, dyn, &sblk, &sdyn,
                                      InstArray, ckt, my_rhs,
                                      ag0, ag1, ag2, ag3,
                                      is_gear3, is_gear2, is_trap2, int_mode,
                                      s0, s1, s2, s3);
    }
    return 0;
}

static inline void
B4P(evalAvxRange)(
    const BSIM4Avx512Block * restrict blocks,
    BSIM4Avx512Dyn * restrict dyn,
    int nBlocks,
    B4P(instance) **InstArray,
    CKTcircuit *ckt,
    double * restrict my_ax,
    double * restrict my_rhs,
    int stamp_mode,
    int dc_only,
    int force_aos)
{
    B4P(evalAvxRangeList)(blocks, dyn, nBlocks, NULL, nBlocks, InstArray, ckt,
                          my_ax, my_rhs, stamp_mode, dc_only, force_aos);
}

/*
 * 8-wide AVX-512 convergence test over AvxBlocks + AvxDyn (zero AoS/state chase!).
 * Returns: -1 if AVX-512 convTest not applicable, 0 if all AVX blocks converged, 1 if noncon.
 */
int
B4P(convTestAvx)(GENmodel *inModel, CKTcircuit *ckt)
{
    B4P(model) *head = (B4P(model) *)inModel;
    if (!head->B4P(AvxBuilt) || !head->B4P(AvxDynValid) ||
        (!B4P(isAvxEligibleTran)(ckt) && !B4P(isAvxEligibleDcOp)(ckt)))
        return -1;
    if (head->B4P(AvxFallbackCount) != 0)
        return -1;

    const BSIM4Avx512Dyn *dyn = (const BSIM4Avx512Dyn *)head->B4P(AvxDyn);
    int nBlocks = head->B4P(AvxBlockCount);
    const double * restrict rhsOld = ckt->CKTrhsOld;
    const v8d v_reltol = v8_set1(ckt->CKTreltol);
    const v8d v_abstol = v8_set1(ckt->CKTabstol);

    const BSIM4AvxLatentState *lat = (const BSIM4AvxLatentState *)head->B4P(AvxLatent);
    const int *act_list = NULL;
    int n_iter = nBlocks;
    if (B4_CKT_MR_SUB_ACTIVE(ckt) && lat && lat->cfEpoch == B4_CKT_MR_SUB_EPOCH(ckt)) {
        act_list = lat->cfFastList;
        n_iter = lat->cfNFast;
    } else if (lat && lat->nFrozen > 0) {
        act_list = lat->activeList;
        n_iter = lat->nActive;
    }

    int noncon = 0;
#ifdef USE_OMP
    int eff_cv = ngspice_get_circuit_omp_threads(ckt, n_iter * 8, 4096);
    if (eff_cv > 32) eff_cv = 32;
    if (n_iter > 64 && eff_cv > 1) {
        #pragma omp parallel for num_threads(eff_cv) schedule(static, 64) reduction(|:noncon)
        for (int ii = 0; ii < n_iter; ii++) {
            if (noncon) continue;
            int bi = act_list ? act_list[ii] : ii;
            const BSIM4Avx512Dyn *d = &dyn[bi];
            int nact = d->n_active;
            __mmask8 active_mask = (__mmask8)((1u << nact) - 1u);
            v8d vds_r, vgs_r, vbs_r;
            B4P(gatherRawVoltages)(d, rhsOld, &vds_r, &vgs_r, &vbs_r);
            v8d delvds = vds_r - d->last_vds;
            v8d delvgs = vgs_r - d->last_vgs;
            v8d delvbs = vbs_r - d->last_vbs;
            v8d dv_max = v8_max(v8_abs(delvds), v8_max(v8_abs(delvgs), v8_abs(delvbs)));
            if ((v8_le(dv_max, v8_set1(1.0e-14)) & active_mask) == active_mask)
                continue;

            v8d cd_diff = d->cd_g * delvgs + d->cd_d * delvds + d->cd_b * delvbs;
            v8d cdhat = d->Idtot + cd_diff;
            v8d tol0 = v_reltol * v8_max(v8_abs(cdhat), v8_abs(d->Idtot)) + v_abstol;

            v8d cb_diff = d->cb_g * delvgs + d->cb_d * delvds + d->cb_b * delvbs;
            v8d cbhat = d->Ibtot + cb_diff;
            v8d tol6 = v_reltol * v8_max(v8_abs(cbhat), v8_abs(d->Ibtot)) + v_abstol;

            __mmask8 fail = (v8_ge(v8_abs(cd_diff), tol0) | v8_gt(v8_abs(cb_diff), tol6)) & active_mask;
            if (fail)
                noncon = 1;
        }
        return noncon;
    }
#endif
    for (int ii = 0; ii < n_iter; ii++) {
        int bi = act_list ? act_list[ii] : ii;
        const BSIM4Avx512Dyn *d = &dyn[bi];
        int nact = d->n_active;
        __mmask8 active_mask = (__mmask8)((1u << nact) - 1u);
        v8d vds_r, vgs_r, vbs_r;
        B4P(gatherRawVoltages)(d, rhsOld, &vds_r, &vgs_r, &vbs_r);
        v8d delvds = vds_r - d->last_vds;
        v8d delvgs = vgs_r - d->last_vgs;
        v8d delvbs = vbs_r - d->last_vbs;
        v8d dv_max = v8_max(v8_abs(delvds), v8_max(v8_abs(delvgs), v8_abs(delvbs)));
        if ((v8_le(dv_max, v8_set1(1.0e-14)) & active_mask) == active_mask)
            continue;

        v8d cd_diff = d->cd_g * delvgs + d->cd_d * delvds + d->cd_b * delvbs;
        v8d cdhat = d->Idtot + cd_diff;
        v8d tol0 = v_reltol * v8_max(v8_abs(cdhat), v8_abs(d->Idtot)) + v_abstol;

        v8d cb_diff = d->cb_g * delvgs + d->cb_d * delvds + d->cb_b * delvbs;
        v8d cbhat = d->Ibtot + cb_diff;
        v8d tol6 = v_reltol * v8_max(v8_abs(cbhat), v8_abs(d->Ibtot)) + v_abstol;

        __mmask8 fail = (v8_ge(v8_abs(cd_diff), tol0) | v8_gt(v8_abs(cb_diff), tol6)) & active_mask;
        if (fail)
            return 1;
    }
    return 0;
}

/*
 * Fast 8-lane load from scattered device state offsets without Zen 4/5 microcoded vgatherdpd.
 */
static inline v8d
B4P(load_state_v8)(const double * restrict s, const int * restrict st, int qo, int nact)
{
    __attribute__((aligned(64))) double tmp[8];
    if (__builtin_expect(nact == 8, 1)) {
        tmp[0] = s[st[0] + qo];
        tmp[1] = s[st[1] + qo];
        tmp[2] = s[st[2] + qo];
        tmp[3] = s[st[3] + qo];
        tmp[4] = s[st[4] + qo];
        tmp[5] = s[st[5] + qo];
        tmp[6] = s[st[6] + qo];
        tmp[7] = s[st[7] + qo];
    } else {
        for (int l = 0; l < 8; l++)
            tmp[l] = (l < nact) ? s[st[l] + qo] : 0.0;
    }
    return v8_load(tmp);
}

/*
 * 8-wide AVX-512 truncation error over AvxBlocks (zero AoS chase + exact d0_min early exit +
 * microcode-free 4-pipe load + deferred c0/c1 load!).
 * Handles ord == 1..3 when CKTterrCacheValid is set.
 */
static inline double
B4P(terrBlock8)(
    const BSIM4Avx512Dyn * restrict dyn,
    const double * restrict s0,
    const double * restrict s1,
    const double * restrict s2,
    const double * restrict s3,
    const double * restrict s4,
    int ord,
    v8d v_abstol, v8d v_reltol, v8d v_relInvD, v8d v_chgtol,
    v8d v_trtol, v8d v_tfac,
    v8d v_w0, v8d v_w1, v8d v_w2, v8d v_w3, v8d v_w4,
    double num_min_over_tfac,
    double cur)
{
    int nact = dyn->n_active;
    __mmask8 active_mask = (__mmask8)((1u << nact) - 1u);
    const int * restrict st = dyn->stateBase;
    static const int q_offs[3] = { 11, 13, 15 };

    if (ord == 2) {
        double d0_min = (cur < 1e70) ? (num_min_over_tfac / (cur * cur)) : -1.0;
        v8d v_d0_min = v8_set1(d0_min);
        for (int c = 0; c < 3; c++) {
            int qo = q_offs[c];
            v8d q0 = B4P(load_state_v8)(s0, st, qo, nact);
            v8d q1 = B4P(load_state_v8)(s1, st, qo, nact);
            v8d q2 = B4P(load_state_v8)(s2, st, qo, nact);
            v8d q3 = B4P(load_state_v8)(s3, st, qo, nact);
            v8d ad0 = v8_abs(v_w0 * q0 + v_w1 * q1 + v_w2 * q2 + v_w3 * q3);
            /* Exact lower-bound check: if no lane's |d0| exceeds d0_min(cur), del < cur is impossible! */
            if (cur < 1e70 && !(v8_gt(ad0, v_d0_min) & active_mask))
                continue;
            v8d c0 = v8_abs(B4P(load_state_v8)(s0, st, qo + 1, nact));
            v8d c1 = v8_abs(B4P(load_state_v8)(s1, st, qo + 1, nact));
            v8d volttol = v_abstol + v_reltol * v8_max(c0, c1);
            v8d qmax = v8_max(v8_abs(q0), v8_abs(q1));
            v8d chargetol = v_relInvD * v8_max(qmax, v_chgtol);
            v8d tol = v8_max(volttol, chargetol);
            v8d den = v8_max(v_abstol, v_tfac * ad0);
            v8d num = v_trtol * tol;
            __mmask8 m_beat = (cur >= 1e150) ? active_mask : (v8_lt(num, v8_set1(cur * cur) * den) & active_mask);
            if (m_beat) {
                double del[8];
                v8_store(del, v8_sqrt(num / den));
                unsigned int mb = (unsigned int)m_beat;
                while (mb) {
                    int lane = __builtin_ctz(mb);
                    mb &= mb - 1u;
                    if (del[lane] < cur)
                        cur = del[lane];
                }
                d0_min = (cur < 1e70) ? (num_min_over_tfac / (cur * cur)) : -1.0;
                v_d0_min = v8_set1(d0_min);
            }
        }
    } else if (ord == 1) {
        double d0_min = (cur < 1e70) ? (num_min_over_tfac / cur) : -1.0;
        v8d v_d0_min = v8_set1(d0_min);
        for (int c = 0; c < 3; c++) {
            int qo = q_offs[c];
            v8d q0 = B4P(load_state_v8)(s0, st, qo, nact);
            v8d q1 = B4P(load_state_v8)(s1, st, qo, nact);
            v8d q2 = B4P(load_state_v8)(s2, st, qo, nact);
            v8d ad0 = v8_abs(v_w0 * q0 + v_w1 * q1 + v_w2 * q2);
            if (cur < 1e70 && !(v8_gt(ad0, v_d0_min) & active_mask))
                continue;
            v8d c0 = v8_abs(B4P(load_state_v8)(s0, st, qo + 1, nact));
            v8d c1 = v8_abs(B4P(load_state_v8)(s1, st, qo + 1, nact));
            v8d volttol = v_abstol + v_reltol * v8_max(c0, c1);
            v8d qmax = v8_max(v8_abs(q0), v8_abs(q1));
            v8d chargetol = v_relInvD * v8_max(qmax, v_chgtol);
            v8d tol = v8_max(volttol, chargetol);
            v8d den = v8_max(v_abstol, v_tfac * ad0);
            v8d num = v_trtol * tol;
            __mmask8 m_beat = (cur >= 1e150) ? active_mask : (v8_lt(num, v8_set1(cur) * den) & active_mask);
            if (m_beat) {
                double del[8];
                v8_store(del, num / den);
                unsigned int mb = (unsigned int)m_beat;
                while (mb) {
                    int lane = __builtin_ctz(mb);
                    mb &= mb - 1u;
                    if (del[lane] < cur)
                        cur = del[lane];
                }
                d0_min = (cur < 1e70) ? (num_min_over_tfac / cur) : -1.0;
                v_d0_min = v8_set1(d0_min);
            }
        }
    } else {
        double d0_min = (cur < 1e70) ? (num_min_over_tfac / (cur * cur * cur)) : -1.0;
        v8d v_d0_min = v8_set1(d0_min);
        for (int c = 0; c < 3; c++) {
            int qo = q_offs[c];
            v8d q0 = B4P(load_state_v8)(s0, st, qo, nact);
            v8d q1 = B4P(load_state_v8)(s1, st, qo, nact);
            v8d q2 = B4P(load_state_v8)(s2, st, qo, nact);
            v8d q3 = B4P(load_state_v8)(s3, st, qo, nact);
            v8d q4 = B4P(load_state_v8)(s4, st, qo, nact);
            v8d ad0 = v8_abs(v_w0 * q0 + v_w1 * q1 + v_w2 * q2 + v_w3 * q3 + v_w4 * q4);
            if (cur < 1e70 && !(v8_gt(ad0, v_d0_min) & active_mask))
                continue;
            v8d c0 = v8_abs(B4P(load_state_v8)(s0, st, qo + 1, nact));
            v8d c1 = v8_abs(B4P(load_state_v8)(s1, st, qo + 1, nact));
            v8d volttol = v_abstol + v_reltol * v8_max(c0, c1);
            v8d qmax = v8_max(v8_abs(q0), v8_abs(q1));
            v8d chargetol = v_relInvD * v8_max(qmax, v_chgtol);
            v8d tol = v8_max(volttol, chargetol);
            v8d den = v8_max(v_abstol, v_tfac * ad0);
            v8d num = v_trtol * tol;
            __mmask8 m_beat = (cur >= 1e150) ? active_mask : (v8_lt(num, v8_set1(cur * cur * cur) * den) & active_mask);
            if (m_beat) {
                double ratio[8];
                v8_store(ratio, num / den);
                unsigned int mb = (unsigned int)m_beat;
                while (mb) {
                    int lane = __builtin_ctz(mb);
                    mb &= mb - 1u;
                    double del = cbrt(ratio[lane]);
                    if (del < cur)
                        cur = del;
                }
                d0_min = (cur < 1e70) ? (num_min_over_tfac / (cur * cur * cur)) : -1.0;
                v_d0_min = v8_set1(d0_min);
            }
        }
    }
    return cur;
}

typedef struct {
    const void *head;
    const void *ckt;
    const void *dyn;
    int nBlocks;
    int nNodes;
    int cap_blks;
    int cap_nodes;
    int cap_edges;
    int last_acc_step;
    double last_vtol;
    int anchor_ready;
    double max_evicted_dqb;
    int *node_ptr;
    int *node_idx;
    double *v_anchor;
    int *eval_step;
    double *dq_bound;
    uint8_t *dq_dirty;
    uint8_t *in_win;
    int *win_blks;
    int n_win;
    uint32_t *seen_gen;
    uint32_t gen;
    int hot_bi[32];
    int n_hot;
    int hot_cursor;
} B4P(TruncFrontier);

static B4P(TruncFrontier) B4P(s_trunc_front)[4];

#if defined(__GNUC__)
__attribute__((destructor))
static void
B4P(free_trunc_frontiers)(void)
{
    for (int s = 0; s < 4; s++) {
        free(B4P(s_trunc_front)[s].node_ptr);
        free(B4P(s_trunc_front)[s].node_idx);
        free(B4P(s_trunc_front)[s].v_anchor);
        free(B4P(s_trunc_front)[s].eval_step);
        free(B4P(s_trunc_front)[s].dq_bound);
        free(B4P(s_trunc_front)[s].dq_dirty);
        free(B4P(s_trunc_front)[s].in_win);
        free(B4P(s_trunc_front)[s].win_blks);
        free(B4P(s_trunc_front)[s].seen_gen);
        memset(&B4P(s_trunc_front)[s], 0, sizeof(B4P(s_trunc_front)[s]));
    }
}
#endif

/*
 * Exact IEEE-754 upper bound on |q_k - q_st| across all 3 charges & active lanes when a block's
 * terminal nodal voltages stay within +-0.25*vtol of v_anchor (|dvds|,|dvgs|,|dvbs| <= vtol):
 *   |q_k - q_st| <= 1.25 * (2*(|C_tg| + |C_td|) + |C_ts|) * vtol + 4e-15 * |q_st|
 */
static inline double
B4P(block_dq_bound)(const BSIM4Avx512Dyn * restrict d, double vtol)
{
    int nact = d->n_active;
    __mmask8 active_mask = (__mmask8)((1u << nact) - 1u);
    v8d v_two = v8_set1(2.0);
    v8d cg = v_two * (v8_abs(d->Cggb) + v8_abs(d->Cgdb)) + v8_abs(d->Cgsb);
    v8d cd = v_two * (v8_abs(d->Cdgb) + v8_abs(d->Cddb)) + v8_abs(d->Cdsb);
    v8d cb = v_two * (v8_abs(d->Cbgb) + v8_abs(d->Cbdb)) + v8_abs(d->Cbsb);
    v8d cmax = v8_max(cg, v8_max(cd, cb));
    v8d qabs = v8_max(v8_abs(d->qg_st), v8_max(v8_abs(d->qd_st), v8_abs(d->qb_st)));
    v8d dqv  = cmax * v8_set1(1.25 * vtol) + qabs * v8_set1(4.0e-15);
    return _mm512_mask_reduce_max_pd(active_mask, (__m512d)dqv);
}

static inline double
B4P(compute_dq_skip_limit)(double minStep, int ord, double abstol,
                           double num_min, double num_min_over_tfac, double w_l1)
{
    if (!(minStep > 0.0 && minStep < 1.0e70) || !(w_l1 > 0.0))
        return -1.0;
    double step_pow = (ord == 2) ? (minStep * minStep)
                    : ((ord == 1) ? minStep : (minStep * minStep * minStep));
    if (!(step_pow > 0.0) || abstol * step_pow >= num_min)
        return -1.0;
    return (num_min_over_tfac / step_pow) / w_l1;
}

static B4P(TruncFrontier) *
B4P(get_trunc_frontier)(const B4P(model) *head, const CKTcircuit *ckt,
                        const BSIM4Avx512Dyn *dyn, int nBlocks, double vtol)
{
    int N = ckt->CKTmaxEqNum;
    if (N <= 1)
        return NULL;
    int slot = -1, victim = 0;
    int acc = ckt->CKTstat->STATaccepted;
    for (int s = 0; s < 4; s++) {
        if (B4P(s_trunc_front)[s].head == (const void *)head) {
            slot = s;
            break;
        }
        if (B4P(s_trunc_front)[s].head == NULL)
            victim = s;
    }
    if (slot < 0)
        slot = victim;
    B4P(TruncFrontier) *f = &B4P(s_trunc_front)[slot];

    if (nBlocks > f->cap_blks) {
        int nc = (nBlocks < 256) ? 256 : (nBlocks + (nBlocks >> 2));
        int *ne      = (int *)realloc(f->eval_step, (size_t)nc * sizeof(int));
        double *ndq  = (double *)realloc(f->dq_bound,  (size_t)nc * sizeof(double));
        uint8_t *ndd = (uint8_t *)realloc(f->dq_dirty, (size_t)nc * sizeof(uint8_t));
        uint8_t *niw = (uint8_t *)realloc(f->in_win,   (size_t)nc * sizeof(uint8_t));
        int *nwb     = (int *)realloc(f->win_blks,  (size_t)nc * sizeof(int));
        uint32_t *ng = (uint32_t *)realloc(f->seen_gen, (size_t)nc * sizeof(uint32_t));
        if (!ne || !ndq || !ndd || !niw || !nwb || !ng) {
            if (ne)  f->eval_step = ne;
            if (ndq) f->dq_bound  = ndq;
            if (ndd) f->dq_dirty  = ndd;
            if (niw) f->in_win    = niw;
            if (nwb) f->win_blks  = nwb;
            if (ng)  f->seen_gen  = ng;
            return NULL;
        }
        f->eval_step = ne;
        f->dq_bound  = ndq;
        f->dq_dirty  = ndd;
        f->in_win    = niw;
        f->win_blks  = nwb;
        f->seen_gen  = ng;
        memset(f->seen_gen, 0, (size_t)nc * sizeof(uint32_t));
        f->gen = 1;
        f->cap_blks = nc;
        f->head = NULL;
    }
    if (N + 2 > f->cap_nodes) {
        int nn = (N + 2 < 512) ? 512 : (N + 2 + (N >> 2));
        int *np    = (int *)realloc(f->node_ptr, (size_t)nn * sizeof(int));
        double *nv = (double *)realloc(f->v_anchor, (size_t)nn * sizeof(double));
        if (!np || !nv) {
            if (np) f->node_ptr = np;
            if (nv) f->v_anchor = nv;
            return NULL;
        }
        f->node_ptr = np;
        f->v_anchor = nv;
        f->cap_nodes = nn;
        f->head = NULL;
    }

    int need_csr = (f->head != (const void *)head || f->ckt != (const void *)ckt ||
                    f->dyn != (const void *)dyn || f->nBlocks != nBlocks || f->nNodes != N);
    if (need_csr) {
        memset(f->node_ptr, 0, (size_t)(N + 2) * sizeof(int));
        int uniq[32];
        for (int bi = 0; bi < nBlocks; bi++) {
            int nu = 0, nact = dyn[bi].n_active;
            for (int l = 0; l < nact; l++) {
                int nd[4] = {
                    dyn[bi].dNodePrime[l], dyn[bi].gNodePrime[l],
                    dyn[bi].sNodePrime[l], dyn[bi].bNodePrime[l]
                };
                for (int t = 0; t < 4; t++) {
                    int u = nd[t];
                    if (u <= 0 || u >= N) continue;
                    int dup = 0;
                    for (int k = 0; k < nu; k++) {
                        if (uniq[k] == u) { dup = 1; break; }
                    }
                    if (!dup) uniq[nu++] = u;
                }
            }
            for (int k = 0; k < nu; k++)
                f->node_ptr[uniq[k] + 1]++;
        }
        for (int u = 1; u <= N; u++)
            f->node_ptr[u] += f->node_ptr[u - 1];
        int total_edges = f->node_ptr[N];
        if (total_edges + 1 > f->cap_edges) {
            int ne = (total_edges < 1024) ? 1024 : (total_edges + 64);
            int *nidx = (int *)realloc(f->node_idx, (size_t)ne * sizeof(int));
            if (!nidx)
                return NULL;
            f->node_idx = nidx;
            f->cap_edges = ne;
        }
        int *cur_p = (int *)malloc((size_t)(N + 2) * sizeof(int));
        if (!cur_p)
            return NULL;
        memcpy(cur_p, f->node_ptr, (size_t)(N + 1) * sizeof(int));
        for (int bi = 0; bi < nBlocks; bi++) {
            int nu = 0, nact = dyn[bi].n_active;
            for (int l = 0; l < nact; l++) {
                int nd[4] = {
                    dyn[bi].dNodePrime[l], dyn[bi].gNodePrime[l],
                    dyn[bi].sNodePrime[l], dyn[bi].bNodePrime[l]
                };
                for (int t = 0; t < 4; t++) {
                    int u = nd[t];
                    if (u <= 0 || u >= N) continue;
                    int dup = 0;
                    for (int k = 0; k < nu; k++) {
                        if (uniq[k] == u) { dup = 1; break; }
                    }
                    if (!dup) uniq[nu++] = u;
                }
            }
            for (int k = 0; k < nu; k++) {
                int u = uniq[k];
                f->node_idx[cur_p[u]++] = bi;
            }
        }
        free(cur_p);
    }

    /* NOTE: Never reset on CKTtime rollback after a rejected step! Reset ONLY on new analysis (acc == 0 or acc < last_acc_step). */
    if (need_csr || f->last_vtol != vtol || acc == 0 || ckt->CKTtime == 0.0 || acc < f->last_acc_step) {
        f->head = (const void *)head;
        f->ckt  = (const void *)ckt;
        f->dyn  = (const void *)dyn;
        f->nBlocks = nBlocks;
        f->nNodes  = N;
        f->last_vtol = vtol;
        f->anchor_ready = 0;
        f->max_evicted_dqb = 0.0;
        for (int i = 0; i < nBlocks; i++) {
            f->eval_step[i] = 0;
            f->dq_bound[i]  = 1.0e30;
            f->dq_dirty[i]  = 1;
            f->in_win[i]    = 1;
            f->win_blks[i]  = i;
        }
        f->n_win = nBlocks;
        f->n_hot = 0;
        f->hot_cursor = 0;
    }
    f->last_acc_step = acc;
    return f;
}

int
B4P(truncAvx)(GENmodel *inModel, CKTcircuit *ckt, double *timeStep)
{
    B4P(model) *head = (B4P(model) *)inModel;
    int ord = ckt->CKTorder;
    if (!head->B4P(AvxBuilt) || !ckt->CKTterrCacheValid || (ord != 1 && ord != 2 && ord != 3))
        return -1;

    const BSIM4Avx512Dyn *dyn = (const BSIM4Avx512Dyn *)head->B4P(AvxDyn);
    int nBlocks = head->B4P(AvxBlockCount);
    const double * restrict s0 = ckt->CKTstate0;
    const double * restrict s1 = ckt->CKTstate1;
    const double * restrict s2 = ckt->CKTstates[2];
    const double * restrict s3 = (ord >= 2) ? ckt->CKTstates[3] : NULL;
    const double * restrict s4 = (ord >= 3) ? ckt->CKTstates[4] : NULL;
    const double *w = ckt->CKTterrWeights;

    v8d v_abstol  = v8_set1(ckt->CKTabstol);
    v8d v_reltol  = v8_set1(ckt->CKTreltol);
    v8d v_relInvD = v8_set1(ckt->CKTterrReltolInvDelta);
    v8d v_chgtol  = v8_set1(ckt->CKTchgtol);
    v8d v_trtol   = v8_set1(ckt->CKTtrtol);
    v8d v_tfac    = v8_set1(ckt->CKTterrFactor);
    v8d v_w0      = v8_set1(w[0]);
    v8d v_w1      = v8_set1(w[1]);
    v8d v_w2      = v8_set1(w[2]);
    v8d v_w3      = v8_set1(ord >= 2 ? w[3] : 0.0);
    v8d v_w4      = v8_set1(ord >= 3 ? w[4] : 0.0);

    double tol_min = MAX(ckt->CKTabstol, ckt->CKTterrReltolInvDelta * ckt->CKTchgtol);
    double num_min = ckt->CKTtrtol * tol_min;
    double num_min_over_tfac = (ckt->CKTterrFactor > 0.0)
        ? (num_min / ckt->CKTterrFactor) : 0.0;
    double w_l1 = fabs(w[0]) + fabs(w[1]) + fabs(w[2])
                + ((ord >= 2) ? fabs(w[3]) : 0.0)
                + ((ord >= 3) ? fabs(w[4]) : 0.0);

    static int mr_trunc_init = 0, mr_trunc_en = 1;
    if (!mr_trunc_init) {
        const char *no_v = getenv("NGSPICE_NO_MR_TRUNC");
        const char *v = getenv("NGSPICE_MR_TRUNC");
        if (no_v != NULL && no_v[0] != '\0' && no_v[0] != '0')
            mr_trunc_en = 0;
        else if (v != NULL && v[0] != '\0')
            mr_trunc_en = (v[0] != '0');
        else
            mr_trunc_en = 1;
        mr_trunc_init = 1;
    }
    int cur_acc = ckt->CKTstat->STATaccepted;
    int active_cutoff = mr_trunc_en ? (cur_acc - (ord + 2)) : -1000000;
    double vtol = B4P(avxBypassTol)(ckt);
    const int allow_vsig_skip = (mr_trunc_en && vtol > 0.0 && vtol <= 1.0e-4 && ckt->CKTrhsOld != NULL);

    const BSIM4AvxLatentState *lat_t = (const BSIM4AvxLatentState *)head->B4P(AvxLatent);
    const int *act_list = NULL;
    int n_iter = nBlocks;
    int sub_mode = 0;
    if (B4_CKT_MR_SUB_ACTIVE(ckt) && lat_t && lat_t->cfEpoch == B4_CKT_MR_SUB_EPOCH(ckt)) {
        act_list = lat_t->cfFastList;
        n_iter = lat_t->cfNFast;
        sub_mode = 1;
    } else if (lat_t && lat_t->nFrozen > 0) {
        act_list = lat_t->activeList;
        n_iter = lat_t->nActive;
    }

    double minStep = *timeStep;
#ifdef USE_OMP
    int eff_tr = ngspice_get_circuit_omp_threads(ckt, n_iter * 8, 4096);
    if (eff_tr > 32) eff_tr = 32;
    if (n_iter > 32 && eff_tr > 1) {
        #pragma omp parallel for num_threads(eff_tr) schedule(static, 64) reduction(min:minStep)
        for (int ii = 0; ii < n_iter; ii++) {
            int bi = act_list ? act_list[ii] : ii;
            if (mr_trunc_en && dyn[bi].phys_valid && dyn[bi].last_active_step < active_cutoff)
                continue;
            minStep = B4P(terrBlock8)(&dyn[bi], s0, s1, s2, s3, s4, ord,
                                      v_abstol, v_reltol, v_relInvD, v_chgtol,
                                      v_trtol, v_tfac, v_w0, v_w1, v_w2, v_w3, v_w4,
                                      num_min_over_tfac, minStep);
        }
    } else
#endif
    {
        B4P(TruncFrontier) *front = (allow_vsig_skip && nBlocks >= 64)
            ? B4P(get_trunc_frontier)(head, ckt, dyn, nBlocks, vtol) : NULL;

        if (front && cur_acc >= 4) {
            uint32_t gen = ++front->gen;
            if (gen == 0) {
                memset(front->seen_gen, 0, (size_t)front->cap_blks * sizeof(uint32_t));
                gen = ++front->gen;
            }
            uint32_t * restrict seen = front->seen_gen;
            int * restrict estep     = front->eval_step;
            double * restrict dqb    = front->dq_bound;
            uint8_t * restrict dqd   = front->dq_dirty;
            uint8_t * restrict iwin  = front->in_win;
            int * restrict wblks     = front->win_blks;
            const double * restrict vcur = ckt->CKTrhsOld;
            double * restrict vanc       = front->v_anchor;
            const int N = front->nNodes;

            if (!front->anchor_ready) {
                memcpy(vanc, vcur, (size_t)N * sizeof(double));
                for (int bi = 0; bi < nBlocks; bi++) {
                    estep[bi] = cur_acc;
                    dqd[bi]   = 1;
                    iwin[bi]  = 1;
                    wblks[bi] = bi;
                }
                front->n_win = nBlocks;
                front->max_evicted_dqb = 0.0;
                front->anchor_ready = 1;
            } else {
                /* Unit-stride AVX-512 nodal activity scan over 1..N-1 (zero 4.8KB dyn[] TLB misses!) */
                const double thr = 0.25 * vtol;
                const __m512d v_thr = _mm512_set1_pd(thr);
                const __m512i v_abs_mask = _mm512_set1_epi64(0x7FFFFFFFFFFFFFFFLL);
                const int * restrict nptr = front->node_ptr;
                const int * restrict nidx = front->node_idx;
                int u = 1;
                for (; u + 8 <= N; u += 8) {
                    __m512d vc = _mm512_loadu_pd(vcur + u);
                    __m512d va = _mm512_loadu_pd(vanc + u);
                    __m512d dv = (__m512d)_mm512_and_epi64(_mm512_castpd_si512(_mm512_sub_pd(vc, va)), v_abs_mask);
                    __mmask8 mv = _mm512_cmp_pd_mask(dv, v_thr, _CMP_GT_OQ);
                    if (mv) {
                        unsigned int m = (unsigned int)mv;
                        while (m) {
                            int lane = __builtin_ctz(m);
                            m &= m - 1u;
                            int nu = u + lane;
                            vanc[nu] = vcur[nu];
                            for (int p = nptr[nu]; p < nptr[nu + 1]; p++) {
                                int bi = nidx[p];
                                estep[bi] = cur_acc;
                                dqd[bi] = 1;
                                if (!iwin[bi]) {
                                    iwin[bi] = 1;
                                    wblks[front->n_win++] = bi;
                                }
                            }
                        }
                    }
                }
                for (; u < N; u++) {
                    if (fabs(vcur[u] - vanc[u]) > thr) {
                        vanc[u] = vcur[u];
                        for (int p = nptr[u]; p < nptr[u + 1]; p++) {
                            int bi = nidx[p];
                            estep[bi] = cur_acc;
                            dqd[bi] = 1;
                            if (!iwin[bi]) {
                                iwin[bi] = 1;
                                wblks[front->n_win++] = bi;
                            }
                        }
                    }
                }
            }

            /* Phase 1: Evaluate the <= 32 Hot-Limiter blocks FIRST to lower minStep immediately! */
            if (!sub_mode && front->n_hot > 0) {
                for (int hk = 0; hk < front->n_hot; hk++) {
                    int bi = front->hot_bi[hk];
                    if (bi < 0 || bi >= nBlocks) continue;
                    seen[bi] = gen;
                    if (dyn[bi].latent_frozen) continue;
                    minStep = B4P(terrBlock8)(&dyn[bi], s0, s1, s2, s3, s4, ord,
                                              v_abstol, v_reltol, v_relInvD, v_chgtol,
                                              v_trtol, v_tfac, v_w0, v_w1, v_w2, v_w3, v_w4,
                                              num_min_over_tfac, minStep);
                }
            }

            double dq_skip_limit = B4P(compute_dq_skip_limit)(minStep, ord, ckt->CKTabstol,
                                                              num_min, num_min_over_tfac, w_l1);

            /* If a steep step jump temporarily drops dq_skip_limit below max_evicted_dqb, re-verify all */
            if (dq_skip_limit < front->max_evicted_dqb) {
                for (int ii = 0; ii < n_iter; ii++) {
                    int bi = act_list ? act_list[ii] : ii;
                    if (seen[bi] == gen) continue;
                    if (dyn[bi].latent_frozen) continue;
                    double prev_min = minStep;
                    minStep = B4P(terrBlock8)(&dyn[bi], s0, s1, s2, s3, s4, ord,
                                              v_abstol, v_reltol, v_relInvD, v_chgtol,
                                              v_trtol, v_tfac, v_w0, v_w1, v_w2, v_w3, v_w4,
                                              num_min_over_tfac, minStep);
                    if (minStep < prev_min) {
                        int dup = 0;
                        for (int hk = 0; hk < front->n_hot; hk++) {
                            if (front->hot_bi[hk] == bi) { dup = 1; break; }
                        }
                        if (!dup) {
                            if (front->n_hot < 32) front->hot_bi[front->n_hot++] = bi;
                            else { front->hot_bi[front->hot_cursor] = bi; front->hot_cursor = (front->hot_cursor + 1) & 31; }
                        }
                    }
                }
            } else if (sub_mode) {
                /* Micro-step fast partition: O(1) skip using iwin[] without touching 4.8KB dyn[]! */
                for (int ii = 0; ii < n_iter; ii++) {
                    int bi = act_list[ii];
                    if (!iwin[bi] && dqb[bi] <= dq_skip_limit) continue;
                    if (dyn[bi].latent_frozen) continue;
                    minStep = B4P(terrBlock8)(&dyn[bi], s0, s1, s2, s3, s4, ord,
                                              v_abstol, v_reltol, v_relInvD, v_chgtol,
                                              v_trtol, v_tfac, v_w0, v_w1, v_w2, v_w3, v_w4,
                                              num_min_over_tfac, minStep);
                }
            } else {
                /* Phase 2: O(K) Active-Window scan + lazy eviction of aged-out stationary blocks */
                int w_out = 0;
                int n_win = front->n_win;
                for (int wi = 0; wi < n_win; wi++) {
                    int bi = wblks[wi];
                    if (estep[bi] < active_cutoff) {
                        if (dqd[bi]) {
                            dqb[bi] = dyn[bi].phys_valid ? B4P(block_dq_bound)(&dyn[bi], vtol) : 1.0e30;
                            dqd[bi] = 0;
                        }
                        /* Only evict normal <= 2 pF MOSFET blocks (dqb <= 5e-18) so a few giant
                         * decoupling moscap blocks stay in win_blks without triggering full-array fallback! */
                        if (dqb[bi] <= dq_skip_limit && dqb[bi] <= 5.0e-18) {
                            iwin[bi] = 0;
                            if (dqb[bi] > front->max_evicted_dqb)
                                front->max_evicted_dqb = dqb[bi];
                            continue;
                        }
                    }
                    wblks[w_out++] = bi;
                    if (seen[bi] == gen || dyn[bi].latent_frozen)
                        continue;
                    double prev_min = minStep;
                    minStep = B4P(terrBlock8)(&dyn[bi], s0, s1, s2, s3, s4, ord,
                                              v_abstol, v_reltol, v_relInvD, v_chgtol,
                                              v_trtol, v_tfac, v_w0, v_w1, v_w2, v_w3, v_w4,
                                              num_min_over_tfac, minStep);
                    if (minStep < prev_min) {
                        dq_skip_limit = B4P(compute_dq_skip_limit)(minStep, ord, ckt->CKTabstol,
                                                                   num_min, num_min_over_tfac, w_l1);
                        int dup = 0;
                        for (int hk = 0; hk < front->n_hot; hk++) {
                            if (front->hot_bi[hk] == bi) { dup = 1; break; }
                        }
                        if (!dup) {
                            if (front->n_hot < 32) {
                                front->hot_bi[front->n_hot++] = bi;
                            } else {
                                front->hot_bi[front->hot_cursor] = bi;
                                front->hot_cursor = (front->hot_cursor + 1) & 31;
                            }
                        }
                    }
                }
                front->n_win = w_out;
            }
        } else {
            for (int ii = 0; ii < n_iter; ii++) {
                int bi = act_list ? act_list[ii] : ii;
                if (mr_trunc_en && dyn[bi].phys_valid && dyn[bi].last_active_step < active_cutoff)
                    continue;
                minStep = B4P(terrBlock8)(&dyn[bi], s0, s1, s2, s3, s4, ord,
                                          v_abstol, v_reltol, v_relInvD, v_chgtol,
                                          v_trtol, v_tfac, v_w0, v_w1, v_w2, v_w3, v_w4,
                                          num_min_over_tfac, minStep);
            }
        }
    }

    int nFb = head->B4P(AvxFallbackCount);
    if (nFb > 0) {
        const int *fbIdx = head->B4P(AvxFallbackIdx);
        B4P(instance) **InstArray = head->B4P(InstanceArray);
        for (int k = 0; k < nFb; k++) {
            B4P(instance) *inst = InstArray[fbIdx[k]];
            CKTterr(inst->B4P(qb), ckt, &minStep);
            CKTterr(inst->B4P(qg), ckt, &minStep);
            CKTterr(inst->B4P(qd), ckt, &minStep);
            if (inst->B4P(trnqsMod))
                CKTterr(inst->B4P(qcdump), ckt, &minStep);
            if (inst->B4P(rbodyMod)) {
                CKTterr(inst->B4P(qbs), ckt, &minStep);
                CKTterr(inst->B4P(qbd), ckt, &minStep);
            }
            if (inst->B4P(rgateMod) == 3)
                CKTterr(inst->B4P(qgmid), ckt, &minStep);
        }
    }

    *timeStep = minStep;
    return 0;
}

#endif /* NGSPICE_OPT_SIMD && ARCH_HAS_AVX512 */
