/*
 * Per-version glue (BSIM4v5 / BSIM4v6) for Apple Silicon (ARM64 NEON) BSIM4 kernel.
 *
 * Features:
 *   - Deduplicates shared BSIM4ApplePParam per unique (model, pParam, channel params)
 *   - Per-instance (W=1) Level-1 / Level-2 stationary bypass over 128B BSIM4AppleCheck
 *   - Dynamic compaction of active misses into dense 2-wide NEON pairs sharing one pp
 *   - Adaptive incremental KLU delta-stamping (zero matrix/RHS stamps on L1 hits!)
 *   - Fast convTest and 2-wide NEON trunc over compact BSIM4AppleCheck
 */
#if NGSPICE_OPT_SIMD && ARCH_HAS_NEON

#include "ngspice/bsim4_apple_core.h"
#include "ngspice/bsim4_ckt_compat.h"
#include "ngspice/opt_omp.h"
#if ARCH_HAS_6X128_PIPES
#include "ngspice/bsim4_soa12_arm64.h"
#endif
#if NGSPICE_OPT_BSIM4_LUT
#include "ngspice/bsim4_lut_arm64.h"
#endif
#if NGSPICE_OPT_BSIM4_FP32
#include "ngspice/bsim4_arm64_fp32.h"
#endif
#if NGSPICE_OPT_LATENCY_PERIODIC
#include "ngspice/periodic_latency.h"
#endif

#define B4S_MAX_SG 8
#ifndef B4S_MAX_W
#define B4S_MAX_W 24
#endif

/* Hybrid multi-core-class runtime dispatch:
 * On PLAT_N1X (ARCH_CORTEX_X925 && ARCH_CORTEX_A725), threads on Cortex-X925
 * dispatch to the 6x128b BSIM4Soa24 kernel while threads on Cortex-A725
 * dispatch to the low-footprint B4A_W=2 (+ SVE FEXPA) kernel (2ns vDSO check).
 * On single-core-class builds this folds to a compile-time constant 0 or 1. */
static inline int
b4a_use_soa12_here(void)
{
#if ARCH_HAS_6X128_PIPES
#  if ARCH_IS_MULTI_CORE_CLASS && ARCH_HAS_2X128_PIPES
    return (ngspice_current_cpu_arch() != OPT_ARCH_CORTEX_A725);
#  else
    return 1;
#  endif
#else
    return 0;
#endif
}

#define B4A_PF_HIST_VALID 1u
#define B4A_PF_PER_RESEED 2u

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

typedef struct {
    const BSIM4AppleLatentState *lat_key;
    int  all_phys_valid;
    int *cf_act_groups;
    int  cf_act_cap;
    int  cf_n_act_groups;
} B4P(CfAuxState);

static B4P(CfAuxState) B4P(g_cf_aux) = { NULL, 0, NULL, 0, 0 };

#ifdef USE_OMP
typedef struct {
    const BSIM4ApplePack *pack_key;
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
#endif /* USE_OMP */

int B4P(AvxNeedAosSync) = 0;

static inline int
B4P(isAvxEligibleTran)(CKTcircuit *ckt)
{
    if (b4_env_simd_disabled())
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
    if (b4_env_simd_disabled())
        return 0;

    long mode = ckt->CKTmode;
    if (!(mode & (MODEDCOP | MODETRANOP)))
        return 0;
    if ((mode & MODETRANOP) && ckt->CKTdiagGmin != 0.0)
        return 0;
    if (!(mode & (MODEINITFLOAT | MODEINITJCT | MODEINITFIX)))
        return 0;
    if (mode & (MODEINITSMSIG | MODEINITTRAN | MODEUIC | MODEDCTRANCURVE | MODEAC | MODETRAN))
        return 0;
    if (ckt->CKTbypass)
        return 0;
    return 1;
}

void
B4P(freeAvxLatent)(void *p)
{
    BSIM4AppleLatentState *lat = (BSIM4AppleLatentState *)p;
    if (!lat) return;
    if (getenv("NGSPICE_MR_STATS") != NULL && lat->statCalls > 0) {
        double avg_f = (double)lat->statFrozenSum / (double)lat->statCalls;
        double pct = 100.0 * avg_f / (double)(lat->nElig > 0 ? lat->nElig : 1);
        fprintf(stderr,
                "[MR_LATENT] insts=%d calls=%llu avg_frozen=%.1f (%.1f%%) freezes=%llu wakes=%llu resets=%llu fail(val=%llu icap=%llu cache=%llu snap=%llu)\n",
                lat->nElig, lat->statCalls, avg_f, pct,
                lat->statFreezes, lat->statWakes, lat->statResets,
                lat->statFailValid, lat->statFailIcap, lat->statFailCache, lat->statFailSnap);
    }
    free(lat->latentFrozen);
    free(lat->latentStreak);
    free(lat->instGroup);
    free(lat->activeList);
    free(lat->activePos);
    free(lat->grpActiveList);
    free(lat->grpActivePos);
    free(lat->grpActiveCnt);
    free(lat->nodeInstPtr);
    free(lat->nodeInstIdx);
    free(lat->vSnap);
    free(lat->nodeFrozenCnt);
    free(lat->isAnalogNode);
    free(lat->cfFastList);
    free(lat->cfGrpStart);
    free(lat->cfGrpCnt);
    if (B4P(g_cf_aux).lat_key == lat) {
        free(B4P(g_cf_aux).cf_act_groups);
        B4P(g_cf_aux).lat_key = NULL;
        B4P(g_cf_aux).all_phys_valid = 0;
        B4P(g_cf_aux).cf_act_groups = NULL;
        B4P(g_cf_aux).cf_act_cap = 0;
        B4P(g_cf_aux).cf_n_act_groups = 0;
    }
    free(lat->cfIsFastInst);
    free(lat);
}

#ifdef KLU
static void B4P(latentUnfreezeAll)(B4P(model) *head, CKTcircuit *ckt, KLUmatrix *km);
#endif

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
B4P(mrLatentVtol)(const CKTcircuit *ckt, int is_digital)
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
    const int exp_fast = B4_CKT_EXP_FAST(ckt);
    const int adev_flag = B4_CKT_ADEV_FLAG(ckt);
    const int is_msd_med = (exp_fast != 0 && adev_flag != 0 && ckt->CKTmaxEqNum >= 700);
    if (is_digital && exp_fast) {
        if (ckt->CKTmaxEqNum >= 10000)
            return 1.0e-4;
        if (ckt->CKTreltol <= 3.0e-3 &&
            ((ckt->CKTmode & MODEUIC) || (ckt->CKTmaxStep > 0.0 && ckt->CKTmaxStep <= 5.0e-10)) &&
            (ckt->CKTmaxEqNum >= 950 || is_msd_med ||
             ((ckt->CKTmode & MODEUIC) && adev_flag != 0 && ckt->CKTmaxEqNum >= 150)))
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
    if (exp_fast != 0 && !(ckt->CKTmode & MODEUIC) &&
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
B4P(mrLatentStreakReq)(const CKTcircuit *ckt, int is_digital)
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
    const int exp_fast = B4_CKT_EXP_FAST(ckt);
    const int adev_flag = B4_CKT_ADEV_FLAG(ckt);
    if (exp_fast != 0 && !(ckt->CKTmode & MODEUIC) &&
        ckt->CKTmaxStep >= 5.0e-9 && ckt->CKTmaxStep <= 50.0e-9 && ckt->CKTreltol <= 3.0e-3)
        return (ckt->CKTmaxEqNum >= 3000) ? 2 : 1;
    const int is_msd_med = (exp_fast != 0 && adev_flag != 0 && ckt->CKTmaxEqNum >= 700);
    if (is_digital && exp_fast && ckt->CKTreltol <= 3.0e-3 &&
        (ckt->CKTmaxEqNum >= 1100 || is_msd_med || ((ckt->CKTmode & MODEUIC) &&
         (ckt->CKTmaxEqNum >= 950 || (adev_flag != 0 && ckt->CKTmaxEqNum >= 150)))))
    {
        if (ckt->CKTmaxStep > 0.0 && ckt->CKTmaxStep <= 5.0e-10 &&
            (ckt->CKTmaxEqNum >= 1150 || is_msd_med) && ckt->CKTmaxEqNum < 10000)
            return 1;
        return 2;
    }
    return 3;
}

static inline int
B4P(hasSubstrCI)(const char *hay, const char *ndl)
{
    if (!hay || !ndl) return 0;
    size_t nlen = strlen(ndl);
    if (nlen == 0) return 1;
    for (const char *p = hay; *p; p++) {
        size_t k = 0;
        while (k < nlen && p[k]) {
            char a = p[k], b = ndl[k];
            if (a >= 'A' && a <= 'Z') a = (char)(a + ('a' - 'A'));
            if (b >= 'A' && b <= 'Z') b = (char)(b + ('a' - 'A'));
            if (a != b) break;
            k++;
        }
        if (k == nlen) return 1;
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

static inline int
B4P(cmpNaturalName)(const char *a, const char *b)
{
    if (a == b) return 0;
    if (!a) return -1;
    if (!b) return 1;
    while (*a && *b) {
        if (*a >= '0' && *a <= '9' && *b >= '0' && *b <= '9') {
            while (*a == '0') a++;
            while (*b == '0') b++;
            const char *sa = a, *sb = b;
            while (*a >= '0' && *a <= '9') a++;
            while (*b >= '0' && *b <= '9') b++;
            size_t la = (size_t)(a - sa), lb = (size_t)(b - sb);
            if (la != lb) return (la < lb) ? -1 : 1;
            for (size_t k = 0; k < la; k++) {
                if (sa[k] != sb[k]) return (sa[k] < sb[k]) ? -1 : 1;
            }
        } else {
            if (*a != *b) return ((unsigned char)*a < (unsigned char)*b) ? -1 : 1;
            a++; b++;
        }
    }
    return ((unsigned char)*a < (unsigned char)*b) ? -1 : ((unsigned char)*a > (unsigned char)*b ? 1 : 0);
}

void
B4P(freeApplePack)(B4P(model) *head)
{
    BSIM4ApplePack *pack = (BSIM4ApplePack *)head->B4P(AvxBlocks);
    if (pack) {
#ifdef USE_OMP
        if (B4P(g_direct_tbl).pack_key == pack) {
            free(B4P(g_direct_tbl).ax_slot);
            free(B4P(g_direct_tbl).rhs_slot);
            free(B4P(g_direct_tbl).rail_ax_off);
            free(B4P(g_direct_tbl).rail_rhs_node);
            free(B4P(g_direct_tbl).rail_ax_tls);
            free(B4P(g_direct_tbl).rail_rhs_tls);
            memset(&B4P(g_direct_tbl), 0, sizeof(B4P(g_direct_tbl)));
        }
#endif
#if NGSPICE_OPT_BSIM4_LUT
        b4a_lut_free(pack->lutSet);
#endif
        free(pack->f32Groups);
        free(pack->f32Jcts);
        free(pack->groups);
        free(pack->checks);
        free(pack->stamps);
        free(pack->l2s);
        free(pack->jcts);
        free(pack->eval_q);
        free(pack->orig_order);
        free(pack->eval_vds);
        free(pack->eval_vgs);
        free(pack->eval_vbs);
        free(pack);
        head->B4P(AvxBlocks) = NULL;
    }
    B4P(freeAvxLatent)(head->B4P(AvxLatent));
    head->B4P(AvxLatent) = NULL;
    head->B4P(AvxDyn) = NULL;
    head->B4P(AvxDynValid) = 0;
    head->B4P(AvxBlockCount) = 0;
}

typedef struct {
    const char *mod_name;
    const char *inst_name;
    double    l, w;
    uintptr_t mod_ptr;
    uintptr_t pp_ptr;
    int       has_trap;
    int       topo_class;
    uint8_t   is_dig;
    uint8_t   has_lut;
    uint8_t   rail_tied;
    uint8_t   sort_by_topo;
    int       sNodePrime, bNodePrime, gNodePrime, dNodePrime;
    double    nf;
    double    vth0, vfb, vfbzb, vbsc, k2ox, eta0, u0temp, vsattemp, vtfbphi2;
    int       orig_idx;
} B4P(GroupSortKey);

static int
B4P(cmpGroupKey)(const void *pa, const void *pb)
{
    const B4P(GroupSortKey) *a = (const B4P(GroupSortKey) *)pa;
    const B4P(GroupSortKey) *b = (const B4P(GroupSortKey) *)pb;
    if (a->is_dig != b->is_dig) return (int)a->is_dig - (int)b->is_dig;
    if (a->has_lut != b->has_lut) return (int)a->has_lut - (int)b->has_lut;
    if (a->rail_tied != b->rail_tied) return (int)b->rail_tied - (int)a->rail_tied;
    if (a->mod_ptr != b->mod_ptr) {
        int mc = strcmp(a->mod_name, b->mod_name);
        if (mc != 0) return mc;
        return (a->mod_ptr < b->mod_ptr) ? -1 : 1;
    }
    if (a->l != b->l) return (a->l < b->l) ? -1 : 1;
    if (a->w != b->w) return (a->w < b->w) ? -1 : 1;
    if (a->pp_ptr  != b->pp_ptr)  return (a->pp_ptr  < b->pp_ptr)  ? -1 : 1;
    if (a->has_trap != b->has_trap) return a->has_trap - b->has_trap;
    if (a->nf != b->nf) return (a->nf < b->nf) ? -1 : 1;
    int c = memcmp(&a->vth0, &b->vth0, 9 * sizeof(double));
    if (c != 0) return c;
    if (a->topo_class != b->topo_class) return a->topo_class - b->topo_class;
    if (a->sort_by_topo) {
        if (a->sNodePrime != b->sNodePrime) return a->sNodePrime - b->sNodePrime;
        if (a->bNodePrime != b->bNodePrime) return a->bNodePrime - b->bNodePrime;
        if (a->gNodePrime != b->gNodePrime) return a->gNodePrime - b->gNodePrime;
        if (a->dNodePrime != b->dNodePrime) return a->dNodePrime - b->dNodePrime;
    }
    int nc = B4P(cmpNaturalName)(a->inst_name, b->inst_name);
    if (nc != 0) return nc;
    return a->orig_idx - b->orig_idx;
}

static int
B4P(sameGroupKey)(const B4P(GroupSortKey) *a, const B4P(GroupSortKey) *b)
{
    return (a->is_dig  == b->is_dig &&
            a->mod_ptr == b->mod_ptr &&
            a->pp_ptr  == b->pp_ptr &&
            a->has_trap == b->has_trap &&
            a->nf == b->nf &&
            memcmp(&a->vth0, &b->vth0, 9 * sizeof(double)) == 0);
}

static inline int
B4P(ptrToKluOff)(const double *ptr, uintptr_t ax_addr, size_t ax_bytes, int nz)
{
    uintptr_t d = (uintptr_t)ptr - ax_addr;
    if (d < ax_bytes)
        return (int)(d / sizeof(double));
    return nz;
}

static void
B4P(fillApplePParam)(BSIM4ApplePParam *pp, B4P(instance) *h, B4P(model) *m, CKTcircuit *ckt)
{
    memset(pp, 0, sizeof(*pp));
#if B4_IS_V6
    struct bsim4v6SizeDependParam *p = h->pParam;
    pp->is_v6 = 1;
#else
    struct bsim4v5SizeDependParam *p = h->pParam;
    pp->is_v6 = 0;
#endif
    double leff = p->B4P(leff);
    double TempRatio = ckt->CKTtemp / m->B4P(tnom) - 1.0;

    pp->type        = (double)m->B4P(type);
    pp->nf          = h->B4P(nf);
    pp->f_nf_ne1    = (h->B4P(nf) != 1.0) ? 1 : 0;
    pp->vth0_signed = (double)m->B4P(type) * h->B4P(vth0);
    pp->vfb_plus_phi= h->B4P(vfb) + p->B4P(phi);
    pp->vfbzb       = h->B4P(vfbzb);
    pp->f_vfbzb_le0 = (h->B4P(vfbzb) <= 0.0) ? 1 : 0;
    pp->vbsc        = h->B4P(vbsc);
    pp->phi         = p->B4P(phi);
    pp->phi_095     = 0.95 * p->B4P(phi);
    pp->sqrtPhi     = p->B4P(sqrtPhi);
    pp->V0          = p->B4P(vbi) - p->B4P(phi);
    pp->vtm         = m->B4P(vtm);
    pp->coxe        = m->B4P(coxe);
    pp->invCoxe     = 1.0 / m->B4P(coxe);
    pp->coxp        = m->B4P(coxp);
    pp->toxe        = m->B4P(toxe);
    pp->invToxe     = 1.0 / m->B4P(toxe);
    pp->toxp        = m->B4P(toxp);
    pp->tox_ctm     = 1.0e8 * m->B4P(toxp);
    pp->inv_tox_ctm = 1.0 / (1.0e8 * m->B4P(toxp));
    pp->inv_2e8_toxp= 1.0 / (2.0e8 * m->B4P(toxp));
    pp->link_ctm    = 1.0e-3 * m->B4P(toxp);
    pp->leff        = leff;
    pp->invLeff     = 1.0 / leff;
    pp->sqrtLeff    = p->B4P(sqrtLeff);
    pp->weff        = p->B4P(weff);
    pp->weffCV      = p->B4P(weffCV);
    pp->leffCV      = p->B4P(leffCV);
    pp->CoxWL_ov_coxe = p->B4P(weffCV) * p->B4P(leffCV) * h->B4P(nf);
    pp->CoxWL       = m->B4P(coxe) * pp->CoxWL_ov_coxe;
#if B4_IS_V6
    pp->ados1p9     = 1.9e-9 * m->B4P(ados);
    pp->bdos0p7     = 0.7 * m->B4P(bdos);
#else
    pp->ados1p9     = 1.9e-9;
    pp->bdos0p7     = 0.7;
#endif
    pp->invNvtms    = 1.0 / (m->B4P(vtm) * m->B4P(SjctEmissionCoeff));
    pp->invNvtmd    = 1.0 / (m->B4P(vtm) * m->B4P(DjctEmissionCoeff));
    pp->vcrit       = m->B4P(vcrit);

    if (h->B4P(hasTrapTunnel)) {
        pp->has_trap_tunnel = 1;
#if B4_IS_V6
        double nvs    = m->B4P(vtm0) * m->B4P(njtsstemp);
        double nvd    = m->B4P(vtm0) * m->B4P(njtsdtemp);
        double nvsws  = m->B4P(vtm0) * m->B4P(njtsswstemp);
        double nvswd  = m->B4P(vtm0) * m->B4P(njtsswdtemp);
        double nvswgs = m->B4P(vtm0) * m->B4P(njtsswgstemp);
        double nvswgd = m->B4P(vtm0) * m->B4P(njtsswgdtemp);
#else
        double nvs    = m->B4P(vtm0) * m->B4P(njtstemp);
        double nvd    = nvs;
        double nvsws  = m->B4P(vtm0) * m->B4P(njtsswtemp);
        double nvswd  = nvsws;
        double nvswgs = m->B4P(vtm0) * m->B4P(njtsswgtemp);
        double nvswgd = nvswgs;
#endif
        pp->invNvtmrs_s    = (nvs != 0.0)    ? (1.0 / nvs)    : 0.0;
        pp->invNvtmrs_d    = (nvd != 0.0)    ? (1.0 / nvd)    : 0.0;
        pp->invNvtmrssw_s  = (nvsws != 0.0)  ? (1.0 / nvsws)  : 0.0;
        pp->invNvtmrssw_d  = (nvswd != 0.0)  ? (1.0 / nvswd)  : 0.0;
        pp->invNvtmrsswg_s = (nvswgs != 0.0) ? (1.0 / nvswgs) : 0.0;
        pp->invNvtmrsswg_d = (nvswgd != 0.0) ? (1.0 / nvswgd) : 0.0;
        pp->vtss    = m->B4P(vtss);
        pp->vtsd    = m->B4P(vtsd);
        pp->vtssws  = m->B4P(vtssws);
        pp->vtsswd  = m->B4P(vtsswd);
        pp->vtsswgs = m->B4P(vtsswgs);
        pp->vtsswgd = m->B4P(vtsswgd);
    } else {
        pp->vtss = pp->vtsd = pp->vtssws = pp->vtsswd = pp->vtsswgs = pp->vtsswgd = 10.0;
    }

    pp->xdep0OverSqrtPhi = p->B4P(xdep0OverSqrtPhi);
    pp->factor1          = m->B4P(factor1);
    pp->dvt0             = p->B4P(dvt0);
    pp->dvt1_leff        = p->B4P(dvt1) * leff;
    pp->dvt2             = p->B4P(dvt2);
    pp->dvt0w            = p->B4P(dvt0w);
    pp->dvt1w_weff_leff  = p->B4P(dvt1w) * p->B4P(weff) * leff;
    pp->dvt2w            = p->B4P(dvt2w);
    pp->f_dvt0w          = (p->B4P(dvt0w) != 0.0) ? 1 : 0;

    pp->k1           = p->B4P(k1);
    pp->k1ox         = p->B4P(k1ox);
    pp->f_k1ox_zero  = (p->B4P(k1ox) == 0.0) ? 1 : 0;
    pp->f_k1ox_le0   = (p->B4P(k1ox) <= 0.0) ? 1 : 0;
    pp->k2ox         = h->B4P(k2ox);
    pp->k3           = p->B4P(k3);
    pp->k3b          = p->B4P(k3b);
    pp->lpebFactor   = p->B4P(lpebFactor);
    pp->vthNarrowW   = p->B4P(vthNarrowW);
    pp->vth_const_T1 = (double)m->B4P(type) * h->B4P(vth0)
                     - p->B4P(k1) * p->B4P(sqrtPhi) * p->B4P(lpebFactor)
                     + p->B4P(k3) * p->B4P(vthNarrowW)
                     + p->B4P(k1ox) * (p->B4P(lpe0Factor) - 1.0) * p->B4P(sqrtPhi)
                     + (p->B4P(kt1) + p->B4P(kt1l) / leff) * TempRatio;
    pp->kt2_TempRatio= p->B4P(kt2) * TempRatio;
    pp->eta0         = h->B4P(eta0);
    pp->etab         = p->B4P(etab);
    pp->theta0vb0    = p->B4P(theta0vb0);
    pp->nfactor      = p->B4P(nfactor);
    pp->cit          = p->B4P(cit);
    pp->cdsc         = p->B4P(cdsc);
    pp->cdscb        = p->B4P(cdscb);
    pp->cdscd        = p->B4P(cdscd);
    pp->dvtp0        = p->B4P(dvtp0);
    pp->dvtp1        = p->B4P(dvtp1);
    pp->f_dvtp0      = (p->B4P(dvtp0) > 0.0) ? 1 : 0;

    if (p->B4P(ngate) > 1.0e18 && p->B4P(ngate) < 1.0e25) {
        pp->f_ngate_valid = 1;
        pp->polyT1 = 1.0e6 * CHARGE * EPSSI * p->B4P(ngate) / (m->B4P(coxe) * m->B4P(coxe));
    } else {
        pp->polyT1 = 1.0;
    }
    pp->mstar         = p->B4P(mstar);
    pp->voffcbn       = p->B4P(voffcbn);
    pp->coxe_ov_cdep0 = m->B4P(coxe) / p->B4P(cdep0);

    pp->dwg          = p->B4P(dwg);
    pp->dwb          = p->B4P(dwb);
    pp->prwg         = p->B4P(prwg);
    pp->prwb         = p->B4P(prwb);
    pp->rds0_half    = 0.5 * p->B4P(rds0);
    pp->rdswmin      = p->B4P(rdswmin);
    pp->xj           = p->B4P(xj);
    pp->a0           = p->B4P(a0);
    pp->b0_ov_wb1    = p->B4P(b0) / (p->B4P(weff) + p->B4P(b1));
    pp->ags_a0       = p->B4P(ags) * p->B4P(a0);
    pp->keta         = p->B4P(keta);
    pp->abulkCVfactor= p->B4P(abulkCVfactor);

    pp->ua       = p->B4P(ua);
    pp->ub       = p->B4P(ub);
    pp->uc       = p->B4P(uc);
    pp->ud       = p->B4P(ud);
    pp->has_ud   = (p->B4P(ud) != 0.0) ? 1 : 0;
    pp->u0temp   = h->B4P(u0temp);
    pp->vsattemp = h->B4P(vsattemp);
    pp->a1       = p->B4P(a1);
    pp->f_has_a1 = (p->B4P(a1) != 0.0) ? 1 : 0;
    pp->a2       = p->B4P(a2);
    pp->delta    = p->B4P(delta);
    pp->lambda   = p->B4P(lambda);
    pp->litl     = p->B4P(litl);
    pp->f_lambda = (m->B4P(lambdaGiven) && m->B4P(lambda) > 0.0) ? 1 : 0;
    pp->fprout   = p->B4P(fprout);
    pp->f_fprout = (p->B4P(fprout) > 0.0) ? 1 : 0;
    pp->pvag     = p->B4P(pvag);
    pp->pclm     = p->B4P(pclm);
    if (p->B4P(pclm) > B4V_MIN_EXP) {
        pp->f_pclm = 1;
        pp->inv_pclm_litl = 1.0 / (p->B4P(pclm) * p->B4P(litl));
    }
    pp->thetaRout = p->B4P(thetaRout);
    if (p->B4P(thetaRout) > B4V_MIN_EXP) {
        pp->f_thetaRout = 1;
        pp->inv_thetaRout = 1.0 / p->B4P(thetaRout);
    }
    pp->pdiblb      = p->B4P(pdiblb);
    pp->pdits       = p->B4P(pdits);
    pp->pditsd      = p->B4P(pditsd);
    pp->pditsl_term = 1.0 + m->B4P(pditsl) * leff;
    if (p->B4P(pdits) > B4V_MIN_EXP) {
        pp->f_pdits = 1;
        pp->inv_pdits = 1.0 / p->B4P(pdits);
    }
    pp->pscbe1_litl = p->B4P(pscbe1) * p->B4P(litl);
#if B4_IS_V6
    if (p->B4P(pscbe2) > 0.0 && p->B4P(pscbe1) >= 0.0) {
#else
    if (p->B4P(pscbe2) > 0.0) {
#endif
        pp->f_pscbe = 1;
        pp->inv_pscbe2 = 1.0 / p->B4P(pscbe2);
    }
    double atmp = p->B4P(alpha0) + p->B4P(alpha1) * leff;
    if (atmp > 0.0 && p->B4P(beta0) > 0.0) {
        pp->f_isub = 1;
        pp->alpha_ov_leff = atmp / leff;
    }
    pp->beta0 = p->B4P(beta0);
    if (m->B4P(vtlGiven) && m->B4P(vtl) > 0.0) {
        pp->f_vtl = 1;
        pp->inv_vtl_tfactor = 1.0 / (p->B4P(vtl) * p->B4P(tfactor));
    }
    pp->vtfbphi2 = h->B4P(vtfbphi2);

    pp->inv_3toxe    = 1.0 / (3.0 * m->B4P(toxe));
    pp->agidl_weffCJ = p->B4P(agidl) * p->B4P(weffCJ);
    pp->bgidl        = p->B4P(bgidl);
    pp->cgidl        = p->B4P(cgidl);
    pp->egidl        = p->B4P(egidl);
    pp->f_gidl_en    = (p->B4P(agidl) > 0.0 && p->B4P(bgidl) > 0.0 && p->B4P(cgidl) > 0.0) ? 1 : 0;
#if B4_IS_V6
    pp->agisl_weffCJ = p->B4P(agisl) * p->B4P(weffCJ);
    pp->bgisl        = p->B4P(bgisl);
    pp->cgisl        = p->B4P(cgisl);
    pp->egisl        = p->B4P(egisl);
    pp->f_gisl_en    = (p->B4P(agisl) > 0.0 && p->B4P(bgisl) > 0.0 && p->B4P(cgisl) > 0.0) ? 1 : 0;
#else
    pp->agisl_weffCJ = pp->agidl_weffCJ;
    pp->bgisl        = pp->bgidl;
    pp->cgisl        = pp->cgidl;
    pp->egisl        = pp->egidl;
    pp->f_gisl_en    = pp->f_gidl_en;
#endif

    pp->noff   = p->B4P(noff);
    pp->voffcv = p->B4P(voffcv);
    pp->acde   = p->B4P(acde);
    pp->ldeb   = p->B4P(ldeb);
    pp->moin   = p->B4P(moin);
    if (m->B4P(xpart) > 0.5) {
        pp->f_xpart_gt05 = 1;
        pp->xpart_mode = 1;
    } else if (m->B4P(xpart) < 0.5) {
        pp->f_xpart_lt05 = 1;
        pp->xpart_mode = 0;
    } else {
        pp->xpart_mode = 2;
    }

    pp->cgdo        = p->B4P(cgdo);
    pp->cgso        = p->B4P(cgso);
    pp->cgbo        = p->B4P(cgbo);
    pp->weffCV_cgdl = p->B4P(weffCV) * p->B4P(cgdl);
    pp->ckappad     = p->B4P(ckappad);
    pp->inv_ckappad = 1.0 / p->B4P(ckappad);
    pp->weffCV_cgsl = p->B4P(weffCV) * p->B4P(cgsl);
    pp->ckappas     = p->B4P(ckappas);
    pp->inv_ckappas = 1.0 / p->B4P(ckappas);

    pp->PhiBS    = m->B4P(PhiBS);    pp->invPhiBS    = 1.0 / m->B4P(PhiBS);
    pp->PhiBSWS  = m->B4P(PhiBSWS);  pp->invPhiBSWS  = 1.0 / m->B4P(PhiBSWS);
    pp->PhiBSWGS = m->B4P(PhiBSWGS); pp->invPhiBSWGS = 1.0 / m->B4P(PhiBSWGS);
    pp->PhiBD    = m->B4P(PhiBD);    pp->invPhiBD    = 1.0 / m->B4P(PhiBD);
    pp->PhiBSWD  = m->B4P(PhiBSWD);  pp->invPhiBSWD  = 1.0 / m->B4P(PhiBSWD);
    pp->PhiBSWGD = m->B4P(PhiBSWGD); pp->invPhiBSWGD = 1.0 / m->B4P(PhiBSWGD);

    double mjs    = m->B4P(SbulkJctBotGradingCoeff);
    double mjsws  = m->B4P(SbulkJctSideGradingCoeff);
    double mjswgs = m->B4P(SbulkJctGateSideGradingCoeff);
    double mjd    = m->B4P(DbulkJctBotGradingCoeff);
    double mjswd  = m->B4P(DbulkJctSideGradingCoeff);
    double mjswgd = m->B4P(DbulkJctGateSideGradingCoeff);
    pp->MJS    = mjs;    pp->inv1mMJS    = 1.0 / (1.0 - mjs);
    pp->MJSWS  = mjsws;  pp->inv1mMJSWS  = 1.0 / (1.0 - mjsws);
    pp->MJSWGS = mjswgs; pp->inv1mMJSWGS = 1.0 / (1.0 - mjswgs);
    pp->MJD    = mjd;    pp->inv1mMJD    = 1.0 / (1.0 - mjd);
    pp->MJSWD  = mjswd;  pp->inv1mMJSWD  = 1.0 / (1.0 - mjswd);
    pp->MJSWGD = mjswgd; pp->inv1mMJSWGD = 1.0 / (1.0 - mjswgd);
    pp->f_mjs_half    = (mjs    == 0.5) ? 1 : 0;
    pp->f_mjsws_half  = (mjsws  == 0.5) ? 1 : 0;
    pp->f_mjswgs_half = (mjswgs == 0.5) ? 1 : 0;
    pp->f_mjd_half    = (mjd    == 0.5) ? 1 : 0;
    pp->f_mjswd_half  = (mjswd  == 0.5) ? 1 : 0;
    pp->f_mjswgd_half = (mjswgd == 0.5) ? 1 : 0;
}

/* Complete 33-bit feature mask covering every control-flow branch in bsim4_soa12_stages.h
 * so groups with identical feature flags can safely pool tails into 6x128b super-group tiles. */
static inline uint64_t
B4P(ppFeatureMask)(const BSIM4ApplePParam *pp)
{
    uint64_t m = 0;
    if (pp->f_dvt0w)            m |= (1ULL << 0);
    if (pp->f_dvtp0)            m |= (1ULL << 1);
    if (pp->f_ngate_valid)      m |= (1ULL << 2);
    if (pp->has_ud)             m |= (1ULL << 3);
    if (pp->is_v6)              m |= (1ULL << 4);
    if (pp->f_has_a1)           m |= (1ULL << 5);
    if (pp->f_lambda)           m |= (1ULL << 6);
    if (pp->f_fprout)           m |= (1ULL << 7);
    if (pp->pvag != 0.0)        m |= (1ULL << 8);
    if (pp->f_pclm)             m |= (1ULL << 9);
    if (pp->f_thetaRout)        m |= (1ULL << 10);
    if (pp->pdiblb != 0.0)      m |= (1ULL << 11);
    if (pp->f_pdits)            m |= (1ULL << 12);
    if (pp->f_pscbe)            m |= (1ULL << 13);
    if (pp->f_isub)             m |= (1ULL << 14);
    if (pp->f_vtl)              m |= (1ULL << 15);
    if (pp->f_gidl_en)          m |= (1ULL << 16);
    if (pp->f_gisl_en)          m |= (1ULL << 17);
    if (pp->f_nf_ne1)           m |= (1ULL << 18);
    if (pp->has_trap_tunnel)    m |= (1ULL << 19);
    if (pp->f_vfbzb_le0)        m |= (1ULL << 20);
    if (pp->f_k1ox_zero)        m |= (1ULL << 21);
    if (pp->f_k1ox_le0)         m |= (1ULL << 22);
    m |= ((uint64_t)(pp->xpart_mode & 3) << 23);
    if (pp->f_mjs_half)         m |= (1ULL << 25);
    if (pp->f_mjsws_half)       m |= (1ULL << 26);
    if (pp->f_mjswgs_half)      m |= (1ULL << 27);
    if (pp->f_mjd_half)         m |= (1ULL << 28);
    if (pp->f_mjswd_half)       m |= (1ULL << 29);
    if (pp->f_mjswgd_half)      m |= (1ULL << 30);
    if (pp->weffCV_cgdl != 0.0) m |= (1ULL << 31);
    if (pp->weffCV_cgsl != 0.0) m |= (1ULL << 32);
    return m;
}

static void
B4P(ensureAvxPack)(B4P(model) *head, CKTcircuit *ckt)
{
    const int exp_fast = B4_CKT_EXP_FAST(ckt);
    const int adev_flag = B4_CKT_ADEV_FLAG(ckt);
    const int is_msd_med = (exp_fast != 0 && adev_flag != 0 && ckt->CKTmaxEqNum >= 700);
#if NGSPICE_OPT_BSIM4_FP32
    const int want_f32 = (exp_fast != 0 && (ckt->CKTmaxEqNum >= 1150 || is_msd_med));
#else
    const int want_f32 = 0;
#endif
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
        (!want_f32 || (head->B4P(AvxBlocks) != NULL && ((BSIM4ApplePack *)head->B4P(AvxBlocks))->hasF32)))
        return;

#ifdef KLU
    if (head->B4P(AvxLatent) && ckt->CKTmatrix && ckt->CKTmatrix->CKTkluMODE &&
        ckt->CKTmatrix->SMPkluMatrix)
        B4P(latentUnfreezeAll)(head, ckt, ckt->CKTmatrix->SMPkluMatrix);
#endif
    B4P(freeApplePack)(head);
    FREE(head->B4P(AvxFallbackIdx));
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

    /* Discover constant DC supply rails, mark g_exp_rail_flags digital bits,
     * and classify repeated digital standard-cell / PEX LUT MOSFETs BEFORE sorting & grouping!
     * Only active in exp_fast mode (std mode uses zero LUT/digital-bypass metadata -> 0 setup cost!). */
    int16_t *instGeomId = NULL;
    uint8_t *instIsDig  = NULL;
    uint8_t *instSymLut = NULL;
    int nDigGeoms = 0;
    int nDigInsts = 0;
    double lut_vdd = 0.0;
#if NGSPICE_OPT_BSIM4_LUT
    if (exp_fast != 0 && nElig > 32) {
        instGeomId = (int16_t *)malloc((size_t)count * sizeof(int16_t));
        instIsDig  = (uint8_t *)calloc((size_t)count, sizeof(uint8_t));
        instSymLut = (uint8_t *)calloc((size_t)count, sizeof(uint8_t));
        if (instGeomId) {
            for (int idx = 0; idx < count; idx++)
                instGeomId[idx] = -1;
        }
    }
    if (exp_fast != 0 && instGeomId && nElig > 32) {
        uint8_t *rail_kind = NULL;
        int is_single_supply = 0;
        lut_vdd = b4a_lut_discover_rails(ckt, &rail_kind, &is_single_supply);
        if (rail_kind && lut_vdd >= 1.2) {
            const int nmax_eq = ckt->CKTmaxEqNum;
            {
                unsigned char *rfl = B4_RAIL_FLAGS(ckt);
                if (is_single_supply && rfl != NULL) {
                    int max_u = B4_RAIL_LEN(ckt) - 1;
                    for (int ei = 0; ei < nElig; ei++) {
                        B4P(instance) *h = InstArray[eligIdx[ei]];
                        B4P(model) *m = B4P(modPtr)(h);
                        int bn = h->B4P(bNodePrime);
                        int want_rk = (m->B4P(type) > 0) ? 1 : 2;
                        if (bn < 0 || bn > nmax_eq || rail_kind[bn] != want_rk)
                            continue;
                        unsigned char bit_r = (want_rk == 1) ? 1u : 2u;
                        int dn = h->B4P(dNodePrime);
                        int sn = h->B4P(sNodePrime);
                        if (dn > 0 && dn <= max_u) rfl[dn] |= bit_r;
                        if (sn > 0 && sn <= max_u) rfl[sn] |= bit_r;
                    }
                }
            }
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
            B4ALutGeomKey *hkeys = (B4ALutGeomKey *)calloc((size_t)hcap, sizeof(B4ALutGeomKey));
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
                const int is_sc_lut_skip = (exp_fast != 0 && !(ckt->CKTmode & MODEUIC) &&
                                            ckt->CKTmaxStep >= 5.0e-9 && ckt->CKTmaxStep <= 50.0e-9 &&
                                            ckt->CKTreltol <= 3.0e-3);
                const int allow_pex_lut = (exp_fast != 0 && !is_sc_lut_skip &&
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
                    if (exp_fast != 0 && !is_pex_db_lut)
                        inst_dig_cand[idx] = (uint8_t)((!has_nonzero_ad_as && sym_jct) ? 2 : 1);
                    if (instSymLut && sym_jct)
                        instSymLut[idx] = 1;
                    B4ALutGeomKey key;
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
                    uint64_t hv = b4a_lut_hash_key(&key);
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
#endif /* NGSPICE_OPT_BSIM4_LUT */

    if (exp_fast != 0 && (ckt->CKTmode & MODEUIC) &&
        ((ckt->CKTmaxEqNum >= 950 && ckt->CKTmaxEqNum < 1150) ||
         (adev_flag != 0 && ckt->CKTmaxEqNum >= 150 && ckt->CKTmaxEqNum < 1150)))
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

    const int uic_tt_no_dig = ((ckt->CKTmode & MODEUIC) &&
                               ((ckt->CKTmaxEqNum >= 950 && ckt->CKTmaxEqNum < 1150) ||
                                (exp_fast != 0 && adev_flag != 0 &&
                                 ckt->CKTmaxEqNum >= 150 && ckt->CKTmaxEqNum < 1150)));
    const int tiny_ckt = (ckt->CKTmaxEqNum < 500);
    const int do_dig_sort = (!tiny_ckt && exp_fast != 0);
    const int do_topo_sort = ((!tiny_ckt && exp_fast != 0 &&
                               !(ckt->CKTmode & MODEUIC) && ckt->CKTmaxStep >= 5.0e-9 &&
                               ckt->CKTmaxStep <= 50.0e-9 && ckt->CKTreltol <= 3.0e-3) ||
                              getenv("NGSPICE_TOPO_SORT") != NULL);

    B4P(GroupSortKey) *keys = TMALLOC(B4P(GroupSortKey), nElig > 0 ? nElig : 1);
    for (int ei = 0; ei < nElig; ei++) {
        int idx = eligIdx[ei];
        B4P(instance) *h = InstArray[idx];
        B4P(model) *m = B4P(modPtr)(h);
        B4P(GroupSortKey) *k = &keys[ei];
        int sn = h->B4P(sNodePrime), bn = h->B4P(bNodePrime);
        int gn = h->B4P(gNodePrime), dn = h->B4P(dNodePrime);
        int is_d = (instIsDig != NULL && instIsDig[idx] != 0 && !(uic_tt_no_dig && h->B4P(hasTrapTunnel)));
        int has_l = (instGeomId != NULL && instGeomId[idx] >= 0);
        k->mod_name     = m->gen.GENmodName;
        k->inst_name    = h->B4P(name);
        k->l            = h->B4P(l);
        k->w            = h->B4P(w);
        k->mod_ptr      = (uintptr_t)m;
        k->pp_ptr       = (uintptr_t)h->pParam;
        k->has_trap     = h->B4P(hasTrapTunnel) ? 1 : 0;
        k->topo_class   = (sn == 0 && bn == 0) ? 0 : ((sn == bn) ? 1 : ((bn == 0) ? 2 : 3));
        k->is_dig       = (do_dig_sort && nDigInsts > 0 && is_d) ? 1u : 0u;
        k->has_lut      = (do_dig_sort && nDigGeoms > 0 && has_l) ? 1u : 0u;
        k->rail_tied    = (k->has_lut && (sn == bn || dn == bn)) ? 1u : 0u;
        k->sort_by_topo = do_topo_sort ? 1u : 0u;
        k->sNodePrime   = sn;
        k->bNodePrime   = bn;
        k->gNodePrime   = gn;
        k->dNodePrime   = dn;
        k->nf           = h->B4P(nf);
        k->vth0         = h->B4P(vth0);
        k->vfb          = h->B4P(vfb);
        k->vfbzb        = h->B4P(vfbzb);
        k->vbsc         = h->B4P(vbsc);
        k->k2ox         = h->B4P(k2ox);
        k->eta0         = h->B4P(eta0);
        k->u0temp       = h->B4P(u0temp);
        k->vsattemp     = h->B4P(vsattemp);
        k->vtfbphi2     = h->B4P(vtfbphi2);
        k->orig_idx     = idx;
    }

    if (nElig > 1) {
        qsort(keys, (size_t)nElig, sizeof(B4P(GroupSortKey)), B4P(cmpGroupKey));
    }

    int nGroups = 0;
    int run_len = 0;
    for (int i = 0; i < nElig; i++) {
        if (i == 0 || !B4P(sameGroupKey)(&keys[i], &keys[i - 1]) || run_len >= B4A_MAX_GROUP_CHUNK) {
            nGroups++;
            run_len = 1;
        } else {
            run_len++;
        }
    }

    BSIM4ApplePack *pack = (BSIM4ApplePack *)calloc(1, sizeof(BSIM4ApplePack));
    int alloc_ok = (pack != NULL);
    if (alloc_ok && nElig > 0) {
        if (posix_memalign((void **)&pack->groups, 128, (size_t)nGroups * sizeof(BSIM4AppleGroup)) != 0) alloc_ok = 0;
        if (alloc_ok && posix_memalign((void **)&pack->checks, 128, (size_t)nElig * sizeof(BSIM4AppleCheck)) != 0) alloc_ok = 0;
        if (alloc_ok && posix_memalign((void **)&pack->stamps, 64, (size_t)nElig * sizeof(BSIM4AppleStamp)) != 0) alloc_ok = 0;
        if (alloc_ok && posix_memalign((void **)&pack->l2s, 64, (size_t)nElig * sizeof(BSIM4AppleL2)) != 0) alloc_ok = 0;
        if (alloc_ok && posix_memalign((void **)&pack->jcts, 64, (size_t)nElig * sizeof(BSIM4AppleJct)) != 0) alloc_ok = 0;
        if (alloc_ok) {
            pack->eval_q     = (int *)malloc((size_t)(nElig + 2) * sizeof(int));
            pack->orig_order = (nFb == 0 && nElig <= 64) ? (int *)malloc((size_t)(nElig + 2) * sizeof(int)) : NULL;
            pack->eval_vds   = (double *)malloc((size_t)(nElig + 2) * sizeof(double));
            pack->eval_vgs   = (double *)malloc((size_t)(nElig + 2) * sizeof(double));
            pack->eval_vbs   = (double *)malloc((size_t)(nElig + 2) * sizeof(double));
            if (!pack->eval_q || (nFb == 0 && nElig <= 64 && !pack->orig_order) ||
                !pack->eval_vds || !pack->eval_vgs || !pack->eval_vbs)
                alloc_ok = 0;
        }
    }

    if (!alloc_ok) {
        if (pack) {
            free(pack->groups); free(pack->checks); free(pack->stamps);
            free(pack->l2s); free(pack->jcts);
            free(pack->eval_q); free(pack->orig_order);
            free(pack->eval_vds); free(pack->eval_vgs); free(pack->eval_vbs);
            free(pack);
        }
        free(instSymLut);
        free(instIsDig);
        free(instGeomId);
        FREE(eligIdx);
        FREE(keys);
        for (int idx = 0; idx < count; idx++) fbIdx[idx] = idx;
        head->B4P(AvxFallbackIdx) = fbIdx;
        head->B4P(AvxFallbackCount) = count;
        head->B4P(AvxBuiltTemp) = ckt->CKTtemp;
        head->B4P(AvxKluAxBase) = ax;
        head->B4P(AvxKluNz) = nz;
        head->B4P(AvxBuilt) = 1;
        return;
    }

    if (nElig > 0) {
        memset(pack->checks, 0, (size_t)nElig * sizeof(BSIM4AppleCheck));
        memset(pack->stamps, 0, (size_t)nElig * sizeof(BSIM4AppleStamp));
        memset(pack->l2s,    0, (size_t)nElig * sizeof(BSIM4AppleL2));
        memset(pack->jcts,   0, (size_t)nElig * sizeof(BSIM4AppleJct));
    }

    pack->kluAxBase    = ax;
    pack->kluNz        = (int)nz;
    pack->nGroups      = nGroups;
    pack->nSuperGroups = 0;
    pack->nElig        = nElig;

    uint64_t sg_fmasks[B4S_MAX_SG];
    int nSG = 0;

    uintptr_t ax_addr = (uintptr_t)ax;
    size_t ax_bytes = (size_t)nz * sizeof(double);

    int gi = -1;
#if NGSPICE_OPT_BSIM4_LUT
    const int allow_lut_flag = (exp_fast != 0 && !b4_env_lut_disabled());
#else
    const int allow_lut_flag = 0;
#endif
    for (int i = 0; i < nElig; i++) {
        int orig_idx = keys[i].orig_idx;
        B4P(instance) *h = InstArray[orig_idx];
        B4P(model) *m = B4P(modPtr)(h);
#if B4_IS_V6
        struct bsim4v6SizeDependParam *p = h->pParam;
#else
        struct bsim4v5SizeDependParam *p = h->pParam;
#endif
        if (i == 0 || !B4P(sameGroupKey)(&keys[i], &keys[i - 1]) ||
            pack->groups[gi].count >= B4A_MAX_GROUP_CHUNK) {
            gi++;
            pack->groups[gi].offset = i;
            pack->groups[gi].count  = 0;
            pack->groups[gi].lut_geom_id = -1;
            pack->groups[gi].super_gid   = -1;
            pack->groups[gi].is_digital = (exp_fast != 0 && nDigInsts > 0) ? 1 : 0;
            pack->groups[gi].has_f32 = 0;
            pack->groups[gi].has_lut = 0;
            B4P(fillApplePParam)(&pack->groups[gi].pp, h, m, ckt);
            uint64_t fm = B4P(ppFeatureMask)(&pack->groups[gi].pp);
            int sg = -1;
            for (int s = 0; s < nSG; s++) {
                if (sg_fmasks[s] == fm) { sg = s; break; }
            }
            if (sg < 0 && nSG < B4S_MAX_SG) {
                sg = nSG++;
                sg_fmasks[sg] = fm;
            }
            pack->groups[gi].super_gid = sg;
        }
        pack->groups[gi].count++;

        BSIM4AppleCheck *c  = &pack->checks[i];
        BSIM4AppleStamp *sp = &pack->stamps[i];
        BSIM4AppleL2    *l2 = &pack->l2s[i];
        BSIM4AppleJct   *jc = &pack->jcts[i];

        c->dNodePrime = h->B4P(dNodePrime);
        c->gNodePrime = h->B4P(gNodePrime);
        c->sNodePrime = h->B4P(sNodePrime);
        c->bNodePrime = h->B4P(bNodePrime);
        c->stateBase  = h->B4P(states);
        c->instIdx    = keys[i].orig_idx;
        if (pack->orig_order)
            pack->orig_order[keys[i].orig_idx] = i;
        c->has_dint   = (h->B4P(dNode) != h->B4P(dNodePrime)) ? 1 : 0;
        c->has_sint   = (h->B4P(sNode) != h->B4P(sNodePrime)) ? 1 : 0;
        c->type       = (double)m->B4P(type);

        sp->m          = h->B4P(m);
        sp->drainCond  = h->B4P(drainConductance);
        sp->sourceCond = h->B4P(sourceConductance);
        sp->mgd        = h->B4P(m) * h->B4P(drainConductance);
        sp->mgs        = h->B4P(m) * h->B4P(sourceConductance);
        sp->vcrit      = m->B4P(vcrit);
        sp->von        = h->B4P(von);

        l2->m     = h->B4P(m);
        l2->mtype = h->B4P(m) * (double)m->B4P(type);

        if (ax != NULL && nz > 0) {
            sp->kluOff[0]  = B4P(ptrToKluOff)(h->B4P(GPgpPtr), ax_addr, ax_bytes, (int)nz);
            sp->kluOff[1]  = B4P(ptrToKluOff)(h->B4P(GPdpPtr), ax_addr, ax_bytes, (int)nz);
            sp->kluOff[2]  = B4P(ptrToKluOff)(h->B4P(GPspPtr), ax_addr, ax_bytes, (int)nz);
            sp->kluOff[3]  = B4P(ptrToKluOff)(h->B4P(GPbpPtr), ax_addr, ax_bytes, (int)nz);
            sp->kluOff[4]  = B4P(ptrToKluOff)(h->B4P(DPdpPtr), ax_addr, ax_bytes, (int)nz);
            sp->kluOff[5]  = B4P(ptrToKluOff)(h->B4P(DPgpPtr), ax_addr, ax_bytes, (int)nz);
            sp->kluOff[6]  = B4P(ptrToKluOff)(h->B4P(DPspPtr), ax_addr, ax_bytes, (int)nz);
            sp->kluOff[7]  = B4P(ptrToKluOff)(h->B4P(DPbpPtr), ax_addr, ax_bytes, (int)nz);
            sp->kluOff[8]  = B4P(ptrToKluOff)(h->B4P(SPdpPtr), ax_addr, ax_bytes, (int)nz);
            sp->kluOff[9]  = B4P(ptrToKluOff)(h->B4P(SPgpPtr), ax_addr, ax_bytes, (int)nz);
            sp->kluOff[10] = B4P(ptrToKluOff)(h->B4P(SPspPtr), ax_addr, ax_bytes, (int)nz);
            sp->kluOff[11] = B4P(ptrToKluOff)(h->B4P(SPbpPtr), ax_addr, ax_bytes, (int)nz);
            sp->kluOff[12] = B4P(ptrToKluOff)(h->B4P(BPdpPtr), ax_addr, ax_bytes, (int)nz);
            sp->kluOff[13] = B4P(ptrToKluOff)(h->B4P(BPgpPtr), ax_addr, ax_bytes, (int)nz);
            sp->kluOff[14] = B4P(ptrToKluOff)(h->B4P(BPspPtr), ax_addr, ax_bytes, (int)nz);
            sp->kluOff[15] = B4P(ptrToKluOff)(h->B4P(BPbpPtr), ax_addr, ax_bytes, (int)nz);
        }

        /* Per-instance junction parameters */
        uint16_t jf = 0;
        jc->SourceSatCurrent = h->B4P(SourceSatCurrent);
        jc->DrainSatCurrent  = h->B4P(DrainSatCurrent);
        if (jc->SourceSatCurrent > 0.0) jf |= B4A_JF_SRC_SAT;
        if (jc->DrainSatCurrent  > 0.0) jf |= B4A_JF_DRN_SAT;
        jc->vjsmFwd  = h->B4P(vjsmFwd);
        jc->vjdmFwd  = h->B4P(vjdmFwd);
        jc->IVjsmFwd = h->B4P(IVjsmFwd);
        jc->IVjdmFwd = h->B4P(IVjdmFwd);

        double czbs    = m->B4P(SunitAreaTempJctCap) * h->B4P(Aseff);
        double czbssw  = m->B4P(SunitLengthSidewallTempJctCap) * h->B4P(Pseff);
        double czbsswg = m->B4P(SunitLengthGateSidewallTempJctCap) * p->B4P(weffCJ) * h->B4P(nf);
        double czbd    = m->B4P(DunitAreaTempJctCap) * h->B4P(Adeff);
        double czbdsw  = m->B4P(DunitLengthSidewallTempJctCap) * h->B4P(Pdeff);
        double czbdswg = m->B4P(DunitLengthGateSidewallTempJctCap) * p->B4P(weffCJ) * h->B4P(nf);
        jc->czbs = czbs; jc->czbssw = czbssw; jc->czbsswg = czbsswg;
        jc->czbd = czbd; jc->czbdsw = czbdsw; jc->czbdswg = czbdswg;
        if (czbs    > 0.0) jf |= B4A_JF_CZBS;
        if (czbssw  > 0.0) jf |= B4A_JF_CZBSSW;
        if (czbsswg > 0.0) jf |= B4A_JF_CZBSSWG;
        if (czbd    > 0.0) jf |= B4A_JF_CZBD;
        if (czbdsw  > 0.0) jf |= B4A_JF_CZBDSW;
        if (czbdswg > 0.0) jf |= B4A_JF_CZBDSWG;

        const BSIM4ApplePParam *pp = &pack->groups[gi].pp;
        jc->jctS_sum = czbs + czbssw + czbsswg;
        jc->jctD_sum = czbd + czbdsw + czbdswg;
        jc->jctS_lin = czbs * pp->MJS * pp->invPhiBS
                     + czbssw * pp->MJSWS * pp->invPhiBSWS
                     + czbsswg * pp->MJSWGS * pp->invPhiBSWGS;
        jc->jctD_lin = czbd * pp->MJD * pp->invPhiBD
                     + czbdsw * pp->MJSWD * pp->invPhiBSWD
                     + czbdswg * pp->MJSWGD * pp->invPhiBSWGD;

        if (h->B4P(hasTrapTunnel)) {
            jc->SjctRevSat = h->B4P(SjctTempRevSatCur);
            jc->DjctRevSat = h->B4P(DjctTempRevSatCur);
            jc->SswRevSat  = h->B4P(SswTempRevSatCur);
            jc->DswRevSat  = h->B4P(DswTempRevSatCur);
            jc->SswgRevSat = h->B4P(SswgTempRevSatCur);
            jc->DswgRevSat = h->B4P(DswgTempRevSatCur);
            if (jc->SjctRevSat != 0.0) jf |= B4A_JF_TT_S;
            if (jc->DjctRevSat != 0.0) jf |= B4A_JF_TT_D;
            if (jc->SswRevSat  != 0.0) jf |= B4A_JF_TT_SSW;
            if (jc->DswRevSat  != 0.0) jf |= B4A_JF_TT_DSW;
            if (jc->SswgRevSat != 0.0) jf |= B4A_JF_TT_SSWG;
            if (jc->DswgRevSat != 0.0) jf |= B4A_JF_TT_DSWG;
        }
        jc->flags = jf;

        /* Assign per-instance digital / LUT metadata */
        uint8_t is_d = (exp_fast != 0 && instIsDig != NULL && instIsDig[orig_idx] != 0 &&
                        !(uic_tt_no_dig && pack->groups[gi].pp.has_trap_tunnel)) ? 1u : 0u;
        sp->is_digital = is_d;
        if (!is_d)
            pack->groups[gi].is_digital = 0;
        int16_t gid = (allow_lut_flag && instGeomId != NULL) ? instGeomId[orig_idx] : (int16_t)-1;
        sp->lut_geom_id = gid;
        if (gid >= 0) {
            pack->groups[gi].has_lut = 1;
            if (pack->groups[gi].lut_geom_id < 0)
                pack->groups[gi].lut_geom_id = gid;
        }
        uint8_t rf = 0;
        if (c->sNodePrime == c->bNodePrime) rf |= 1u;
        if (c->dNodePrime == c->bNodePrime) rf |= 2u;
        if (c->type < 0.0)                  rf |= 4u;
        if (instSymLut && instSymLut[orig_idx]) rf |= 8u;
        sp->lut_rail_flags = rf;
        sp->reanchor_cnt   = 0;
        sp->reanchor_drift = 0.0f;
    }
    pack->nSuperGroups = nSG;

    /* Build lazy-populated 2D Bicubic Hermite Digital LUT + 4-wide NEON FP32 pack */
    if (nElig > 0) {
#if NGSPICE_OPT_BSIM4_LUT
        if (allow_lut_flag && nDigGeoms > 0 && lut_vdd >= 1.2) {
            BSIM4ApplePParam *protoPPs  = (BSIM4ApplePParam *)calloc((size_t)nDigGeoms, sizeof(BSIM4ApplePParam));
            BSIM4AppleJct    *protoJcts = (BSIM4AppleJct *)calloc((size_t)nDigGeoms, sizeof(BSIM4AppleJct));
            uint8_t          *proto_done = (uint8_t *)calloc((size_t)nDigGeoms, sizeof(uint8_t));
            if (protoPPs && protoJcts && proto_done) {
                for (int g = 0; g < nGroups; g++) {
                    BSIM4AppleGroup *grp = &pack->groups[g];
                    if (!grp->has_lut) continue;
                    int off_g = grp->offset, cnt_g = grp->count;
                    for (int ii = 0; ii < cnt_g; ii++) {
                        int idx_p = off_g + ii;
                        int gid = (int)pack->stamps[idx_p].lut_geom_id;
                        if (gid < 0 || gid >= nDigGeoms || proto_done[gid])
                            continue;
                        BSIM4ApplePParam *pp_d = &protoPPs[gid];
                        BSIM4AppleJct    *jc_d = &protoJcts[gid];
                        *pp_d = grp->pp;
                        *jc_d = pack->jcts[idx_p];
                        const BSIM4AppleCheck *c = &pack->checks[idx_p];
                        if (c->dNodePrime == c->bNodePrime && c->sNodePrime != c->bNodePrime) {
                            /* PEX DB-tied transistor: LUT runs forward mode (D -> real S),
                             * so mirror source junction/GIDL/overlap params into drain slots. */
                            pp_d->invNvtmd       = pp_d->invNvtms;
                            pp_d->agidl_weffCJ   = pp_d->agisl_weffCJ;
                            pp_d->bgidl          = pp_d->bgisl;
                            pp_d->cgidl          = pp_d->cgisl;
                            pp_d->egidl          = pp_d->egisl;
                            pp_d->f_gidl_en      = pp_d->f_gisl_en;
                            pp_d->cgdo           = pp_d->cgso;
                            pp_d->weffCV_cgdl    = pp_d->weffCV_cgsl;
                            pp_d->ckappad        = pp_d->ckappas;
                            pp_d->inv_ckappad    = pp_d->inv_ckappas;
                            pp_d->PhiBD          = pp_d->PhiBS;
                            pp_d->invPhiBD       = pp_d->invPhiBS;
                            pp_d->PhiBSWD        = pp_d->PhiBSWS;
                            pp_d->invPhiBSWD     = pp_d->invPhiBSWS;
                            pp_d->PhiBSWGD       = pp_d->PhiBSWGS;
                            pp_d->invPhiBSWGD    = pp_d->invPhiBSWGS;
                            pp_d->MJD            = pp_d->MJS;
                            pp_d->inv1mMJD       = pp_d->inv1mMJS;
                            pp_d->f_mjd_half     = pp_d->f_mjs_half;
                            pp_d->MJSWD          = pp_d->MJSWS;
                            pp_d->inv1mMJSWD     = pp_d->inv1mMJSWS;
                            pp_d->f_mjswd_half   = pp_d->f_mjsws_half;
                            pp_d->MJSWGD         = pp_d->MJSWGS;
                            pp_d->inv1mMJSWGD    = pp_d->inv1mMJSWGS;
                            pp_d->f_mjswgd_half  = pp_d->f_mjswgs_half;
                            pp_d->invNvtmrs_d    = pp_d->invNvtmrs_s;
                            pp_d->invNvtmrssw_d  = pp_d->invNvtmrssw_s;
                            pp_d->invNvtmrsswg_d = pp_d->invNvtmrsswg_s;
                            pp_d->vtsd           = pp_d->vtss;
                            pp_d->vtsswd         = pp_d->vtssws;
                            pp_d->vtsswgd        = pp_d->vtsswgs;

                            jc_d->DrainSatCurrent = jc_d->SourceSatCurrent;
                            jc_d->vjdmFwd         = jc_d->vjsmFwd;
                            jc_d->IVjdmFwd        = jc_d->IVjsmFwd;
                            jc_d->czbd            = jc_d->czbs;
                            jc_d->czbdsw          = jc_d->czbssw;
                            jc_d->czbdswg         = jc_d->czbsswg;
                            jc_d->jctD_sum        = jc_d->jctS_sum;
                            jc_d->jctD_lin        = jc_d->jctS_lin;
                            jc_d->DjctRevSat      = jc_d->SjctRevSat;
                            jc_d->DswRevSat       = jc_d->SswRevSat;
                            jc_d->DswgRevSat      = jc_d->SswgRevSat;

                            uint16_t jf_m = jc_d->flags;
                            jf_m = (uint16_t)(jf_m & ~(B4A_JF_DRN_SAT | B4A_JF_CZBD | B4A_JF_CZBDSW | B4A_JF_CZBDSWG |
                                                       B4A_JF_TT_D | B4A_JF_TT_DSW | B4A_JF_TT_DSWG));
                            if (jf_m & B4A_JF_SRC_SAT)  jf_m |= B4A_JF_DRN_SAT;
                            if (jf_m & B4A_JF_CZBS)     jf_m |= B4A_JF_CZBD;
                            if (jf_m & B4A_JF_CZBSSW)   jf_m |= B4A_JF_CZBDSW;
                            if (jf_m & B4A_JF_CZBSSWG)  jf_m |= B4A_JF_CZBDSWG;
                            if (jf_m & B4A_JF_TT_S)     jf_m |= B4A_JF_TT_D;
                            if (jf_m & B4A_JF_TT_SSW)   jf_m |= B4A_JF_TT_DSW;
                            if (jf_m & B4A_JF_TT_SSWG)  jf_m |= B4A_JF_TT_DSWG;
                            jc_d->flags = jf_m;
                        }
                        pp_d->has_trap_tunnel = ((jc_d->flags & (B4A_JF_TT_S | B4A_JF_TT_D | B4A_JF_TT_SSW |
                                                                 B4A_JF_TT_DSW | B4A_JF_TT_SSWG | B4A_JF_TT_DSWG)) != 0) ? 1 : 0;
                        proto_done[gid] = 1;
                    }
                }
                BSIM4Arm64LutSet *lut = b4a_lut_create(lut_vdd, 0, nDigGeoms, protoPPs, protoJcts);
                if (lut)
                    pack->lutSet = (void *)lut;
            }
            free(protoPPs);
            free(protoJcts);
            free(proto_done);
        }
#else
        (void)allow_lut_flag;
        (void)nDigGeoms;
        (void)lut_vdd;
#endif /* NGSPICE_OPT_BSIM4_LUT */

        /* Pack 4-wide NEON FP32 parameter tables when exp_fast wants FP32 Chord eval */
#if NGSPICE_OPT_BSIM4_FP32
        if (want_f32 && !b4_env_fp32_disabled()) {
            BSIM4Arm64PParamF32 *f32g = NULL;
            BSIM4Arm64JctF32    *f32j = NULL;
            if (posix_memalign((void **)&f32g, 64, (size_t)nGroups * sizeof(BSIM4Arm64PParamF32)) == 0 &&
                posix_memalign((void **)&f32j, 64, (size_t)nElig * sizeof(BSIM4Arm64JctF32)) == 0)
            {
                for (int g = 0; g < nGroups; g++) {
                    bsim4_arm64_pack_pp_f32(&f32g[g], &pack->groups[g].pp);
                    pack->groups[g].has_f32 = 1;
                }
                for (int i = 0; i < nElig; i++) {
                    bsim4_arm64_pack_jct_f32(&f32j[i], &pack->jcts[i]);
                }
                pack->f32Groups = (void *)f32g;
                pack->f32Jcts   = (void *)f32j;
                pack->hasF32    = 1;
            } else {
                free(f32g);
                free(f32j);
            }
        }
#else
        (void)want_f32;
#endif /* NGSPICE_OPT_BSIM4_FP32 */
    }

    free(instSymLut);
    free(instIsDig);
    free(instGeomId);
    FREE(eligIdx);
    FREE(keys);
    head->B4P(AvxBlocks) = (void *)pack;
    head->B4P(AvxDyn) = NULL;
    head->B4P(AvxLatent) = NULL;
    head->B4P(AvxDynValid) = 0;
    head->B4P(AvxBlockCount) = nGroups;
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
    BSIM4ApplePack *pack = (BSIM4ApplePack *)head->B4P(AvxBlocks);
    if (!pack) return;
    B4P(instance) **InstArray = head->B4P(InstanceArray);
    int nElig = pack->nElig;
    for (int i = 0; i < nElig; i++) {
        BSIM4AppleCheck *c  = &pack->checks[i];
        BSIM4AppleStamp *sp = &pack->stamps[i];
        sp->von = InstArray[c->instIdx]->B4P(von);
        sp->f32_used = 0;
        sp->pad_flags = 0;
        sp->reanchor_cnt = 0;
        sp->reanchor_drift = 0.0f;
        c->phys_valid = 0;
        c->stamp_valid = 0;
        c->last_active_step = -100;
    }
    pack->step_valid = 0;
    head->B4P(AvxDynValid) = 1;
}

static inline double
B4P(avxBypassTol)(const CKTcircuit *ckt)
{
    static int init = 0;
    static int mode = 0;
    static double override_tol = 1.0e-6;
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

static inline int
B4P(instCacheMatch)(
    const BSIM4AppleCheck * restrict c,
    const BSIM4AppleStamp * restrict sp,
    const BSIM4AppleL2 * restrict l2,
    double vds, double vgs, double vbs,
    double vtol, double reltol, double abstol,
    double ag0, int exp_fast,
    int *exact_zero_step_out,
    int *exact_zero_base_out)
{
    double delvds = vds - l2->a_vds;
    double delvgs = vgs - l2->a_vgs;
    double delvbs = vbs - l2->a_vbs;
    double a0 = fabs(delvds), a1 = fabs(delvgs), a2 = fabs(delvbs);
    double dv = (a0 > a1) ? a0 : a1;
    if (a2 > dv) dv = a2;
    if (dv <= 1.0e-13) {
        if (exact_zero_base_out) *exact_zero_base_out = 1;
        if (exact_zero_step_out) {
            double ds0 = fabs(vds - c->last_vds);
            double ds1 = fabs(vgs - c->last_vgs);
            double ds2 = fabs(vbs - c->last_vbs);
            double dv_s = (ds0 > ds1) ? ds0 : ds1;
            if (ds2 > dv_s) dv_s = ds2;
            *exact_zero_step_out = (dv_s <= 1.0e-13);
        }
        return 1;
    }

    int dig_fast = (exp_fast && sp->is_digital && ag0 > 0.0 &&
                    (exp_fast >= 2 || ag0 <= 4.0e11));
    int is_ohmic = ((l2->a_vgs - sp->von) > 0.35 && fabs(l2->a_vds) < 0.05);
    int is_rail  = is_ohmic || (l2->a_vgs <= 0.05);
    double eff_vtol = vtol;
    if (dig_fast) {
        static int s_ed_init = 0;
        static double s_ed_act = -1.0, s_ed_rail = -1.0;
        if (!s_ed_init) {
            const char *ea = getenv("NGSPICE_EXP_DIG_BYPASS_TOL");
            const char *er = getenv("NGSPICE_EXP_DIG_RAIL_TOL");
            if (ea && ea[0]) s_ed_act = atof(ea);
            if (er && er[0]) s_ed_rail = atof(er);
            s_ed_init = 1;
        }
        double def_rail = (exp_fast >= 2) ? 1.60e-4 : 8.0e-5;
        double def_act  = (exp_fast >= 2) ? 3.5e-5  : 2.5e-5;
        eff_vtol = is_rail ? ((s_ed_rail > 0.0) ? s_ed_rail : def_rail)
                           : ((s_ed_act  > 0.0) ? s_ed_act  : def_act);
    }
    if (dv > eff_vtol)
        return 0;
    if ((vds >= 0.0) != (l2->a_vds >= 0.0) &&
        (fabs(vds) > 1.0e-11 || fabs(l2->a_vds) > 1.0e-11))
        return 0;

    /* Exact parity with bsim4_avx512_glue.h laneCacheHitMask:
     * Bound true 2nd-order Taylor linearization error (DC + ag0*C curvature). */
    double tfac = dig_fast ? 0.15 : 0.05;
    double v_rel = tfac * reltol;
    double v_abs = tfac * abstol;
    double dv2   = dv * dv;
    double c_curv = is_ohmic ? 2.0 : 20.0;
    double gd_sum = fabs(c->cd_g) + fabs(c->cd_d) + fabs(c->cd_b);
    double gb_sum = fabs(c->cb_g) + fabs(c->cb_d) + fabs(c->cb_b);
    double err2_d = c_curv * gd_sum * dv2;
    if (dig_fast || (ag0 > 0.0 && reltol > 2.0e-3)) {
        double cap_sum = fabs(l2->Cggb) + fabs(l2->Cdgb) + fabs(l2->Cddb);
        double c_cap   = (dig_fast && exp_fast >= 2)
                       ? (is_rail ? (0.35 * ag0) : (2.0 * ag0))
                       : (2.0 * ag0);
        err2_d += c_cap * cap_sum * dv2;
    }
    double err2_b = 20.0 * gb_sum * dv2;
    double tol0 = v_rel * fabs(l2->base_Idtot) + v_abs;
    double tol6 = v_rel * fabs(l2->base_Ibtot) + v_abs;
    if (err2_d >= tol0 || err2_b >= tol6)
        return 0;
    double ds0 = fabs(vds - c->last_vds);
    double ds1 = fabs(vgs - c->last_vgs);
    double ds2 = fabs(vbs - c->last_vbs);
    double dv_s = (ds0 > ds1) ? ds0 : ds1;
    if (ds2 > dv_s) dv_s = ds2;
    if (exact_zero_step_out) *exact_zero_step_out = (dv_s <= 1.0e-13);
    if (exact_zero_base_out) *exact_zero_base_out = (dv <= 1.0e-13);
    return 1;
}

static inline void
B4P(stampOneDirect)(
    const BSIM4ApplePack * restrict pack,
    const BSIM4AppleCheck * restrict c,
    const BSIM4AppleStamp * restrict sp,
    B4P(instance) **InstArray,
    double * restrict my_ax,
    double * restrict my_rhs,
    int stamp_mode)
{
    const double * restrict st = sp->st;
    if (stamp_mode == 1) {
#ifdef USE_OMP
        if (__builtin_expect(B4P(tls_direct_ax) != 0, 0)) {
            const int * restrict off = sp->kluOff;
            B4P(directAddRhs)(my_rhs, c->dNodePrime,  st[0]);
            B4P(directAddRhs)(my_rhs, c->gNodePrime, -st[1]);
            B4P(directAddRhs)(my_rhs, c->bNodePrime,  st[2]);
            B4P(directAddRhs)(my_rhs, c->sNodePrime,  st[3]);
            B4P(directAddAx)(my_ax, off[0],   st[4]);
            B4P(directAddAx)(my_ax, off[1],   st[5]);
            B4P(directAddAx)(my_ax, off[2],   st[6]);
            B4P(directAddAx)(my_ax, off[3],   st[7]);
            B4P(directAddAx)(my_ax, off[4],   st[8]);
            B4P(directAddAx)(my_ax, off[5],   st[9]);
            B4P(directAddAx)(my_ax, off[6],  -st[10]);
            B4P(directAddAx)(my_ax, off[7],  -st[11]);
            B4P(directAddAx)(my_ax, off[8],  -st[12]);
            B4P(directAddAx)(my_ax, off[9],   st[13]);
            B4P(directAddAx)(my_ax, off[10],  st[14]);
            B4P(directAddAx)(my_ax, off[11], -st[15]);
            B4P(directAddAx)(my_ax, off[12],  st[16]);
            B4P(directAddAx)(my_ax, off[13],  st[17]);
            B4P(directAddAx)(my_ax, off[14],  st[18]);
            B4P(directAddAx)(my_ax, off[15],  st[19]);
            if (__builtin_expect(c->has_dint | c->has_sint, 0)) {
                B4P(instance) *here = InstArray[c->instIdx];
                uintptr_t ax_addr = (uintptr_t)pack->kluAxBase;
                int klu_nz = pack->kluNz;
                size_t ax_bytes = (size_t)klu_nz * sizeof(double);
                if (c->has_dint) {
                    double mgd = sp->mgd;
                    B4P(directAddAx)(my_ax, B4P(ptrToKluOff)(here->B4P(DPdPtr), ax_addr, ax_bytes, klu_nz), -mgd);
                    B4P(directAddAx)(my_ax, B4P(ptrToKluOff)(here->B4P(DdpPtr), ax_addr, ax_bytes, klu_nz), -mgd);
                    B4P(directAddAx)(my_ax, B4P(ptrToKluOff)(here->B4P(DdPtr),  ax_addr, ax_bytes, klu_nz),  mgd);
                }
                if (c->has_sint) {
                    double mgs = sp->mgs;
                    B4P(directAddAx)(my_ax, B4P(ptrToKluOff)(here->B4P(SPsPtr), ax_addr, ax_bytes, klu_nz), -mgs);
                    B4P(directAddAx)(my_ax, B4P(ptrToKluOff)(here->B4P(SspPtr), ax_addr, ax_bytes, klu_nz), -mgs);
                    B4P(directAddAx)(my_ax, B4P(ptrToKluOff)(here->B4P(SsPtr),  ax_addr, ax_bytes, klu_nz),  mgs);
                }
            }
            return;
        }
#endif
        const int * restrict off = sp->kluOff;
        int dn = c->dNodePrime;
        int gn = c->gNodePrime;
        int sn = c->sNodePrime;
        int bn = c->bNodePrime;
        if (dn) my_rhs[dn] += st[0];
        if (gn) my_rhs[gn] -= st[1];
        if (bn) my_rhs[bn] += st[2];
        if (sn) my_rhs[sn] += st[3];
        /* 4-way ground-skip stamping: eliminates serialized my_ax[inz] store-forwarding stalls */
        if (sn != 0 && bn != 0) {
            my_ax[off[0]]  += st[4];
            my_ax[off[1]]  += st[5];
            my_ax[off[2]]  += st[6];
            my_ax[off[3]]  += st[7];
            my_ax[off[4]]  += st[8];
            my_ax[off[5]]  += st[9];
            my_ax[off[6]]  -= st[10];
            my_ax[off[7]]  -= st[11];
            my_ax[off[8]]  -= st[12];
            my_ax[off[9]]  += st[13];
            my_ax[off[10]] += st[14];
            my_ax[off[11]] -= st[15];
            my_ax[off[12]] += st[16];
            my_ax[off[13]] += st[17];
            my_ax[off[14]] += st[18];
            my_ax[off[15]] += st[19];
        } else if (sn != 0) {
            my_ax[off[0]]  += st[4];
            my_ax[off[1]]  += st[5];
            my_ax[off[2]]  += st[6];
            my_ax[off[4]]  += st[8];
            my_ax[off[5]]  += st[9];
            my_ax[off[6]]  -= st[10];
            my_ax[off[8]]  -= st[12];
            my_ax[off[9]]  += st[13];
            my_ax[off[10]] += st[14];
        } else if (bn != 0) {
            my_ax[off[0]]  += st[4];
            my_ax[off[1]]  += st[5];
            my_ax[off[3]]  += st[7];
            my_ax[off[4]]  += st[8];
            my_ax[off[5]]  += st[9];
            my_ax[off[7]]  -= st[11];
            my_ax[off[12]] += st[16];
            my_ax[off[13]] += st[17];
            my_ax[off[15]] += st[19];
        } else {
            my_ax[off[0]]  += st[4];
            my_ax[off[1]]  += st[5];
            my_ax[off[4]]  += st[8];
            my_ax[off[5]]  += st[9];
        }
        if (__builtin_expect(c->has_dint | c->has_sint, 0)) {
            B4P(instance) *here = InstArray[c->instIdx];
            uintptr_t ax_addr = (uintptr_t)pack->kluAxBase;
            int klu_nz = pack->kluNz;
            size_t ax_bytes = (size_t)klu_nz * sizeof(double);
            if (c->has_dint) {
                double mgd = sp->mgd;
                my_ax[B4P(ptrToKluOff)(here->B4P(DPdPtr), ax_addr, ax_bytes, klu_nz)] -= mgd;
                my_ax[B4P(ptrToKluOff)(here->B4P(DdpPtr), ax_addr, ax_bytes, klu_nz)] -= mgd;
                my_ax[B4P(ptrToKluOff)(here->B4P(DdPtr),  ax_addr, ax_bytes, klu_nz)] += mgd;
            }
            if (c->has_sint) {
                double mgs = sp->mgs;
                my_ax[B4P(ptrToKluOff)(here->B4P(SPsPtr), ax_addr, ax_bytes, klu_nz)] -= mgs;
                my_ax[B4P(ptrToKluOff)(here->B4P(SspPtr), ax_addr, ax_bytes, klu_nz)] -= mgs;
                my_ax[B4P(ptrToKluOff)(here->B4P(SsPtr),  ax_addr, ax_bytes, klu_nz)] += mgs;
            }
        }
    } else if (stamp_mode == 2) {
        B4P(instance) *here = InstArray[c->instIdx];
        int dn = c->dNodePrime;
        int gn = c->gNodePrime;
        int sn = c->sNodePrime;
        int bn = c->bNodePrime;
        if (dn) my_rhs[dn] += st[0];
        if (gn) my_rhs[gn] -= st[1];
        if (bn) my_rhs[bn] += st[2];
        if (sn) my_rhs[sn] += st[3];
        if (sn != 0 && bn != 0) {
            *(here->B4P(GPgpPtr)) += st[4];
            *(here->B4P(GPdpPtr)) += st[5];
            *(here->B4P(GPspPtr)) += st[6];
            *(here->B4P(GPbpPtr)) += st[7];
            *(here->B4P(DPdpPtr)) += st[8];
            *(here->B4P(DPgpPtr)) += st[9];
            *(here->B4P(DPspPtr)) -= st[10];
            *(here->B4P(DPbpPtr)) -= st[11];
            *(here->B4P(SPdpPtr)) -= st[12];
            *(here->B4P(SPgpPtr)) += st[13];
            *(here->B4P(SPspPtr)) += st[14];
            *(here->B4P(SPbpPtr)) -= st[15];
            *(here->B4P(BPdpPtr)) += st[16];
            *(here->B4P(BPgpPtr)) += st[17];
            *(here->B4P(BPspPtr)) += st[18];
            *(here->B4P(BPbpPtr)) += st[19];
        } else if (sn != 0) {
            *(here->B4P(GPgpPtr)) += st[4];
            *(here->B4P(GPdpPtr)) += st[5];
            *(here->B4P(GPspPtr)) += st[6];
            *(here->B4P(DPdpPtr)) += st[8];
            *(here->B4P(DPgpPtr)) += st[9];
            *(here->B4P(DPspPtr)) -= st[10];
            *(here->B4P(SPdpPtr)) -= st[12];
            *(here->B4P(SPgpPtr)) += st[13];
            *(here->B4P(SPspPtr)) += st[14];
        } else if (bn != 0) {
            *(here->B4P(GPgpPtr)) += st[4];
            *(here->B4P(GPdpPtr)) += st[5];
            *(here->B4P(GPbpPtr)) += st[7];
            *(here->B4P(DPdpPtr)) += st[8];
            *(here->B4P(DPgpPtr)) += st[9];
            *(here->B4P(DPbpPtr)) -= st[11];
            *(here->B4P(BPdpPtr)) += st[16];
            *(here->B4P(BPgpPtr)) += st[17];
            *(here->B4P(BPbpPtr)) += st[19];
        } else {
            *(here->B4P(GPgpPtr)) += st[4];
            *(here->B4P(GPdpPtr)) += st[5];
            *(here->B4P(DPdpPtr)) += st[8];
            *(here->B4P(DPgpPtr)) += st[9];
        }
        if (__builtin_expect(c->has_dint, 0)) {
            double mgd = sp->mgd;
            *(here->B4P(DPdPtr)) -= mgd;
            *(here->B4P(DdpPtr)) -= mgd;
            *(here->B4P(DdPtr))  += mgd;
        }
        if (__builtin_expect(c->has_sint, 0)) {
            double mgs = sp->mgs;
            *(here->B4P(SPsPtr)) -= mgs;
            *(here->B4P(SspPtr)) -= mgs;
            *(here->B4P(SsPtr))  += mgs;
        }
    } else if (stamp_mode == 4) {
        double * restrict dst = pack->gatherStampBuf + pack->gatherValBase[c->instIdx];
        if (c->sNodePrime == c->bNodePrime && !c->has_dint && !c->has_sint) {
            dst[0]  =  st[0];
            dst[1]  = -st[1];
            dst[2]  =  st[3] + st[2];
            dst[3]  =  st[4];
            dst[4]  =  st[5];
            dst[5]  =  st[6] + st[7];
            dst[6]  =  st[8];
            dst[7]  =  st[9];
            dst[8]  = -(st[10] + st[11]);
            dst[9]  =  st[16] - st[12];
            dst[10] =  st[13] + st[17];
            dst[11] = (st[14] - st[15]) + (st[18] + st[19]);
        } else {
            dst[0]  =  st[0];
            dst[1]  = -st[1];
            dst[2]  =  st[2];
            dst[3]  =  st[3];
            dst[4]  =  st[4];
            dst[5]  =  st[5];
            dst[6]  =  st[6];
            dst[7]  =  st[7];
            dst[8]  =  st[8];
            dst[9]  =  st[9];
            dst[10] = -st[10];
            dst[11] = -st[11];
            dst[12] = -st[12];
            dst[13] =  st[13];
            dst[14] =  st[14];
            dst[15] = -st[15];
            dst[16] =  st[16];
            dst[17] =  st[17];
            dst[18] =  st[18];
            dst[19] =  st[19];
            int k = 20;
            if (__builtin_expect(c->has_dint, 0)) {
                double mgd = sp->mgd;
                dst[k]     = -mgd;
                dst[k + 1] = -mgd;
                dst[k + 2] =  mgd;
                k += 3;
            }
            if (__builtin_expect(c->has_sint, 0)) {
                double mgs = sp->mgs;
                dst[k]     = -mgs;
                dst[k + 1] = -mgs;
                dst[k + 2] =  mgs;
            }
        }
    } else {
        B4P(instance) *here = InstArray[c->instIdx];
        here->B4P(rhsdPrime) = st[0];
        here->B4P(rhsgPrime) = st[1];
        here->B4P(rhsbPrime) = st[2];
        here->B4P(rhssPrime) = st[3];
        here->B4P(_34) = st[4];
        here->B4P(_35) = st[5];
        here->B4P(_36) = st[6];
        here->B4P(_37) = st[7];
        here->B4P(_44) = st[8];
        here->B4P(_46) = st[9];
        here->B4P(_47) = st[10];
        here->B4P(_48) = st[11];
        if (__builtin_expect(c->has_dint, 0)) {
            double mgd = sp->mgd;
            here->B4P(_45) = mgd;
            here->B4P(_49) = mgd;
            here->B4P(_50) = mgd;
        }
        here->B4P(_51) = st[12];
        here->B4P(_52) = st[13];
        here->B4P(_53) = st[14];
        here->B4P(_55) = st[15];
        if (__builtin_expect(c->has_sint, 0)) {
            double mgs = sp->mgs;
            here->B4P(_54) = mgs;
            here->B4P(_56) = mgs;
            here->B4P(_57) = mgs;
        }
        here->B4P(_58) = st[16];
        here->B4P(_59) = st[17];
        here->B4P(_60) = st[18];
        here->B4P(_61) = st[19];
    }
}

#ifdef USE_OMP
static void
B4P(ensureDirectStamp)(B4P(model) *head, CKTcircuit *ckt, int nz, int rhs_len)
{
    (void)ckt;
    if (!head || !head->B4P(AvxBuilt) || head->B4P(AvxFallbackCount) > 0 || nz <= 0 || rhs_len <= 1)
        return;
    const BSIM4ApplePack *pack = (const BSIM4ApplePack *)head->B4P(AvxBlocks);
    if (!pack || pack->nElig <= 0)
        return;
    int max_t = omp_get_max_threads();
    if (max_t <= 1)
        return;

    B4P(DirectStampTable) *t = &B4P(g_direct_tbl);
    if (t->pack_key == pack && t->nz == nz && t->rhs_len == rhs_len && t->max_threads >= max_t)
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

    B4P(instance) **InstArray = head->B4P(InstanceArray);
    uintptr_t ax_addr = (uintptr_t)pack->kluAxBase;
    size_t ax_bytes = (size_t)nz * sizeof(double);
    int nElig = pack->nElig;
    const BSIM4AppleCheck *checks = pack->checks;
    const BSIM4AppleStamp *stamps = pack->stamps;

    for (int i = 0; i < nElig; i++) {
        const BSIM4AppleCheck *c = &checks[i];
        const BSIM4AppleStamp *sp = &stamps[i];
        const int *off = sp->kluOff;
        for (int m = 0; m < 16; m++) {
            int o = off[m];
            if (o >= 0 && o < nz && ax_deg[o] < 65535u)
                ax_deg[o]++;
        }
        if (c->has_dint) {
            B4P(instance) *here = InstArray[c->instIdx];
            int oo[3] = {
                B4P(ptrToKluOff)(here->B4P(DPdPtr), ax_addr, ax_bytes, nz),
                B4P(ptrToKluOff)(here->B4P(DdpPtr), ax_addr, ax_bytes, nz),
                B4P(ptrToKluOff)(here->B4P(DdPtr),  ax_addr, ax_bytes, nz)
            };
            for (int k = 0; k < 3; k++) {
                if (oo[k] >= 0 && oo[k] < nz && ax_deg[oo[k]] < 65535u)
                    ax_deg[oo[k]]++;
            }
        }
        if (c->has_sint) {
            B4P(instance) *here = InstArray[c->instIdx];
            int oo[3] = {
                B4P(ptrToKluOff)(here->B4P(SPsPtr), ax_addr, ax_bytes, nz),
                B4P(ptrToKluOff)(here->B4P(SspPtr), ax_addr, ax_bytes, nz),
                B4P(ptrToKluOff)(here->B4P(SsPtr),  ax_addr, ax_bytes, nz)
            };
            for (int k = 0; k < 3; k++) {
                if (oo[k] >= 0 && oo[k] < nz && ax_deg[oo[k]] < 65535u)
                    ax_deg[oo[k]]++;
            }
        }
        int nodes[4] = { c->dNodePrime, c->gNodePrime, c->sNodePrime, c->bNodePrime };
        for (int k = 0; k < 4; k++) {
            int u = nodes[k];
            if (u > 0 && u < rhs_len && rhs_deg[u] < 65535u)
                rhs_deg[u]++;
        }
        if (c->has_dint) {
            int u = InstArray[c->instIdx]->B4P(dNode);
            if (u > 0 && u < rhs_len && rhs_deg[u] < 65535u) rhs_deg[u]++;
        }
        if (c->has_sint) {
            int u = InstArray[c->instIdx]->B4P(sNode);
            if (u > 0 && u < rhs_len && rhs_deg[u] < 65535u) rhs_deg[u]++;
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

    t->pack_key      = pack;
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
#endif /* USE_OMP */

static inline int
B4P(stampCancelRiskArr)(const double st[20])
{
    double g0 = fabs(st[8]), g1 = fabs(st[14]), g2 = fabs(st[19]);
    double gmax = (g0 > g1) ? g0 : g1;
    if (g2 > gmax) gmax = g2;
    double r0 = fabs(st[0]), r1 = fabs(st[2]), r2 = fabs(st[3]);
    double rmax = (r0 > r1) ? r0 : r1;
    if (r2 > rmax) rmax = r2;
    return (gmax > 0.5 || rmax > 1.0);
}

static inline void
B4P(stampOneDelta)(
    const BSIM4AppleCheck * restrict c,
    const BSIM4AppleStamp * restrict sp,
    const double old_st[20],
    double * restrict my_ax,
    double * restrict my_rhs)
{
    const double * restrict ns = sp->st;
    const int * restrict off = sp->kluOff;
    int dn = c->dNodePrime;
    int gn = c->gNodePrime;
    int sn = c->sNodePrime;
    int bn = c->bNodePrime;

    if (dn) my_rhs[dn] += (ns[0] - old_st[0]);
    if (gn) my_rhs[gn] -= (ns[1] - old_st[1]);
    my_ax[off[0]] += (ns[4] - old_st[4]);
    my_ax[off[1]] += (ns[5] - old_st[5]);
    my_ax[off[4]] += (ns[8] - old_st[8]);
    my_ax[off[5]] += (ns[9] - old_st[9]);

    if (sn == 0 && bn == 0)
        return;

    if (bn) my_rhs[bn] += (ns[2] - old_st[2]);
    if (sn) my_rhs[sn] += (ns[3] - old_st[3]);
    if (sn != 0 && bn != 0) {
        my_ax[off[2]]  += (ns[6]  - old_st[6]);
        my_ax[off[3]]  += (ns[7]  - old_st[7]);
        my_ax[off[6]]  -= (ns[10] - old_st[10]);
        my_ax[off[7]]  -= (ns[11] - old_st[11]);
        my_ax[off[8]]  -= (ns[12] - old_st[12]);
        my_ax[off[9]]  += (ns[13] - old_st[13]);
        my_ax[off[10]] += (ns[14] - old_st[14]);
        my_ax[off[11]] -= (ns[15] - old_st[15]);
        my_ax[off[12]] += (ns[16] - old_st[16]);
        my_ax[off[13]] += (ns[17] - old_st[17]);
        my_ax[off[14]] += (ns[18] - old_st[18]);
        my_ax[off[15]] += (ns[19] - old_st[19]);
    } else if (sn != 0) {
        my_ax[off[2]]  += (ns[6]  - old_st[6]);
        my_ax[off[6]]  -= (ns[10] - old_st[10]);
        my_ax[off[8]]  -= (ns[12] - old_st[12]);
        my_ax[off[9]]  += (ns[13] - old_st[13]);
        my_ax[off[10]] += (ns[14] - old_st[14]);
    } else {
        my_ax[off[3]]  += (ns[7]  - old_st[7]);
        my_ax[off[7]]  -= (ns[11] - old_st[11]);
        my_ax[off[12]] += (ns[16] - old_st[16]);
        my_ax[off[13]] += (ns[17] - old_st[17]);
        my_ax[off[15]] += (ns[19] - old_st[19]);
    }
}

static inline void
B4P(stampOneRhsOnly)(
    const BSIM4AppleCheck * restrict c,
    const BSIM4AppleStamp * restrict sp,
    B4P(instance) **InstArray,
    const double * restrict rhsOld,
    double * restrict my_rhs,
    double rd, double rg_pos, double rb, double rs)
{
#ifdef USE_OMP
    if (__builtin_expect(B4P(tls_direct_rhs) != 0, 0)) {
        B4P(directAddRhs)(my_rhs, c->dNodePrime,  rd);
        B4P(directAddRhs)(my_rhs, c->gNodePrime, -rg_pos);
        B4P(directAddRhs)(my_rhs, c->bNodePrime,  rb);
        B4P(directAddRhs)(my_rhs, c->sNodePrime,  rs);
        if (__builtin_expect(c->has_dint, 0)) {
            B4P(instance) *here = InstArray[c->instIdx];
            int d_ext = here->B4P(dNode);
            int dn = c->dNodePrime;
            double id_ser = sp->mgd * (rhsOld[d_ext] - rhsOld[dn]);
            B4P(directAddRhs)(my_rhs, d_ext, -id_ser);
            B4P(directAddRhs)(my_rhs, dn,     id_ser);
        }
        if (__builtin_expect(c->has_sint, 0)) {
            B4P(instance) *here = InstArray[c->instIdx];
            int s_ext = here->B4P(sNode);
            int sn = c->sNodePrime;
            double is_ser = sp->mgs * (rhsOld[s_ext] - rhsOld[sn]);
            B4P(directAddRhs)(my_rhs, s_ext, -is_ser);
            B4P(directAddRhs)(my_rhs, sn,     is_ser);
        }
        return;
    }
#endif
    int dn = c->dNodePrime;
    int gn = c->gNodePrime;
    int sn = c->sNodePrime;
    int bn = c->bNodePrime;
    if (dn) my_rhs[dn] += rd;
    if (gn) my_rhs[gn] -= rg_pos;
    if (bn) my_rhs[bn] += rb;
    if (sn) my_rhs[sn] += rs;
    if (__builtin_expect(c->has_dint, 0)) {
        B4P(instance) *here = InstArray[c->instIdx];
        int d_ext = here->B4P(dNode);
        double id_ser = sp->mgd * (rhsOld[d_ext] - rhsOld[dn]);
        if (d_ext) my_rhs[d_ext] -= id_ser;
        if (dn)    my_rhs[dn]    += id_ser;
    }
    if (__builtin_expect(c->has_sint, 0)) {
        B4P(instance) *here = InstArray[c->instIdx];
        int s_ext = here->B4P(sNode);
        double is_ser = sp->mgs * (rhsOld[s_ext] - rhsOld[sn]);
        if (s_ext) my_rhs[s_ext] -= is_ser;
        if (sn)    my_rhs[sn]    += is_ser;
    }
}

static inline int
B4P(instRhsCacheMatch)(
    const BSIM4AppleCheck * restrict c,
    const BSIM4AppleL2 * restrict l2,
    double vds, double vgs, double vbs,
    double dv_cap, double ag0, double reltol, double abstol,
    int *exact_zero_step_out,
    int *exact_zero_base_out)
{
    double delvds = vds - l2->a_vds;
    double delvgs = vgs - l2->a_vgs;
    double delvbs = vbs - l2->a_vbs;
    double a0 = fabs(delvds), a1 = fabs(delvgs), a2 = fabs(delvbs);
    double dv = (a0 > a1) ? a0 : a1;
    if (a2 > dv) dv = a2;
    if (dv <= 1.0e-13) {
        if (exact_zero_base_out) *exact_zero_base_out = 1;
        if (exact_zero_step_out) {
            double ds0 = fabs(vds - c->last_vds);
            double ds1 = fabs(vgs - c->last_vgs);
            double ds2 = fabs(vbs - c->last_vbs);
            double dv_s = (ds0 > ds1) ? ds0 : ds1;
            if (ds2 > dv_s) dv_s = ds2;
            *exact_zero_step_out = (dv_s <= 1.0e-13);
        }
        return 1;
    }
    if (dv > dv_cap)
        return 0;
    if ((vds >= 0.0) != (l2->a_vds >= 0.0) &&
        (fabs(vds) > 1.0e-11 || fabs(l2->a_vds) > 1.0e-11))
        return 0;
    double dv2 = dv * dv;
    double g_sum = fabs(c->cd_d) + fabs(c->cd_g) + fabs(c->cd_b)
                 + fabs(c->cb_d) + fabs(c->cb_g) + fabs(c->cb_b);
    double c_sum = fabs(l2->Cggb) + fabs(l2->Cgdb) + fabs(l2->Cgsb)
                 + fabs(l2->Cdgb) + fabs(l2->Cddb) + fabs(l2->Cdsb);
    double err2  = (16.0 * g_sum + 2.5 * ag0 * c_sum) * dv2;
    double m0 = fabs(l2->base_Idtot), m1 = fabs(l2->base_Ibtot);
    double i_ref = (m0 > m1) ? m0 : m1;
    double tol_i = 0.12 * reltol * i_ref + 0.25 * abstol;
    if (err2 > tol_i)
        return 0;
    double ds0 = fabs(vds - c->last_vds);
    double ds1 = fabs(vgs - c->last_vgs);
    double ds2 = fabs(vbs - c->last_vbs);
    double dv_s = (ds0 > ds1) ? ds0 : ds1;
    if (ds2 > dv_s) dv_s = ds2;
    if (exact_zero_step_out) *exact_zero_step_out = (dv_s <= 1.0e-13);
    if (exact_zero_base_out) *exact_zero_base_out = (dv <= 1.0e-13);
    return 1;
}

static inline void
B4P(scatterAosOne)(B4P(instance) *here, const BSIM4AppleOut *out, int lane)
{
    here->B4P(von)    = out->von[lane];
    here->B4P(mode)   = out->mode[lane];
    here->B4P(cd)     = out->cd[lane];
    here->B4P(gds)    = out->gds[lane];
    here->B4P(gm)     = out->gm[lane];
    here->B4P(gmbs)   = out->gmbs[lane];
    here->B4P(gbd)    = out->gbd[lane];
    here->B4P(gbs)    = out->gbs[lane];
    here->B4P(cbs)    = out->cbs[lane];
    here->B4P(cbd)    = out->cbd[lane];
    here->B4P(csub)   = out->csub[lane];
    here->B4P(gbds)   = out->gbds[lane];
    here->B4P(gbgs)   = out->gbgs[lane];
    here->B4P(gbbs)   = out->gbbs[lane];
    here->B4P(Igidl)  = out->Igidl[lane];
    here->B4P(ggidld) = out->ggidld[lane];
    here->B4P(ggidlg) = out->ggidlg[lane];
    here->B4P(ggidlb) = out->ggidlb[lane];
    here->B4P(ggidls) = -(out->ggidld[lane] + out->ggidlg[lane] + out->ggidlb[lane]);
    here->B4P(Igisl)  = out->Igisl[lane];
    here->B4P(ggisls) = out->ggisls[lane];
    here->B4P(ggislg) = out->ggislg[lane];
    here->B4P(ggislb) = out->ggislb[lane];
    here->B4P(ggisld) = -(out->ggisls[lane] + out->ggislg[lane] + out->ggislb[lane]);
}

#ifdef KLU
static inline int
B4P(collectUniqueNodesInst)(const BSIM4AppleCheck * restrict c,
                            B4P(instance) * const *InstArray, int N, int out[6])
{
    int nu = 0;
    int nd[6] = { c->dNodePrime, c->gNodePrime, c->sNodePrime, c->bNodePrime, 0, 0 };
    int n_cand = 4;
    if (__builtin_expect((c->has_dint | c->has_sint) && InstArray != NULL, 0)) {
        const B4P(instance) *here = InstArray[c->instIdx];
        if (c->has_dint) nd[n_cand++] = here->B4P(dNode);
        if (c->has_sint) nd[n_cand++] = here->B4P(sNode);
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
    return nu;
}

static inline void
B4P(stampFrozenDelta)(
    const BSIM4AppleCheck * restrict c,
    const BSIM4AppleStamp * restrict sp,
    const BSIM4AppleL2 * restrict l2,
    B4P(instance) **InstArray,
    KLUmatrix *km,
    double ag0,
    double sign)
{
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

    double vm    = l2->m * sign;
    double mtype = l2->mtype * sign;

    double u_ceqqg = l2->q_lin_g * mtype;
    double u_ceqqd = l2->q_lin_d * mtype;
    double u_ceqqb = l2->q_lin_b * mtype;

    double drhsd = l2->mdc_rhsd * sign;
    double drhsb = l2->mdc_rhsb * sign;
    double drhss = l2->mdc_rhss * sign;
    double crhsd = -u_ceqqd;
    double crhsg = -u_ceqqg;
    double crhsb = -u_ceqqb;
    double crhss = u_ceqqg + u_ceqqb + u_ceqqd;

    double c34 = l2->Cggb * vm, c35 = l2->Cgdb * vm, c36 = l2->Cgsb * vm;
    double c37 = -(c34 + c35 + c36);
    double c44 = l2->Cddb * vm, c46 = l2->Cdgb * vm, c47 = l2->Cdsb * vm;
    double c48 = -(c46 + c44 + c47);
    double c51 = l2->Csdb * vm, c52 = l2->Csgb * vm, c53 = l2->Cssb * vm;
    double c55 = -(c52 + c51 + c53);
    double c58 = l2->Cbdb * vm, c59 = l2->Cbgb * vm, c60 = l2->Cbsb * vm;
    double c61 = -(c59 + c58 + c60);

    double d44 =  l2->mdc44 * sign, d46 =  l2->mdc46 * sign;
    double d47 = -l2->mdc47 * sign, d48 = -l2->mdc48 * sign;
    double d51 = -l2->mdc51 * sign, d52 =  l2->mdc52 * sign;
    double d53 =  l2->mdc53 * sign, d55 = -l2->mdc55 * sign;
    double d58 =  l2->mdc58 * sign, d59 =  l2->mdc59 * sign;
    double d60 =  l2->mdc60 * sign, d61 =  l2->mdc61 * sign;

#define B4A_LAT_ADD_CAP(o, cv) do { \
    int _o = (o); \
    if (_o < inz) { \
        lcap[_o] += (cv); \
        if (upd_rcb) rcb[_o] += ag0 * (cv); \
    } \
} while (0)

#define B4A_LAT_ADD_BOTH(o, dv, cv) do { \
    int _o = (o); \
    if (_o < inz) { \
        ldc[_o]  += (dv); \
        lcap[_o] += (cv); \
        if (upd_rcb) rcb[_o] += (dv) + ag0 * (cv); \
    } \
} while (0)

    const int * restrict off = sp->kluOff;
    int dn = c->dNodePrime;
    int gn = c->gNodePrime;
    int sn = c->sNodePrime;
    int bn = c->bNodePrime;
    if (dn) { rdc[dn] += drhsd; rcap[dn] += crhsd; }
    if (gn) { rcap[gn] += crhsg; }
    if (bn) { rdc[bn] += drhsb; rcap[bn] += crhsb; }
    if (sn) { rdc[sn] += drhss; rcap[sn] += crhss; }

    B4A_LAT_ADD_CAP(off[0], c34);
    B4A_LAT_ADD_CAP(off[1], c35);
    B4A_LAT_ADD_BOTH(off[4], d44, c44);
    B4A_LAT_ADD_BOTH(off[5], d46, c46);
    if (sn != 0 && bn != 0) {
        B4A_LAT_ADD_CAP(off[2], c36);
        B4A_LAT_ADD_CAP(off[3], c37);
        B4A_LAT_ADD_BOTH(off[6],  d47, c47);
        B4A_LAT_ADD_BOTH(off[7],  d48, c48);
        B4A_LAT_ADD_BOTH(off[8],  d51, c51);
        B4A_LAT_ADD_BOTH(off[9],  d52, c52);
        B4A_LAT_ADD_BOTH(off[10], d53, c53);
        B4A_LAT_ADD_BOTH(off[11], d55, c55);
        B4A_LAT_ADD_BOTH(off[12], d58, c58);
        B4A_LAT_ADD_BOTH(off[13], d59, c59);
        B4A_LAT_ADD_BOTH(off[14], d60, c60);
        B4A_LAT_ADD_BOTH(off[15], d61, c61);
    } else if (sn != 0) {
        B4A_LAT_ADD_CAP(off[2], c36);
        B4A_LAT_ADD_BOTH(off[6],  d47, c47);
        B4A_LAT_ADD_BOTH(off[8],  d51, c51);
        B4A_LAT_ADD_BOTH(off[9],  d52, c52);
        B4A_LAT_ADD_BOTH(off[10], d53, c53);
    } else if (bn != 0) {
        B4A_LAT_ADD_CAP(off[3], c37);
        B4A_LAT_ADD_BOTH(off[7],  d48, c48);
        B4A_LAT_ADD_BOTH(off[12], d58, c58);
        B4A_LAT_ADD_BOTH(off[13], d59, c59);
        B4A_LAT_ADD_BOTH(off[15], d61, c61);
    }

    if (__builtin_expect(c->has_dint | c->has_sint, 0)) {
        B4P(instance) *here = InstArray[c->instIdx];
        uintptr_t ax_addr = (uintptr_t)km->KLUmatrixAx;
        size_t ax_bytes = (size_t)inz * sizeof(double);
        if (c->has_dint) {
            double mgd = sp->mgd * sign;
            int o16 = B4P(ptrToKluOff)(here->B4P(DPdPtr), ax_addr, ax_bytes, inz);
            int o17 = B4P(ptrToKluOff)(here->B4P(DdpPtr), ax_addr, ax_bytes, inz);
            int o18 = B4P(ptrToKluOff)(here->B4P(DdPtr),  ax_addr, ax_bytes, inz);
            if (o16 < inz) { ldc[o16] -= mgd; if (upd_rcb) rcb[o16] -= mgd; }
            if (o17 < inz) { ldc[o17] -= mgd; if (upd_rcb) rcb[o17] -= mgd; }
            if (o18 < inz) { ldc[o18] += mgd; if (upd_rcb) rcb[o18] += mgd; }
        }
        if (c->has_sint) {
            double mgs = sp->mgs * sign;
            int o19 = B4P(ptrToKluOff)(here->B4P(SPsPtr), ax_addr, ax_bytes, inz);
            int o20 = B4P(ptrToKluOff)(here->B4P(SspPtr), ax_addr, ax_bytes, inz);
            int o21 = B4P(ptrToKluOff)(here->B4P(SsPtr),  ax_addr, ax_bytes, inz);
            if (o19 < inz) { ldc[o19] -= mgs; if (upd_rcb) rcb[o19] -= mgs; }
            if (o20 < inz) { ldc[o20] -= mgs; if (upd_rcb) rcb[o20] -= mgs; }
            if (o21 < inz) { ldc[o21] += mgs; if (upd_rcb) rcb[o21] += mgs; }
        }
    }
#undef B4A_LAT_ADD_CAP
#undef B4A_LAT_ADD_BOTH
    km->KLUmatrixLatentOps++;
}

static inline void
B4P(syncFrozenStateOnWake)(
    const BSIM4AppleCheck * restrict c,
    const BSIM4AppleL2 * restrict l2,
    CKTcircuit *ckt,
    int sync_s0)
{
    double *s0 = ckt->CKTstate0;
    double *s1 = ckt->CKTstate1;
    double *s2 = ckt->CKTstate2;
    double *s3 = ckt->CKTstates[3];
    double *s4 = ckt->CKTstates[4];
    int st = c->stateBase;
    double vbd = l2->a_vbd, vbs = l2->a_vbs, vgs = l2->a_vgs, vds = l2->a_vds;
    double qb  = l2->qb_st, qg  = l2->qg_st, qd  = l2->qd_st;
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

static void
B4P(latentUnfreezeAll)(B4P(model) *head, CKTcircuit *ckt, KLUmatrix *km)
{
    BSIM4AppleLatentState *lat = (BSIM4AppleLatentState *)head->B4P(AvxLatent);
    if (!lat || lat->nFrozen == 0)
        return;
    BSIM4ApplePack *pack = (BSIM4ApplePack *)head->B4P(AvxBlocks);
    if (!pack) return;
    BSIM4AppleCheck *checks = pack->checks;
    const BSIM4AppleStamp *stamps = pack->stamps;
    BSIM4AppleL2 *l2s = pack->l2s;
    B4P(instance) **InstArray = head->B4P(InstanceArray);
    int nElig = lat->nElig;
    int nGroups = lat->nGroups;
    int sync_s0 = ((ckt->CKTmode & MODETRAN) && !(ckt->CKTmode & MODEINITPRED));
    double ag0 = ckt->CKTag[0];
    int acc = ckt->CKTstat->STATaccepted;
    int all_mine = (km && km->KLUmatrixLatentCount == lat->nFrozen);

    for (int i = 0; i < nElig; i++) {
        if (lat->latentFrozen[i]) {
            if (!all_mine && km && km->KLUmatrixAxLatentDC)
                B4P(stampFrozenDelta)(&checks[i], &stamps[i], &l2s[i], InstArray, km, ag0, -1.0);
            if (ckt->CKTmode & MODETRAN)
                B4P(syncFrozenStateOnWake)(&checks[i], &l2s[i], ckt, sync_s0);
            lat->latentFrozen[i] = 0;
            lat->latentStreak[i] = 0;
            checks[i].stamp_valid = 0;
            checks[i].last_active_step = acc;
        }
        lat->activeList[i] = i;
        lat->activePos[i] = i;
    }
    for (int gi = 0; gi < nGroups; gi++) {
        int goff = pack->groups[gi].offset;
        int gcnt = pack->groups[gi].count;
        lat->grpActiveCnt[gi] = gcnt;
        for (int k = 0; k < gcnt; k++) {
            lat->grpActiveList[goff + k] = goff + k;
            lat->grpActivePos[goff + k] = k;
        }
    }
    if (km) {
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
    lat->nActive = nElig;
    lat->nFrozen = 0;
    lat->cfEpoch = 0;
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

static BSIM4AppleLatentState *
B4P(ensureLatentState)(B4P(model) *head, CKTcircuit *ckt)
{
    BSIM4ApplePack *pack = (BSIM4ApplePack *)head->B4P(AvxBlocks);
    if (!pack) return NULL;
    int nElig = pack->nElig;
    int nGroups = pack->nGroups;
    int N = ckt->CKTmaxEqNum;
    BSIM4AppleLatentState *lat = (BSIM4AppleLatentState *)head->B4P(AvxLatent);
    if (lat && lat->nElig == nElig && lat->nGroups == nGroups && lat->nNodes == N)
        return lat;

    B4P(freeAvxLatent)(lat);
    head->B4P(AvxLatent) = NULL;
    if (nElig <= 32 || nGroups <= 0 || N <= 1)
        return NULL;

    lat = (BSIM4AppleLatentState *)calloc(1, sizeof(BSIM4AppleLatentState));
    if (!lat) return NULL;
    lat->nElig = nElig;
    lat->nGroups = nGroups;
    lat->nNodes = N;
    lat->nActive = nElig;
    lat->nFrozen = 0;
    lat->lastAccepted = -1;
    lat->lastGmin = ckt->CKTgmin;

    lat->latentFrozen  = (uint8_t *)calloc((size_t)nElig, sizeof(uint8_t));
    lat->latentStreak  = (uint8_t *)calloc((size_t)nElig, sizeof(uint8_t));
    lat->instGroup     = (int *)malloc((size_t)nElig * sizeof(int));
    lat->activeList    = (int *)malloc((size_t)nElig * sizeof(int));
    lat->activePos     = (int *)malloc((size_t)nElig * sizeof(int));
    lat->grpActiveList = (int *)malloc((size_t)nElig * sizeof(int));
    lat->grpActivePos  = (int *)malloc((size_t)nElig * sizeof(int));
    lat->grpActiveCnt  = (int *)malloc((size_t)nGroups * sizeof(int));
    lat->nodeInstPtr   = (int *)calloc((size_t)(N + 2), sizeof(int));
    lat->vSnap         = (double *)calloc((size_t)(N + 1), sizeof(double));
    lat->nodeFrozenCnt = (int *)calloc((size_t)(N + 1), sizeof(int));
    lat->isAnalogNode  = (uint8_t *)calloc((size_t)(N + 1), sizeof(uint8_t));
    lat->cfFastList    = (int *)malloc((size_t)nElig * sizeof(int));
    lat->cfGrpStart    = (int *)malloc((size_t)nGroups * sizeof(int));
    lat->cfGrpCnt      = (int *)calloc((size_t)nGroups, sizeof(int));
    lat->cfIsFastInst  = (unsigned char *)calloc((size_t)nElig, sizeof(unsigned char));

    if (!lat->latentFrozen || !lat->latentStreak || !lat->instGroup ||
        !lat->activeList || !lat->activePos || !lat->grpActiveList ||
        !lat->grpActivePos || !lat->grpActiveCnt || !lat->nodeInstPtr ||
        !lat->vSnap || !lat->nodeFrozenCnt || !lat->isAnalogNode || !lat->cfFastList ||
        !lat->cfGrpStart || !lat->cfGrpCnt || !lat->cfIsFastInst)
    {
        B4P(freeAvxLatent)(lat);
        return NULL;
    }

    const BSIM4AppleCheck *checks = pack->checks;
    for (int gi = 0; gi < nGroups; gi++) {
        int goff = pack->groups[gi].offset;
        int gcnt = pack->groups[gi].count;
        lat->grpActiveCnt[gi] = gcnt;
        for (int k = 0; k < gcnt; k++) {
            int idx = goff + k;
            lat->instGroup[idx] = gi;
            lat->grpActiveList[idx] = idx;
            lat->grpActivePos[idx] = k;
        }
    }

    B4P(instance) **InstArray = head->B4P(InstanceArray);
    int uniq[6];
    for (int i = 0; i < nElig; i++) {
        lat->activeList[i] = i;
        lat->activePos[i] = i;
        int nu = B4P(collectUniqueNodesInst)(&checks[i], InstArray, N, uniq);
        int is_ana_inst = !pack->stamps[i].is_digital;
        for (int k = 0; k < nu; k++) {
            lat->nodeInstPtr[uniq[k] + 1]++;
            if (is_ana_inst)
                lat->isAnalogNode[uniq[k]] = 1;
        }
    }
    for (int i = 1; i <= N; i++)
        lat->nodeInstPtr[i] += lat->nodeInstPtr[i - 1];
    int total = lat->nodeInstPtr[N];
    lat->nodeInstIdx = (int *)malloc((size_t)(total > 0 ? total : 1) * sizeof(int));
    int *cur = (int *)malloc((size_t)(N + 1) * sizeof(int));
    if (!lat->nodeInstIdx || !cur) {
        free(cur);
        B4P(freeAvxLatent)(lat);
        return NULL;
    }
    memcpy(cur, lat->nodeInstPtr, (size_t)(N + 1) * sizeof(int));
    for (int i = 0; i < nElig; i++) {
        int nu = B4P(collectUniqueNodesInst)(&checks[i], InstArray, N, uniq);
        for (int k = 0; k < nu; k++)
            lat->nodeInstIdx[cur[uniq[k]]++] = i;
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
    BSIM4ApplePack *pack = (BSIM4ApplePack *)head->B4P(AvxBlocks);
    BSIM4AppleLatentState *lat_cur = (BSIM4AppleLatentState *)head->B4P(AvxLatent);

    /* Restore slow unfrozen BSIM4 instances' states when returning from a compound-fast micro-burst */
    int cf_just_synced = 0;
    if (!cf_active && lat_cur && lat_cur->cfNeedsSync && pack) {
        BSIM4AppleCheck *checks = pack->checks;
        BSIM4AppleStamp *stamps_mut = pack->stamps;
        const BSIM4AppleL2 *l2s = pack->l2s;
        int nElig = lat_cur->nElig;
        int sync_s0 = ((ckt->CKTmode & MODETRAN) && !(ckt->CKTmode & MODEINITPRED));
        int was_periodic = (lat_cur->cfNeedsSync == 2);
        int acc_wake = ckt->CKTstat->STATaccepted;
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
            int cleared_phys = 0;
#ifdef USE_OMP
            #pragma omp parallel for schedule(static) reduction(|:cleared_phys) if(nElig >= 16384 && !omp_in_parallel())
#endif
            for (int i = 0; i < nElig; i++) {
                if (!lat_cur->cfIsFastInst[i] && !lat_cur->latentFrozen[i]) {
                    BSIM4AppleCheck *c = &checks[i];
                    double t = c->type;
                    double vs1 = v1[c->sNodePrime];
                    double vds1 = (v1[c->dNodePrime] - vs1) * t;
                    double vgs1 = (v1[c->gNodePrime] - vs1) * t;
                    double vbs1 = (v1[c->bNodePrime] - vs1) * t;
                    int near_pre = 0;
                    if (c->phys_valid) {
                        double d0 = fabs(vds1 - l2s[i].a_vds);
                        double d1 = fabs(vgs1 - l2s[i].a_vgs);
                        double d2 = fabs(vbs1 - l2s[i].a_vbs);
                        if (d0 <= 1.0e-3 && d1 <= 1.0e-3 && d2 <= 1.0e-3)
                            near_pre = 1;
                    }
                    if (near_pre) {
                        if (is_tran)
                            B4P(syncFrozenStateOnWake)(c, &l2s[i], ckt, sync_s0);
                        c->stamp_valid = 0;
                    } else {
                        int st = c->stateBase;
                        double vbd1 = vbs1 - vds1;
                        if (is_tran) {
                            if (s1) {
                                s1[st + 0] = vbd1; s1[st + 1] = vbs1;
                                s1[st + 2] = vgs1; s1[st + 3] = vds1;
                            }
                            if (s2) {
                                double vs2 = v2[c->sNodePrime];
                                double vds2 = (v2[c->dNodePrime] - vs2) * t;
                                double vgs2 = (v2[c->gNodePrime] - vs2) * t;
                                double vbs2 = (v2[c->bNodePrime] - vs2) * t;
                                s2[st + 0] = vbs2 - vds2; s2[st + 1] = vbs2;
                                s2[st + 2] = vgs2;        s2[st + 3] = vds2;
                            }
                            if (sync_s0 && s0) {
                                s0[st + 0] = vbd1; s0[st + 1] = vbs1;
                                s0[st + 2] = vgs1; s0[st + 3] = vds1;
                            }
                        }
                        c->phys_valid = 0;
                        c->stamp_valid = 0;
                        c->last_active_step = acc_wake;
                        stamps_mut[i].f32_used = 0;
                        stamps_mut[i].reanchor_cnt = 0;
                        stamps_mut[i].reanchor_drift = 0.0f;
                        stamps_mut[i].pad_flags = is_tran ? B4A_PF_PER_RESEED : 0u;
                        cleared_phys = 1;
                    }
                }
            }
            if (cleared_phys && B4P(g_cf_aux).lat_key == lat_cur)
                B4P(g_cf_aux).all_phys_valid = 0;
        } else {
#ifdef USE_OMP
            #pragma omp parallel for schedule(static) if(nElig >= 16384 && !omp_in_parallel())
#endif
            for (int i = 0; i < nElig; i++) {
                if (!lat_cur->cfIsFastInst[i] && !lat_cur->latentFrozen[i]) {
                    if (checks[i].phys_valid && (ckt->CKTmode & MODETRAN))
                        B4P(syncFrozenStateOnWake)(&checks[i], &l2s[i], ckt, sync_s0);
                    checks[i].stamp_valid = 0;
                }
            }
        }
        lat_cur->cfNeedsSync = 0;
        cf_just_synced = 1;
    }

    if (!lat_en && !cf_active)
        return;

    int nFb = head->B4P(AvxFallbackCount);
    int nthreads = 1;
#ifdef USE_OMP
    nthreads = omp_get_max_threads();
#endif
    int lat_ok = (lat_en && nthreads == 1);
    int eligible = (head->B4P(AvxBuilt) && head->B4P(AvxDynValid) && pack &&
                    B4P(isAvxEligibleTran)(ckt) && !B4P(AvxNeedAosSync) &&
                    pack->nElig > 32 && nFb == 0 && (lat_ok || cf_active) &&
                    ckt->CKTtime > 0.0 && ckt->CKTsenInfo == NULL);
    if (!eligible) {
        if (lat_en)
            B4P(latentUnfreezeAll)(head, ckt, km);
        return;
    }

    BSIM4AppleLatentState *lat = B4P(ensureLatentState)(head, ckt);
    if (!lat) return;

    BSIM4AppleCheck *checks = pack->checks;
    const BSIM4AppleStamp *stamps = pack->stamps;
    BSIM4AppleL2 *l2s = pack->l2s;
    B4P(instance) **InstArray = head->B4P(InstanceArray);
    int nElig = lat->nElig;
    int nGroups = lat->nGroups;
    int N = lat->nNodes;
    int acc = ckt->CKTstat->STATaccepted;
    double ag0 = ckt->CKTag[0];

    if (lat_ok) {
        int rhs_len = (int)km->KLUmatrixNrhs + 1;
        if (rhs_len < ckt->CKTmaxEqNum + 1) rhs_len = ckt->CKTmaxEqNum + 1;
        if (!B4P(ensureLatentBuffers)(km, rhs_len))
            goto build_cf_list;

        double vtol_ana = B4P(mrLatentVtol)(ckt, 0);
        double vtol_dig = B4P(mrLatentVtol)(ckt, 1);
        if (vtol_ana < 0.0 && vtol_dig < 0.0) {
            B4P(latentUnfreezeAll)(head, ckt, km);
            goto build_cf_list;
        }
        double vtol_min = (vtol_ana >= 0.0 && (vtol_dig < 0.0 || vtol_ana < vtol_dig)) ? vtol_ana : vtol_dig;

        if (ckt->CKTgmin != lat->lastGmin || km->KLUmatrixLatentOps > 65536 || acc < lat->lastAccepted) {
            if (lat->nFrozen > 0)
                lat->statResets++;
            B4P(latentUnfreezeAll)(head, ckt, km);
            lat->lastGmin = ckt->CKTgmin;
            lat->lastAccepted = acc;
            lat->cfEpoch = 0;
        }

        const double * restrict rhsOld = ckt->CKTrhsOld;
        int is_pred = ((ckt->CKTmode & MODEINITPRED) != 0);
        BSIM4AppleStamp *stamps_mut = pack->stamps;

        /* 1. Exact node-based wake-up pass (fast nodes only during micro-steps!) */
        if (lat->nFrozen > 0) {
            double half_wake_min = 0.5 * vtol_min;
            const int * restrict fcnt = lat->nodeFrozenCnt;
            double * restrict vsnap = lat->vSnap;
            const int * restrict niptr = lat->nodeInstPtr;
            const int * restrict niidx = lat->nodeInstIdx;
            int uniq[6];
            int woke_any = 0;

            const int *mr_fn = B4_CKT_MR_FAST_NODES(ckt);
            int mr_nfast = B4_CKT_MR_SUB_NFAST(ckt);
            const int *per_osc = NULL;
            int n_per_osc = 0;
            /* Keep O(nF + n_osc) sub_only scan even during CKTperLatActive using the compact
             * per_osc_list (eliminating 1.10M-node scan per NR iter on SLS!). */
            int osc_ok = B4P(getPerOscList)(ckt, &per_osc, &n_per_osc);
            int sub_only = (cf_active && osc_ok && mr_fn && mr_nfast > 0);
            int n_loop = sub_only ? (mr_nfast + n_per_osc) : (N - 1);
            const int exp_fast_l = B4_CKT_EXP_FAST(ckt);
            for (int li = 0; li < n_loop; li++) {
                int node = sub_only
                    ? ((li < mr_nfast) ? mr_fn[li] : per_osc[li - mr_nfast])
                    : (li + 1);
                if (node <= 0 || node >= N || fcnt[node] == 0) continue;
                double vnow = rhsOld[node];
                double dv_n = fabs(vnow - vsnap[node]);
                if (dv_n <= half_wake_min) continue;
                double node_vt = (exp_fast_l && !lat->isAnalogNode[node]) ? vtol_dig : vtol_ana;
                if (node_vt >= 0.0 && dv_n <= 0.5 * node_vt) continue;
                int woke_node = 0;
                int p0 = niptr[node], p1 = niptr[node + 1];
                for (int p = p0; p < p1; p++) {
                    int idx = niidx[p];
                    if (!lat->latentFrozen[idx]) continue;
                    BSIM4AppleCheck *c = &checks[idx];
                    B4P(stampFrozenDelta)(c, &stamps[idx], &l2s[idx], InstArray, km, ag0, -1.0);
                    int nu = B4P(collectUniqueNodesInst)(c, InstArray, N, uniq);
                    for (int k = 0; k < nu; k++)
                        lat->nodeFrozenCnt[uniq[k]]--;
                    B4P(syncFrozenStateOnWake)(c, &l2s[idx], ckt, !is_pred);
                    lat->latentFrozen[idx] = 0;
                    lat->latentStreak[idx] = 0;
                    c->stamp_valid = 0;
                    stamps_mut[idx].pad_flags &= (uint8_t)~B4A_PF_HIST_VALID;
                    if (stamps_mut[idx].f32_used) {
                        c->phys_valid = 0;
                        stamps_mut[idx].f32_used = 0;
                        if (B4P(g_cf_aux).lat_key == lat)
                            B4P(g_cf_aux).all_phys_valid = 0;
                    }
                    c->last_active_step = acc;
                    lat->activePos[idx] = lat->nActive;
                    lat->activeList[lat->nActive++] = idx;
                    int gi = lat->instGroup[idx];
                    int goff = pack->groups[gi].offset;
                    int gpos = lat->grpActiveCnt[gi]++;
                    lat->grpActiveList[goff + gpos] = idx;
                    lat->grpActivePos[idx] = gpos;
                    lat->nFrozen--;
                    km->KLUmatrixLatentCount--;
                    lat->statWakes++;
                    woke_any = 1;
                    woke_node = 1;
                }
                if (woke_node && lat->nodeFrozenCnt[node] == 0)
                    vsnap[node] = vnow;
            }
            if (woke_any)
                lat->cfEpoch = 0;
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
            double *ta_s0 = B4_CKT_TA_SOL(ckt, 0);
            double *ta_s1 = B4_CKT_TA_SOL(ckt, 1);
            const int ta_act = B4_CKT_TA_PRED_ACTIVE(ckt);
            const double * restrict v_acc =
                (ta_act && ta_s0) ? ta_s0 : rhsOld;
            const double * restrict v_prev =
                (ta_act && ta_s0 && ta_s1) ? ta_s1 : NULL;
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
            const int exp_fast_f = B4_CKT_EXP_FAST(ckt);
            const int adev_flag_f = B4_CKT_ADEV_FLAG(ckt);
            const int is_msd_med = (exp_fast_f != 0 && adev_flag_f != 0 && ckt->CKTmaxEqNum >= 700);
            const int is_uic_ms  = (exp_fast_f != 0 && (ckt->CKTmode & MODEUIC) &&
                                    ((ckt->CKTmaxEqNum >= 950 && ckt->CKTmaxEqNum < 1150) ||
                                     (adev_flag_f != 0 && ckt->CKTmaxEqNum >= 150 && ckt->CKTmaxEqNum < 1150)));
            const int is_sub500p_ms = (exp_fast_f != 0 &&
                                       ckt->CKTmaxStep > 0.0 && ckt->CKTmaxStep <= 5.0e-10 &&
                                       (ckt->CKTmaxEqNum >= 1150 || is_msd_med) && ckt->CKTmaxEqNum < 10000);
            double dig_mult = (ckt->CKTmaxEqNum >= 1500 || is_msd_med) ? 15.0 : 5.0;
            double icap_floor_dig = exp_fast_f ? MAX(icap_floor_ana, dig_mult * abstol) : icap_floor_ana;
            if (exp_fast_f && ckt->CKTreltol <= 3.0e-3 &&
                (ckt->CKTmaxEqNum >= 1100 || is_msd_med || ((ckt->CKTmode & MODEUIC) &&
                 (ckt->CKTmaxEqNum >= 950 || (adev_flag_f != 0 && ckt->CKTmaxEqNum >= 150)))) &&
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
            int pack_gmin_ok = (pack->step_valid && pack->last_gmin == ckt->CKTgmin);
            int uniq[6];
            int froze_any = 0;

            for (int ai = lat->nActive - 1; ai >= 0; ai--) {
                int idx = lat->activeList[ai];
                if (cf_just_synced && !lat->cfIsFastInst[idx])
                    continue;
                BSIM4AppleCheck *c = &checks[idx];
                BSIM4AppleStamp *sp = &stamps_mut[idx];
                BSIM4AppleL2    *l2 = &l2s[idx];
                int is_dig = (exp_fast_f != 0) ? (int)sp->is_digital : 0;
                double inst_vtol = is_dig ? vtol_dig : vtol_ana;
                int inst_streak_req = is_dig ? streak_req_dig : streak_req_ana;
                double icap_floor = is_dig ? icap_floor_dig : icap_floor_ana;
                if (inst_vtol < 0.0 || !pack_gmin_ok || !c->phys_valid || !c->stamp_valid || sp->f32_used) {
                    lat->latentStreak[idx] = 0;
                    lat->statFailValid++;
                    continue;
                }
                double vs = v_acc[c->sNodePrime];
                double t  = c->type;
                double vds_r = (v_acc[c->dNodePrime] - vs) * t;
                double vgs_r = (v_acc[c->gNodePrime] - vs) * t;
                double vbs_r = (v_acc[c->bNodePrime] - vs) * t;
                int ez_s = 0, ez_b = 0;
                const int can_reanchor = (is_dig &&
                                          (ckt->CKTmaxEqNum >= 6000 || is_sub500p_ms ||
                                           ((ckt->CKTmode & MODEUIC) &&
                                            (ckt->CKTmaxEqNum >= 950 || (adev_flag_f != 0 && ckt->CKTmaxEqNum >= 150)))));
                const int lat_ef = (is_dig && (is_sub500p_ms || is_uic_ms)) ? 2 : 0;
                if (!B4P(instCacheMatch)(c, sp, l2, vds_r, vgs_r, vbs_r,
                                         inst_vtol, reltol, abstol, ag0, lat_ef, &ez_s, &ez_b)) {
                    lat->latentStreak[idx] = 0;
                    lat->statFailCache++;
                    continue;
                }
                int st = c->stateBase;
                double tol_i = 0.1 * (reltol * fabs(c->Idtot) + abstol);
                if (tol_i < icap_floor) tol_i = icap_floor;
                double pqb = l2->qb_st, pqg = l2->qg_st, pqd = l2->qd_st;
                if (can_reanchor && !ez_b) {
                    double dvds_c = vds_r - l2->a_vds;
                    double dvgs_c = vgs_r - l2->a_vgs;
                    double dvbs_c = vbs_r - l2->a_vbs;
                    double dvgb_c = dvgs_c - dvbs_c;
                    double dvbd_c = dvbs_c - dvds_c;
                    pqb += (l2->Cbgb * dvgb_c - l2->Cbdb * dvbd_c - l2->Cbsb * dvbs_c);
                    pqg += (l2->Cggb * dvgb_c - l2->Cgdb * dvbd_c - l2->Cgsb * dvbs_c);
                    pqd += (l2->Cdgb * dvgb_c - l2->Cddb * dvbd_c - l2->Cdsb * dvbs_c);
                }
                int icap_ok = 1;
                if (!is_dig &&
                    (fabs(s1[st + 12]) > tol_i ||
                     fabs(s1[st + 14]) > tol_i ||
                     fabs(s1[st + 16]) > tol_i))
                {
                    icap_ok = 0;
                }
                if (icap_ok && exp_fast_f) {
                    double cqb, cqg, cqd;
                    if (is_gear3) {
                        cqb = ag0 * pqb + ag1 * s1[st + 11] + ag2 * s2[st + 11] + ag3 * s3[st + 11];
                        cqg = ag0 * pqg + ag1 * s1[st + 13] + ag2 * s2[st + 13] + ag3 * s3[st + 13];
                        cqd = ag0 * pqd + ag1 * s1[st + 15] + ag2 * s2[st + 15] + ag3 * s3[st + 15];
                    } else if (is_gear2) {
                        cqb = ag0 * pqb + ag1 * s1[st + 11] + ag2 * s2[st + 11];
                        cqg = ag0 * pqg + ag1 * s1[st + 13] + ag2 * s2[st + 13];
                        cqd = ag0 * pqd + ag1 * s1[st + 15] + ag2 * s2[st + 15];
                    } else if (is_trap2) {
                        if (fabs(s1[st + 12]) > tol_i || fabs(s1[st + 14]) > tol_i || fabs(s1[st + 16]) > tol_i)
                            icap_ok = 0;
                        cqb = -ag1 * s1[st + 12] + ag0 * (pqb - s1[st + 11]);
                        cqg = -ag1 * s1[st + 14] + ag0 * (pqg - s1[st + 13]);
                        cqd = -ag1 * s1[st + 16] + ag0 * (pqd - s1[st + 15]);
                    } else {
                        cqb = ag0 * pqb + ag1 * s1[st + 11];
                        cqg = ag0 * pqg + ag1 * s1[st + 13];
                        cqd = ag0 * pqd + ag1 * s1[st + 15];
                    }
                    if (fabs(cqb) > tol_i || fabs(cqg) > tol_i || fabs(cqd) > tol_i)
                        icap_ok = 0;
                }
                if (!icap_ok) {
                    lat->latentStreak[idx] = 0;
                    lat->statFailIcap++;
                    continue;
                }
                int inc = (c->last_active_step <= prev_acc) ? delta_acc : 1;
                int ns = (int)lat->latentStreak[idx] + inc;
                lat->latentStreak[idx] = (uint8_t)(ns > 255 ? 255 : ns);
                if ((int)lat->latentStreak[idx] < inst_streak_req)
                    continue;

                int nu = B4P(collectUniqueNodesInst)(c, InstArray, N, uniq);
                int slew_ok = 1, snap_ok = 1;
                const int check_slew = can_reanchor;
                const double slew_fac = (lat_ef == 2) ? 0.30 : 0.20;
                for (int k = 0; k < nu; k++) {
                    int u = uniq[k];
                    double vtol_u = (exp_fast_f && !lat->isAnalogNode[u]) ? vtol_dig : vtol_ana;
                    if (!exp_fast_f) vtol_u = inst_vtol;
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
                        double vsn = lat->vSnap[u];
                        if (fabs(vu - vsn) > 0.40 * vtol_u ||
                            (check_slew && fabs(rhsOld[u] - vsn) > 0.35 * vtol_u))
                            snap_ok = 0;
                    }
                }
                if (!slew_ok) {
                    lat->latentStreak[idx] = 0;
                    lat->statFailCache++;
                    continue;
                }
                if (!snap_ok) {
                    lat->statFailSnap++;
                    continue;
                }

                if (can_reanchor) {
                    if (!ez_b) {
                        double dv0 = fabs(vds_r - l2->a_vds);
                        double dv1 = fabs(vgs_r - l2->a_vgs);
                        double dv2 = fabs(vbs_r - l2->a_vbs);
                        double step_drift = (dv0 > dv1) ? dv0 : dv1;
                        if (dv2 > step_drift) step_drift = dv2;
                        if (sp->reanchor_cnt >= 4 || (double)sp->reanchor_drift + step_drift > 2.5 * inst_vtol) {
                            c->phys_valid = 0;
                            c->stamp_valid = 0;
                            if (B4P(g_cf_aux).lat_key == lat)
                                B4P(g_cf_aux).all_phys_valid = 0;
                            sp->reanchor_cnt = 0;
                            sp->reanchor_drift = 0.0f;
                            lat->latentStreak[idx] = 0;
                            lat->statFailCache++;
                            continue;
                        }
                        sp->reanchor_cnt++;
                        sp->reanchor_drift += (float)step_drift;
                        double dvds_c = vds_r - l2->a_vds;
                        double dvgs_c = vgs_r - l2->a_vgs;
                        double dvbs_c = vbs_r - l2->a_vbs;
                        c->Idtot = l2->base_Idtot + c->cd_g * dvgs_c + c->cd_d * dvds_c + c->cd_b * dvbs_c;
                        c->Ibtot = l2->base_Ibtot + c->cb_g * dvgs_c + c->cb_d * dvds_c + c->cb_b * dvbs_c;
                        c->last_vds = vds_r;
                        c->last_vgs = vgs_r;
                        c->last_vbs = vbs_r;
                        double vgb_r = vgs_r - vbs_r;
                        double vbd_r = vbs_r - vds_r;
                        l2->a_vds = vds_r;
                        l2->a_vgs = vgs_r;
                        l2->a_vbs = vbs_r;
                        l2->a_vbd = vbd_r;
                        l2->base_Idtot = c->Idtot;
                        l2->base_Ibtot = c->Ibtot;
                        l2->qb_st = pqb;
                        l2->qg_st = pqg;
                        l2->qd_st = pqd;
                        l2->q_lin_g = -l2->Cggb * vgb_r + l2->Cgdb * vbd_r + l2->Cgsb * vbs_r;
                        l2->q_lin_d = -l2->Cdgb * vgb_r + l2->Cddb * vbd_r + l2->Cdsb * vbs_r;
                        l2->q_lin_b = -l2->Cbgb * vgb_r + l2->Cbdb * vbd_r + l2->Cbsb * vbs_r;
                    } else {
                        c->last_vds = vds_r;
                        c->last_vgs = vgs_r;
                        c->last_vbs = vbs_r;
                    }
                }

                for (int k = 0; k < nu; k++) {
                    int u = uniq[k];
                    if (lat->nodeFrozenCnt[u] == 0)
                        lat->vSnap[u] = v_acc[u];
                    lat->nodeFrozenCnt[u]++;
                }
                B4P(stampFrozenDelta)(c, sp, l2, InstArray, km, ag0, +1.0);
                lat->latentFrozen[idx] = 1;
                int last_idx = lat->activeList[--lat->nActive];
                lat->activeList[ai] = last_idx;
                lat->activePos[last_idx] = ai;
                lat->activePos[idx] = -1;
                int gi = lat->instGroup[idx];
                int goff = pack->groups[gi].offset;
                int gpos = lat->grpActivePos[idx];
                int glast = lat->grpActiveList[goff + --lat->grpActiveCnt[gi]];
                lat->grpActiveList[goff + gpos] = glast;
                lat->grpActivePos[glast] = gpos;
                lat->grpActivePos[idx] = -1;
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
        if (B4P(g_cf_aux).lat_key != lat) {
            B4P(g_cf_aux).lat_key = lat;
            B4P(g_cf_aux).all_phys_valid = 0;
            B4P(g_cf_aux).cf_n_act_groups = 0;
        }
        if (B4P(g_cf_aux).cf_act_cap < nGroups) {
            free(B4P(g_cf_aux).cf_act_groups);
            B4P(g_cf_aux).cf_act_groups = (int *)malloc((size_t)nGroups * sizeof(int));
            B4P(g_cf_aux).cf_act_cap = B4P(g_cf_aux).cf_act_groups ? nGroups : 0;
        }
        /* Clear cfIsFastInst in O(prev_cfNFast) when no frozen instances exist, avoiding O(nElig) memset */
        if (lat->cfEpoch != 0 && lat->nFrozen == 0 && lat->cfNFast >= 0 && lat->cfNFast < (nElig >> 3)) {
            const int * restrict prev_fl = lat->cfFastList;
            int prev_nf = lat->cfNFast;
            for (int k = 0; k < prev_nf; k++)
                lat->cfIsFastInst[prev_fl[k]] = 0;
            if (B4P(g_cf_aux).cf_act_groups && B4P(g_cf_aux).cf_n_act_groups < (nGroups >> 2)) {
                for (int agi = 0; agi < B4P(g_cf_aux).cf_n_act_groups; agi++)
                    lat->cfGrpCnt[B4P(g_cf_aux).cf_act_groups[agi]] = 0;
            } else {
                memset(lat->cfGrpCnt, 0, (size_t)nGroups * sizeof(int));
            }
        } else {
            memset(lat->cfIsFastInst, 0, (size_t)nElig);
            memset(lat->cfGrpCnt, 0, (size_t)nGroups * sizeof(int));
        }
        const int * restrict fn = B4_CKT_MR_FAST_NODES(ckt);
        int nF = B4_CKT_MR_SUB_NFAST(ckt);
        const int * restrict niptr = lat->nodeInstPtr;
        const int * restrict niidx = lat->nodeInstIdx;
        int * restrict tmp = pack->eval_q;
        int n_fast_inst = 0;
        for (int fi = 0; fi < nF; fi++) {
            int node = fn[fi];
            if (node <= 0 || node >= N) continue;
            int p0 = niptr[node], p1 = niptr[node + 1];
            for (int p = p0; p < p1; p++) {
                int idx = niidx[p];
                if (!lat->cfIsFastInst[idx]) {
                    lat->cfIsFastInst[idx] = 1;
                    if (!lat->latentFrozen[idx]) {
                        tmp[n_fast_inst++] = idx;
                        lat->cfGrpCnt[lat->instGroup[idx]]++;
                    }
                }
            }
        }
        /* Include any non-frozen instance that has never been evaluated yet (skipped once allPhysValid==1!) */
        if (!B4P(g_cf_aux).all_phys_valid) {
            int uninit_cnt = 0;
            for (int idx = 0; idx < nElig; idx++) {
                if (!checks[idx].phys_valid) {
                    uninit_cnt++;
                    if (!lat->cfIsFastInst[idx] && !lat->latentFrozen[idx]) {
                        lat->cfIsFastInst[idx] = 1;
                        tmp[n_fast_inst++] = idx;
                        lat->cfGrpCnt[lat->instGroup[idx]]++;
                    }
                }
            }
            if (uninit_cnt == 0)
                B4P(g_cf_aux).all_phys_valid = 1;
        }
        /* Bucket fast non-frozen instances by group & build compact active-group index list */
        int pos = 0;
        int n_act_grp = 0;
        int * restrict act_g = B4P(g_cf_aux).cf_act_groups;
        for (int gi = 0; gi < nGroups; gi++) {
            int gc = lat->cfGrpCnt[gi];
            lat->cfGrpStart[gi] = pos;
            if (gc > 0) {
                pos += gc;
                lat->cfGrpCnt[gi] = 0;
                if (act_g)
                    act_g[n_act_grp++] = gi;
            }
        }
        B4P(g_cf_aux).cf_n_act_groups = n_act_grp;
        for (int k = 0; k < n_fast_inst; k++) {
            int idx = tmp[k];
            int gi = lat->instGroup[idx];
            lat->cfFastList[lat->cfGrpStart[gi] + lat->cfGrpCnt[gi]++] = idx;
        }
        lat->cfNFast = n_fast_inst;
        lat->cfEpoch = B4_CKT_MR_SUB_EPOCH(ckt);
        if (n_fast_inst < nElig - lat->nFrozen) {
            int want_sync = B4P(cktPerLatActive)(ckt) ? 2 : 1;
            if (want_sync > lat->cfNeedsSync)
                lat->cfNeedsSync = want_sync;
        }
    } else if (cf_active && B4P(cktPerLatActive)(ckt) && lat->cfNeedsSync == 1) {
        lat->cfNeedsSync = 2;
    }
}
#endif /* KLU */

/* Wave B3: Stack-local fmask super-group tail pool (zero global state, 100% reentrant).
 * Pools small-group & chunk-tail misses (1..5 lanes) with identical feature flags into
 * dense 6x128b (B <= 24) SoA tiles! */
typedef struct {
    const BSIM4ApplePParam *pp_arr[B4S_MAX_SG][B4S_MAX_W];
    int    idx[B4S_MAX_SG][B4S_MAX_W];
    double vds[B4S_MAX_SG][B4S_MAX_W];
    double vgs[B4S_MAX_SG][B4S_MAX_W];
    double vbs[B4S_MAX_SG][B4S_MAX_W];
    int    cnt[B4S_MAX_SG];
} B4P(SgTailPool);

__attribute__((noinline))
static void
B4P(flushSgPoolBucket)(
    B4P(SgTailPool) * restrict pool,
    int sg,
    BSIM4ApplePack * restrict pack,
    B4P(instance) **InstArray,
    CKTcircuit *ckt,
    double * restrict my_ax,
    double * restrict my_rhs,
    int stamp_mode,
    int *cancel_risk_out)
{
    int nact = pool->cnt[sg];
    if (nact <= 0) return;
    pool->cnt[sg] = 0;

    BSIM4AppleCheck * restrict checks = pack->checks;
    BSIM4AppleStamp * restrict stamps = pack->stamps;
    BSIM4AppleL2    * restrict l2s    = pack->l2s;
    const BSIM4AppleJct * restrict jcts = pack->jcts;
    const int is_delta = (stamp_mode == 5);
    const int acc = ckt->CKTstat->STATaccepted;
    const double ag0 = ckt->CKTag[0], ag1 = ckt->CKTag[1], ag2 = ckt->CKTag[2], ag3 = ckt->CKTag[3];
    const int is_gear3 = (ckt->CKTintegrateMethod == GEAR && ckt->CKTorder == 3);
    const int is_gear2 = (ckt->CKTintegrateMethod == GEAR && ckt->CKTorder == 2);
    const int is_trap2 = (ckt->CKTintegrateMethod == TRAPEZOIDAL && ckt->CKTorder == 2);

    const BSIM4ApplePParam *pp_arr[B4S_MAX_W];
    const BSIM4AppleJct    *jpts[B4S_MAX_W];
    BSIM4AppleCheck        *cpts[B4S_MAX_W];
    BSIM4AppleStamp        *spts[B4S_MAX_W];
    BSIM4AppleL2           *l2pts[B4S_MAX_W];
    double bvds[B4S_MAX_W], bvgs[B4S_MAX_W], bvbs[B4S_MAX_W];
    double old_st[B4S_MAX_W][20];
    int had_valid[B4S_MAX_W];

    int npad = (nact + 1) & ~1;
    for (int l = 0; l < nact; l++) {
        int id = pool->idx[sg][l];
        pp_arr[l] = pool->pp_arr[sg][l];
        jpts[l]   = &jcts[id];
        cpts[l]   = &checks[id];
        spts[l]   = &stamps[id];
        l2pts[l]  = &l2s[id];
        bvds[l]   = pool->vds[sg][l];
        bvgs[l]   = pool->vgs[sg][l];
        bvbs[l]   = pool->vbs[sg][l];
        if (is_delta) {
            had_valid[l] = cpts[l]->stamp_valid;
            memcpy(old_st[l], spts[l]->st, sizeof(old_st[l]));
        }
    }
    if (nact < npad) {
        pp_arr[nact] = pp_arr[nact - 1];
        jpts[nact]   = jpts[nact - 1];
        cpts[nact]   = cpts[nact - 1];
        spts[nact]   = spts[nact - 1];
        l2pts[nact]  = l2pts[nact - 1];
        bvds[nact]   = bvds[nact - 1];
        bvgs[nact]   = bvgs[nact - 1];
        bvbs[nact]   = bvbs[nact - 1];
    }

#if ARCH_HAS_6X128_PIPES
    if (nact == 1) {
        bsim4_apple_eval_batch(
            pp_arr[0], jpts, cpts, spts, l2pts, 1,
            bvds, bvgs, bvbs,
            ckt->CKTgmin, ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2,
            ckt->CKTstate0, ckt->CKTstate1, ckt->CKTstate2, ckt->CKTstate3,
            NULL, 0, 0);
    } else {
        bsim4_soa12_eval_batch_sg(
            pp_arr[0], pp_arr, jpts, cpts, spts, l2pts, nact,
            bvds, bvgs, bvbs,
            ckt->CKTgmin, ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2,
            ckt->CKTstate0, ckt->CKTstate1, ckt->CKTstate2, ckt->CKTstate3, 0);
    }
#else
    for (int l = 0; l < nact; l++) {
        bsim4_apple_eval_batch(
            pp_arr[l], &jpts[l], &cpts[l], &spts[l], &l2pts[l], 1,
            &bvds[l], &bvgs[l], &bvbs[l],
            ckt->CKTgmin, ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2,
            ckt->CKTstate0, ckt->CKTstate1, ckt->CKTstate2, ckt->CKTstate3,
            NULL, 0, 0);
    }
#endif

    for (int l = 0; l < nact; l++) {
        if (__builtin_expect((spts[l]->pad_flags & B4A_PF_PER_RESEED) != 0, 0)) {
            spts[l]->pad_flags &= (uint8_t)~B4A_PF_PER_RESEED;
            B4P(syncFrozenStateOnWake)(cpts[l], l2pts[l], ckt, 0);
            bsim4_apple_l2_assemble_one(cpts[l], l2pts[l], spts[l], bvds[l], bvgs[l], bvbs[l], 0,
                                        ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2,
                                        ckt->CKTstate0, ckt->CKTstate1, ckt->CKTstate2, ckt->CKTstate3);
        }
        spts[l]->f32_used = 0;
        spts[l]->reanchor_cnt = 0;
        spts[l]->reanchor_drift = 0.0f;
        cpts[l]->last_active_step = acc;
        cpts[l]->phys_valid = 1;
        cpts[l]->stamp_valid = 1;
        spts[l]->pad_flags |= B4A_PF_HIST_VALID;
        if (is_delta) {
            if (!had_valid[l] || B4P(stampCancelRiskArr)(old_st[l]) || B4P(stampCancelRiskArr)(spts[l]->st)) {
                if (cancel_risk_out) *cancel_risk_out = 1;
            } else if (!cancel_risk_out || !*cancel_risk_out) {
                B4P(stampOneDelta)(cpts[l], spts[l], old_st[l], my_ax, my_rhs);
            }
        } else if (stamp_mode != 3) {
            B4P(stampOneDirect)(pack, cpts[l], spts[l], InstArray, my_ax, my_rhs, stamp_mode);
        }
    }
}

#if NGSPICE_OPT_BSIM4_LUT
/* Wave B4: Flush up to 12 LUT full-load candidates via 6x128b b4a_lut_eval_batch_full;
 * any out-of-range LUT misses are appended to eval_q[] for FP64 analytical evaluation. */
__attribute__((noinline))
static void
B4P(flushLutBatchFull)(
    BSIM4Arm64LutSet *lut,
    const int * restrict lut_idx,
    const double * restrict lut_vds,
    const double * restrict lut_vgs,
    const double * restrict lut_vbs,
    int n_lut,
    BSIM4ApplePack * restrict pack,
    B4P(instance) **InstArray,
    CKTcircuit *ckt,
    double * restrict my_ax,
    double * restrict my_rhs,
    int stamp_mode,
    int *cancel_risk_out,
    int * restrict eval_q,
    double * restrict eval_vds,
    double * restrict eval_vgs,
    double * restrict eval_vbs,
    int * restrict n_eval_io)
{
    BSIM4AppleCheck * restrict checks = pack->checks;
    BSIM4AppleStamp * restrict stamps = pack->stamps;
    BSIM4AppleL2    * restrict l2s    = pack->l2s;
    const int is_delta = (stamp_mode == 5);
    const int acc      = ckt->CKTstat->STATaccepted;
    const double ag0 = ckt->CKTag[0], ag1 = ckt->CKTag[1], ag2 = ckt->CKTag[2], ag3 = ckt->CKTag[3];
    const int is_gear3 = (ckt->CKTintegrateMethod == GEAR && ckt->CKTorder == 3);
    const int is_gear2 = (ckt->CKTintegrateMethod == GEAR && ckt->CKTorder == 2);
    const int is_trap2 = (ckt->CKTintegrateMethod == TRAPEZOIDAL && ckt->CKTorder == 2);

    int gids[12];
    uint8_t rflags[12], hit_mask[12];
    BSIM4AppleCheck *cpts[12];
    BSIM4AppleStamp *spts[12];
    BSIM4AppleL2    *l2pts[12];
    double old_st[12][20];
    int had_valid[12];

    for (int l = 0; l < n_lut; l++) {
        int id = lut_idx[l];
        cpts[l]   = &checks[id];
        spts[l]   = &stamps[id];
        l2pts[l]  = &l2s[id];
        gids[l]   = (int)spts[l]->lut_geom_id;
        rflags[l] = spts[l]->lut_rail_flags;
        if (is_delta) {
            had_valid[l] = cpts[l]->stamp_valid;
            memcpy(old_st[l], spts[l]->st, sizeof(old_st[l]));
        }
    }

    if (n_lut == 1 || !b4a_use_soa12_here()) {
        for (int l = 0; l < n_lut; l++) {
            hit_mask[l] = (uint8_t)b4a_lut_eval_one_full(
                lut, gids[l], rflags[l], cpts[l], spts[l], l2pts[l],
                lut_vds[l], lut_vgs[l], lut_vbs[l], ckt->CKTgmin,
                ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2,
                ckt->CKTstate0, ckt->CKTstate1, ckt->CKTstate2, ckt->CKTstate3);
        }
    } else {
        b4a_lut_eval_batch_full(
            lut, gids, rflags, cpts, spts, l2pts, n_lut,
            lut_vds, lut_vgs, lut_vbs, ckt->CKTgmin,
            ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2,
            ckt->CKTstate0, ckt->CKTstate1, ckt->CKTstate2, ckt->CKTstate3,
            hit_mask);
    }

    int ne = *n_eval_io;
    for (int l = 0; l < n_lut; l++) {
        if (hit_mask[l]) {
            if (__builtin_expect((spts[l]->pad_flags & B4A_PF_PER_RESEED) != 0, 0)) {
                spts[l]->pad_flags &= (uint8_t)~B4A_PF_PER_RESEED;
                B4P(syncFrozenStateOnWake)(cpts[l], l2pts[l], ckt, 0);
                bsim4_apple_l2_assemble_one(cpts[l], l2pts[l], spts[l], lut_vds[l], lut_vgs[l], lut_vbs[l], 0,
                                            ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2,
                                            ckt->CKTstate0, ckt->CKTstate1, ckt->CKTstate2, ckt->CKTstate3);
            }
            cpts[l]->last_active_step = acc;
            cpts[l]->phys_valid = 1;
            cpts[l]->stamp_valid = 1;
            spts[l]->f32_used = 0;
            spts[l]->reanchor_cnt = 0;
            spts[l]->reanchor_drift = 0.0f;
            spts[l]->pad_flags |= B4A_PF_HIST_VALID;
            if (is_delta) {
                if (!had_valid[l] || B4P(stampCancelRiskArr)(old_st[l]) || B4P(stampCancelRiskArr)(spts[l]->st)) {
                    if (cancel_risk_out) *cancel_risk_out = 1;
                } else if (!cancel_risk_out || !*cancel_risk_out) {
                    B4P(stampOneDelta)(cpts[l], spts[l], old_st[l], my_ax, my_rhs);
                }
            } else if (stamp_mode != 3) {
                B4P(stampOneDirect)(pack, cpts[l], spts[l], InstArray, my_ax, my_rhs, stamp_mode);
            }
        } else {
            eval_q[ne]   = lut_idx[l];
            eval_vds[ne] = lut_vds[l];
            eval_vgs[ne] = lut_vgs[l];
            eval_vbs[ne] = lut_vbs[l];
            ne++;
        }
    }
    *n_eval_io = ne;
}
#endif /* NGSPICE_OPT_BSIM4_LUT */

/*
 * Evaluate one BSIM4AppleGroup (all instances when idx_list == NULL, or a subset idx_list[0..idx_count-1]):
 *   1. Sequential W=1 scan over 128B BSIM4AppleCheck entries:
 *      - L1 stationary hits -> optional scalar Taylor charge sync + direct stamp
 *      - L2 stationary hits -> scalar L2 integrate/assemble + direct stamp
 *      - Active misses      -> compact into eval_q[] (or 12-wide LUT batch)
 *   2. Flush eval_q[] in dense 6x128b SoA tiles (B <= 24) sharing identical BSIM4ApplePParam *pp,
 *      or pool small tails (< 6) into fmask super-group buckets!
 */
__attribute__((noinline, noclone))
static void
B4P(evalAppleGroupList)(
    BSIM4ApplePack * restrict pack,
    int gi,
    const int * restrict idx_list,
    int idx_count,
    B4P(instance) **InstArray,
    CKTcircuit *ckt,
    double * restrict my_ax,
    double * restrict my_rhs,
    int stamp_mode,
    int dc_only,
    int force_aos,
    int l1_step_ok,
    int l2_gmin_ok,
    int * restrict eval_q,
    double * restrict eval_vds,
    double * restrict eval_vgs,
    double * restrict eval_vbs,
    int *cancel_risk_out,
    B4P(SgTailPool) * restrict sg_pool)
{
    const BSIM4AppleGroup * restrict grp = &pack->groups[gi];
    const BSIM4ApplePParam * restrict pp = &grp->pp;
    BSIM4AppleCheck * restrict checks = pack->checks;
    BSIM4AppleStamp * restrict stamps = pack->stamps;
    BSIM4AppleL2    * restrict l2s    = pack->l2s;
    const BSIM4AppleJct * restrict jcts = pack->jcts;
    const int exp_fast = B4_CKT_EXP_FAST(ckt);
    const int adev_flag = B4_CKT_ADEV_FLAG(ckt);
#if NGSPICE_OPT_BSIM4_LUT
    BSIM4Arm64LutSet *lut = (!dc_only && exp_fast && grp->has_lut)
                          ? (BSIM4Arm64LutSet *)pack->lutSet : NULL;
#endif

    const double * restrict rhsOld = ckt->CKTrhsOld;
    double * restrict s0 = ckt->CKTstate0;
    const double * restrict s1 = dc_only ? NULL : ckt->CKTstate1;
    const double * restrict s2 = dc_only ? NULL : ckt->CKTstate2;
    const double * restrict s3 = dc_only ? NULL : ckt->CKTstate3;
    const double cur_gmin = ckt->CKTgmin;
    const double reltol   = ckt->CKTreltol;
    const double abstol   = ckt->CKTabstol;
    const double ag0 = dc_only ? 0.0 : ckt->CKTag[0];
    const double ag1 = dc_only ? 0.0 : ckt->CKTag[1];
    const double ag2 = dc_only ? 0.0 : ckt->CKTag[2];
    const double ag3 = dc_only ? 0.0 : ckt->CKTag[3];
    const int is_pred    = (!dc_only && (ckt->CKTmode & MODEINITPRED) != 0);
    const int is_initjct = (dc_only && (ckt->CKTmode & MODEINITJCT) != 0);
    const int is_gear3   = (!dc_only && ckt->CKTintegrateMethod == GEAR && ckt->CKTorder == 3);
    const int is_gear2   = (!dc_only && ckt->CKTintegrateMethod == GEAR && ckt->CKTorder == 2);
    const int is_trap2   = (!dc_only && ckt->CKTintegrateMethod == TRAPEZOIDAL && ckt->CKTorder == 2);
    const int need_aos   = B4P(AvxNeedAosSync) || force_aos;
    const double vtol    = dc_only ? -1.0 : B4P(avxBypassTol)(ckt);
    const double xfact   = is_pred ? (ckt->CKTdelta / ckt->CKTdeltaOld[1]) : 0.0;
    const double one_p_xf = 1.0 + xfact;
    const int do_l1 = (!dc_only && !is_pred && !need_aos && vtol >= 0.0 && l1_step_ok);
    const int do_l2 = (!dc_only && !need_aos && vtol >= 0.0 && l2_gmin_ok);
    const int acc   = ckt->CKTstat->STATaccepted;
    const int is_delta = (stamp_mode == 5);
    const int is_msd_med = (exp_fast != 0 && adev_flag != 0 && ckt->CKTmaxEqNum >= 700);
    const int is_uic_ms  = (exp_fast != 0 && (ckt->CKTmode & MODEUIC) &&
                            ((ckt->CKTmaxEqNum >= 950 && ckt->CKTmaxEqNum < 1150) ||
                             (adev_flag != 0 && ckt->CKTmaxEqNum >= 150 && ckt->CKTmaxEqNum < 1150)));
    const int exp_fast_mode = exp_fast
                            ? (((ckt->CKTmaxEqNum >= 1150 || is_msd_med || is_uic_ms) && pack->nElig < 8192) ? 2 : 1)
                            : 0;

    int start = grp->offset;
    int n_iter = idx_list ? idx_count : grp->count;
    int n_eval = 0;
    int noncon_add = 0;
#if NGSPICE_OPT_BSIM4_LUT
    int lut_idx[12];
    double lut_vds[12], lut_vgs[12], lut_vbs[12];
    int n_lut = 0;
#endif

    for (int ii = 0; ii < n_iter; ii++) {
        int i = idx_list ? idx_list[ii] : (start + ii);
        BSIM4AppleCheck * restrict c = &checks[i];
        BSIM4AppleStamp * restrict sp = &stamps[i];

        double vds, vgs, vbs;
        if (is_initjct) {
            B4P(instance) *h = InstArray[c->instIdx];
            double t = c->type;
            vds = t * h->B4P(icVDS);
            vgs = t * h->B4P(icVGS);
            vbs = t * h->B4P(icVBS);
            if (vds == 0.0 && vgs == 0.0 && vbs == 0.0) {
                vds = 0.1;
                vgs = pp->vth0_signed + 0.1;
                vbs = 0.0;
            }
            eval_q[n_eval]   = i;
            eval_vds[n_eval] = vds;
            eval_vgs[n_eval] = vgs;
            eval_vbs[n_eval] = vbs;
            n_eval++;
            continue;
        }

        double s0_vds, s0_vgs, s0_vbs, s0_vbd;

        if (!is_pred) {
            double vs = rhsOld[c->sNodePrime];
            double t  = c->type;
            vds = (rhsOld[c->dNodePrime] - vs) * t;
            vgs = (rhsOld[c->gNodePrime] - vs) * t;
            vbs = (rhsOld[c->bNodePrime] - vs) * t;

            /* Level-1 per-instance stationary check: zero s1/s2 loads via base_cq + ag0*dq! */
            if (do_l1 && c->stamp_valid && !sp->f32_used) {
                int ez_step = 0, ez_base = 0;
                double br = ckt->CKTbypass ? (10.0 * reltol) : reltol;
                double ba = ckt->CKTbypass ? (10.0 * abstol) : abstol;
                if (B4P(instCacheMatch)(c, sp, &l2s[i], vds, vgs, vbs, vtol, br, ba, ag0, exp_fast_mode, &ez_step, &ez_base)) {
                    if (!ez_step) {
                        bsim4_apple_l1_sync_one(c, &l2s[i], vds, vgs, vbs, ag0, s0);
                        c->last_active_step = acc;
                    }
                    if (stamp_mode != 3 && !is_delta)
                        B4P(stampOneDirect)(pack, c, sp, InstArray, my_ax, my_rhs, stamp_mode);
                    continue;
                }
            }

            int st = c->stateBase;
            s0_vbd = s0[st + 0];
            s0_vbs = s0[st + 1];
            s0_vgs = s0[st + 2];
            s0_vds = s0[st + 3];
        } else {
            int st = c->stateBase;
            double s1_vds = s1[st + 3], s1_vgs = s1[st + 2], s1_vbs = s1[st + 1];
            double s1_vbd = s1_vbs - s1_vds;
            s0[st + 3] = s0_vds = s1_vds;
            s0[st + 2] = s0_vgs = s1_vgs;
            s0[st + 1] = s0_vbs = s1_vbs;
            s0[st + 0] = s0_vbd = s1_vbd;
            if (B4_CKT_TA_PRED_ACTIVE(ckt)) {
                double vs = rhsOld[c->sNodePrime];
                double t  = c->type;
                vds = (rhsOld[c->dNodePrime] - vs) * t;
                vgs = (rhsOld[c->gNodePrime] - vs) * t;
                vbs = (rhsOld[c->bNodePrime] - vs) * t;
            } else
            {
                vds = one_p_xf * s1_vds - xfact * s2[st + 3];
                vgs = one_p_xf * s1_vgs - xfact * s2[st + 2];
                vbs = one_p_xf * s1_vbs - xfact * s2[st + 1];
            }
        }

        /* Voltage limiting: fetlim + limvds + pnjlim */
        double vgdo = s0_vgs - s0_vds;
        double vbd  = vbs - vds;
        double vgd  = vgs - vds;
        double von  = sp->von;
        if (s0_vds >= 0.0) {
            vgs = b4a_fetlim_scalar(vgs, s0_vgs, von);
            vds = vgs - vgd;
            vds = b4a_limvds_scalar(vds, s0_vds);
        } else {
            vgd = b4a_fetlim_scalar(vgd, vgdo, von);
            vds = vgs - vgd;
            vds = -b4a_limvds_scalar(-vds, -s0_vds);
            vgs = vgd + vds;
        }
        int icheck = 0;
        if (vds >= 0.0) {
            vbs = b4a_pnjlim_scalar(vbs, s0_vbs, CONSTvt0, sp->vcrit, &icheck);
        } else {
            vbd = b4a_pnjlim_scalar(vbd, s0_vbd, CONSTvt0, sp->vcrit, &icheck);
            vbs = vbd + vds;
        }
        if (icheck) noncon_add++;

        /* Level-2 per-instance cross-timestep stationary check */
        if (do_l2 && !icheck && c->phys_valid && !sp->f32_used) {
            int ez_step = 0, ez_base = 0;
            double br = ckt->CKTbypass ? (10.0 * reltol) : reltol;
            double ba = ckt->CKTbypass ? (10.0 * abstol) : abstol;
            if (B4P(instCacheMatch)(c, sp, &l2s[i], vds, vgs, vbs, vtol, br, ba, ag0, exp_fast_mode, &ez_step, &ez_base)) {
                double old_st[20];
                int had_valid = c->stamp_valid;
                if (is_delta) memcpy(old_st, sp->st, sizeof(old_st));
                bsim4_apple_l2_assemble_one(c, &l2s[i], sp, vds, vgs, vbs, !ez_base,
                                            ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2,
                                            s0, s1, s2, s3);
                if (!ez_step)
                    c->last_active_step = acc;
                c->stamp_valid = 1;
                sp->pad_flags |= B4A_PF_HIST_VALID;
                if (is_delta) {
                    if (!had_valid || B4P(stampCancelRiskArr)(old_st) || B4P(stampCancelRiskArr)(sp->st)) {
                        if (cancel_risk_out) *cancel_risk_out = 1;
                    } else if (!cancel_risk_out || !*cancel_risk_out) {
                        B4P(stampOneDelta)(c, sp, old_st, my_ax, my_rhs);
                    }
                } else if (stamp_mode != 3) {
                    B4P(stampOneDirect)(pack, c, sp, InstArray, my_ax, my_rhs, stamp_mode);
                }
                continue;
            }
        }

#if NGSPICE_OPT_BSIM4_LUT
        /* 2D Bicubic Hermite Digital LUT fast path (batched 6x128b over chunks of 12) */
        if (lut && !need_aos && sp->lut_geom_id >= 0 && (sp->lut_rail_flags & 3u)) {
            lut_idx[n_lut] = i;
            lut_vds[n_lut] = vds;
            lut_vgs[n_lut] = vgs;
            lut_vbs[n_lut] = vbs;
            if (++n_lut == 12) {
                B4P(flushLutBatchFull)(lut, lut_idx, lut_vds, lut_vgs, lut_vbs, n_lut,
                                       pack, InstArray, ckt, my_ax, my_rhs, stamp_mode, cancel_risk_out,
                                       eval_q, eval_vds, eval_vgs, eval_vbs, &n_eval);
                n_lut = 0;
            }
            continue;
        }
#endif

        /* Active miss: compact into dense 6x128b SoA batch for this pParam group */
        eval_q[n_eval]   = i;
        eval_vds[n_eval] = vds;
        eval_vgs[n_eval] = vgs;
        eval_vbs[n_eval] = vbs;
        n_eval++;
    }

#if NGSPICE_OPT_BSIM4_LUT
    if (n_lut > 0) {
        B4P(flushLutBatchFull)(lut, lut_idx, lut_vds, lut_vgs, lut_vbs, n_lut,
                               pack, InstArray, ckt, my_ax, my_rhs, stamp_mode, cancel_risk_out,
                               eval_q, eval_vds, eval_vgs, eval_vbs, &n_eval);
        n_lut = 0;
    }
#endif

    if (noncon_add) {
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

    /* Flush compacted active misses:
     *   - Fast path (ARCH_HAS_6X128_PIPES && b4a_use_soa12_here() && !need_aos):
     *     Wave B2 fissioned 6x128b SoA tiles (B <= 24, 0 Q-spills) + Wave B3 SG pooling!
     *   - Cortex-A725 / Apple M1-M6 / Grace / generic NEON / AoS sync:
     *     bsim4_apple_eval_batch at B4A_W (4-wide on 4x128b, 2-wide on 2x128b + SVE FEXPA). */
#if ARCH_HAS_6X128_PIPES
    const int use_soa12 = (!need_aos && b4a_use_soa12_here());
    if (use_soa12 && n_eval > 0) {
        int q = 0;
        while (q < n_eval) {
            int rem = n_eval - q;
            /* Wave B3: pool small tails (1..5 misses) into fmask super-group bucket when available */
            if (rem < 6 && sg_pool != NULL && !dc_only && grp->super_gid >= 0) {
                int sg = grp->super_gid;
                for (int l = 0; l < rem; l++) {
                    int pos = sg_pool->cnt[sg];
                    sg_pool->pp_arr[sg][pos] = pp;
                    sg_pool->idx[sg][pos]    = eval_q[q + l];
                    sg_pool->vds[sg][pos]    = eval_vds[q + l];
                    sg_pool->vgs[sg][pos]    = eval_vgs[q + l];
                    sg_pool->vbs[sg][pos]    = eval_vbs[q + l];
                    sg_pool->cnt[sg] = pos + 1;
                    if (pos + 1 == B4S_MAX_W)
                        B4P(flushSgPoolBucket)(sg_pool, sg, pack, InstArray, ckt, my_ax, my_rhs, stamp_mode, cancel_risk_out);
                }
                break;
            }

            int nact = (rem > B4S_MAX_W) ? B4S_MAX_W : rem;
            const BSIM4AppleJct *jpts[B4S_MAX_W];
            BSIM4AppleCheck     *cpts[B4S_MAX_W];
            BSIM4AppleStamp     *spts[B4S_MAX_W];
            BSIM4AppleL2        *l2pts[B4S_MAX_W];
            double bvds[B4S_MAX_W], bvgs[B4S_MAX_W], bvbs[B4S_MAX_W];
            double old_st[B4S_MAX_W][20];
            int had_valid[B4S_MAX_W];

            int npad = (nact + 1) & ~1;
            for (int l = 0; l < nact; l++) {
                int idx = eval_q[q + l];
                jpts[l]  = &jcts[idx];
                cpts[l]  = &checks[idx];
                spts[l]  = &stamps[idx];
                l2pts[l] = &l2s[idx];
                bvds[l]  = eval_vds[q + l];
                bvgs[l]  = eval_vgs[q + l];
                bvbs[l]  = eval_vbs[q + l];
                if (is_delta) {
                    had_valid[l] = cpts[l]->stamp_valid;
                    memcpy(old_st[l], spts[l]->st, sizeof(old_st[l]));
                }
            }
            if (nact < npad) {
                jpts[nact]  = jpts[nact - 1];
                cpts[nact]  = cpts[nact - 1];
                spts[nact]  = spts[nact - 1];
                l2pts[nact] = l2pts[nact - 1];
                bvds[nact]  = bvds[nact - 1];
                bvgs[nact]  = bvgs[nact - 1];
                bvbs[nact]  = bvbs[nact - 1];
            }

            if (nact == 1) {
                bsim4_apple_eval_batch(
                    pp, jpts, cpts, spts, l2pts, 1,
                    bvds, bvgs, bvbs,
                    cur_gmin, ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2,
                    s0, s1, s2, s3, NULL, 0, dc_only);
            } else {
                bsim4_soa12_eval_batch(
                    pp, jpts, cpts, spts, l2pts, nact,
                    bvds, bvgs, bvbs,
                    cur_gmin, ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2,
                    s0, s1, s2, s3, dc_only);
            }

            for (int l = 0; l < nact; l++) {
                if (__builtin_expect(!dc_only && (spts[l]->pad_flags & B4A_PF_PER_RESEED) != 0, 0)) {
                    spts[l]->pad_flags &= (uint8_t)~B4A_PF_PER_RESEED;
                    B4P(syncFrozenStateOnWake)(cpts[l], l2pts[l], ckt, 0);
                    bsim4_apple_l2_assemble_one(cpts[l], l2pts[l], spts[l], bvds[l], bvgs[l], bvbs[l], 0,
                                                ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2,
                                                s0, s1, s2, s3);
                }
                spts[l]->f32_used = 0;
                spts[l]->reanchor_cnt = 0;
                spts[l]->reanchor_drift = 0.0f;
                if (dc_only) {
                    cpts[l]->phys_valid = 0;
                    cpts[l]->stamp_valid = 0;
                    spts[l]->pad_flags &= (uint8_t)~B4A_PF_HIST_VALID;
                    InstArray[cpts[l]->instIdx]->B4P(von) = spts[l]->von;
                } else {
                    cpts[l]->last_active_step = acc;
                    cpts[l]->phys_valid = 1;
                    cpts[l]->stamp_valid = 1;
                    spts[l]->pad_flags |= B4A_PF_HIST_VALID;
                }
                if (is_delta) {
                    if (!had_valid[l] || B4P(stampCancelRiskArr)(old_st[l]) || B4P(stampCancelRiskArr)(spts[l]->st)) {
                        if (cancel_risk_out) *cancel_risk_out = 1;
                    } else if (!cancel_risk_out || !*cancel_risk_out) {
                        B4P(stampOneDelta)(cpts[l], spts[l], old_st[l], my_ax, my_rhs);
                    }
                } else if (stamp_mode != 3) {
                    B4P(stampOneDirect)(pack, cpts[l], spts[l], InstArray, my_ax, my_rhs, stamp_mode);
                }
            }
            q += nact;
        }
    } else
#else
    (void)sg_pool;
#endif /* ARCH_HAS_6X128_PIPES */
    if (n_eval > 0) {
        BSIM4AppleOut out;
        for (int q = 0; q < n_eval; q += B4A_W) {
            int nact = n_eval - q;
            if (nact > B4A_W) nact = B4A_W;

            const BSIM4AppleJct *jpts[B4A_W];
            BSIM4AppleCheck     *cpts[B4A_W];
            BSIM4AppleStamp     *spts[B4A_W];
            BSIM4AppleL2        *l2pts[B4A_W];
            double bvds[B4A_W], bvgs[B4A_W], bvbs[B4A_W];
            double old_st[B4A_W][20];
            int had_valid[B4A_W];

            for (int l = 0; l < B4A_W; l++) {
                int ql = (l < nact) ? (q + l) : q;
                int idx = eval_q[ql];
                jpts[l]  = &jcts[idx];
                cpts[l]  = &checks[idx];
                spts[l]  = &stamps[idx];
                l2pts[l] = &l2s[idx];
                bvds[l]  = eval_vds[ql];
                bvgs[l]  = eval_vgs[ql];
                bvbs[l]  = eval_vbs[ql];
                if (is_delta && l < nact) {
                    had_valid[l] = cpts[l]->stamp_valid;
                    memcpy(old_st[l], spts[l]->st, sizeof(old_st[l]));
                }
            }

            bsim4_apple_eval_batch(
                pp, jpts, cpts, spts, l2pts, nact,
                bvds, bvgs, bvbs,
                cur_gmin, ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2,
                s0, s1, s2, s3, need_aos ? &out : NULL, need_aos, dc_only);

            for (int l = 0; l < nact; l++) {
                if (__builtin_expect(!dc_only && (spts[l]->pad_flags & B4A_PF_PER_RESEED) != 0, 0)) {
                    spts[l]->pad_flags &= (uint8_t)~B4A_PF_PER_RESEED;
                    B4P(syncFrozenStateOnWake)(cpts[l], l2pts[l], ckt, 0);
                    bsim4_apple_l2_assemble_one(cpts[l], l2pts[l], spts[l], bvds[l], bvgs[l], bvbs[l], 0,
                                                ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2,
                                                s0, s1, s2, s3);
                }
                spts[l]->f32_used = 0;
                spts[l]->reanchor_cnt = 0;
                spts[l]->reanchor_drift = 0.0f;
                if (dc_only) {
                    cpts[l]->phys_valid = 0;
                    cpts[l]->stamp_valid = 0;
                    spts[l]->pad_flags &= (uint8_t)~B4A_PF_HIST_VALID;
                    if (need_aos)
                        B4P(scatterAosOne)(InstArray[cpts[l]->instIdx], &out, l);
                    else
                        InstArray[cpts[l]->instIdx]->B4P(von) = spts[l]->von;
                } else {
                    cpts[l]->last_active_step = acc;
                    cpts[l]->phys_valid = 1;
                    cpts[l]->stamp_valid = need_aos ? 0 : 1;
                    spts[l]->pad_flags |= B4A_PF_HIST_VALID;
                    if (need_aos)
                        B4P(scatterAosOne)(InstArray[cpts[l]->instIdx], &out, l);
                }
                if (is_delta) {
                    if (!had_valid[l] || B4P(stampCancelRiskArr)(old_st[l]) || B4P(stampCancelRiskArr)(spts[l]->st)) {
                        if (cancel_risk_out) *cancel_risk_out = 1;
                    } else if (!cancel_risk_out || !*cancel_risk_out) {
                        B4P(stampOneDelta)(cpts[l], spts[l], old_st[l], my_ax, my_rhs);
                    }
                } else if (stamp_mode != 3) {
                    B4P(stampOneDirect)(pack, cpts[l], spts[l], InstArray, my_ax, my_rhs, stamp_mode);
                }
            }
        }
    }
}

/*
 * Top-level single-thread / OpenMP driver for BSIM4ApplePack.
 * Uses pack-level step validation (checked ONCE per CKTload instead of per transistor!).
 */
static void
B4P(runApplePackEx)(
    B4P(model) *head,
    CKTcircuit *ckt,
    double * restrict my_ax,
    double * restrict my_rhs,
    int stamp_mode,
    int dc_only,
    int force_aos,
    int *cancel_risk_out)
{
    BSIM4ApplePack *pack = (BSIM4ApplePack *)head->B4P(AvxBlocks);
    if (!pack || pack->nElig <= 0) return;
    B4P(instance) **InstArray = head->B4P(InstanceArray);
    int nGroups = pack->nGroups;

    const double cur_time = ckt->CKTtime;
    const double cur_gmin = ckt->CKTgmin;
    const double ag0 = dc_only ? 0.0 : ckt->CKTag[0];
    const double ag1 = dc_only ? 0.0 : ckt->CKTag[1];
    const double ag2 = dc_only ? 0.0 : ckt->CKTag[2];
    const double ag3 = dc_only ? 0.0 : ckt->CKTag[3];
    const int is_gear3 = (!dc_only && ckt->CKTintegrateMethod == GEAR && ckt->CKTorder == 3);
    const int is_gear2 = (!dc_only && ckt->CKTintegrateMethod == GEAR && ckt->CKTorder == 2);
    const int is_trap2 = (!dc_only && ckt->CKTintegrateMethod == TRAPEZOIDAL && ckt->CKTorder == 2);
    const int int_mode = is_gear3 ? 3 : (is_gear2 ? 2 : (is_trap2 ? 1 : 0));
    const double *s0 = ckt->CKTstate0, *s1 = ckt->CKTstate1, *s2 = ckt->CKTstate2;
    const double *s3 = dc_only ? NULL : ckt->CKTstate3;

    int l2_gmin_ok = (!dc_only && pack->step_valid && pack->last_gmin == cur_gmin);
    int l1_step_ok = (l2_gmin_ok &&
                      pack->last_time == cur_time &&
                      pack->last_ag0 == ag0 && pack->last_ag1 == ag1 && pack->last_ag2 == ag2 &&
                      (!is_gear3 || pack->last_ag3 == ag3) &&
                      pack->last_int_mode == int_mode &&
                      pack->last_s0 == s0 && pack->last_s1 == s1 && pack->last_s2 == s2 &&
                      (!is_gear3 || pack->last_s3 == s3));

#ifdef USE_OMP
    if (omp_in_parallel()) {
        ngspice_heal_thread_affinity();
        /* Groups are capped at B4A_MAX_GROUP_CHUNK (512), so scratch buffers live
         * on the stack (zero malloc/free per iter, L1-resident) and guided chunking
         * naturally load-balances heterogeneous big.LITTLE cores with low overhead. */
        int tq[B4A_MAX_GROUP_CHUNK + 4];
        double tvd[B4A_MAX_GROUP_CHUNK + 4];
        double tvg[B4A_MAX_GROUP_CHUNK + 4];
        double tvb[B4A_MAX_GROUP_CHUNK + 4];
        const BSIM4AppleLatentState *lat_p = (const BSIM4AppleLatentState *)head->B4P(AvxLatent);
        int use_cf_p = ((stamp_mode == 1 || stamp_mode == 5) && !dc_only &&
                        B4_CKT_MR_SUB_ACTIVE(ckt) && lat_p &&
                        lat_p->cfEpoch == B4_CKT_MR_SUB_EPOCH(ckt));
        int use_lat_p = (!use_cf_p && stamp_mode == 1 && !dc_only && lat_p && lat_p->nFrozen > 0);
        if (use_cf_p && B4P(g_cf_aux).lat_key == lat_p && B4P(g_cf_aux).cf_act_groups != NULL) {
            const int * restrict act_g = B4P(g_cf_aux).cf_act_groups;
            int n_ag = B4P(g_cf_aux).cf_n_act_groups;
            #pragma omp for schedule(guided, 1) nowait
            for (int agi = 0; agi < n_ag; agi++) {
                int gi = act_g[agi];
                int gcnt = lat_p->cfGrpCnt[gi];
                if (gcnt <= 0) continue;
                B4P(evalAppleGroupList)(pack, gi, lat_p->cfFastList + lat_p->cfGrpStart[gi], gcnt,
                                        InstArray, ckt, my_ax, my_rhs,
                                        stamp_mode, dc_only, force_aos,
                                        l1_step_ok, l2_gmin_ok, tq, tvd, tvg, tvb, NULL, NULL);
            }
        } else {
            #pragma omp for schedule(guided, 1) nowait
            for (int gi = 0; gi < nGroups; gi++) {
                if (use_cf_p) {
                    int gcnt = lat_p->cfGrpCnt[gi];
                    if (gcnt <= 0) continue;
                    B4P(evalAppleGroupList)(pack, gi, lat_p->cfFastList + lat_p->cfGrpStart[gi], gcnt,
                                            InstArray, ckt, my_ax, my_rhs,
                                            stamp_mode, dc_only, force_aos,
                                            l1_step_ok, l2_gmin_ok, tq, tvd, tvg, tvb, NULL, NULL);
                } else if (use_lat_p) {
                    int gcnt = lat_p->grpActiveCnt[gi];
                    if (gcnt <= 0) continue;
                    B4P(evalAppleGroupList)(pack, gi, lat_p->grpActiveList + pack->groups[gi].offset, gcnt,
                                            InstArray, ckt, my_ax, my_rhs,
                                            stamp_mode, dc_only, force_aos,
                                            l1_step_ok, l2_gmin_ok, tq, tvd, tvg, tvb, NULL, NULL);
                } else {
                    B4P(evalAppleGroupList)(pack, gi, NULL, pack->groups[gi].count,
                                            InstArray, ckt, my_ax, my_rhs,
                                            stamp_mode, dc_only, force_aos,
                                            l1_step_ok, l2_gmin_ok, tq, tvd, tvg, tvb, NULL, NULL);
                }
            }
        }
        /* Synchronize before updating pack->last_* so slower threads never observe
         * cur_time/step_valid from the current iter and falsely set l1_step_ok=1! */
        #pragma omp barrier
        #pragma omp single nowait
        {
            if (dc_only) {
                pack->step_valid = 0;
            } else {
                pack->last_time = cur_time; pack->last_gmin = cur_gmin;
                pack->last_ag0 = ag0; pack->last_ag1 = ag1; pack->last_ag2 = ag2; pack->last_ag3 = ag3;
                pack->last_int_mode = int_mode;
                pack->last_s0 = s0; pack->last_s1 = s1; pack->last_s2 = s2; pack->last_s3 = s3;
                pack->step_valid = !(B4P(AvxNeedAosSync) || force_aos);
            }
        }
        return;
    }
#endif

    const int use_sg_pool = (b4a_use_soa12_here() && !dc_only && !(B4P(AvxNeedAosSync) || force_aos) && pack->nSuperGroups > 0 && nGroups > 1);
    B4P(SgTailPool) sg_pool_buf;
    B4P(SgTailPool) *sg_pool = NULL;
    if (use_sg_pool) {
        for (int sg = 0; sg < pack->nSuperGroups; sg++) sg_pool_buf.cnt[sg] = 0;
        sg_pool = &sg_pool_buf;
    }

    const BSIM4AppleLatentState *lat = (const BSIM4AppleLatentState *)head->B4P(AvxLatent);
    if ((stamp_mode == 1 || stamp_mode == 5) && !dc_only && B4_CKT_MR_SUB_ACTIVE(ckt) && lat && lat->cfEpoch == B4_CKT_MR_SUB_EPOCH(ckt)) {
        if (B4P(g_cf_aux).lat_key == lat && B4P(g_cf_aux).cf_act_groups != NULL) {
            const int * restrict act_g = B4P(g_cf_aux).cf_act_groups;
            int n_ag = B4P(g_cf_aux).cf_n_act_groups;
            for (int agi = 0; agi < n_ag; agi++) {
                int gi = act_g[agi];
                int gcnt = lat->cfGrpCnt[gi];
                if (gcnt <= 0) continue;
                B4P(evalAppleGroupList)(pack, gi, lat->cfFastList + lat->cfGrpStart[gi], gcnt,
                                        InstArray, ckt, my_ax, my_rhs,
                                        stamp_mode, dc_only, force_aos,
                                        l1_step_ok, l2_gmin_ok,
                                        pack->eval_q, pack->eval_vds, pack->eval_vgs, pack->eval_vbs,
                                        cancel_risk_out, sg_pool);
            }
        } else {
            for (int gi = 0; gi < nGroups; gi++) {
                int gcnt = lat->cfGrpCnt[gi];
                if (gcnt <= 0) continue;
                B4P(evalAppleGroupList)(pack, gi, lat->cfFastList + lat->cfGrpStart[gi], gcnt,
                                        InstArray, ckt, my_ax, my_rhs,
                                        stamp_mode, dc_only, force_aos,
                                        l1_step_ok, l2_gmin_ok,
                                        pack->eval_q, pack->eval_vds, pack->eval_vgs, pack->eval_vbs,
                                        cancel_risk_out, sg_pool);
            }
        }
    } else if ((stamp_mode == 1 || stamp_mode == 5) && !dc_only && lat && lat->nFrozen > 0) {
        for (int gi = 0; gi < nGroups; gi++) {
            int gcnt = lat->grpActiveCnt[gi];
            if (gcnt <= 0) continue;
            B4P(evalAppleGroupList)(pack, gi, lat->grpActiveList + pack->groups[gi].offset, gcnt,
                                    InstArray, ckt, my_ax, my_rhs,
                                    stamp_mode, dc_only, force_aos,
                                    l1_step_ok, l2_gmin_ok,
                                    pack->eval_q, pack->eval_vds, pack->eval_vgs, pack->eval_vbs,
                                    cancel_risk_out, sg_pool);
        }
    } else if (stamp_mode == 2 && dc_only && pack->orig_order) {
        /* For L1-resident blocks (nElig <= 64), stamp Sparse DCOP/TRANOP in exact InstArray order */
        for (int gi = 0; gi < nGroups; gi++) {
            B4P(evalAppleGroupList)(pack, gi, NULL, pack->groups[gi].count,
                                    InstArray, ckt, my_ax, my_rhs,
                                    3, dc_only, force_aos,
                                    l1_step_ok, l2_gmin_ok,
                                    pack->eval_q, pack->eval_vds, pack->eval_vgs, pack->eval_vbs,
                                    NULL, NULL);
        }
        const int * restrict ord = pack->orig_order;
        int nElig = pack->nElig;
        for (int oi = 0; oi < nElig; oi++) {
            int idx = ord[oi];
            B4P(stampOneDirect)(pack, &pack->checks[idx], &pack->stamps[idx], InstArray, my_ax, my_rhs, 2);
        }
    } else {
        for (int gi = 0; gi < nGroups; gi++) {
            B4P(evalAppleGroupList)(pack, gi, NULL, pack->groups[gi].count,
                                    InstArray, ckt, my_ax, my_rhs,
                                    stamp_mode, dc_only, force_aos,
                                    l1_step_ok, l2_gmin_ok,
                                    pack->eval_q, pack->eval_vds, pack->eval_vgs, pack->eval_vbs,
                                    cancel_risk_out, sg_pool);
        }
    }

    if (sg_pool != NULL) {
        for (int sg = 0; sg < pack->nSuperGroups; sg++) {
            if (sg_pool->cnt[sg] > 0)
                B4P(flushSgPoolBucket)(sg_pool, sg, pack, InstArray, ckt, my_ax, my_rhs, stamp_mode, cancel_risk_out);
        }
    }

    if (dc_only) {
        pack->step_valid = 0;
    } else {
        pack->last_time = cur_time; pack->last_gmin = cur_gmin;
        pack->last_ag0 = ag0; pack->last_ag1 = ag1; pack->last_ag2 = ag2; pack->last_ag3 = ag3;
        pack->last_int_mode = int_mode;
        pack->last_s0 = s0; pack->last_s1 = s1; pack->last_s2 = s2; pack->last_s3 = s3;
        pack->step_valid = !(B4P(AvxNeedAosSync) || force_aos);
    }
}

static inline void
B4P(runApplePack)(
    B4P(model) *head,
    CKTcircuit *ckt,
    double * restrict my_ax,
    double * restrict my_rhs,
    int stamp_mode,
    int dc_only,
    int force_aos)
{
    B4P(runApplePackEx)(head, ckt, my_ax, my_rhs, stamp_mode, dc_only, force_aos, NULL);
}

#ifdef KLU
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
    B4P(runApplePackEx)(head, ckt, my_ax, my_rhs, 5, 0, 0, cancel_risk_out);
    return 0;
}

void
B4P(restampAvxStep0)(GENmodel *inModel, CKTcircuit *ckt, double *my_ax, double *my_rhs)
{
    B4P(model) *head = (B4P(model) *)inModel;
    BSIM4ApplePack *pack = (BSIM4ApplePack *)head->B4P(AvxBlocks);
    if (!pack || pack->nElig <= 0) return;
    B4P(instance) **InstArray = head->B4P(InstanceArray);
    const BSIM4AppleLatentState *lat = (const BSIM4AppleLatentState *)head->B4P(AvxLatent);
    (void)ckt;
    if (lat && lat->nFrozen > 0) {
        int nAct = lat->nActive;
        const int *act = lat->activeList;
        for (int ii = 0; ii < nAct; ii++) {
            int idx = act[ii];
            B4P(stampOneDirect)(pack, &pack->checks[idx], &pack->stamps[idx], InstArray, my_ax, my_rhs, 1);
        }
    } else {
        int nElig = pack->nElig;
        for (int idx = 0; idx < nElig; idx++) {
            B4P(stampOneDirect)(pack, &pack->checks[idx], &pack->stamps[idx], InstArray, my_ax, my_rhs, 1);
        }
    }
}

#if NGSPICE_OPT_BSIM4_LUT
/* Wave B4: Flush up to 12 LUT RHS-only candidates via 6x128b b4a_lut_eval_batch_rhs_only */
__attribute__((noinline))
static void
B4P(flushLutBatchRhsOnly)(
    BSIM4Arm64LutSet *lut,
    const int * restrict lut_idx,
    const double * restrict lut_vds,
    const double * restrict lut_vgs,
    const double * restrict lut_vbs,
    const uint8_t * restrict lut_same,
    int n_lut,
    BSIM4ApplePack * restrict pack,
    B4P(instance) **InstArray,
    CKTcircuit *ckt,
    double * restrict my_rhs,
    int * restrict eval_q,
    double * restrict eval_vds,
    double * restrict eval_vgs,
    double * restrict eval_vbs,
    uint8_t * restrict eval_same,
    int * restrict n_eval_io)
{
    BSIM4AppleCheck * restrict checks = pack->checks;
    BSIM4AppleStamp * restrict stamps = pack->stamps;
    BSIM4AppleL2    * restrict l2s    = pack->l2s;
    const double * restrict rhsOld = ckt->CKTrhsOld;
    const int acc = ckt->CKTstat->STATaccepted;
    const double ag0 = ckt->CKTag[0], ag1 = ckt->CKTag[1], ag2 = ckt->CKTag[2], ag3 = ckt->CKTag[3];
    const int is_gear3 = (ckt->CKTintegrateMethod == GEAR && ckt->CKTorder == 3);
    const int is_gear2 = (ckt->CKTintegrateMethod == GEAR && ckt->CKTorder == 2);
    const int is_trap2 = (ckt->CKTintegrateMethod == TRAPEZOIDAL && ckt->CKTorder == 2);

    int gids[12];
    uint8_t rflags[12], hit_mask[12];
    BSIM4AppleCheck *cpts[12];
    BSIM4AppleStamp *spts[12];
    BSIM4AppleL2    *l2pts[12];
    double out_rd[12], out_rg[12], out_rb[12], out_rs[12];

    for (int l = 0; l < n_lut; l++) {
        int id = lut_idx[l];
        cpts[l]   = &checks[id];
        spts[l]   = &stamps[id];
        l2pts[l]  = &l2s[id];
        gids[l]   = (int)spts[l]->lut_geom_id;
        rflags[l] = spts[l]->lut_rail_flags;
    }

    if (n_lut == 1 || !b4a_use_soa12_here()) {
        for (int l = 0; l < n_lut; l++) {
            hit_mask[l] = (uint8_t)b4a_lut_eval_one_rhs_only(
                lut, gids[l], rflags[l], cpts[l], spts[l], l2pts[l],
                lut_vds[l], lut_vgs[l], lut_vbs[l], ckt->CKTgmin,
                ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2, (int)lut_same[l],
                ckt->CKTstate0, ckt->CKTstate1, ckt->CKTstate2, ckt->CKTstate3,
                &out_rd[l], &out_rg[l], &out_rb[l], &out_rs[l]);
        }
    } else {
        b4a_lut_eval_batch_rhs_only(
            lut, gids, rflags, cpts, spts, l2pts, n_lut,
            lut_vds, lut_vgs, lut_vbs, lut_same, ckt->CKTgmin,
            ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2,
            ckt->CKTstate0, ckt->CKTstate1, ckt->CKTstate2, ckt->CKTstate3,
            out_rd, out_rg, out_rb, out_rs, hit_mask);
    }

    int ne = *n_eval_io;
    for (int l = 0; l < n_lut; l++) {
        if (hit_mask[l]) {
            cpts[l]->last_active_step = acc;
            cpts[l]->stamp_valid = 0;
            spts[l]->f32_used = 0;
            spts[l]->reanchor_cnt = 0;
            spts[l]->reanchor_drift = 0.0f;
            spts[l]->pad_flags |= B4A_PF_HIST_VALID;
            B4P(stampOneRhsOnly)(cpts[l], spts[l], InstArray, rhsOld, my_rhs,
                                 out_rd[l], out_rg[l], out_rb[l], out_rs[l]);
        } else {
            eval_q[ne]    = lut_idx[l];
            eval_vds[ne]  = lut_vds[l];
            eval_vgs[ne]  = lut_vgs[l];
            eval_vbs[ne]  = lut_vbs[l];
            eval_same[ne] = lut_same[l];
            ne++;
        }
    }
    *n_eval_io = ne;
}
#endif /* NGSPICE_OPT_BSIM4_LUT */

/*
 * RHS-Only per-group ARM64 NEON evaluator for Delta-Form Chord iterations (CKTloadRhsOnly):
 * Accumulates exact nodal KCL residual -F_mos(CKTrhsOld) into my_rhs without touching KLUmatrixAx,
 * dispatching L1/L2 cached hits, 6x128b batched 2D Hermite LUT, 24-wide fissioned FP32, and 24-wide fissioned FP64!
 */
__attribute__((noinline, noclone))
static void
B4P(evalAppleGroupListRhsOnly)(
    BSIM4ApplePack * restrict pack,
    int gi,
    const int * restrict idx_list,
    int idx_count,
    B4P(instance) **InstArray,
    CKTcircuit *ckt,
    double * restrict my_rhs,
    int l1_step_ok,
    int l2_gmin_ok,
    int use_f32_grp,
    int * restrict eval_q,
    double * restrict eval_vds,
    double * restrict eval_vgs,
    double * restrict eval_vbs,
    uint8_t * restrict eval_same)
{
    const BSIM4AppleGroup * restrict grp = &pack->groups[gi];
    const BSIM4ApplePParam * restrict pp = &grp->pp;
    BSIM4AppleCheck * restrict checks = pack->checks;
    BSIM4AppleStamp * restrict stamps = pack->stamps;
    BSIM4AppleL2    * restrict l2s    = pack->l2s;
    const BSIM4AppleJct * restrict jcts = pack->jcts;
    const int exp_fast = B4_CKT_EXP_FAST(ckt);
    const int adev_flag = B4_CKT_ADEV_FLAG(ckt);
#if NGSPICE_OPT_BSIM4_LUT
    BSIM4Arm64LutSet *lut = (exp_fast && grp->has_lut)
                          ? (BSIM4Arm64LutSet *)pack->lutSet : NULL;
#endif
#if NGSPICE_OPT_BSIM4_FP32
    const BSIM4Arm64PParamF32 *pp_f32 = (use_f32_grp && grp->has_f32 && pack->f32Groups)
                                      ? &((const BSIM4Arm64PParamF32 *)pack->f32Groups)[gi] : NULL;
    const BSIM4Arm64JctF32 *jcts_f32 = (pp_f32 != NULL) ? (const BSIM4Arm64JctF32 *)pack->f32Jcts : NULL;
#else
    (void)use_f32_grp;
#endif

    const double * restrict rhsOld = ckt->CKTrhsOld;
    double * restrict s0 = ckt->CKTstate0;
    const double * restrict s1 = ckt->CKTstate1;
    const double * restrict s2 = ckt->CKTstate2;
    const double * restrict s3 = ckt->CKTstate3;
    const double cur_gmin = ckt->CKTgmin;
    const double reltol   = ckt->CKTreltol;
    const double abstol   = ckt->CKTabstol;
    const double ag0 = ckt->CKTag[0];
    const double ag1 = ckt->CKTag[1];
    const double ag2 = ckt->CKTag[2];
    const double ag3 = ckt->CKTag[3];
    const int is_pred  = ((ckt->CKTmode & MODEINITPRED) != 0);
    const int is_gear3 = (ckt->CKTintegrateMethod == GEAR && ckt->CKTorder == 3);
    const int is_gear2 = (ckt->CKTintegrateMethod == GEAR && ckt->CKTorder == 2);
    const int is_trap2 = (ckt->CKTintegrateMethod == TRAPEZOIDAL && ckt->CKTorder == 2);
    const double vtol  = B4P(avxBypassTol)(ckt);
    const double ro_dv_cap_dig = (exp_fast && reltol <= 2.0e-3) ? 2.0e-3 : 1.0e-3;
    const double ro_dv_cap_ana = 1.0e-3;
    const double xfact = is_pred ? (ckt->CKTdelta / ckt->CKTdeltaOld[1]) : 0.0;
    const double one_p_xf = 1.0 + xfact;
    const int acc = ckt->CKTstat->STATaccepted;
    const int is_msd_med = (exp_fast != 0 && adev_flag != 0 && ckt->CKTmaxEqNum >= 700);
    const int exp_fast_mode = exp_fast
                            ? (((ckt->CKTmaxEqNum >= 1150 || is_msd_med) && pack->nElig < 8192) ? 2 : 1)
                            : 0;

    int start = grp->offset;
    int n_iter = idx_list ? idx_count : grp->count;
    int n_eval = 0;
    int noncon_add = 0;
#if NGSPICE_OPT_BSIM4_LUT
    int lut_idx[12];
    double lut_vds[12], lut_vgs[12], lut_vbs[12];
    uint8_t lut_same[12];
    int n_lut = 0;
#endif

    for (int ii = 0; ii < n_iter; ii++) {
        int i = idx_list ? idx_list[ii] : (start + ii);
        BSIM4AppleCheck * restrict c  = &checks[i];
        BSIM4AppleStamp * restrict sp = &stamps[i];
        BSIM4AppleL2    * restrict l2 = &l2s[i];
        int same_step = (!is_pred && l1_step_ok && (c->stamp_valid || (sp->pad_flags & B4A_PF_HIST_VALID)));
#if NGSPICE_OPT_BSIM4_FP32
        int f32_reject = (!pp_f32 && sp->f32_used);
#else
        int f32_reject = 0;
#endif
        double dv_cap = sp->is_digital ? ro_dv_cap_dig : ro_dv_cap_ana;
        if (vtol >= 0.0 && dv_cap < vtol) dv_cap = vtol;

        double vds, vgs, vbs, s0_vds, s0_vgs, s0_vbs, s0_vbd;
        if (!is_pred) {
            double vs = rhsOld[c->sNodePrime];
            double t  = c->type;
            vds = (rhsOld[c->dNodePrime] - vs) * t;
            vgs = (rhsOld[c->gNodePrime] - vs) * t;
            vbs = (rhsOld[c->bNodePrime] - vs) * t;

            if (same_step && l2_gmin_ok && !f32_reject && vtol >= 0.0) {
                if (c->phys_valid) {
                    int ez_step = 0, ez_base = 0;
                    if (B4P(instRhsCacheMatch)(c, l2, vds, vgs, vbs, dv_cap, ag0, reltol, abstol, &ez_step, &ez_base)) {
                        double rd, rg_pos, rb, rs;
                        bsim4_apple_cached_rhs_one(c, l2, sp, vds, vgs, vbs, 1, !ez_base,
                                                   ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2,
                                                   s0, s1, s2, s3, &rd, &rg_pos, &rb, &rs);
                        if (!ez_step) c->last_active_step = acc;
                        B4P(stampOneRhsOnly)(c, sp, InstArray, rhsOld, my_rhs, rd, rg_pos, rb, rs);
                        continue;
                    }
                } else if (fabs(vds - l2->a_vds) <= 1.0e-13 &&
                           fabs(vgs - l2->a_vgs) <= 1.0e-13 &&
                           fabs(vbs - l2->a_vbs) <= 1.0e-13) {
                    double mtype = l2->mtype;
                    double id_leave = (l2->a_vds >= 0.0) ? l2->base_Idtot : -l2->base_Idtot;
                    double rg_pos = l2->base_cqg * mtype;
                    double rd = -(id_leave + l2->base_cqd) * mtype;
                    double rb = -(l2->base_Ibtot + l2->base_cqb) * mtype;
                    double rs = rg_pos - (rd + rb);
                    B4P(stampOneRhsOnly)(c, sp, InstArray, rhsOld, my_rhs, rd, rg_pos, rb, rs);
                    continue;
                }
            }

            int st = c->stateBase;
            s0_vbd = s0[st + 0];
            s0_vbs = s0[st + 1];
            s0_vgs = s0[st + 2];
            s0_vds = s0[st + 3];
        } else {
            int st = c->stateBase;
            double s1_vds = s1[st + 3], s1_vgs = s1[st + 2], s1_vbs = s1[st + 1];
            double s1_vbd = s1_vbs - s1_vds;
            s0[st + 3] = s0_vds = s1_vds;
            s0[st + 2] = s0_vgs = s1_vgs;
            s0[st + 1] = s0_vbs = s1_vbs;
            s0[st + 0] = s0_vbd = s1_vbd;
            if (B4_CKT_TA_PRED_ACTIVE(ckt)) {
                double vs = rhsOld[c->sNodePrime];
                double t  = c->type;
                vds = (rhsOld[c->dNodePrime] - vs) * t;
                vgs = (rhsOld[c->gNodePrime] - vs) * t;
                vbs = (rhsOld[c->bNodePrime] - vs) * t;
            } else
            {
                vds = one_p_xf * s1_vds - xfact * s2[st + 3];
                vgs = one_p_xf * s1_vgs - xfact * s2[st + 2];
                vbs = one_p_xf * s1_vbs - xfact * s2[st + 1];
            }
        }

        /* Voltage limiting: fetlim + limvds + pnjlim */
        double vgdo = s0_vgs - s0_vds;
        double vbd  = vbs - vds;
        double vgd  = vgs - vds;
        double von  = sp->von;
        if (s0_vds >= 0.0) {
            vgs = b4a_fetlim_scalar(vgs, s0_vgs, von);
            vds = vgs - vgd;
            vds = b4a_limvds_scalar(vds, s0_vds);
        } else {
            vgd = b4a_fetlim_scalar(vgd, vgdo, von);
            vds = vgs - vgd;
            vds = -b4a_limvds_scalar(-vds, -s0_vds);
            vgs = vgd + vds;
        }
        int icheck = 0;
        if (vds >= 0.0) {
            vbs = b4a_pnjlim_scalar(vbs, s0_vbs, CONSTvt0, sp->vcrit, &icheck);
        } else {
            vbd = b4a_pnjlim_scalar(vbd, s0_vbd, CONSTvt0, sp->vcrit, &icheck);
            vbs = vbd + vds;
        }
        if (icheck) noncon_add++;

        /* Cross-step L2 cached RHS-only hit */
        if (!icheck && l2_gmin_ok && c->phys_valid && !f32_reject && vtol >= 0.0) {
            int ez_step = 0, ez_base = 0;
            int hit_l2 = same_step
                       ? B4P(instRhsCacheMatch)(c, l2, vds, vgs, vbs, dv_cap, ag0, reltol, abstol, &ez_step, &ez_base)
                       : (exp_fast
                          ? (B4P(instCacheMatch)(c, sp, l2, vds, vgs, vbs, vtol, reltol, abstol, ag0, exp_fast_mode, &ez_step, &ez_base) ||
                             B4P(instRhsCacheMatch)(c, l2, vds, vgs, vbs, dv_cap, ag0, reltol, abstol, &ez_step, &ez_base))
                          : B4P(instRhsCacheMatch)(c, l2, vds, vgs, vbs, dv_cap, ag0, reltol, abstol, &ez_step, &ez_base));
            if (hit_l2) {
                double rd, rg_pos, rb, rs;
                bsim4_apple_cached_rhs_one(c, l2, sp, vds, vgs, vbs, same_step, !ez_base,
                                           ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2,
                                           s0, s1, s2, s3, &rd, &rg_pos, &rb, &rs);
                if (!ez_step) c->last_active_step = acc;
                if (!same_step) {
                    c->stamp_valid = 0;
                    sp->pad_flags |= B4A_PF_HIST_VALID;
                }
                B4P(stampOneRhsOnly)(c, sp, InstArray, rhsOld, my_rhs, rd, rg_pos, rb, rs);
                continue;
            }
        }

#if NGSPICE_OPT_BSIM4_LUT
        /* 2D Bicubic Hermite Digital LUT RHS-only fast path (batched 6x128b over chunks of 12) */
        if (lut && sp->lut_geom_id >= 0 && (sp->lut_rail_flags & 3u)) {
            lut_idx[n_lut]  = i;
            lut_vds[n_lut]  = vds;
            lut_vgs[n_lut]  = vgs;
            lut_vbs[n_lut]  = vbs;
            lut_same[n_lut] = (uint8_t)same_step;
            if (++n_lut == 12) {
                B4P(flushLutBatchRhsOnly)(lut, lut_idx, lut_vds, lut_vgs, lut_vbs, lut_same, n_lut,
                                          pack, InstArray, ckt, my_rhs,
                                          eval_q, eval_vds, eval_vgs, eval_vbs, eval_same, &n_eval);
                n_lut = 0;
            }
            continue;
        }
#endif

        eval_q[n_eval]    = i;
        eval_vds[n_eval]  = vds;
        eval_vgs[n_eval]  = vgs;
        eval_vbs[n_eval]  = vbs;
        eval_same[n_eval] = (uint8_t)same_step;
        n_eval++;
    }

#if NGSPICE_OPT_BSIM4_LUT
    if (n_lut > 0) {
        B4P(flushLutBatchRhsOnly)(lut, lut_idx, lut_vds, lut_vgs, lut_vbs, lut_same, n_lut,
                                  pack, InstArray, ckt, my_rhs,
                                  eval_q, eval_vds, eval_vgs, eval_vbs, eval_same, &n_eval);
        n_lut = 0;
    }
#endif

    if (noncon_add) {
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

    const int use_soa12 = b4a_use_soa12_here();
#if NGSPICE_OPT_BSIM4_FP32
    if (pp_f32 != NULL && jcts_f32 != NULL) {
        const int f32_max = use_soa12 ? 24 : 4;
        for (int q = 0; q < n_eval; ) {
            int rem = n_eval - q;
            int nact = (rem > f32_max) ? f32_max : rem;

            const BSIM4Arm64JctF32 *jfpts[24];
            BSIM4AppleCheck *cpts[24];
            BSIM4AppleStamp *spts[24];
            BSIM4AppleL2    *l2pts[24];
            double bvds[24], bvgs[24], bvbs[24];
            double out_rd[24], out_rg[24], out_rb[24], out_rs[24];
            uint32_t same_mask = 0;

            int npad = (nact + 3) & ~3;
            for (int l = 0; l < nact; l++) {
                int ql = q + l;
                int idx = eval_q[ql];
                jfpts[l] = &jcts_f32[idx];
                cpts[l]  = &checks[idx];
                spts[l]  = &stamps[idx];
                l2pts[l] = &l2s[idx];
                bvds[l]  = eval_vds[ql];
                bvgs[l]  = eval_vgs[ql];
                bvbs[l]  = eval_vbs[ql];
                if (eval_same[ql])
                    same_mask |= (1u << l);
            }
            for (int l = nact; l < npad; l++) {
                jfpts[l] = jfpts[nact - 1];
                cpts[l]  = cpts[nact - 1];
                spts[l]  = spts[nact - 1];
                l2pts[l] = l2pts[nact - 1];
                bvds[l]  = bvds[nact - 1];
                bvgs[l]  = bvgs[nact - 1];
                bvbs[l]  = bvbs[nact - 1];
            }

            if (nact <= 4) {
                bsim4_arm64_eval_batch_f32_rhs_only(
                    pp_f32, pp, jfpts, cpts, spts, l2pts, nact,
                    bvds, bvgs, bvbs, cur_gmin,
                    ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2, same_mask,
                    s0, s1, s2, s3, out_rd, out_rg, out_rb, out_rs);
            } else {
                bsim4_arm64_eval_batch24_f32_rhs_only(
                    pp_f32, pp, jfpts, cpts, spts, l2pts, nact,
                    bvds, bvgs, bvbs, cur_gmin,
                    ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2, same_mask,
                    s0, s1, s2, s3, out_rd, out_rg, out_rb, out_rs);
            }
            for (int l = 0; l < nact; l++) {
                cpts[l]->last_active_step = acc;
                cpts[l]->stamp_valid = 0;
                spts[l]->f32_used = 1;
                spts[l]->pad_flags |= B4A_PF_HIST_VALID;
                B4P(stampOneRhsOnly)(cpts[l], spts[l], InstArray, rhsOld, my_rhs,
                                     out_rd[l], out_rg[l], out_rb[l], out_rs[l]);
            }
            q += nact;
        }
    } else
#endif /* NGSPICE_OPT_BSIM4_FP32 */
    {
        const int f64_max = use_soa12 ? B4S_MAX_W : B4A_W;
        for (int q = 0; q < n_eval; ) {
            int rem = n_eval - q;
            int nact = (rem > f64_max) ? f64_max : rem;

            const BSIM4AppleJct *jpts[B4S_MAX_W];
            BSIM4AppleCheck *cpts[B4S_MAX_W];
            BSIM4AppleStamp *spts[B4S_MAX_W];
            BSIM4AppleL2    *l2pts[B4S_MAX_W];
            double bvds[B4S_MAX_W], bvgs[B4S_MAX_W], bvbs[B4S_MAX_W];
            double out_rd[B4S_MAX_W], out_rg[B4S_MAX_W], out_rb[B4S_MAX_W], out_rs[B4S_MAX_W];
            uint32_t same_mask = 0;

            int npad = use_soa12 ? ((nact + 1) & ~1) : B4A_W;
            for (int l = 0; l < nact; l++) {
                int ql = q + l;
                int idx = eval_q[ql];
                jpts[l]  = &jcts[idx];
                cpts[l]  = &checks[idx];
                spts[l]  = &stamps[idx];
                l2pts[l] = &l2s[idx];
                bvds[l]  = eval_vds[ql];
                bvgs[l]  = eval_vgs[ql];
                bvbs[l]  = eval_vbs[ql];
                if (eval_same[ql])
                    same_mask |= (1u << l);
            }
            for (int l = nact; l < npad; l++) {
                jpts[l]  = jpts[nact - 1];
                cpts[l]  = cpts[nact - 1];
                spts[l]  = spts[nact - 1];
                l2pts[l] = l2pts[nact - 1];
                bvds[l]  = bvds[nact - 1];
                bvgs[l]  = bvgs[nact - 1];
                bvbs[l]  = bvbs[nact - 1];
            }

#if ARCH_HAS_6X128_PIPES
            if (use_soa12 && nact > 1) {
                bsim4_soa12_eval_batch_rhs_only(
                    pp, jpts, cpts, spts, l2pts, nact,
                    bvds, bvgs, bvbs, cur_gmin,
                    ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2, same_mask,
                    s0, s1, s2, s3, out_rd, out_rg, out_rb, out_rs);
            } else
#endif
            {
                bsim4_apple_eval_batch_rhs_only(
                    pp, jpts, cpts, spts, l2pts, nact,
                    bvds, bvgs, bvbs, cur_gmin,
                    ag0, ag1, ag2, ag3, is_gear3, is_gear2, is_trap2, same_mask,
                    s0, s1, s2, s3, out_rd, out_rg, out_rb, out_rs);
            }
            for (int l = 0; l < nact; l++) {
                cpts[l]->last_active_step = acc;
                cpts[l]->phys_valid = 0;
                cpts[l]->stamp_valid = 0;
                spts[l]->f32_used = 0;
                spts[l]->pad_flags |= B4A_PF_HIST_VALID;
                B4P(stampOneRhsOnly)(cpts[l], spts[l], InstArray, rhsOld, my_rhs,
                                     out_rd[l], out_rg[l], out_rb[l], out_rs[l]);
            }
            q += nact;
        }
    }
}

static int
B4P(runApplePackRhsOnly)(
    B4P(model) *head,
    CKTcircuit *ckt,
    double * restrict my_rhs)
{
    BSIM4ApplePack *pack = (BSIM4ApplePack *)head->B4P(AvxBlocks);
    if (!pack || pack->nElig <= 0) return 0;
    B4P(instance) **InstArray = head->B4P(InstanceArray);
    int nGroups = pack->nGroups;

    static _Thread_local int ro_cfg_init = 0;
    static _Thread_local int ro_f32_allow = 1;
    static _Thread_local int ro_f32_max_it_ov = 0;
    static _Thread_local int ro_f32_dig_only = 1;
    if (!ro_cfg_init) {
        if (b4_env_fp32_disabled())
            ro_f32_allow = 0;
        const char *ef = getenv("NGSPICE_SC_FP32_ITERS");
        ro_f32_max_it_ov = (ef && *ef) ? atoi(ef) : 0;
        const char *ea = getenv("NGSPICE_FP32_ALLOW_ANA");
        if (ea && ea[0] == '1')
            ro_f32_dig_only = 0;
        ro_cfg_init = 1;
    }

    const double cur_time = ckt->CKTtime;
    const double cur_gmin = ckt->CKTgmin;
    const double ag0 = ckt->CKTag[0];
    const double ag1 = ckt->CKTag[1];
    const double ag2 = ckt->CKTag[2];
    const double ag3 = ckt->CKTag[3];
    const int is_pred  = ((ckt->CKTmode & MODEINITPRED) != 0);
    const int is_gear3 = (ckt->CKTintegrateMethod == GEAR && ckt->CKTorder == 3);
    const int is_gear2 = (ckt->CKTintegrateMethod == GEAR && ckt->CKTorder == 2);
    const int is_trap2 = (ckt->CKTintegrateMethod == TRAPEZOIDAL && ckt->CKTorder == 2);
    const int int_mode = is_gear3 ? 3 : (is_gear2 ? 2 : (is_trap2 ? 1 : 0));
    const double *s0 = ckt->CKTstate0, *s1 = ckt->CKTstate1, *s2 = ckt->CKTstate2;
    const double *s3 = ckt->CKTstate3;

    int l2_gmin_ok = (pack->step_valid && pack->last_gmin == cur_gmin);
    int l1_step_ok = (l2_gmin_ok &&
                      pack->last_time == cur_time &&
                      pack->last_ag0 == ag0 && pack->last_ag1 == ag1 && pack->last_ag2 == ag2 &&
                      (!is_gear3 || pack->last_ag3 == ag3) &&
                      pack->last_int_mode == int_mode &&
                      pack->last_s0 == s0 && pack->last_s1 == s1 && pack->last_s2 == s2 &&
                      (!is_gear3 || pack->last_s3 == s3));

    static _Thread_local const BSIM4ApplePack *s_ro_pack = NULL;
    static _Thread_local double s_ro_time = -1.0;
    static _Thread_local double s_ro_ag0  = -1.0;
    static _Thread_local long   s_ro_acc  = -1;
    static _Thread_local int    s_ro_iter = 0;
    {
        long acc = ckt->CKTstat ? ckt->CKTstat->STATaccepted : 0;
        if (is_pred || s_ro_pack != pack || s_ro_time != cur_time || s_ro_ag0 != ag0 || s_ro_acc != acc) {
            s_ro_pack = pack;
            s_ro_time = cur_time;
            s_ro_ag0  = ag0;
            s_ro_acc  = acc;
            s_ro_iter = 0;
        } else {
            s_ro_iter++;
        }
    }

    const int exp_fast = B4_CKT_EXP_FAST(ckt);
    const int adev_flag = B4_CKT_ADEV_FLAG(ckt);
    const int is_msd_med = (exp_fast != 0 && adev_flag != 0 && ckt->CKTmaxEqNum >= 700);
    const int is_sc_coarse = (exp_fast != 0 && !(ckt->CKTmode & MODEUIC) &&
                              ckt->CKTmaxStep >= 5.0e-9 && ckt->CKTmaxStep <= 50.0e-9 &&
                              ckt->CKTreltol <= 3.0e-3);
    const int eff_f32_it = (ro_f32_max_it_ov > 0) ? ro_f32_max_it_ov : (is_sc_coarse ? 12 : 4);
#if NGSPICE_OPT_BSIM4_FP32
    const int use_f32 = (exp_fast != 0 && (ckt->CKTmaxEqNum >= 1150 || is_msd_med) &&
                         pack->nElig >= 128 && pack->hasF32 && ro_f32_allow &&
                         s_ro_iter < eff_f32_it && ag0 <= 1.5e12);
#else
    const int use_f32 = 0;
    (void)eff_f32_it;
#endif

#ifdef USE_OMP
    if (omp_in_parallel()) {
        ngspice_heal_thread_affinity();
        int tq[B4A_MAX_GROUP_CHUNK + 4];
        double tvd[B4A_MAX_GROUP_CHUNK + 4];
        double tvg[B4A_MAX_GROUP_CHUNK + 4];
        double tvb[B4A_MAX_GROUP_CHUNK + 4];
        uint8_t tsame[B4A_MAX_GROUP_CHUNK + 4];
        const BSIM4AppleLatentState *lat_p = (const BSIM4AppleLatentState *)head->B4P(AvxLatent);
        int use_cf_p = (B4_CKT_MR_SUB_ACTIVE(ckt) && lat_p &&
                        lat_p->cfEpoch == B4_CKT_MR_SUB_EPOCH(ckt));
        int use_lat_p = (!use_cf_p && lat_p && lat_p->nFrozen > 0);
        if (use_cf_p && B4P(g_cf_aux).lat_key == lat_p && B4P(g_cf_aux).cf_act_groups != NULL) {
            const int * restrict act_g = B4P(g_cf_aux).cf_act_groups;
            int n_ag = B4P(g_cf_aux).cf_n_act_groups;
            #pragma omp for schedule(guided, 1) nowait
            for (int agi = 0; agi < n_ag; agi++) {
                int gi = act_g[agi];
                int gcnt = lat_p->cfGrpCnt[gi];
                if (gcnt <= 0) continue;
                int g_f32 = (use_f32 && (!ro_f32_dig_only || pack->groups[gi].is_digital));
                B4P(evalAppleGroupListRhsOnly)(pack, gi, lat_p->cfFastList + lat_p->cfGrpStart[gi], gcnt,
                                               InstArray, ckt, my_rhs, l1_step_ok, l2_gmin_ok, g_f32,
                                               tq, tvd, tvg, tvb, tsame);
            }
        } else {
            #pragma omp for schedule(guided, 1) nowait
            for (int gi = 0; gi < nGroups; gi++) {
                int g_f32 = (use_f32 && (!ro_f32_dig_only || pack->groups[gi].is_digital));
                if (use_cf_p) {
                    int gcnt = lat_p->cfGrpCnt[gi];
                    if (gcnt <= 0) continue;
                    B4P(evalAppleGroupListRhsOnly)(pack, gi, lat_p->cfFastList + lat_p->cfGrpStart[gi], gcnt,
                                                   InstArray, ckt, my_rhs, l1_step_ok, l2_gmin_ok, g_f32,
                                                   tq, tvd, tvg, tvb, tsame);
                } else if (use_lat_p) {
                    int gcnt = lat_p->grpActiveCnt[gi];
                    if (gcnt <= 0) continue;
                    B4P(evalAppleGroupListRhsOnly)(pack, gi, lat_p->grpActiveList + pack->groups[gi].offset, gcnt,
                                                   InstArray, ckt, my_rhs, l1_step_ok, l2_gmin_ok, g_f32,
                                                   tq, tvd, tvg, tvb, tsame);
                } else {
                    B4P(evalAppleGroupListRhsOnly)(pack, gi, NULL, pack->groups[gi].count,
                                                   InstArray, ckt, my_rhs, l1_step_ok, l2_gmin_ok, g_f32,
                                                   tq, tvd, tvg, tvb, tsame);
                }
            }
        }
        /* Synchronize before updating pack->last_* so slower threads never observe
         * cur_time/step_valid from the current iter and falsely set l1_step_ok=1! */
        #pragma omp barrier
        #pragma omp single nowait
        {
            pack->last_time = cur_time; pack->last_gmin = cur_gmin;
            pack->last_ag0 = ag0; pack->last_ag1 = ag1; pack->last_ag2 = ag2; pack->last_ag3 = ag3;
            pack->last_int_mode = int_mode;
            pack->last_s0 = s0; pack->last_s1 = s1; pack->last_s2 = s2; pack->last_s3 = s3;
            pack->step_valid = 1;
        }
        return 0;
    }
#endif

    uint8_t tsame[B4A_MAX_GROUP_CHUNK + 4];
    const BSIM4AppleLatentState *lat = (const BSIM4AppleLatentState *)head->B4P(AvxLatent);
    if (B4_CKT_MR_SUB_ACTIVE(ckt) && lat && lat->cfEpoch == B4_CKT_MR_SUB_EPOCH(ckt)) {
        if (B4P(g_cf_aux).lat_key == lat && B4P(g_cf_aux).cf_act_groups != NULL) {
            const int * restrict act_g = B4P(g_cf_aux).cf_act_groups;
            int n_ag = B4P(g_cf_aux).cf_n_act_groups;
            for (int agi = 0; agi < n_ag; agi++) {
                int gi = act_g[agi];
                int gcnt = lat->cfGrpCnt[gi];
                if (gcnt <= 0) continue;
                int g_f32 = (use_f32 && (!ro_f32_dig_only || pack->groups[gi].is_digital));
                B4P(evalAppleGroupListRhsOnly)(pack, gi, lat->cfFastList + lat->cfGrpStart[gi], gcnt,
                                               InstArray, ckt, my_rhs, l1_step_ok, l2_gmin_ok, g_f32,
                                               pack->eval_q, pack->eval_vds, pack->eval_vgs, pack->eval_vbs, tsame);
            }
        } else {
            for (int gi = 0; gi < nGroups; gi++) {
                int gcnt = lat->cfGrpCnt[gi];
                if (gcnt <= 0) continue;
                int g_f32 = (use_f32 && (!ro_f32_dig_only || pack->groups[gi].is_digital));
                B4P(evalAppleGroupListRhsOnly)(pack, gi, lat->cfFastList + lat->cfGrpStart[gi], gcnt,
                                               InstArray, ckt, my_rhs, l1_step_ok, l2_gmin_ok, g_f32,
                                               pack->eval_q, pack->eval_vds, pack->eval_vgs, pack->eval_vbs, tsame);
            }
        }
    } else if (lat && lat->nFrozen > 0) {
        for (int gi = 0; gi < nGroups; gi++) {
            int gcnt = lat->grpActiveCnt[gi];
            if (gcnt <= 0) continue;
            int g_f32 = (use_f32 && (!ro_f32_dig_only || pack->groups[gi].is_digital));
            B4P(evalAppleGroupListRhsOnly)(pack, gi, lat->grpActiveList + pack->groups[gi].offset, gcnt,
                                           InstArray, ckt, my_rhs, l1_step_ok, l2_gmin_ok, g_f32,
                                           pack->eval_q, pack->eval_vds, pack->eval_vgs, pack->eval_vbs, tsame);
        }
    } else {
        for (int gi = 0; gi < nGroups; gi++) {
            int g_f32 = (use_f32 && (!ro_f32_dig_only || pack->groups[gi].is_digital));
            B4P(evalAppleGroupListRhsOnly)(pack, gi, NULL, pack->groups[gi].count,
                                           InstArray, ckt, my_rhs, l1_step_ok, l2_gmin_ok, g_f32,
                                           pack->eval_q, pack->eval_vds, pack->eval_vgs, pack->eval_vbs, tsame);
        }
    }

    pack->last_time = cur_time; pack->last_gmin = cur_gmin;
    pack->last_ag0 = ag0; pack->last_ag1 = ag1; pack->last_ag2 = ag2; pack->last_ag3 = ag3;
    pack->last_int_mode = int_mode;
    pack->last_s0 = s0; pack->last_s1 = s1; pack->last_s2 = s2; pack->last_s3 = s3;
    pack->step_valid = 1;
    return 0;
}
#endif /* KLU */

/*
 * Fast convergence test over 128B BSIM4AppleCheck (zero AoS chase!).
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
    BSIM4ApplePack *pack = (BSIM4ApplePack *)head->B4P(AvxBlocks);
    if (!pack) return -1;

    const BSIM4AppleCheck * restrict checks = pack->checks;
    int nElig = pack->nElig;
    const double * restrict rhsOld = ckt->CKTrhsOld;
    const double reltol = ckt->CKTreltol;
    const double abstol = ckt->CKTabstol;

    const BSIM4AppleLatentState *lat = (const BSIM4AppleLatentState *)head->B4P(AvxLatent);
    const int *act_list = NULL;
    int n_iter = nElig;
    if (B4_CKT_MR_SUB_ACTIVE(ckt) && lat && lat->cfEpoch == B4_CKT_MR_SUB_EPOCH(ckt)) {
        act_list = lat->cfFastList;
        n_iter = lat->cfNFast;
    } else if (lat && lat->nFrozen > 0) {
        act_list = lat->activeList;
        n_iter = lat->nActive;
    }

#ifdef USE_OMP
    if (n_iter >= 4096) {
        int max_t = omp_get_max_threads();
        int cap = (n_iter < 65536) ? 8 : ((n_iter < 262144) ? 16 : 32);
        int eff = (max_t < cap) ? max_t : cap;
        eff = ngspice_topo_clamp_load_threads(eff, ckt->CKTmaxEqNum);
        if (eff > 1) {
            int noncon = 0;
            #pragma omp parallel num_threads(eff)
            {
                ngspice_heal_thread_affinity();
                #pragma omp for schedule(guided, 256)
                for (int ii = 0; ii < n_iter; ii++) {
                    if (__atomic_load_n(&noncon, __ATOMIC_RELAXED))
                        continue;
                    int i = act_list ? act_list[ii] : ii;
                    const BSIM4AppleCheck * restrict c = &checks[i];
                    double vs = rhsOld[c->sNodePrime];
                    double t  = c->type;
                    double delvds = (rhsOld[c->dNodePrime] - vs) * t - c->last_vds;
                    double delvgs = (rhsOld[c->gNodePrime] - vs) * t - c->last_vgs;
                    double delvbs = (rhsOld[c->bNodePrime] - vs) * t - c->last_vbs;

                    double cd_diff = c->cd_g * delvgs + c->cd_d * delvds + c->cd_b * delvbs;
                    double cdhat = c->Idtot + cd_diff;
                    double m0 = fabs(cdhat), m1 = fabs(c->Idtot);
                    double tol0 = reltol * ((m0 > m1) ? m0 : m1) + abstol;
                    if (fabs(cd_diff) >= tol0) {
                        __atomic_store_n(&noncon, 1, __ATOMIC_RELAXED);
                        continue;
                    }

                    double cb_diff = c->cb_g * delvgs + c->cb_d * delvds + c->cb_b * delvbs;
                    double cbhat = c->Ibtot + cb_diff;
                    double m2 = fabs(cbhat), m3 = fabs(c->Ibtot);
                    double tol6 = reltol * ((m2 > m3) ? m2 : m3) + abstol;
                    if (fabs(cb_diff) > tol6)
                        __atomic_store_n(&noncon, 1, __ATOMIC_RELAXED);
                }
            }
            return noncon;
        }
    }
#endif

    for (int ii = 0; ii < n_iter; ii++) {
        int i = act_list ? act_list[ii] : ii;
        const BSIM4AppleCheck * restrict c = &checks[i];
        double vs = rhsOld[c->sNodePrime];
        double t  = c->type;
        double delvds = (rhsOld[c->dNodePrime] - vs) * t - c->last_vds;
        double delvgs = (rhsOld[c->gNodePrime] - vs) * t - c->last_vgs;
        double delvbs = (rhsOld[c->bNodePrime] - vs) * t - c->last_vbs;

        double cd_diff = c->cd_g * delvgs + c->cd_d * delvds + c->cd_b * delvbs;
        double cdhat = c->Idtot + cd_diff;
        double m0 = fabs(cdhat), m1 = fabs(c->Idtot);
        double tol0 = reltol * ((m0 > m1) ? m0 : m1) + abstol;
        if (fabs(cd_diff) >= tol0)
            return 1;

        double cb_diff = c->cb_g * delvgs + c->cb_d * delvds + c->cb_b * delvbs;
        double cbhat = c->Ibtot + cb_diff;
        double m2 = fabs(cbhat), m3 = fabs(c->Ibtot);
        double tol6 = reltol * ((m2 > m3) ? m2 : m3) + abstol;
        if (fabs(cb_diff) > tol6)
            return 1;
    }
    return 0;
}

/*
 * 2-wide NEON truncation error over BSIM4AppleCheck (zero AoS chase, zero Q-spills!).
 * Scalar params are passed in a compact L1D struct and reloaded on demand (free on X925)
 * instead of pinning 11 Q-regs across cbrt/sqrt calls (eliminates 221 Q-spills!).
 */
typedef struct {
    double abstol, reltol, relInvD, chgtol, trtol, tfac;
    double w0, w1, w2, w3, w4;
} B4P(TerrParams);

static inline float64x2_t b4a_t2_pair(double a, double b) { float64x2_t r = { a, b }; return r; }

__attribute__((noinline))
static double
B4P(terrPairNeon)(
    int st0, int st1, int nact,
    const double * restrict s0, const double * restrict s1,
    const double * restrict s2, const double * restrict s3,
    const double * restrict s4,
    int ord,
    const B4P(TerrParams) * restrict tp,
    double cur)
{
    static const int qoffs[3] = { 11, 13, 15 };
    if (ord == 3) {
        double cur_cu = (cur < 1.0e100) ? (cur * cur * cur) : 1.0e300;
        for (int c = 0; c < 3; c++) {
            int i0 = st0 + qoffs[c];
            int i1 = (nact > 1) ? (st1 + qoffs[c]) : i0;
            float64x2_t q0 = b4a_t2_pair(s0[i0], s0[i1]);
            float64x2_t q1 = b4a_t2_pair(s1[i0], s1[i1]);
            float64x2_t q2 = b4a_t2_pair(s2[i0], s2[i1]);
            float64x2_t q3 = b4a_t2_pair(s3[i0], s3[i1]);
            float64x2_t q4 = b4a_t2_pair(s4[i0], s4[i1]);
            float64x2_t c0 = vabsq_f64(b4a_t2_pair(s0[i0 + 1], s0[i1 + 1]));
            float64x2_t c1 = vabsq_f64(b4a_t2_pair(s1[i0 + 1], s1[i1 + 1]));
            float64x2_t v_abstol = vdupq_n_f64(tp->abstol);
            float64x2_t volttol = vfmaq_f64(v_abstol, vdupq_n_f64(tp->reltol), vmaxnmq_f64(c0, c1));
            float64x2_t qmax = vmaxnmq_f64(vabsq_f64(q0), vabsq_f64(q1));
            float64x2_t chargetol = vmulq_f64(vdupq_n_f64(tp->relInvD), vmaxnmq_f64(qmax, vdupq_n_f64(tp->chgtol)));
            float64x2_t tol = vmaxnmq_f64(volttol, chargetol);
            float64x2_t d0 = vfmaq_f64(
                vfmaq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(vdupq_n_f64(tp->w0), q0), vdupq_n_f64(tp->w1), q1), vdupq_n_f64(tp->w2), q2), vdupq_n_f64(tp->w3), q3),
                vdupq_n_f64(tp->w4), q4);
            float64x2_t den = vmaxnmq_f64(v_abstol, vmulq_f64(vdupq_n_f64(tp->tfac), vabsq_f64(d0)));
            float64x2_t num = vmulq_f64(vdupq_n_f64(tp->trtol), tol);
            if (__builtin_expect(cur >= 1.0e100 || vmaxvq_u32(vreinterpretq_u32_u64(vcltq_f64(num, vmulq_f64(vdupq_n_f64(cur_cu), den)))) != 0, 0)) {
                float64x2_t ratio = vdivq_f64(num, den);
                double r0 = vgetq_lane_f64(ratio, 0);
                if (r0 < cur_cu) { cur = cbrt(r0); cur_cu = r0; }
                if (nact > 1) {
                    double r1 = vgetq_lane_f64(ratio, 1);
                    if (r1 < cur_cu) { cur = cbrt(r1); cur_cu = r1; }
                }
            }
        }
    } else if (ord == 2) {
        double cur_sq = (cur < 1.0e150) ? (cur * cur) : 1.0e300;
        for (int c = 0; c < 3; c++) {
            int i0 = st0 + qoffs[c];
            int i1 = (nact > 1) ? (st1 + qoffs[c]) : i0;
            float64x2_t q0 = b4a_t2_pair(s0[i0], s0[i1]);
            float64x2_t q1 = b4a_t2_pair(s1[i0], s1[i1]);
            float64x2_t q2 = b4a_t2_pair(s2[i0], s2[i1]);
            float64x2_t q3 = b4a_t2_pair(s3[i0], s3[i1]);
            float64x2_t c0 = vabsq_f64(b4a_t2_pair(s0[i0 + 1], s0[i1 + 1]));
            float64x2_t c1 = vabsq_f64(b4a_t2_pair(s1[i0 + 1], s1[i1 + 1]));
            float64x2_t v_abstol = vdupq_n_f64(tp->abstol);
            float64x2_t volttol = vfmaq_f64(v_abstol, vdupq_n_f64(tp->reltol), vmaxnmq_f64(c0, c1));
            float64x2_t qmax = vmaxnmq_f64(vabsq_f64(q0), vabsq_f64(q1));
            float64x2_t chargetol = vmulq_f64(vdupq_n_f64(tp->relInvD), vmaxnmq_f64(qmax, vdupq_n_f64(tp->chgtol)));
            float64x2_t tol = vmaxnmq_f64(volttol, chargetol);
            float64x2_t d0 = vfmaq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(vdupq_n_f64(tp->w0), q0), vdupq_n_f64(tp->w1), q1), vdupq_n_f64(tp->w2), q2), vdupq_n_f64(tp->w3), q3);
            float64x2_t den = vmaxnmq_f64(v_abstol, vmulq_f64(vdupq_n_f64(tp->tfac), vabsq_f64(d0)));
            float64x2_t num = vmulq_f64(vdupq_n_f64(tp->trtol), tol);
            if (__builtin_expect(cur >= 1.0e150 || vmaxvq_u32(vreinterpretq_u32_u64(vcltq_f64(num, vmulq_f64(vdupq_n_f64(cur_sq), den)))) != 0, 0)) {
                float64x2_t ratio = vdivq_f64(num, den);
                double r0 = vgetq_lane_f64(ratio, 0);
                if (r0 < cur_sq) { cur = sqrt(r0); cur_sq = r0; }
                if (nact > 1) {
                    double r1 = vgetq_lane_f64(ratio, 1);
                    if (r1 < cur_sq) { cur = sqrt(r1); cur_sq = r1; }
                }
            }
        }
    } else {
        for (int c = 0; c < 3; c++) {
            int i0 = st0 + qoffs[c];
            int i1 = (nact > 1) ? (st1 + qoffs[c]) : i0;
            float64x2_t q0 = b4a_t2_pair(s0[i0], s0[i1]);
            float64x2_t q1 = b4a_t2_pair(s1[i0], s1[i1]);
            float64x2_t q2 = b4a_t2_pair(s2[i0], s2[i1]);
            float64x2_t c0 = vabsq_f64(b4a_t2_pair(s0[i0 + 1], s0[i1 + 1]));
            float64x2_t c1 = vabsq_f64(b4a_t2_pair(s1[i0 + 1], s1[i1 + 1]));
            float64x2_t v_abstol = vdupq_n_f64(tp->abstol);
            float64x2_t volttol = vfmaq_f64(v_abstol, vdupq_n_f64(tp->reltol), vmaxnmq_f64(c0, c1));
            float64x2_t qmax = vmaxnmq_f64(vabsq_f64(q0), vabsq_f64(q1));
            float64x2_t chargetol = vmulq_f64(vdupq_n_f64(tp->relInvD), vmaxnmq_f64(qmax, vdupq_n_f64(tp->chgtol)));
            float64x2_t tol = vmaxnmq_f64(volttol, chargetol);
            float64x2_t d0 = vfmaq_f64(vfmaq_f64(vmulq_f64(vdupq_n_f64(tp->w0), q0), vdupq_n_f64(tp->w1), q1), vdupq_n_f64(tp->w2), q2);
            float64x2_t den = vmaxnmq_f64(v_abstol, vmulq_f64(vdupq_n_f64(tp->tfac), vabsq_f64(d0)));
            float64x2_t num = vmulq_f64(vdupq_n_f64(tp->trtol), tol);
            if (__builtin_expect(cur >= 1.0e150 || vmaxvq_u32(vreinterpretq_u32_u64(vcltq_f64(num, vmulq_f64(vdupq_n_f64(cur), den)))) != 0, 0)) {
                float64x2_t del = vdivq_f64(num, den);
                double d_0 = vgetq_lane_f64(del, 0);
                if (d_0 < cur) cur = d_0;
                if (nact > 1) {
                    double d_1 = vgetq_lane_f64(del, 1);
                    if (d_1 < cur) cur = d_1;
                }
            }
        }
    }
    return cur;
}

int
B4P(truncAvx)(GENmodel *inModel, CKTcircuit *ckt, double *timeStep)
{
    B4P(model) *head = (B4P(model) *)inModel;
    int ord = ckt->CKTorder;
    if (!head->B4P(AvxBuilt) || !ckt->CKTterrCacheValid || (ord != 1 && ord != 2 && ord != 3))
        return -1;
    BSIM4ApplePack *pack = (BSIM4ApplePack *)head->B4P(AvxBlocks);
    if (!pack) return -1;

    const BSIM4AppleCheck * restrict checks = pack->checks;
    int nElig = pack->nElig;
    const double * restrict s0 = ckt->CKTstate0;
    const double * restrict s1 = ckt->CKTstate1;
    const double * restrict s2 = ckt->CKTstates[2];
    const double * restrict s3 = (ord >= 2) ? ckt->CKTstates[3] : NULL;
    const double * restrict s4 = (ord >= 3) ? ckt->CKTstates[4] : NULL;
    const double *w = ckt->CKTterrWeights;

    const B4P(TerrParams) tp = {
        ckt->CKTabstol, ckt->CKTreltol, ckt->CKTterrReltolInvDelta,
        ckt->CKTchgtol, ckt->CKTtrtol, ckt->CKTterrFactor,
        w[0], w[1], w[2], (ord >= 2 ? w[3] : 0.0), (ord >= 3 ? w[4] : 0.0)
    };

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
    int active_cutoff = mr_trunc_en ? (ckt->CKTstat->STATaccepted - (ord + 2)) : -1000000;

    const BSIM4AppleLatentState *lat_t = (const BSIM4AppleLatentState *)head->B4P(AvxLatent);
    const int *act_list = NULL;
    int n_iter = nElig;
    if (B4_CKT_MR_SUB_ACTIVE(ckt) && lat_t && lat_t->cfEpoch == B4_CKT_MR_SUB_EPOCH(ckt)) {
        act_list = lat_t->cfFastList;
        n_iter = lat_t->cfNFast;
    } else if (lat_t && lat_t->nFrozen > 0) {
        act_list = lat_t->activeList;
        n_iter = lat_t->nActive;
    }

    double minStep = *timeStep;
#ifdef USE_OMP
    int max_t = omp_get_max_threads();
    int cap = (n_iter < 65536) ? 8 : ((n_iter < 262144) ? 16 : 32);
    int eff = (max_t < cap) ? max_t : cap;
    eff = ngspice_topo_clamp_load_threads(eff, ckt->CKTmaxEqNum);
    if (n_iter >= 4096 && eff > 1) {
        #pragma omp parallel num_threads(eff) reduction(min:minStep)
        {
            ngspice_heal_thread_affinity();
            #pragma omp for schedule(guided, 256)
            for (int ii = 0; ii < n_iter; ii += 2) {
                int i0 = act_list ? act_list[ii] : ii;
                int has1 = (ii + 1 < n_iter);
                int i1 = has1 ? (act_list ? act_list[ii + 1] : (ii + 1)) : i0;
                int a0 = !(mr_trunc_en && checks[i0].phys_valid && checks[i0].last_active_step < active_cutoff);
                int a1 = has1 &&
                         !(mr_trunc_en && checks[i1].phys_valid && checks[i1].last_active_step < active_cutoff);
                if (!a0 && !a1)
                    continue;
                int st0 = a0 ? checks[i0].stateBase : checks[i1].stateBase;
                int st1 = (a0 && a1) ? checks[i1].stateBase : st0;
                int nact = (a0 && a1) ? 2 : 1;
                minStep = B4P(terrPairNeon)(st0, st1, nact, s0, s1, s2, s3, s4, ord, &tp, minStep);
            }
        }
    } else
#endif
    {
        int pend_st = -1;
        for (int ii = 0; ii < n_iter; ii++) {
            int i = act_list ? act_list[ii] : ii;
            if (mr_trunc_en && checks[i].phys_valid && checks[i].last_active_step < active_cutoff)
                continue;
            int st = checks[i].stateBase;
            if (pend_st < 0) {
                pend_st = st;
            } else {
                minStep = B4P(terrPairNeon)(pend_st, st, 2, s0, s1, s2, s3, s4, ord, &tp, minStep);
                pend_st = -1;
            }
        }
        if (pend_st >= 0) {
            minStep = B4P(terrPairNeon)(pend_st, pend_st, 1, s0, s1, s2, s3, s4, ord, &tp, minStep);
        }
    }

    int nFb = head->B4P(AvxFallbackCount);
    if (nFb > 0) {
        const int *fbIdx = head->B4P(AvxFallbackIdx);
        B4P(instance) **InstArray = head->B4P(InstanceArray);
        for (int fi = 0; fi < nFb; fi++) {
            B4P(instance) *here = InstArray[fbIdx[fi]];
            CKTterr(here->B4P(qb), ckt, &minStep);
            CKTterr(here->B4P(qg), ckt, &minStep);
            CKTterr(here->B4P(qd), ckt, &minStep);
        }
    }

    *timeStep = minStep;
    return OK;
}

#endif /* NGSPICE_OPT_SIMD && ARCH_HAS_NEON */
