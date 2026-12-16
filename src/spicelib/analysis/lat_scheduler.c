/*
 * lat_scheduler.c -- FastSPICE Event-Driven Multirate Latency Scheduler
 *
 * Implements the scheduler layer of the FastSPICE latency engine defined in
 * src/include/ngspice/latency_engine.h:
 *   - Runtime config & gating (NGSPICE_LATENCY / --opt-profile=latency)
 *   - Per-partition local time/dt/status & indexed binary min-heap event queue
 *   - Dynamic active-fraction hybrid gating (sparse -> multirate, dense -> global SIMD)
 *   - Lazy O(P_active) window snapshots, rollbacks, and incremental exports
 *   - Dependency-safe OpenMP parallel time-window wavefront execution
 *   - Port waveform interpolation & exact independent source evaluation
 *   - Selective-trace fanout wake-up & quiescence latency freezing (preserved across syncs)
 *   - Adaptive macro-window boundary KCL sync verification & clean global fallback
 *   - Telemetry & KLU-DD latent-solve statistics reporting (NGSPICE_LAT_STATS=1)
 *
 * Strictly ISO C99 compliant; zero overhead when NGSPICE_OPT_LATENCY == 0.
 */

#include "ngspice/ngspice.h"
#include "ngspice/latency_engine.h"

#if NGSPICE_OPT_LATENCY

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef USE_OMP
#include <omp.h>
#endif

#include "ngspice/cktdefs.h"
#include "ngspice/trandefs.h"
#include "ngspice/sperror.h"
#include "ngspice/missing_math.h"
#include "ngspice/devdefs.h"
#include "vsrc/vsrcdefs.h"
#include "isrc/isrcdefs.h"
#include "cap/capdefs.h"
#if defined(KLU)
#include "ngspice/klu.h"
#endif
#ifdef XSPICE
#include "ngspice/evt.h"
#endif

/* =========================================================================
 * Internal Helpers & Extended Engine State
 * ========================================================================= */

typedef struct LatGlobalSrc {
    int       node;      /* 1-based global voltage node */
    double    sign;      /* +1.0 if posNode==node, -1.0 if negNode==node */
    LatDevRef dref;      /* VSRC reference for exact lat_eval_src_at_time() */
} LatGlobalSrc;

typedef struct LatEngineImpl {
    LatEngine          pub;               /* MUST be first member for LatEngine* casts */
    CKTcircuit        *ckt_ref;           /* Borrowed circuit pointer for stats queries */

    /* Per-window scratch (O(P_active) lazy snapshot / export tracking) */
    int               *substeps_in_win;   /* [n_parts] local steps taken in current window */
    unsigned char     *batch_mark;        /* [n_parts] 1 if partition is in current batch */
    unsigned char     *src_active_win;    /* [n_parts] 1 if owned source varies in window */
    unsigned char     *snap_saved;        /* [n_parts] 1 if snapshot saved in current window */
    int               *snap_list;         /* [n_parts] list of partitions touched in window */
    int                snap_cnt;
    LatStepOut        *batch_out;         /* [n_parts] per-batch step outputs (OMP safe) */
    double            *batch_dt_used;     /* [n_parts] dt passed to each batch member */
    double            *batch_t_prev;      /* [n_parts] pre-step t_curr of each batch member */
    double            *batch_t_tgt;       /* [n_parts] target time of each batch member */

    /* Sync-preservation scratch (sized n_parts) */
    LatPartStatus     *saved_status;      /* [n_parts] */
    int               *saved_streak;      /* [n_parts] */
    double            *saved_dt_next;     /* [n_parts] */
    int               *saved_lu_valid;    /* [n_parts] */
    unsigned char     *part_port_moved;   /* [n_parts] */

    int                states_dirty;      /* 1 if global CKTstates lag behind t_sync */
    int                subsolver_stale;   /* 1 if subsolver hasn't synced to latest global t0 */
    unsigned long long unsynced_wins;     /* Pure multirate windows since last global sync */
    int                sync_period;       /* Current adaptive sync interval (windows) */
    int                sync_period_max;   /* Maximum sync interval */
    double             sync_abort_v;      /* Max allowed KCL sync correction before fallback */
    double             max_active_frac;   /* Bypass subsolver when active frac exceeds this */
    int                consec_fallbacks;  /* Consecutive subsolve/sync fallbacks for backoff */
    int                cooldown_rem;      /* Global steps to skip in O(1) before retrying */
    double             t_last_global_sync;

    /* Grounded time-varying VSRCs (exact Dirichlet evaluation for hub/port nodes) */
    LatGlobalSrc      *global_srcs;
    int                n_global_srcs;
    int               *node_to_gsrc;      /* [n_rhs + 1] index in global_srcs, or -1 */

    double            *v_tmp_sync;        /* [n_rhs + 1] scratch for sync delta check */
} LatEngineImpl;

static double
lat_mono_sec(void)
{
#ifdef CLOCK_MONOTONIC
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0)
        return (double)ts.tv_sec + (double)ts.tv_nsec * 1.0e-9;
#endif
    return (double)clock() / (double)CLOCKS_PER_SEC;
}

static int
lat_env_int(const char *name, int defval)
{
    const char *s = getenv(name);
    if (!s || !*s)
        return defval;
    return atoi(s);
}

static double
lat_env_double(const char *name, double defval)
{
    const char *s = getenv(name);
    if (!s || !*s)
        return defval;
    char *end = NULL;
    double v = strtod(s, &end);
    return (end != s) ? v : defval;
}

/* =========================================================================
 * Public Configuration API
 * ========================================================================= */

int
lat_is_enabled(void)
{
    const char *s = getenv("NGSPICE_LATENCY");
    if (!s || !*s)
        return 0;
    return (atoi(s) > 0) ? 1 : 0;
}

void
lat_config_init(LatConfig *cfg, const CKTcircuit *ckt)
{
    if (!cfg)
        return;
    memset(cfg, 0, sizeof(*cfg));

    cfg->enabled = lat_is_enabled();
    cfg->stats   = lat_env_int("NGSPICE_LAT_STATS", 0) != 0 ? 1 : 0;
    cfg->debug   = lat_env_int("NGSPICE_LAT_DEBUG", 0) != 0 ? 1 : 0;

    /* Partitioner controls */
    cfg->min_nodes         = lat_env_int("NGSPICE_LAT_MIN_N", 64);
    cfg->min_part_size     = lat_env_int("NGSPICE_LAT_MIN_PART", 4);
    cfg->max_part_size     = lat_env_int("NGSPICE_LAT_MAX_PART", 256);
    cfg->hub_degree_thresh = lat_env_int("NGSPICE_LAT_HUB_DEG", 32);
    cfg->max_analog_frac   = lat_env_double("NGSPICE_LAT_MAX_ANALOG_FRAC", 0.85);
    if (cfg->min_nodes < 2) cfg->min_nodes = 2;
    if (cfg->min_part_size < 1) cfg->min_part_size = 1;
    if (cfg->max_part_size < cfg->min_part_size) cfg->max_part_size = cfg->min_part_size;
    if (cfg->hub_degree_thresh < 4) cfg->hub_degree_thresh = 4;
    if (cfg->max_analog_frac < 0.05) cfg->max_analog_frac = 0.05;
    if (cfg->max_analog_frac > 1.0) cfg->max_analog_frac = 1.0;

    /* Subsolver controls */
    cfg->use_mt             = lat_env_int("NGSPICE_LAT_MT", NG_BUILD_HAS_OMP ? 1 : 0) != 0 ? 1 : 0;
    cfg->use_small_dense    = lat_env_int("NGSPICE_LAT_SMALL_DENSE", 1) != 0 ? 1 : 0;
    cfg->small_dense_thresh = lat_env_int("NGSPICE_LAT_DENSE_THRESH", 8);
    cfg->use_isomorphic_sym = lat_env_int("NGSPICE_LAT_ISO_SYM", 1) != 0 ? 1 : 0;
    cfg->use_chord          = lat_env_int("NGSPICE_LAT_CHORD", 1) != 0 ? 1 : 0;
    cfg->max_local_iter     = lat_env_int("NGSPICE_LAT_MAX_ITER", 20);
    if (cfg->small_dense_thresh < 1) cfg->small_dense_thresh = 1;
    if (cfg->max_local_iter < 4) cfg->max_local_iter = 4;

    /* Scheduler & latency thresholds */
    cfg->max_macro_substeps = lat_env_int("NGSPICE_LAT_MAX_SUBSTEPS", 32);
    cfg->lat_streak         = lat_env_int("NGSPICE_LAT_STREAK", 3);
    cfg->max_wr_iters       = lat_env_int("NGSPICE_LAT_MAX_WR", 2);
    cfg->sync_verify        = lat_env_int("NGSPICE_LAT_SYNC_VERIFY", 1);
    if (cfg->max_macro_substeps < 2) cfg->max_macro_substeps = 2;
    if (cfg->lat_streak < 1) cfg->lat_streak = 1;
    if (cfg->max_wr_iters < 1) cfg->max_wr_iters = 1;

    double vntol  = (ckt && ckt->CKTvoltTol > 0.0) ? ckt->CKTvoltTol : 1.0e-6;
    double abstol = (ckt && ckt->CKTabstol > 0.0) ? ckt->CKTabstol : 1.0e-12;
    double def_vlat  = (5.0 * vntol > 1.0e-5) ? (5.0 * vntol) : 1.0e-5;
    double def_vwake = (20.0 * vntol > 5.0e-5) ? (20.0 * vntol) : 5.0e-5;
    double def_ilat  = (10.0 * abstol > 1.0e-11) ? (10.0 * abstol) : 1.0e-11;

    cfg->v_lat           = lat_env_double("NGSPICE_LAT_VTOL", def_vlat);
    cfg->v_wake          = lat_env_double("NGSPICE_LAT_VWAKE", def_vwake);
    cfg->i_lat           = lat_env_double("NGSPICE_LAT_ITOL", def_ilat);
    cfg->max_win_dt      = lat_env_double("NGSPICE_LAT_MAX_WIN", 0.0);
    cfg->lookahead_ratio = lat_env_double("NGSPICE_LAT_LOOKAHEAD", 1.0);
    if (cfg->v_lat <= 0.0) cfg->v_lat = def_vlat;
    if (cfg->v_wake < cfg->v_lat) cfg->v_wake = 2.0 * cfg->v_lat;
    if (cfg->i_lat <= 0.0) cfg->i_lat = def_ilat;
    if (cfg->lookahead_ratio < 0.0) cfg->lookahead_ratio = 0.0;

    /* MT COMPFAST & DD latent-solve controls */
    cfg->compfast_mt     = lat_env_int("NGSPICE_MR_COMPFAST_MT", cfg->enabled ? 1 : 0) != 0 ? 1 : 0;
    cfg->compfast_par_nz = lat_env_int("NGSPICE_MR_CF_PAR_NZ", 32768);
    if (cfg->compfast_par_nz < 1024) cfg->compfast_par_nz = 1024;
    cfg->dd_lat_solve    = lat_env_int("NGSPICE_DD_LAT_SOLVE", cfg->enabled ? 1 : 0) != 0 ? 1 : 0;
    cfg->dd_lat_rhs_tol  = lat_env_double("NGSPICE_DD_LAT_RHS_TOL", 1.0e-12);
    cfg->dd_lat_sep_tol  = lat_env_double("NGSPICE_DD_LAT_SEP_TOL", 1.0e-9);
}

/* =========================================================================
 * Indexed Binary Min-Heap Ordered by (next_time[p], topo_level[p], p)
 * ========================================================================= */

static inline int
lat_heap_less(const LatEngine *eng, int pa, int pb)
{
    double ta = eng->next_time[pa];
    double tb = eng->next_time[pb];
    double eps = 1.0e-15 * (fabs(ta) + fabs(tb) + 1.0e-15);
    if (ta < tb - eps)
        return 1;
    if (tb < ta - eps)
        return 0;
    int la = eng->graph->parts[pa].topo_level;
    int lb = eng->graph->parts[pb].topo_level;
    if (la != lb)
        return la < lb;
    return pa < pb;
}

static inline void
lat_heap_swap(LatEngine *eng, int i, int j)
{
    int pi = eng->heap_part[i];
    int pj = eng->heap_part[j];
    eng->heap_part[i] = pj;
    eng->heap_part[j] = pi;
    eng->heap_pos[pj] = i;
    eng->heap_pos[pi] = j;
}

static void
lat_heap_sift_up(LatEngine *eng, int idx)
{
    while (idx > 0) {
        int parent = (idx - 1) >> 1;
        if (lat_heap_less(eng, eng->heap_part[idx], eng->heap_part[parent])) {
            lat_heap_swap(eng, idx, parent);
            idx = parent;
        } else {
            break;
        }
    }
}

static void
lat_heap_sift_down(LatEngine *eng, int idx)
{
    int n = eng->heap_size;
    for (;;) {
        int left = (idx << 1) + 1;
        int right = left + 1;
        int best = idx;
        if (left < n && lat_heap_less(eng, eng->heap_part[left], eng->heap_part[best]))
            best = left;
        if (right < n && lat_heap_less(eng, eng->heap_part[right], eng->heap_part[best]))
            best = right;
        if (best != idx) {
            lat_heap_swap(eng, idx, best);
            idx = best;
        } else {
            break;
        }
    }
}

static void
lat_heap_clear(LatEngine *eng)
{
    for (int i = 0; i < eng->heap_size; i++) {
        int p = eng->heap_part[i];
        eng->heap_pos[p] = -1;
        eng->in_queue[p] = 0;
    }
    eng->heap_size = 0;
}

static void
lat_heap_push_or_update(LatEngine *eng, int p, double t_next)
{
    int pos = eng->heap_pos[p];
    eng->next_time[p] = t_next;
    if (pos < 0) {
        pos = eng->heap_size++;
        eng->heap_part[pos] = p;
        eng->heap_pos[p] = pos;
        eng->in_queue[p] = 1;
        lat_heap_sift_up(eng, pos);
    } else {
        lat_heap_sift_up(eng, pos);
        lat_heap_sift_down(eng, eng->heap_pos[p]);
    }
}

static int
lat_heap_pop(LatEngine *eng)
{
    int root = eng->heap_part[0];
    int last = --eng->heap_size;
    eng->heap_pos[root] = -1;
    eng->in_queue[root] = 0;
    if (last > 0) {
        int p_last = eng->heap_part[last];
        eng->heap_part[0] = p_last;
        eng->heap_pos[p_last] = 0;
        lat_heap_sift_down(eng, 0);
    }
    return root;
}

/* =========================================================================
 * Lazy Snapshot Helpers (O(P_active) instead of O(P_total))
 * ========================================================================= */

static inline void
lat_ensure_part_snapshot(LatEngineImpl *impl, int p, double t0)
{
    if (!impl->snap_saved[p]) {
        LatPartSolver *ps = &impl->pub.sub->solvers[p];
        ps->state.t_curr = t0;
        lat_part_save_window_snapshot(ps);
        impl->snap_saved[p] = 1;
        impl->snap_list[impl->snap_cnt++] = p;
    }
}

static void
lat_clear_window_touches(LatEngineImpl *impl)
{
    for (int i = 0; i < impl->snap_cnt; i++) {
        int p = impl->snap_list[i];
        impl->snap_saved[p] = 0;
        impl->substeps_in_win[p] = 0;
    }
    impl->snap_cnt = 0;
}

static void
lat_rollback_touched_parts(LatEngineImpl *impl)
{
    LatSubsolverCtx *sub = impl->pub.sub;
    for (int i = 0; i < impl->snap_cnt; i++) {
        int p = impl->snap_list[i];
        lat_part_rollback_window(&sub->solvers[p]);
        impl->snap_saved[p] = 0;
        impl->substeps_in_win[p] = 0;
    }
    impl->snap_cnt = 0;
}

/* =========================================================================
 * Grounded Time-Varying Source Indexing & Port Interpolation
 * ========================================================================= */

static void
lat_index_global_timevar_sources(LatEngineImpl *impl, CKTcircuit *ckt)
{
    const LatPartitionGraph *g = impl->pub.graph;
    if (!g || !ckt)
        return;

    int n_rhs = g->n_rhs;
    impl->node_to_gsrc = (int *)malloc((size_t)(n_rhs + 1) * sizeof(int));
    if (!impl->node_to_gsrc)
        return;
    for (int i = 0; i <= n_rhs; i++)
        impl->node_to_gsrc[i] = -1;

    int vcode = CKTtypelook("Vsource");
    if (vcode < 0 || !ckt->CKThead[vcode])
        return;

    int cap = 0;
    for (VSRCmodel *m = (VSRCmodel *)ckt->CKThead[vcode]; m; m = VSRCnextModel(m)) {
        for (VSRCinstance *h = VSRCinstances(m); h; h = VSRCnextInstance(h)) {
            if (h->VSRCtrnoise_state != NULL || h->VSRCtrrandom_state != NULL)
                continue;
            if (!h->VSRCfuncTGiven || h->VSRCfunctionType == 0)
                continue;
            int p = h->VSRCposNode;
            int n = h->VSRCnegNode;
            int u = -1;
            double sgn = 1.0;
            if (p > 0 && p <= n_rhs && n == 0) {
                u = p;
                sgn = 1.0;
            } else if (n > 0 && n <= n_rhs && p == 0) {
                u = n;
                sgn = -1.0;
            } else {
                continue;
            }
            if (impl->n_global_srcs >= cap) {
                int new_cap = (cap == 0) ? 16 : cap * 2;
                LatGlobalSrc *tmp = (LatGlobalSrc *)realloc(
                    impl->global_srcs, (size_t)new_cap * sizeof(LatGlobalSrc));
                if (!tmp)
                    return;
                impl->global_srcs = tmp;
                cap = new_cap;
            }
            int idx = impl->n_global_srcs++;
            LatGlobalSrc *gs = &impl->global_srcs[idx];
            gs->node          = u;
            gs->sign          = sgn;
            gs->dref.kind     = LAT_DEV_VSRC;
            gs->dref.dev_type = vcode;
            gs->dref.model    = (GENmodel *)m;
            gs->dref.inst     = (GENinstance *)h;
            gs->dref.flags    = LAT_DEV_FLAG_TIMEVAR;
            impl->node_to_gsrc[u] = idx;
        }
    }
}

static int
lat_src_varies_in_window(const CKTcircuit *ckt, const LatDevRef *dref,
                         double t0, double t1, double tol, double v_ref,
                         int check_ref)
{
    double v0 = lat_eval_src_at_time(ckt, dref, t0);
    if (check_ref && fabs(v0 - v_ref) > tol)
        return 1;
    double w = t1 - t0;
    double ts[4] = {
        t0 + 0.25 * w,
        t0 + 0.50 * w,
        t0 + 0.75 * w,
        t1
    };
    for (int k = 0; k < 4; k++) {
        double vk = lat_eval_src_at_time(ckt, dref, ts[k]);
        if (fabs(vk - v0) > tol)
            return 1;
    }
    return 0;
}

/* Thread-safe port voltage interpolation for partition p at time t_tgt.
 * Reads only committed waveforms of partitions NOT in the active parallel batch. */
static void
lat_fill_port_voltages(const LatEngineImpl *impl, const CKTcircuit *ckt,
                       int part_id, double t_tgt, double *port_v)
{
    const LatEngine *eng = &impl->pub;
    const LatPartitionGraph *g = eng->graph;
    const LatPartition *part = &g->parts[part_id];
    const LatSubsolverCtx *sub = eng->sub;
    const int n_ports = part->n_ports;
    const int n_rhs = g->n_rhs;

    for (int j = 0; j < n_ports; j++) {
        int u = part->port_nodes[j];
        if (u <= 0 || u > n_rhs) {
            port_v[j] = 0.0;
            continue;
        }
        if (part->port_is_rail[j] || g->is_rail[u]) {
            port_v[j] = eng->v_sync[u];
            continue;
        }
        if (impl->node_to_gsrc && impl->node_to_gsrc[u] >= 0) {
            const LatGlobalSrc *gs = &impl->global_srcs[impl->node_to_gsrc[u]];
            port_v[j] = gs->sign * lat_eval_src_at_time(ckt, &gs->dref, t_tgt);
            continue;
        }
        int drv = part->port_driver[j];
        if (drv >= 0 && drv < g->n_parts) {
            int loc = g->node_to_local[u];
            if (loc >= 0 && loc < g->parts[drv].n_int) {
                lat_part_interp_node(&sub->solvers[drv], loc, t_tgt, &port_v[j]);
                continue;
            }
        }
        port_v[j] = eng->v_sync[u];
    }
}

/* =========================================================================
 * Global CKTstates Resynchronization & Incremental Export
 * ========================================================================= */

static void
lat_resync_global_states(CKTcircuit *ckt, double t_ref, const double *v_ref, int n_rhs)
{
    if (!ckt || !ckt->CKTmatrix)
        return;

    int mat_sz = SMPmatSize(ckt->CKTmatrix);
    int copy_n = (n_rhs + 1 < mat_sz + 1) ? (n_rhs + 1) : (mat_sz + 1);
    if (copy_n > 0 && v_ref && ckt->CKTrhsOld) {
        memcpy(ckt->CKTrhsOld, v_ref, (size_t)copy_n * sizeof(double));
        ckt->CKTrhsOld[0] = 0.0;
        if (ckt->CKTrhs) {
            memcpy(ckt->CKTrhs, ckt->CKTrhsOld, (size_t)copy_n * sizeof(double));
            ckt->CKTrhs[0] = 0.0;
        }
    }

    if (ckt->CKTnumStates > 0 && ckt->CKTstates[0]) {
        double saved_time   = ckt->CKTtime;
        long   saved_mode   = ckt->CKTmode;
        int    saved_ord    = ckt->CKTorder;
        int    saved_byp    = ckt->CKTbypass;
        int    saved_noncon = ckt->CKTnoncon;
        int    saved_pred   = ckt->CKTtaPredActive;
        double saved_ag[7];
        memcpy(saved_ag, ckt->CKTag, sizeof(saved_ag));

        /* MODETRAN | MODEINITPRED with CKTtaPredActive=1 forces BSIM4v5/v6 and CAP
         * to compute exact terminal charges directly from CKTrhsOld with zero
         * DEVfetlim limiting in a single CKTload pass! */
        ckt->CKTtime         = t_ref;
        ckt->CKTmode         = (saved_mode & MODEUIC) | MODETRAN | MODEINITPRED;
        ckt->CKTorder        = 1;
        ckt->CKTbypass       = 0;
        ckt->CKTtaPredActive = 1;
        memset(ckt->CKTag, 0, sizeof(ckt->CKTag));

        (void)CKTload(ckt);

        size_t st_bytes = (size_t)ckt->CKTnumStates * sizeof(double);
        for (int s = 1; s <= 3; s++) {
            if (ckt->CKTstates[s])
                memcpy(ckt->CKTstates[s], ckt->CKTstates[0], st_bytes);
        }

        ckt->CKTtime         = saved_time;
        ckt->CKTmode         = saved_mode;
        ckt->CKTorder        = saved_ord;
        ckt->CKTbypass       = saved_byp;
        ckt->CKTnoncon       = saved_noncon;
        ckt->CKTtaPredActive = saved_pred;
        memcpy(ckt->CKTag, saved_ag, sizeof(saved_ag));
    }

#if NGSPICE_OPT_FAST_DEVICES && NGSPICE_OPT_GENERAL
    {
        static int s_cap_code = -2;
        if (s_cap_code == -2)
            s_cap_code = CKTtypelook("Capacitor");
        if (s_cap_code >= 0 && ckt->CKThead[s_cap_code]) {
            CAPmodel *cm = (CAPmodel *)ckt->CKThead[s_cap_code];
            cm->CAPmrHistValid = 0;
            cm->CAPmrStateLazy = 0;
        }
    }
#endif
    ckt->CKTkluLuValid        = 0;
    ckt->CKTkluChordCount     = 0;
    ckt->CKTkluLastStepSmooth = 0;
    ckt->CKTtaSolCount        = 0;
#ifdef KLU
    if (ckt->CKTmatrix->CKTkluMODE && ckt->CKTmatrix->SMPkluMatrix)
        ckt->CKTmatrix->SMPkluMatrix->KLUmatrixRhsCapValid = 0;
#endif
}

static void
lat_rotate_ckt_states_fwd(CKTcircuit *ckt, int rot_ord)
{
    double *tmp = ckt->CKTstates[rot_ord + 1];
    for (int i = rot_ord; i >= 0; i--)
        ckt->CKTstates[i + 1] = ckt->CKTstates[i];
    ckt->CKTstates[0] = tmp;
}

static void
lat_rotate_ckt_states_bwd(CKTcircuit *ckt, int rot_ord)
{
    double *tmp = ckt->CKTstates[0];
    for (int i = 0; i <= rot_ord; i++)
        ckt->CKTstates[i] = ckt->CKTstates[i + 1];
    ckt->CKTstates[rot_ord + 1] = tmp;
}

/* Incremental O(N_active) export of touched partitions + global sources at t_target.
 * Never touches CKTstate0 so global state history at t0 stays intact before rotation. */
static void
lat_export_active_solution(const LatEngineImpl *impl, CKTcircuit *ckt, double t_target)
{
    const LatEngine *eng = &impl->pub;
    const LatPartitionGraph *g = eng->graph;
    const LatSubsolverCtx *sub = eng->sub;
    int n_rhs = g->n_rhs;
    int mat_sz = SMPmatSize(ckt->CKTmatrix);
    int copy_n = (n_rhs + 1 < mat_sz + 1) ? (n_rhs + 1) : (mat_sz + 1);
    double *rhsOld = ckt->CKTrhsOld;
    double *rhs    = ckt->CKTrhs;

    if (copy_n > 0) {
        memcpy(rhsOld, eng->v_sync, (size_t)copy_n * sizeof(double));
        rhsOld[0] = 0.0;
    }

    for (int si = 0; si < impl->snap_cnt; si++) {
        int p = impl->snap_list[si];
        const LatPartition *part = &g->parts[p];
        const LatPartSolver *ps = &sub->solvers[p];
        int n_int = ps->n_int;
        int exact_t = (fabs(t_target - ps->state.t_curr) <= 1.0e-30);
        for (int i = 0; i < n_int; i++) {
            int gn = part->int_nodes[i];
            if (gn <= 0 || gn >= copy_n)
                continue;
            double v;
            if (exact_t)
                v = ps->state.v_curr[i];
            else
                lat_part_interp_node(ps, i, t_target, &v);
            rhsOld[gn] = v;
        }
    }

    for (int i = 0; i < impl->n_global_srcs; i++) {
        const LatGlobalSrc *gs = &impl->global_srcs[i];
        if (gs->node > 0 && gs->node < copy_n)
            rhsOld[gs->node] = gs->sign * lat_eval_src_at_time(ckt, &gs->dref, t_target);
    }

    if (copy_n > 0 && rhs) {
        memcpy(rhs, rhsOld, (size_t)copy_n * sizeof(double));
        rhs[0] = 0.0;
    }
}

/* =========================================================================
 * Sync-Preserving State Transfer Helpers
 * ========================================================================= */

/*
 * Lightweight global-step quiescence tracker: updates v_sync/v_sync_prev and
 * advances partition quiet_streak / LAT_STATUS_LATENT directly from DCtran's
 * global step WITHOUT touching subsolver device states yet!
 * Only when n_init_active <= active_cap do we call lat_sync_subsolver_lazy().
 */
static void
lat_update_quiescence_from_global(LatEngineImpl *impl, const CKTcircuit *ckt,
                                  double t0, int copy_n)
{
    LatEngine *eng = &impl->pub;
    const LatPartitionGraph *g = eng->graph;
    LatSubsolverCtx *sub = eng->sub;
    const LatConfig *cfg = &eng->cfg;
    const int n_parts = g->n_parts;

    if (copy_n > 0) {
        memcpy(eng->v_sync_prev, eng->v_sync, (size_t)copy_n * sizeof(double));
        memcpy(eng->v_sync, ckt->CKTrhsOld, (size_t)copy_n * sizeof(double));
        eng->v_sync[0] = 0.0;
    }

    /* Mark partitions whose external port nodes moved > v_wake during global step */
    memset(impl->part_port_moved, 0, (size_t)n_parts);
    for (int u = 1; u < copy_n; u++) {
        if (g->is_rail[u])
            continue;
        double dv = fabs(eng->v_sync[u] - eng->v_sync_prev[u]);
        if (dv > cfg->v_wake) {
            int f0 = g->node_fanout_ptr[u];
            int f1 = g->node_fanout_ptr[u + 1];
            for (int fi = f0; fi < f1; fi++) {
                int dst = g->node_fanout_part[fi];
                if (dst >= 0 && dst < n_parts)
                    impl->part_port_moved[dst] = 1;
            }
        }
    }

    for (int k = 0; k < n_parts; k++) {
        const LatPartition *part = &g->parts[k];
        LatPartSolver *ps = &sub->solvers[k];

        double max_dv = 0.0;
        for (int i = 0; i < part->n_int; i++) {
            int u = part->int_nodes[i];
            if (u > 0 && u < copy_n) {
                double d = fabs(eng->v_sync[u] - eng->v_sync_prev[u]);
                if (d > max_dv)
                    max_dv = d;
            }
        }

        if (max_dv <= cfg->v_lat && !impl->part_port_moved[k] &&
            part->pclass != LAT_CLASS_ANALOG)
        {
            int streak = ps->state.quiet_streak + 1;
            if (streak > 1000)
                streak = 1000;
            ps->state.quiet_streak = streak;
            if (streak >= cfg->lat_streak) {
                if (ps->state.status != LAT_STATUS_LATENT)
                    eng->stats.freeze_events++;
                ps->state.status = LAT_STATUS_LATENT;
            }
        } else {
            if (ps->state.status == LAT_STATUS_LATENT &&
                (max_dv > cfg->v_wake || impl->part_port_moved[k]))
            {
                ps->stat_wake_events++;
                eng->stats.wake_events++;
            }
            ps->state.status = LAT_STATUS_ACTIVE;
            ps->state.quiet_streak = 0;
        }
    }

    eng->t_sync = t0;
    impl->states_dirty = 0;
    impl->unsynced_wins = 0;
    impl->t_last_global_sync = t0;
    impl->subsolver_stale = 1;
}

/*
 * Lazily synchronize subsolver voltages & device states from CKTcircuit when
 * transitioning from global steps into a sparse multirate window, preserving
 * status / quiet_streak / dt_next / lu_valid on unchanged partitions.
 */
static void
lat_sync_subsolver_lazy(LatEngineImpl *impl, const CKTcircuit *ckt, double t0)
{
    if (!impl->subsolver_stale)
        return;
    LatEngine *eng = &impl->pub;
    LatSubsolverCtx *sub = eng->sub;
    const int n_parts = eng->graph->n_parts;

    for (int k = 0; k < n_parts; k++) {
        const LatPartSolver *ps = &sub->solvers[k];
        impl->saved_status[k]   = ps->state.status;
        impl->saved_streak[k]   = ps->state.quiet_streak;
        impl->saved_dt_next[k]  = ps->state.dt_next;
        impl->saved_lu_valid[k] = ps->lu_valid;
    }

    lat_subsolver_sync_from_ckt(sub, ckt, t0);

    for (int k = 0; k < n_parts; k++) {
        LatPartSolver *ps = &sub->solvers[k];
        ps->state.status       = impl->saved_status[k];
        ps->state.quiet_streak = impl->saved_streak[k];
        if (ps->state.status == LAT_STATUS_LATENT) {
            if (impl->saved_dt_next[k] > ps->state.dt_next)
                ps->state.dt_next = impl->saved_dt_next[k];
            if (impl->saved_lu_valid[k] && (ps->use_dense || ps->klu_num != NULL))
                ps->lu_valid = impl->saved_lu_valid[k];
        }
    }
    impl->subsolver_stale = 0;
}

static inline void
lat_trigger_fallback_cooldown(LatEngineImpl *impl)
{
    if (impl->consec_fallbacks < 10)
        impl->consec_fallbacks++;
    int shift = (impl->consec_fallbacks < 5) ? impl->consec_fallbacks : 5;
    impl->cooldown_rem = 1 << shift; /* 2, 4, 8, 16, 32 global steps */
    if (impl->cooldown_rem > 32)
        impl->cooldown_rem = 32;
}

/*
 * Re-anchor subsolvers after a converged global KCL sync at t_win_end,
 * preserving status, quiet_streak, dt_next, and lu_valid for every partition
 * whose local solution agreed with global KCL within cfg->v_wake!
 */
static void
lat_reanchor_after_global_sync(LatEngineImpl *impl, const CKTcircuit *ckt,
                               double t_win_end, int copy_n)
{
    LatEngine *eng = &impl->pub;
    const LatPartitionGraph *g = eng->graph;
    LatSubsolverCtx *sub = eng->sub;
    const LatConfig *cfg = &eng->cfg;
    const int n_parts = g->n_parts;

    for (int k = 0; k < n_parts; k++) {
        const LatPartSolver *ps = &sub->solvers[k];
        impl->saved_status[k]   = ps->state.status;
        impl->saved_streak[k]   = ps->state.quiet_streak;
        impl->saved_dt_next[k]  = ps->state.dt_next;
        impl->saved_lu_valid[k] = ps->lu_valid;
    }

    lat_subsolver_sync_from_ckt(sub, ckt, t_win_end);

    for (int k = 0; k < n_parts; k++) {
        const LatPartition *part = &g->parts[k];
        LatPartSolver *ps = &sub->solvers[k];

        double corr_k = 0.0;
        for (int i = 0; i < part->n_int; i++) {
            int u = part->int_nodes[i];
            if (u > 0 && u < copy_n) {
                double d = fabs(ckt->CKTrhsOld[u] - impl->v_tmp_sync[u]);
                if (d > corr_k)
                    corr_k = d;
            }
        }

        if (corr_k <= cfg->v_wake) {
            ps->state.status       = impl->saved_status[k];
            ps->state.quiet_streak = impl->saved_streak[k];
            if (impl->saved_dt_next[k] > 0.0)
                ps->state.dt_next  = impl->saved_dt_next[k];
            if (impl->saved_lu_valid[k] && (ps->use_dense || ps->klu_num != NULL))
                ps->lu_valid       = impl->saved_lu_valid[k];
        } else {
            if (impl->saved_status[k] == LAT_STATUS_LATENT) {
                ps->stat_wake_events++;
                eng->stats.wake_events++;
            }
            ps->state.status       = LAT_STATUS_ACTIVE;
            ps->state.quiet_streak = 0;
            ps->lu_valid           = 0;
        }
    }
}

/* =========================================================================
 * Wake / Freeze Helper
 * ========================================================================= */

static void
lat_wake_partition(LatEngineImpl *impl, int p, double t_event, double dt_hint, double t_win_end)
{
    LatEngine *eng = &impl->pub;
    LatPartSolver *ps = &eng->sub->solvers[p];
    double t_cur = ps->state.t_curr;

    eng->woken_mark[p] = 1;
    ps->state.quiet_streak = 0;

    if (ps->state.status == LAT_STATUS_LATENT) {
        ps->state.status = LAT_STATUS_ACTIVE;
        ps->stat_wake_events++;
        eng->stats.wake_events++;
    }

    if (t_cur >= t_win_end - 1.0e-18)
        return;

    double t_sched;
    if (t_event > t_cur + 1.5 * dt_hint && dt_hint > 0.0) {
        t_sched = t_event;
    } else {
        double dt_use = (dt_hint > 0.0) ? dt_hint : (t_win_end - t_cur);
        if (ps->state.dt_next > 0.0 && ps->state.dt_next < dt_use)
            dt_use = ps->state.dt_next;
        t_sched = t_cur + dt_use;
    }
    if (t_sched > t_win_end || (t_win_end - t_sched) < 0.2 * (t_sched - t_cur))
        t_sched = t_win_end;

    if (eng->heap_pos[p] < 0) {
        lat_heap_push_or_update(eng, p, t_sched);
    } else if (t_sched < eng->next_time[p]) {
        lat_heap_push_or_update(eng, p, t_sched);
    }
}

/* =========================================================================
 * Public Lifecycle API: create / destroy / sync_dcop
 * ========================================================================= */

LatEngine *
lat_engine_create(CKTcircuit *ckt)
{
    if (!ckt)
        return NULL;

    LatEngineImpl *impl = (LatEngineImpl *)calloc(1, sizeof(LatEngineImpl));
    if (!impl)
        return NULL;

    LatEngine *eng = &impl->pub;
    impl->ckt_ref = ckt;
    lat_config_init(&eng->cfg, ckt);

    if (!eng->cfg.enabled) {
        free(impl);
        return NULL;
    }

    eng->ckt_uid = CKTensureUniqueId(ckt);
    impl->max_active_frac = lat_env_double("NGSPICE_LAT_MAX_ACTIVE_FRAC", 0.45);
    if (impl->max_active_frac < 0.05) impl->max_active_frac = 0.05;
    if (impl->max_active_frac > 1.0)  impl->max_active_frac = 1.0;

    /* Always configure MT COMPFAST and KLU-DD latent-solve hooks when enabled,
     * even if full multirate partitioning declines a pure-analog or XSPICE deck. */
#if defined(KLU) && NGSPICE_OPT_GENERAL
    if (ckt->CKTmatrix && ckt->CKTmatrix->CKTkluMODE) {
        if (eng->cfg.compfast_mt)
            SMPkluSubSetMtConfig(ckt->CKTmatrix, 1, eng->cfg.compfast_par_nz);
        if (eng->cfg.dd_lat_solve)
            SMPkluDdSetLatencyConfig(ckt->CKTmatrix, 1,
                                     eng->cfg.dd_lat_rhs_tol,
                                     eng->cfg.dd_lat_sep_tol);
    }
#endif

    /* Gate full multirate partition engine on supported simulation modes */
    int can_partition = 1;
    if (!ckt->CKTkluMODE || !ckt->CKTmatrix || !ckt->CKTmatrix->SMPkluMatrix)
        can_partition = 0;
    if (ckt->CKTsenInfo != NULL || ckt->CKTprobeOnlyMode == 3)
        can_partition = 0;
#ifdef XSPICE
    if (ckt->evt && ckt->evt->counts.num_insts > 0)
        can_partition = 0;
#endif

    if (can_partition) {
        double t0 = lat_mono_sec();
        eng->graph = lat_graph_build(ckt, &eng->cfg);
        eng->stats.time_partition_s = lat_mono_sec() - t0;

        if (eng->cfg.debug && eng->graph)
            lat_graph_print_summary(eng->graph, stderr);

        if (eng->graph && eng->graph->eligible && eng->graph->n_parts > 0) {
            lat_index_global_timevar_sources(impl, ckt);

            /* Defensive KCL check: verify no dynamic non-rail, non-source hub
             * node was left unowned (node_to_part[u] < 0), which would freeze it. */
            int unowned_dyn_hubs = 0;
            for (int u = 1; u <= eng->graph->n_rhs; u++) {
                if (eng->graph->is_hub[u] && !eng->graph->is_rail[u] &&
                    eng->graph->node_to_part[u] < 0 &&
                    (!impl->node_to_gsrc || impl->node_to_gsrc[u] < 0))
                {
                    unowned_dyn_hubs++;
                }
            }
            if (unowned_dyn_hubs > 0) {
                eng->graph->eligible = 0;
                snprintf(eng->graph->ineligible_reason,
                         sizeof(eng->graph->ineligible_reason),
                         "unowned dynamic hub nodes (%d)", unowned_dyn_hubs);
            }
        }

        if (eng->graph && eng->graph->eligible && eng->graph->n_parts > 0) {
            /* Configure accuracy-aware sync period & abort tolerance */
            int def_period = (eng->graph->n_analog_parts > 0) ? 4 : 8;
            impl->sync_period_max = lat_env_int("NGSPICE_LAT_SYNC_PERIOD", def_period);
            if (impl->sync_period_max < 1)
                impl->sync_period_max = 1;
            impl->sync_period = impl->sync_period_max;

            double def_sync_tol = (eng->graph->n_analog_parts > 0) ? 1.0e-3 : 5.0e-3;
            impl->sync_abort_v = lat_env_double("NGSPICE_LAT_SYNC_TOL", def_sync_tol);
            if (impl->sync_abort_v <= 0.0)
                impl->sync_abort_v = def_sync_tol;

            double t1 = lat_mono_sec();
            eng->sub = lat_subsolver_init(ckt, eng->graph, &eng->cfg);
            eng->stats.time_subsolver_init_s = lat_mono_sec() - t1;

            if (eng->sub) {
                int np = eng->graph->n_parts;
                int nr = eng->graph->n_rhs;

                eng->active_list      = (int *)calloc((size_t)np, sizeof(int));
                eng->next_active_list = (int *)calloc((size_t)np, sizeof(int));
                eng->in_queue         = (unsigned char *)calloc((size_t)np, sizeof(unsigned char));
                eng->woken_mark       = (unsigned char *)calloc((size_t)np, sizeof(unsigned char));
                eng->next_time        = (double *)calloc((size_t)np, sizeof(double));
                eng->heap_pos         = (int *)malloc((size_t)np * sizeof(int));
                eng->heap_part        = (int *)calloc((size_t)np, sizeof(int));

                eng->v_sync           = (double *)calloc((size_t)(nr + 1), sizeof(double));
                eng->v_sync_prev      = (double *)calloc((size_t)(nr + 1), sizeof(double));
                eng->t_node_last      = (double *)calloc((size_t)(nr + 1), sizeof(double));

                impl->substeps_in_win = (int *)calloc((size_t)np, sizeof(int));
                impl->batch_mark      = (unsigned char *)calloc((size_t)np, sizeof(unsigned char));
                impl->src_active_win  = (unsigned char *)calloc((size_t)np, sizeof(unsigned char));
                impl->snap_saved      = (unsigned char *)calloc((size_t)np, sizeof(unsigned char));
                impl->snap_list       = (int *)calloc((size_t)np, sizeof(int));
                impl->batch_out       = (LatStepOut *)calloc((size_t)np, sizeof(LatStepOut));
                impl->batch_dt_used   = (double *)calloc((size_t)np, sizeof(double));
                impl->batch_t_prev    = (double *)calloc((size_t)np, sizeof(double));
                impl->batch_t_tgt     = (double *)calloc((size_t)np, sizeof(double));

                impl->saved_status    = (LatPartStatus *)calloc((size_t)np, sizeof(LatPartStatus));
                impl->saved_streak    = (int *)calloc((size_t)np, sizeof(int));
                impl->saved_dt_next   = (double *)calloc((size_t)np, sizeof(double));
                impl->saved_lu_valid  = (int *)calloc((size_t)np, sizeof(int));
                impl->part_port_moved = (unsigned char *)calloc((size_t)np, sizeof(unsigned char));

                impl->v_tmp_sync      = (double *)calloc((size_t)(nr + 1), sizeof(double));

                if (eng->active_list && eng->next_active_list && eng->in_queue &&
                    eng->woken_mark && eng->next_time && eng->heap_pos && eng->heap_part &&
                    eng->v_sync && eng->v_sync_prev && eng->t_node_last &&
                    impl->substeps_in_win && impl->batch_mark && impl->src_active_win &&
                    impl->snap_saved && impl->snap_list &&
                    impl->batch_out && impl->batch_dt_used && impl->batch_t_prev &&
                    impl->batch_t_tgt && impl->saved_status && impl->saved_streak &&
                    impl->saved_dt_next && impl->saved_lu_valid && impl->part_port_moved &&
                    impl->v_tmp_sync)
                {
                    for (int k = 0; k < np; k++)
                        eng->heap_pos[k] = -1;
                    eng->active = 1;
                }
            }
        }
    }

    eng->initialized = 1;
    return eng;
}

void
lat_engine_destroy(LatEngine *eng)
{
    if (!eng)
        return;
    LatEngineImpl *impl = (LatEngineImpl *)eng;

    free(eng->active_list);
    free(eng->next_active_list);
    free(eng->in_queue);
    free(eng->woken_mark);
    free(eng->next_time);
    free(eng->heap_pos);
    free(eng->heap_part);
    free(eng->v_sync);
    free(eng->v_sync_prev);
    free(eng->t_node_last);

    free(impl->substeps_in_win);
    free(impl->batch_mark);
    free(impl->src_active_win);
    free(impl->snap_saved);
    free(impl->snap_list);
    free(impl->batch_out);
    free(impl->batch_dt_used);
    free(impl->batch_t_prev);
    free(impl->batch_t_tgt);

    free(impl->saved_status);
    free(impl->saved_streak);
    free(impl->saved_dt_next);
    free(impl->saved_lu_valid);
    free(impl->part_port_moved);

    free(impl->global_srcs);
    free(impl->node_to_gsrc);
    free(impl->v_tmp_sync);

    if (eng->sub)
        lat_subsolver_destroy(eng->sub);
    if (eng->graph)
        lat_graph_destroy(eng->graph);

    free(impl);
}

void
lat_engine_sync_dcop(LatEngine *eng, CKTcircuit *ckt)
{
    if (!eng || !eng->active || !eng->graph || !eng->sub || !ckt || !ckt->CKTrhsOld)
        return;
    LatEngineImpl *impl = (LatEngineImpl *)eng;

    double t_now = ckt->CKTtime;
    eng->t_sync = t_now;
    eng->dt_sync_prev = 0.0;
    impl->states_dirty = 0;
    impl->subsolver_stale = 0;
    impl->unsynced_wins = 0;
    impl->consec_fallbacks = 0;
    impl->cooldown_rem = 0;
    impl->t_last_global_sync = t_now;

    int n_rhs = eng->graph->n_rhs;
    int mat_sz = ckt->CKTmatrix ? SMPmatSize(ckt->CKTmatrix) : (ckt->CKTmaxEqNum - 1);
    int copy_n = (n_rhs + 1 < mat_sz + 1) ? (n_rhs + 1) : (mat_sz + 1);
    if (copy_n > 0) {
        memcpy(eng->v_sync, ckt->CKTrhsOld, (size_t)copy_n * sizeof(double));
        eng->v_sync[0] = 0.0;
        memcpy(eng->v_sync_prev, eng->v_sync, (size_t)copy_n * sizeof(double));
    }
    for (int i = 0; i <= n_rhs; i++)
        eng->t_node_last[i] = t_now;

    lat_subsolver_sync_from_ckt(eng->sub, ckt, t_now);

    double dt_init = (ckt->CKTdelta > ckt->CKTdelmin) ? ckt->CKTdelta : ckt->CKTstep;
    if (dt_init <= 0.0)
        dt_init = ckt->CKTmaxStep;
    for (int k = 0; k < eng->graph->n_parts; k++) {
        LatPartSolver *ps = &eng->sub->solvers[k];
        ps->state.status = LAT_STATUS_ACTIVE;
        ps->state.quiet_streak = 0;
        if (ps->state.dt_next <= 0.0)
            ps->state.dt_next = dt_init;
    }
}

/* =========================================================================
 * Core Multirate Event-Driven Macro-Window Execution: lat_engine_step()
 * ========================================================================= */

LatEngineStepStatus
lat_engine_step(LatEngine *eng,
                CKTcircuit *ckt,
                double t_win_end,
                double *t_reached_out,
                double *dt_next_out)
{
    if (!eng || !eng->active || !eng->graph || !eng->sub || !ckt || !ckt->CKTrhsOld)
        return LAT_ENG_FALLBACK;

    LatEngineImpl *impl = (LatEngineImpl *)eng;
    const LatPartitionGraph *g = eng->graph;
    LatSubsolverCtx *sub = eng->sub;
    const LatConfig *cfg = &eng->cfg;
    const int n_parts = g->n_parts;
    const int n_rhs = g->n_rhs;

    double t0 = ckt->CKTtime;
    double win_dt = t_win_end - t0;
    if (win_dt <= ckt->CKTdelmin || win_dt <= 0.0)
        return LAT_ENG_FALLBACK;

    int mat_sz = SMPmatSize(ckt->CKTmatrix);
    int copy_n = (n_rhs + 1 < mat_sz + 1) ? (n_rhs + 1) : (mat_sz + 1);

    /* Fast O(1) exponential fallback cooldown during tightly-coupled analog bursts */
    if (impl->cooldown_rem > 0) {
        if (impl->cooldown_rem == 1 && copy_n > 0) {
            /* Anchor v_sync on final cooldown step so next step has a clean 1-step delta */
            memcpy(eng->v_sync, ckt->CKTrhsOld, (size_t)copy_n * sizeof(double));
            eng->v_sync[0] = 0.0;
            eng->t_sync = t0;
        }
        impl->cooldown_rem--;
        impl->subsolver_stale = 1;
        impl->states_dirty = 0;
        impl->unsynced_wins = 0;
        return LAT_ENG_FALLBACK;
    }

    double wall_start = lat_mono_sec();
    eng->window_epoch++;

    /* ---------------------------------------------------------------------
     * Step 0: If DCtran advanced globally since our last sync, update lightweight
     * quiescence streaks FIRST (avoiding O(N) device-state sync if dense!).
     * --------------------------------------------------------------------- */
    if (fabs(t0 - eng->t_sync) > 1.0e-18 * (fabs(t0) + fabs(eng->t_sync) + 1.0)) {
        lat_update_quiescence_from_global(impl, ckt, t0, copy_n);
    }

    /* ---------------------------------------------------------------------
     * Step 1: Reset per-window tracking (lazy snapshots saved on demand!)
     * --------------------------------------------------------------------- */
    lat_heap_clear(eng);
    lat_clear_window_touches(impl);
    memset(eng->woken_mark, 0, (size_t)n_parts);
    memset(impl->src_active_win, 0, (size_t)n_parts);

    /* ---------------------------------------------------------------------
     * Step 2: Detect time-varying independent sources changing in [t0, t_win_end]
     * --------------------------------------------------------------------- */
    double src_v_tol = 0.25 * cfg->v_wake;
    for (int i = 0; i < impl->n_global_srcs; i++) {
        const LatGlobalSrc *gs = &impl->global_srcs[i];
        int u = gs->node;
        double v_ref = (u > 0 && u <= n_rhs) ? (gs->sign * eng->v_sync[u]) : 0.0;
        if (lat_src_varies_in_window(ckt, &gs->dref, t0, t_win_end, src_v_tol, v_ref, 1)) {
            int owner = (u > 0 && u <= n_rhs) ? g->node_to_part[u] : -1;
            if (owner >= 0 && owner < n_parts) {
                impl->src_active_win[owner] = 1;
                if (sub->solvers[owner].state.status == LAT_STATUS_LATENT) {
                    sub->solvers[owner].state.status = LAT_STATUS_ACTIVE;
                    sub->solvers[owner].stat_wake_events++;
                    eng->stats.wake_events++;
                }
                sub->solvers[owner].state.quiet_streak = 0;
                eng->woken_mark[owner] = 1;
            }
            if (u > 0 && u <= n_rhs) {
                int f0 = g->node_fanout_ptr[u];
                int f1 = g->node_fanout_ptr[u + 1];
                for (int fi = f0; fi < f1; fi++) {
                    int dst = g->node_fanout_part[fi];
                    if (dst >= 0 && dst < n_parts) {
                        if (sub->solvers[dst].state.status == LAT_STATUS_LATENT) {
                            sub->solvers[dst].state.status = LAT_STATUS_ACTIVE;
                            sub->solvers[dst].stat_wake_events++;
                            eng->stats.wake_events++;
                        }
                        sub->solvers[dst].state.quiet_streak = 0;
                        eng->woken_mark[dst] = 1;
                    }
                }
            }
        }
    }

    for (int k = 0; k < n_parts; k++) {
        const LatPartition *part = &g->parts[k];
        if (!part->has_timevar_src)
            continue;
        for (int di = 0; di < part->n_devs; di++) {
            const LatDevRef *dref = &part->devs[di];
            if (!(dref->flags & LAT_DEV_FLAG_TIMEVAR))
                continue;
            double tol = (dref->kind == LAT_DEV_ISRC) ? (0.25 * cfg->i_lat) : src_v_tol;
            if (lat_src_varies_in_window(ckt, dref, t0, t_win_end, tol, 0.0, 0)) {
                impl->src_active_win[k] = 1;
                if (sub->solvers[k].state.status == LAT_STATUS_LATENT) {
                    sub->solvers[k].state.status = LAT_STATUS_ACTIVE;
                    sub->solvers[k].stat_wake_events++;
                    eng->stats.wake_events++;
                }
                sub->solvers[k].state.quiet_streak = 0;
                eng->woken_mark[k] = 1;
                break;
            }
        }
    }

    /* ---------------------------------------------------------------------
     * Step 3: Count active partitions & apply dynamic hybrid active-frac gate.
     * When > max_active_frac of the circuit is switching simultaneously (e.g.
     * global clock edge), bypass scalar subsolver immediately so DCtran uses
     * vectorized SIMD + KLU; engage multirate whenever circuit is sparse!
     * --------------------------------------------------------------------- */
    int n_init_active = 0;
    for (int k = 0; k < n_parts; k++) {
        if (g->parts[k].pclass == LAT_CLASS_ANALOG)
            sub->solvers[k].state.status = LAT_STATUS_ACTIVE;
        if (sub->solvers[k].state.status != LAT_STATUS_LATENT)
            n_init_active++;
    }

    int active_cap = (int)(impl->max_active_frac * (double)n_parts);
    if (active_cap < 1)
        active_cap = 1;
    if (n_init_active > active_cap) {
        if (impl->states_dirty) {
            lat_resync_global_states(ckt, t0, eng->v_sync, n_rhs);
            ckt->CKTorder = 1;
            impl->states_dirty = 0;
            impl->unsynced_wins = 0;
        }
        eng->stats.macro_fallbacks++;
        eng->stats.time_total_s += lat_mono_sec() - wall_start;
        return LAT_ENG_FALLBACK;
    }

    /* Circuit is sparse: lazily sync subsolver state once before stepping */
    if (impl->subsolver_stale) {
        lat_sync_subsolver_lazy(impl, ckt, t0);
    }

    /* Seed indexed min-heap with initially ACTIVE partitions */
    for (int k = 0; k < n_parts; k++) {
        LatPartSolver *ps = &sub->solvers[k];
        if (ps->state.status != LAT_STATUS_LATENT) {
            ps->state.t_curr = t0;
            double dt_k = ps->state.dt_next;
            if (dt_k <= 0.0 || dt_k > win_dt)
                dt_k = win_dt;
            if (dt_k < ckt->CKTdelmin)
                dt_k = ckt->CKTdelmin;
            double t_next = t0 + dt_k;
            if (t_next > t_win_end || (t_win_end - t_next) < 0.25 * dt_k)
                t_next = t_win_end;
            lat_heap_push_or_update(eng, k, t_next);
        }
    }

    /* ---------------------------------------------------------------------
     * Step 4: Parallel Time-Window Event-Driven Wavefront Execution
     * --------------------------------------------------------------------- */
    double subsolve_t0 = lat_mono_sec();
    int abort_fallback = 0;
    int need_feedback_sync = 0;
    int analog_moved = 0;
    int max_substeps_taken = 0;
    double min_active_dt_next = win_dt * 2.0;
    double min_last_dt_used = win_dt;
    int any_active_stepped = 0;
    int wavefront_guard = 0;
    const int max_wavefronts = cfg->max_macro_substeps * (n_parts + 16);
    int cascade_cap = (int)(0.65 * (double)n_parts);
    if (cascade_cap < active_cap + 8)
        cascade_cap = active_cap + 8;

    while (eng->heap_size > 0 && !abort_fallback) {
        if (++wavefront_guard > max_wavefronts) {
            abort_fallback = 1;
            break;
        }

        /* Pop root partition and gather a dependency-free parallel wavefront batch */
        int p0 = lat_heap_pop(eng);
        double t_min = eng->next_time[p0];
        double dt0 = t_min - sub->solvers[p0].state.t_curr;
        if (dt0 < ckt->CKTdelmin)
            dt0 = ckt->CKTdelmin;
        double lookahead_horizon = t_min + cfg->lookahead_ratio * dt0;
        if (lookahead_horizon > t_win_end)
            lookahead_horizon = t_win_end;

        int batch_n = 0;
        eng->active_list[batch_n++] = p0;
        impl->batch_mark[p0] = 1;

        int deferred_n = 0;
        while (eng->heap_size > 0) {
            int p = eng->heap_part[0];
            if (eng->next_time[p] > lookahead_horizon + 1.0e-18)
                break;

            int has_dep = 0;
            int fi0 = g->fanin_ptr[p];
            int fi1 = g->fanin_ptr[p + 1];
            for (int fi = fi0; fi < fi1; fi++) {
                int drv = g->fanin_idx[fi];
                if (drv >= 0 && drv < n_parts && impl->batch_mark[drv]) {
                    has_dep = 1;
                    break;
                }
            }
            if (has_dep) {
                if (deferred_n >= 32 || batch_n >= 256)
                    break;
                (void)lat_heap_pop(eng);
                eng->next_active_list[deferred_n++] = p;
                continue;
            }

            (void)lat_heap_pop(eng);
            eng->active_list[batch_n++] = p;
            impl->batch_mark[p] = 1;
        }

        for (int di = 0; di < deferred_n; di++) {
            int p = eng->next_active_list[di];
            lat_heap_push_or_update(eng, p, eng->next_time[p]);
        }

        /* Lazily save window snapshot only for partitions about to step */
        for (int bi = 0; bi < batch_n; bi++) {
            int p = eng->active_list[bi];
            lat_ensure_part_snapshot(impl, p, t0);
            double tc = sub->solvers[p].state.t_curr;
            double tt = eng->next_time[p];
            if (tt > t_win_end)
                tt = t_win_end;
            impl->batch_t_prev[bi]  = tc;
            impl->batch_t_tgt[bi]   = tt;
            impl->batch_dt_used[bi] = tt - tc;
        }

        /* If cascading wake-ups turned this into a full-chip wave, switch to global */
        if (impl->snap_cnt > cascade_cap && n_parts > 32) {
            for (int bi = 0; bi < batch_n; bi++)
                impl->batch_mark[eng->active_list[bi]] = 0;
            abort_fallback = 1;
            break;
        }

        /* Execute batch: 100% race-free parallel OpenMP when batch_n >= 4 */
#ifdef USE_OMP
        int run_par = (cfg->use_mt && batch_n >= 4 && omp_get_max_threads() > 1 && !omp_in_parallel());
        if (run_par) {
            #pragma omp parallel for schedule(dynamic, 1)
            for (int bi = 0; bi < batch_n; bi++) {
                int p = eng->active_list[bi];
                LatPartSolver *ps = &sub->solvers[p];
                double tt = impl->batch_t_tgt[bi];
                double dt = impl->batch_dt_used[bi];
                if (dt <= 0.0) {
                    memset(&impl->batch_out[bi], 0, sizeof(LatStepOut));
                    impl->batch_out[bi].status = LAT_STEP_OK;
                    impl->batch_out[bi].dt_next = ps->state.dt_next;
                    impl->batch_out[bi].is_quiet = 1;
                    continue;
                }
                lat_fill_port_voltages(impl, ckt, p, tt, ps->port_v);
                lat_part_step(ckt, cfg, g, ps, tt, dt, ps->port_v, &impl->batch_out[bi]);
            }
        } else
#endif
        {
            for (int bi = 0; bi < batch_n; bi++) {
                int p = eng->active_list[bi];
                LatPartSolver *ps = &sub->solvers[p];
                double tt = impl->batch_t_tgt[bi];
                double dt = impl->batch_dt_used[bi];
                if (dt <= 0.0) {
                    memset(&impl->batch_out[bi], 0, sizeof(LatStepOut));
                    impl->batch_out[bi].status = LAT_STEP_OK;
                    impl->batch_out[bi].dt_next = ps->state.dt_next;
                    impl->batch_out[bi].is_quiet = 1;
                    continue;
                }
                lat_fill_port_voltages(impl, ckt, p, tt, ps->port_v);
                lat_part_step(ckt, cfg, g, ps, tt, dt, ps->port_v, &impl->batch_out[bi]);
            }
        }

        for (int bi = 0; bi < batch_n; bi++)
            impl->batch_mark[eng->active_list[bi]] = 0;

        /* Serial post-batch processing: commit, retry, wake fanout, or freeze */
        for (int bi = 0; bi < batch_n; bi++) {
            int p = eng->active_list[bi];
            const LatPartition *part = &g->parts[p];
            LatPartSolver *ps = &sub->solvers[p];
            const LatStepOut *out = &impl->batch_out[bi];
            double t_prev_p = impl->batch_t_prev[bi];
            double t_tgt    = impl->batch_t_tgt[bi];
            double dt_used  = impl->batch_dt_used[bi];

            if (dt_used <= 0.0)
                continue;

            eng->stats.newton_iters_total += (unsigned long long)out->newton_iters;

            if (out->status == LAT_STEP_FALLBACK_GLOBAL || out->status == LAT_STEP_ERROR) {
                abort_fallback = 1;
                break;
            }

            if (out->status == LAT_STEP_RETRY_SMALLER_DT) {
                eng->stats.part_steps_rejected++;
                impl->substeps_in_win[p]++;

                double dt_retry = out->dt_next;
                if (dt_retry <= 0.0 || dt_retry >= 0.8 * dt_used)
                    dt_retry = 0.5 * dt_used;
                if (dt_retry <= ckt->CKTdelmin || impl->substeps_in_win[p] > cfg->max_macro_substeps) {
                    abort_fallback = 1;
                    break;
                }
                lat_heap_push_or_update(eng, p, t_prev_p + dt_retry);
                continue;
            }

            /* Step accepted (LAT_STEP_OK) */
            any_active_stepped = 1;
            eng->stats.part_steps_accepted++;
            impl->substeps_in_win[p]++;
            if (impl->substeps_in_win[p] > max_substeps_taken)
                max_substeps_taken = impl->substeps_in_win[p];

            double dt_rec = (out->dt_next > ckt->CKTdelmin) ? out->dt_next : dt_used;
            lat_part_commit_step(ps, t_tgt, dt_used, dt_rec);

            if (dt_rec < min_active_dt_next)
                min_active_dt_next = dt_rec;
            if (dt_used < min_last_dt_used)
                min_last_dt_used = dt_used;

            if (part->pclass == LAT_CLASS_ANALOG && out->max_dv > cfg->v_wake)
                analog_moved = 1;

            /* Selective-trace fanout wake-up */
            if (out->max_port_dv > cfg->v_wake || out->max_dv > cfg->v_wake) {
                if (ps->state.v_wake_ref && ps->state.v_curr && ps->n_int > 0)
                    memcpy(ps->state.v_wake_ref, ps->state.v_curr,
                           (size_t)ps->n_int * sizeof(double));

                int fo0 = g->fanout_ptr[p];
                int fo1 = g->fanout_ptr[p + 1];
                for (int fi = fo0; fi < fo1; fi++) {
                    int dst = g->fanout_idx[fi];
                    if (dst == p || dst < 0 || dst >= n_parts)
                        continue;
                    LatPartSolver *ps_dst = &sub->solvers[dst];
                    if (ps_dst->state.status == LAT_STATUS_LATENT)
                        ps_dst->state.t_curr = t0;
                    if (ps_dst->state.status != LAT_STATUS_LATENT &&
                        ps_dst->state.t_curr > t_tgt + 1.0e-18)
                    {
                        need_feedback_sync = 1;
                        ps_dst->state.quiet_streak = 0;
                        eng->woken_mark[dst] = 1;
                    } else {
                        lat_wake_partition(impl, dst, t_prev_p, dt_used, t_win_end);
                    }
                }
            }

            /* Latency freezing check */
            if (out->is_quiet && out->max_dv <= cfg->v_lat) {
                ps->state.quiet_streak++;
            } else {
                ps->state.quiet_streak = 0;
            }

            int can_freeze = (ps->state.quiet_streak >= cfg->lat_streak &&
                              part->pclass != LAT_CLASS_ANALOG &&
                              !impl->src_active_win[p] &&
                              !eng->woken_mark[p]);
            if (can_freeze) {
                ps->state.status = LAT_STATUS_LATENT;
                eng->stats.freeze_events++;
                continue;
            }

            /* Reschedule if partition has not yet reached t_win_end */
            if (t_tgt < t_win_end - 1.0e-18 * (fabs(t_win_end) + 1.0)) {
                if (impl->substeps_in_win[p] >= cfg->max_macro_substeps) {
                    abort_fallback = 1;
                    break;
                }
                double rem = t_win_end - t_tgt;
                double dt_next_p = dt_rec;
                if (dt_next_p < ckt->CKTdelmin)
                    dt_next_p = ckt->CKTdelmin;
                double t_next_p;
                if (rem <= 1.25 * dt_next_p)
                    t_next_p = t_win_end;
                else
                    t_next_p = t_tgt + dt_next_p;
                lat_heap_push_or_update(eng, p, t_next_p);
            }
        }
    }

    eng->stats.time_subsolve_s += lat_mono_sec() - subsolve_t0;

    /* ---------------------------------------------------------------------
     * Handle Abort / Rollback -> Clean Global Fallback
     * --------------------------------------------------------------------- */
    if (abort_fallback) {
        lat_heap_clear(eng);
        lat_rollback_touched_parts(impl);
        if (impl->states_dirty) {
            lat_resync_global_states(ckt, t0, eng->v_sync, n_rhs);
            ckt->CKTorder = 1;
            impl->states_dirty = 0;
            impl->unsynced_wins = 0;
        } else if (copy_n > 0) {
            memcpy(ckt->CKTrhsOld, eng->v_sync, (size_t)copy_n * sizeof(double));
            ckt->CKTrhsOld[0] = 0.0;
        }
        ckt->CKTtime = t0;
        lat_trigger_fallback_cooldown(impl);
        eng->stats.macro_fallbacks++;
        eng->stats.time_total_s += lat_mono_sec() - wall_start;
        return LAT_ENG_FALLBACK;
    }

    /* ---------------------------------------------------------------------
     * Step 5: Export Multirate Solution & Adaptive Global KCL Sync Verify
     * --------------------------------------------------------------------- */
    lat_export_active_solution(impl, ckt, t_win_end);

    int at_final_or_brk = (ckt->CKTbreak != 0 ||
                           AlmostEqualUlps(t_win_end, ckt->CKTfinalTime, 100) ||
                           (ckt->CKTbreaks && AlmostEqualUlps(t_win_end, ckt->CKTbreaks[0], 100)));

    int do_global_sync = 0;
    if (cfg->sync_verify >= 2) {
        do_global_sync = 1;
    } else if (cfg->sync_verify == 1) {
        if (need_feedback_sync || analog_moved || at_final_or_brk ||
            impl->unsynced_wins + 1 >= (unsigned long long)impl->sync_period)
        {
            do_global_sync = 1;
        }
    }

    if (do_global_sync) {
        double sync_t0 = lat_mono_sec();

        if (copy_n > 0)
            memcpy(impl->v_tmp_sync, ckt->CKTrhsOld, (size_t)copy_n * sizeof(double));

        double saved_delta_old[7];
        memcpy(saved_delta_old, ckt->CKTdeltaOld, sizeof(saved_delta_old));
        double saved_delta = ckt->CKTdelta;
        int    saved_order = ckt->CKTorder;
        long   saved_mode  = ckt->CKTmode;
        int    rot_ord     = ckt->CKTmaxOrder;
        if (rot_ord < 1) rot_ord = 1;
        if (rot_ord > 6) rot_ord = 6;

        /* When states_dirty == 0, global CKTstates[0..3] are ALREADY exact at t0!
         * NEVER overwrite CKTstates before NIiter succeeds so a rejected sync can
         * un-rotate CKTstates and restore CKTorder 100% bit-identically.
         * Only resync CKTstates at t_prev_sync when states_dirty == 1 (after pure-MR windows). */
        double dt_sync = win_dt;
        int resynced_for_slice = 0;
        if (impl->states_dirty) {
            if (max_substeps_taken > 1 && min_last_dt_used > ckt->CKTdelmin &&
                min_last_dt_used < win_dt)
            {
                dt_sync = min_last_dt_used;
            }
            double t_prev_sync = t_win_end - dt_sync;
            if (t_prev_sync < t0) {
                t_prev_sync = t0;
                dt_sync = t_win_end - t0;
            }
            lat_export_active_solution(impl, ckt, t_prev_sync);
            lat_resync_global_states(ckt, t_prev_sync, ckt->CKTrhsOld, n_rhs);
            ckt->CKTorder = 1;
            resynced_for_slice = 1;
        }

        for (int i = 5; i >= 0; i--)
            ckt->CKTdeltaOld[i + 1] = ckt->CKTdeltaOld[i];
        ckt->CKTdeltaOld[0] = dt_sync;
        lat_rotate_ckt_states_fwd(ckt, rot_ord);

        if (copy_n > 0) {
            memcpy(ckt->CKTrhsOld, impl->v_tmp_sync, (size_t)copy_n * sizeof(double));
            ckt->CKTrhsOld[0] = 0.0;
        }
        ckt->CKTtime  = t_win_end;
        ckt->CKTdelta = dt_sync;
        ckt->CKTmode  = (saved_mode & MODEUIC) | MODETRAN | MODEINITFLOAT;
        NIcomCof(ckt);

        int it_before = ckt->CKTstat->STATnumIter;
        int sync_max_it = (ckt->CKTtranMaxIter < 12) ? ckt->CKTtranMaxIter : 12;
        int conv = NIiter(ckt, sync_max_it);
        int it_used = ckt->CKTstat->STATnumIter - it_before;
        eng->stats.macro_sync_iters += (unsigned long long)(it_used > 0 ? it_used : 0);

        double max_sync_corr = 0.0;
        if (conv == 0 && copy_n > 0) {
            const unsigned char *is_v = (ckt->CKTnodeIsVolt && ckt->CKTnodeIsVoltSize >= copy_n - 1)
                                        ? ckt->CKTnodeIsVolt : NULL;
            for (int u = 1; u < copy_n; u++) {
                if (is_v && !is_v[u])
                    continue;
                double d = fabs(ckt->CKTrhsOld[u] - impl->v_tmp_sync[u]);
                if (d > max_sync_corr)
                    max_sync_corr = d;
            }
        }

        eng->stats.time_sync_s += lat_mono_sec() - sync_t0;

        if (conv != 0 || max_sync_corr > impl->sync_abort_v) {
            lat_rotate_ckt_states_bwd(ckt, rot_ord);
            memcpy(ckt->CKTdeltaOld, saved_delta_old, sizeof(saved_delta_old));
            ckt->CKTdelta = saved_delta;
            ckt->CKTorder = saved_order;
            ckt->CKTmode  = saved_mode;
            ckt->CKTtime  = t0;

            lat_rollback_touched_parts(impl);

            if (impl->states_dirty || resynced_for_slice) {
                lat_resync_global_states(ckt, t0, eng->v_sync, n_rhs);
                ckt->CKTorder = 1;
                impl->states_dirty = 0;
                impl->unsynced_wins = 0;
            } else if (copy_n > 0) {
                memcpy(ckt->CKTrhsOld, eng->v_sync, (size_t)copy_n * sizeof(double));
                ckt->CKTrhsOld[0] = 0.0;
            }

            if (impl->sync_period > 1)
                impl->sync_period = (impl->sync_period + 1) / 2;

            lat_trigger_fallback_cooldown(impl);
            eng->stats.macro_fallbacks++;
            eng->stats.time_total_s += lat_mono_sec() - wall_start;
            return LAT_ENG_FALLBACK;
        }

        if (copy_n > 0 && ckt->CKTrhs) {
            memcpy(ckt->CKTrhs, ckt->CKTrhsOld, (size_t)copy_n * sizeof(double));
            ckt->CKTrhs[0] = 0.0;
        }

        /* Re-anchor partitions to exact KCL WITHOUT wiping latent streaks or LU caches! */
        lat_reanchor_after_global_sync(impl, ckt, t_win_end, copy_n);
        impl->states_dirty = 0;
        impl->unsynced_wins = 0;
        impl->t_last_global_sync = t_win_end;

        if (max_sync_corr <= 0.25 * impl->sync_abort_v && impl->sync_period < impl->sync_period_max)
            impl->sync_period++;
        else if (max_sync_corr > 0.6 * impl->sync_abort_v && impl->sync_period > 1)
            impl->sync_period = (impl->sync_period + 1) / 2;
    } else {
        impl->states_dirty = 1;
        impl->unsynced_wins++;
        ckt->CKTtime = t_win_end;
    }

    /* ---------------------------------------------------------------------
     * Step 6: Account Latent Skips, Synced Node Snapshots & Next Window dt
     * --------------------------------------------------------------------- */
    int n_skipped_win = n_parts - impl->snap_cnt;
    if (n_skipped_win > 0)
        eng->stats.part_steps_latent_skipped += (unsigned long long)n_skipped_win;

    for (int k = 0; k < n_parts; k++) {
        LatPartSolver *ps = &sub->solvers[k];
        if (!impl->snap_saved[k] && ps->state.status == LAT_STATUS_LATENT)
            ps->stat_latent_skips++;
        ps->state.t_curr = t_win_end;
    }

    if (copy_n > 0) {
        memcpy(eng->v_sync_prev, eng->v_sync, (size_t)copy_n * sizeof(double));
        memcpy(eng->v_sync, ckt->CKTrhsOld, (size_t)copy_n * sizeof(double));
        eng->v_sync[0] = 0.0;
    }
    eng->t_sync = t_win_end;
    eng->dt_sync_prev = win_dt;
    impl->consec_fallbacks = 0;
    impl->cooldown_rem = 0;
    eng->stats.macro_windows++;

    /* Smooth macro-window timestep recommendation */
    double dt_next_rec;
    if (!any_active_stepped) {
        dt_next_rec = 2.0 * win_dt;
    } else if (max_substeps_taken <= 2) {
        dt_next_rec = (min_active_dt_next > win_dt) ? min_active_dt_next : (1.5 * win_dt);
        if (dt_next_rec > 2.0 * win_dt)
            dt_next_rec = 2.0 * win_dt;
    } else {
        dt_next_rec = 4.0 * min_active_dt_next;
        if (dt_next_rec < win_dt)
            dt_next_rec = win_dt;
        if (dt_next_rec > 2.0 * win_dt)
            dt_next_rec = 2.0 * win_dt;
    }
    if (ckt->CKTmaxStep > 0.0 && dt_next_rec > ckt->CKTmaxStep)
        dt_next_rec = ckt->CKTmaxStep;
    if (cfg->max_win_dt > 0.0 && dt_next_rec > cfg->max_win_dt)
        dt_next_rec = cfg->max_win_dt;
    if (dt_next_rec < ckt->CKTdelmin)
        dt_next_rec = ckt->CKTdelmin;

    if (t_reached_out)
        *t_reached_out = t_win_end;
    if (dt_next_out)
        *dt_next_out = dt_next_rec;

    eng->stats.time_total_s += lat_mono_sec() - wall_start;
    return LAT_ENG_ADVANCED;
}

/* =========================================================================
 * Telemetry & Diagnostics Printing (NGSPICE_LAT_STATS=1)
 * ========================================================================= */

void
lat_engine_print_stats(const LatEngine *eng, FILE *fp)
{
    if (!eng)
        return;
    if (!fp)
        fp = stderr;

    const LatEngineImpl *impl = (const LatEngineImpl *)eng;
    const LatPartitionGraph *g = eng->graph;
    const LatSubsolverCtx *sub = eng->sub;

    unsigned long long lu_fac = 0, lu_ref = 0, chord = 0;
    if (sub && sub->solvers) {
        for (int k = 0; k < sub->n_parts; k++) {
            lu_fac += sub->solvers[k].stat_lu_factors;
            lu_ref += sub->solvers[k].stat_lu_refactors;
            chord  += sub->solvers[k].stat_chord_reuses;
        }
    }

    unsigned long long tot_part_ops = eng->stats.part_steps_accepted +
                                      eng->stats.part_steps_latent_skipped;
    double skip_pct = (tot_part_ops > 0)
        ? (100.0 * (double)eng->stats.part_steps_latent_skipped / (double)tot_part_ops)
        : 0.0;

    fprintf(fp, "\n[LATENCY_ENGINE] active=%d", eng->active);
    if (g) {
        fprintf(fp, " eligible=%d N=%d parts=%d (dig=%d mix=%d ana=%d drv=%d) "
                    "templates=%d rails=%d hubs=%d max_part_n=%d",
                g->eligible, g->n_rhs, g->n_parts,
                g->n_digital_parts, g->n_mixed_parts, g->n_analog_parts, g->n_driver_parts,
                g->n_templates, g->n_rails, g->n_hubs, g->max_part_n_int);
        if (!g->eligible && g->ineligible_reason[0] != '\0')
            fprintf(fp, " reason=\"%s\"", g->ineligible_reason);
    }
    fprintf(fp, "\n");

    if (sub) {
        fprintf(fp, "[LATENCY_SUBSOLVER] dense_parts=%d klu_parts=%d sym_shared=%d "
                    "lu_fac=%llu lu_ref=%llu chord=%llu\n",
                sub->n_dense_parts, sub->n_klu_parts, sub->n_sym_shared,
                lu_fac, lu_ref, chord);
    }

    fprintf(fp, "[LATENCY_SCHED] windows=%llu fallbacks=%llu sync_iters=%llu "
                "part_steps(acc=%llu rej=%llu latent_skip=%llu %.1f%%) "
                "wake=%llu freeze=%llu local_nr=%llu\n",
            eng->stats.macro_windows, eng->stats.macro_fallbacks,
            eng->stats.macro_sync_iters,
            eng->stats.part_steps_accepted, eng->stats.part_steps_rejected,
            eng->stats.part_steps_latent_skipped, skip_pct,
            eng->stats.wake_events, eng->stats.freeze_events,
            eng->stats.newton_iters_total);

    fprintf(fp, "[LATENCY_TIME] part=%.4fs init=%.4fs subsolve=%.4fs sync=%.4fs total=%.4fs\n",
            eng->stats.time_partition_s, eng->stats.time_subsolver_init_s,
            eng->stats.time_subsolve_s, eng->stats.time_sync_s,
            eng->stats.time_total_s);

#if defined(KLU) && NGSPICE_OPT_GENERAL
    if (impl->ckt_ref && impl->ckt_ref->CKTmatrix && impl->ckt_ref->CKTmatrix->CKTkluMODE) {
        LatDdSolveStats dd_st;
        memset(&dd_st, 0, sizeof(dd_st));
        if (SMPkluDdGetLatencyStats(impl->ckt_ref->CKTmatrix, &dd_st) && dd_st.dom_solve_total > 0) {
            double dd_pct = 100.0 * (double)dd_st.dom_solve_skipped / (double)dd_st.dom_solve_total;
            fprintf(fp, "[LATENCY_DD] dom_solve_skipped=%llu / %llu (%.1f%%) fallback_exact=%llu\n",
                    dd_st.dom_solve_skipped, dd_st.dom_solve_total, dd_pct, dd_st.fallback_exact);
        }
    }
#endif
    fflush(fp);
}

#else /* !NGSPICE_OPT_LATENCY */

typedef int lat_scheduler_empty_tu;

#endif /* NGSPICE_OPT_LATENCY */
