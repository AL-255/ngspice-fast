/*
 * lat_periodic.c -- Pillar A: Periodic Waveform Caching, Periodic-Latency
 *                   Classification, Waveform Replay & Periodicity-Disturbance
 *                   Wake-Up Engine
 *
 * Implements the Pillar A API declared in ngspice/periodic_latency.h:
 *   1. Automatic period detection (env override, PULSE, repeating PWL, SINE,
 *      rational/harmonic multi-clock LCM, and autonomous mid-rail crossing).
 *   2. Memory-efficient, edge-preserving phase-major waveform cache with O(1)
 *      sequential cursor lookup, seamless periodic wrap-around interpolation,
 *      and sparse oscillating-node storage (0 waveform bytes for DC-latent
 *      SRAM/idle nodes on 1M+ SLS circuits).
 *   3. Period-over-period waveform classification into PER_NODE_ACTIVE,
 *      PER_NODE_DC_LATENT, PER_NODE_PER_LATENT, and PER_NODE_RAIL, with
 *      analog/ASRC tolerance tightening, finished-PWL DC promotion, floating
 *      VSRC triple closure, and wake-monitor halo marking.
 *   4. Live O(N)/O(n_osc) SIMD/OpenMP waveform replay into CKTperReplayV and
 *      CKTrhsOld, plus periodicity-disturbance wake-up (|v_j - W_j(phi)| >
 *      v_per_wake) with 2-hop BFS wake propagation through circuit adjacency.
 *
 * Strictly ISO C99 compliant; zero overhead when NGSPICE_OPT_LATENCY_PERIODIC == 0.
 */

#include "ngspice/ngspice.h"
#include "ngspice/opt_config.h"
#include "ngspice/periodic_latency.h"

#if NGSPICE_OPT_LATENCY_PERIODIC

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef USE_OMP
#include <omp.h>
#endif

#include "ngspice/devdefs.h"
#include "ngspice/compatmode.h"
#include "vsrc/vsrcdefs.h"
#include "isrc/isrcdefs.h"
#include "asrc/asrcdefs.h"
#include "vcvs/vcvsdefs.h"
#include "dio/diodefs.h"
#include "cap/capdefs.h"
#include "res/resdefs.h"
#include "bsim4v5/bsim4v5def.h"
#include "bsim4v6/bsim4v6def.h"

#if defined(KLU)
#include "ngspice/klu.h"
#endif

#ifdef XSPICE
#include "ngspice/evt.h"
#endif

/* =========================================================================
 * Internal Data Structures (stored behind PerLatEngine::extra)
 * ========================================================================= */

typedef struct PerVsrcTriple {
    int pos;
    int neg;
    int br;
} PerVsrcTriple;

typedef struct PerPwlSrc {
    int    pos;
    int    neg;
    int    br;
    double t_end;
} PerPwlSrc;

typedef struct PerAutoTrack {
    int     phase;           /* 0=scanning candidates, 1=tracking auto_node, 2=locked */
    int     scan_steps;
    double  scan_t_end;
    double *cand_vmin;       /* [n_rhs + 1] */
    double *cand_vmax;       /* [n_rhs + 1] */
    int    *cand_cross;      /* [n_rhs + 1] */
    double *cand_prev;       /* [n_rhs + 1] */
    double  last_period;
    int     period_match;
} PerAutoTrack;

/*
 * Temporary node-major Cycle-0 sparse recorder for large SLS circuits (N > 100k).
 * Records only nodes that deviate from v_dc_ref[u] by > v_dc_tol during Cycle 0,
 * then transposes into phase-major PerWaveCache::prev_v at end of Cycle 0.
 */
typedef struct PerSparseC0 {
    int     active;
    int     cap_samples;
    int     n_samples;
    double *phi;             /* [cap_samples] */
    int     n_osc;
    int     osc_cap;
    int     osc_max_cap;     /* Memory-budget cap on discovered oscillating nodes */
    int    *osc_nodes;       /* [osc_cap] */
    float  *v_f32;           /* [osc_cap * cap_samples] node-major */
    double *last_rhs;        /* [n_rhs + 1] optional prev sample for thinning */
} PerSparseC0;

/*
 * V2 Multi-Period Harmonic & Multi-Template Waveform History Slot.
 * Stores one completed cycle (up to 4 rolling cycles for 1T/2T/4T harmonic
 * lag detection AND K-state conditional template matching).
 */
#define PER_HIST_MAX_SLOTS 4

typedef struct PerHistSlot {
    int     valid;
    int     cycle_id;
    int     count;
    int     cap;
    int     stride;
    int     use_fp32;
    int     cursor;
    double *phi;             /* [cap] */
    double *v_f64;           /* [cap * stride] */
    float  *v_f32;           /* [cap * stride] */
    double *start_v;         /* [n_rhs + 1] state at cycle start (template key) */
} PerHistSlot;

typedef struct PerLatExtra {
    /* Symmetric non-rail adjacency CSR (1-based RHS node space: 0 .. n_rhs) */
    int            adj_built;
    int           *adj_ptr;          /* [n_rhs + 2] */
    int           *adj_idx;          /* [adj_nnz] */
    int            adj_nnz;

    /* Per-node auxiliary flags (1-based: 0 .. n_rhs) */
    unsigned char *is_analog;        /* 1 if connected to ASRC/VCVS/DIO or large cap */
    unsigned char *is_voltage_node;  /* 1 if SP_VOLTAGE node */
    unsigned char *is_periodic_safe; /* 1 if node matched periodic waveform */
    unsigned char *is_rc_coupled;    /* 1 if attached to floating RES or CAP >= 50fF */

    /* Compact active & wake-monitor lists for O(|A|) per-micro-step cost on 1M+ SLS */
    int           *wake_list;        /* [n_rhs + 1] */
    unsigned char *wake_has_per_nbr; /* [n_rhs + 1] 1 if wake_list node borders PER_LATENT (not just DC) */
    int            n_wake_list;
    int           *active_list;      /* [n_rhs + 1] */
    int            n_active_list;
    double        *v_max_diff_prev;  /* [n_rhs + 1] previous completed cycle's v_max_diff */
    double        *v_burst_start;    /* [n_rhs + 1] live CKTrhsOld[u] at burst entry */
    double        *v_burst_offset;   /* [n_rhs + 1] live[u] - W_prev(phi_burst_start) at burst entry */

    /* V2 CCC conducting-component grouping (Union-Find over channel/R/strong-C) */
    int            ccc_built;
    int           *ccc_ptr;          /* [n_ccc + 1] CSR into ccc_nodes */
    int           *ccc_nodes;        /* [n_ccc_nodes] 1-based node indices */

    /* V2 Multi-period harmonic bank (1T/2T/4T) & K-state template cache */
    PerHistSlot    hist[PER_HIST_MAX_SLOTS]; /* ring: hist[0] = most recent, 1 = lag-2, 2 = lag-3, 3 = lag-4 */
    int            hist_count;       /* Valid historical cycles stored (0..4) */
    double        *v_max_diff_2t;    /* [n_rhs + 1] max diff vs lag-2 (2T) */
    double        *v_max_diff_4t;    /* [n_rhs + 1] max diff vs lag-4 (4T) */
    double        *v_max_diff_tpl;   /* [n_rhs + 1] max diff vs selected template */
    unsigned char *harm_streak;      /* [n_rhs + 1] consecutive matching 2T/4T cycles */
    int            n_samples_2t;     /* Steps evaluated against lag-2 in current cycle */
    int            n_samples_4t;     /* Steps evaluated against lag-4 in current cycle */
    int            n_samples_tpl;    /* Steps evaluated against selected template in current cycle */
    double        *curr_start_v;     /* [n_rhs + 1] state at current cycle start */
    int            curr_start_valid;
    int            selected_tpl_slot;/* hist[] index of matched template for current cycle (-1 if none) */
    int            hist_alloc_ok;

    /* V2 Monotonic active mask stability (prevents KLU submatrix cache thrashing!) */
    int            wakes_this_cycle;
    int            stable_cycles;    /* Consecutive clean cycles without wake storm */

    /* Floating VSRC triples & finite non-repeating PWL sources */
    PerVsrcTriple *triples;
    int            n_triples;
    PerPwlSrc     *pwl_srcs;
    int            n_pwl_srcs;

    /* Sample-change metadata for edge-preserving thinning & compaction */
    double        *curr_sample_dv;   /* [cap_samples] */
    int            curr_started;     /* 1 once first sample of current cycle recorded */
    int            replay_in_cycle;  /* Number of replay steps during current cycle */
    double        *prev_end_v;       /* [n_rhs + 1] node values at end of previous cycle */
    int            prev_end_valid;

    /* Post-reset Cycle-0/Cycle-1 tracking (e.g. riscv_picorv32 resetn @ 30ns) */
    int            reset_in_c0;
    double         reset_phi_cutoff;
    double        *v_post_reset_diff;/* [n_rhs + 1] max diff for phi >= reset_phi_cutoff */
    double         dt_jit_override;  /* NGSPICE_PER_DT_JIT (0 => auto) */

    /* Replay state tracking */
    double         last_replay_t;
    int            last_replay_valid;
    int            sparse_replay_seeded; /* 1 once v_replay/v_replay_prev seeded from v_dc_ref */

    /* Wake BFS scratch (reused across wakes, no malloc in hot path) */
    int           *bfs_queue;        /* [n_rhs + 1] */
    unsigned char *bfs_dist;         /* [n_rhs + 1] */
    int           *woken_list;       /* [n_rhs + 1] */

    /* Config override flags */
    int            user_vtol_given;
    int            user_vwake_given;

    /* Autonomous oscillator detector */
    PerAutoTrack   auto_trk;

    /* Sparse Cycle-0 dynamic recorder */
    PerSparseC0    sc0;

    /* Cached cursor for const per_lat_eval_phase() */
    int            eval_cursor;
} PerLatExtra;

/* =========================================================================
 * Timing & Environment Helpers
 * ========================================================================= */

static double
per_mono_sec(void)
{
#ifdef CLOCK_MONOTONIC
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0)
        return (double)ts.tv_sec + (double)ts.tv_nsec * 1.0e-9;
#endif
    return (double)clock() / (double)CLOCKS_PER_SEC;
}

static int
per_env_int(const char *name, int defval)
{
    const char *s = getenv(name);
    if (!s || !*s)
        return defval;
    return atoi(s);
}

static double
per_env_double(const char *name, double defval, int *given_out)
{
    const char *s = getenv(name);
    if (!s || !*s) {
        if (given_out)
            *given_out = 0;
        return defval;
    }
    char *end = NULL;
    double v = strtod(s, &end);
    if (end != s) {
        if (given_out)
            *given_out = 1;
        return v;
    }
    if (given_out)
        *given_out = 0;
    return defval;
}

static int
per_gcd_int(int a, int b)
{
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) {
        int t = a % b;
        a = b;
        b = t;
    }
    return (a > 0) ? a : 1;
}

static const char *
per_detect_source_name(PerDetectSource src)
{
    switch (src) {
    case PER_DETECT_ENV:        return "env";
    case PER_DETECT_VSRC_PULSE: return "pulse";
    case PER_DETECT_VSRC_SINE:  return "sine";
    case PER_DETECT_MULTI_LCM:  return "multi_lcm";
    case PER_DETECT_AUTONOMOUS: return "autonomous";
    case PER_DETECT_VSRC_PWL:   return "pwl";
    default:                    return "none";
    }
}

static inline double
per_norm_phase(double t, double t0, double T)
{
    if (T <= 0.0)
        return 0.0;
    double rel = t - t0;
    double cyc = floor(rel / T + 1.0e-12);
    double phi = rel - cyc * T;
    if (phi < 0.0)
        phi = 0.0;
    if (phi >= T)
        phi = fmod(phi, T);
    if (phi < 0.0)
        phi += T;
    return phi;
}

static inline int
per_use_omp(const PerLatEngine *eng, int work)
{
#if defined(USE_OMP) && defined(_OPENMP)
    if (!eng || !eng->cfg.use_mt)
        return 0;
    return (work >= 32768 && omp_get_max_threads() > 1 && !omp_in_parallel()) ? 1 : 0;
#else
    (void)eng;
    (void)work;
    return 0;
#endif
}

/* =========================================================================
 * Public Configuration API
 * ========================================================================= */

int
per_lat_is_enabled(void)
{
    const char *no_s = getenv("NGSPICE_NO_LAT_PERIODIC");
    if (no_s && no_s[0] != '\0' && no_s[0] != '0')
        return 0;
    const char *s = getenv("NGSPICE_LAT_PERIODIC");
    if (!s || !*s)
        return 0;
    return (atoi(s) > 0) ? 1 : 0;
}

void
per_lat_config_init(PerLatConfig *cfg, const CKTcircuit *ckt)
{
    if (!cfg)
        return;
    memset(cfg, 0, sizeof(*cfg));

    cfg->enabled = per_lat_is_enabled();
    cfg->stats   = (per_env_int("NGSPICE_PER_STATS", 0) != 0) ? 1 : 0;
    cfg->debug   = (per_env_int("NGSPICE_PER_DEBUG", 0) != 0) ? 1 : 0;

    cfg->min_nodes              = per_env_int("NGSPICE_PER_MIN_N", 64);
    cfg->max_nodes              = per_env_int("NGSPICE_PER_MAX_N", 2000000);
    cfg->phase_bins             = per_env_int("NGSPICE_PER_BINS", 256);
    cfg->max_samples_per_period = per_env_int("NGSPICE_PER_MAX_SAMPLES", 512);
    cfg->max_cache_mb           = per_env_int("NGSPICE_PER_MAX_MB", 256);
    cfg->per_streak             = per_env_int("NGSPICE_PER_STREAK", 1);
    cfg->verify_interval        = per_env_int("NGSPICE_PER_VERIFY_INT", 64);
    cfg->allow_autonomous       = (per_env_int("NGSPICE_PER_AUTO", 1) != 0) ? 1 : 0;
#ifdef USE_OMP
    cfg->use_mt                 = (per_env_int("NGSPICE_PER_MT", 1) != 0) ? 1 : 0;
#else
    cfg->use_mt                 = 0;
#endif

    /* V2 Advanced Periodicity & Replay controls */
    cfg->max_harm_mult          = per_env_int("NGSPICE_PER_MAX_MULT", 1);
    cfg->max_templates          = per_env_int("NGSPICE_PER_TEMPLATES", 1);
    cfg->use_ccc_groups         = (per_env_int("NGSPICE_PER_CCC", 1) != 0) ? 1 : 0;
    cfg->use_predictor          = (per_env_int("NGSPICE_PER_PREDICT", 0) != 0) ? 1 : 0;
    cfg->max_per_burst_len      = per_env_int("NGSPICE_PER_MAX_BURST", 64);
    cfg->lu_phase_buckets       = per_env_int("NGSPICE_PER_LU_BUCKETS", 16);

    if (cfg->min_nodes < 8) cfg->min_nodes = 8;
    if (cfg->max_nodes < cfg->min_nodes) cfg->max_nodes = cfg->min_nodes;
    if (cfg->phase_bins < 16) cfg->phase_bins = 16;
    if (cfg->max_samples_per_period < 32) cfg->max_samples_per_period = 32;
    if (cfg->max_samples_per_period > 4096) cfg->max_samples_per_period = 4096;
    if (cfg->max_cache_mb < 16) cfg->max_cache_mb = 16;
    if (cfg->per_streak < 1) cfg->per_streak = 1;
    if (cfg->per_streak > 16) cfg->per_streak = 16;
    if (cfg->verify_interval < 0) cfg->verify_interval = 0;
    if (cfg->max_harm_mult < 1) cfg->max_harm_mult = 1;
    if (cfg->max_harm_mult > 4) cfg->max_harm_mult = 4;
    if (cfg->max_templates < 1) cfg->max_templates = 1;
    if (cfg->max_templates > PER_HIST_MAX_SLOTS) cfg->max_templates = PER_HIST_MAX_SLOTS;
    if (cfg->max_per_burst_len < 8) cfg->max_per_burst_len = 8;
    if (cfg->max_per_burst_len > 1024) cfg->max_per_burst_len = 1024;
    if (cfg->lu_phase_buckets < 0) cfg->lu_phase_buckets = 0;
    if (cfg->lu_phase_buckets > 32) cfg->lu_phase_buckets = 32;

    cfg->period_override = per_env_double("NGSPICE_PER_PERIOD", 0.0, NULL);
    cfg->v_per_tol       = per_env_double("NGSPICE_PER_VTOL", 5.0e-4, NULL);
    cfg->v_per_tol_analog= per_env_double("NGSPICE_PER_VTOL_ANA", 5.0e-5, NULL);
    cfg->v_per_wake      = per_env_double("NGSPICE_PER_VWAKE", 5.0e-4, NULL);
    cfg->v_dc_tol        = per_env_double("NGSPICE_PER_DC_TOL", 2.0e-5, NULL);
    cfg->edge_dv_thresh  = per_env_double("NGSPICE_PER_EDGE_DV", 1.0e-3, NULL);
    cfg->max_active_frac = per_env_double("NGSPICE_PER_MAX_ACTIVE_FRAC", 0.78, NULL);

    /* Guard sparse_mode (1.10M SLS): require tight v_dc_tol <= 1e-5V so currently-drifting
     * analog/pad nodes (moving > 10uV/step) are NEVER frozen as DC_LATENT! */
    if (ckt && ckt->CKTmaxEqNum > 100000 && cfg->v_dc_tol > 1.0e-5)
        cfg->v_dc_tol = 1.0e-5;
    if (cfg->v_per_tol <= 0.0) cfg->v_per_tol = 5.0e-4;
    if (cfg->v_per_tol_analog <= 0.0) cfg->v_per_tol_analog = 5.0e-5;
    if (cfg->v_per_wake <= 0.0) cfg->v_per_wake = 5.0e-4;
    if (cfg->v_dc_tol <= 0.0) cfg->v_dc_tol = 2.0e-5;
    if (cfg->edge_dv_thresh <= 0.0) cfg->edge_dv_thresh = 1.0e-3;
    if (cfg->max_active_frac < 0.05) cfg->max_active_frac = 0.05;
    if (cfg->max_active_frac > 0.98) cfg->max_active_frac = 0.98;
}

/* =========================================================================
 * Wave Cache & Sparse Cycle-0 Memory Management
 * ========================================================================= */

static void
per_sc0_free(PerSparseC0 *sc0)
{
    if (!sc0)
        return;
    free(sc0->phi);
    free(sc0->osc_nodes);
    free(sc0->v_f32);
    free(sc0->last_rhs);
    memset(sc0, 0, sizeof(*sc0));
}

static void
per_cache_free(PerWaveCache *wc)
{
    if (!wc)
        return;
    free(wc->osc_nodes);
    free(wc->node_to_osc);
    free(wc->v_dc_ref);
    free(wc->curr_phi);
    free(wc->curr_v_f64);
    free(wc->curr_v_f32);
    free(wc->prev_phi);
    free(wc->prev_v_f64);
    free(wc->prev_v_f32);
    memset(wc, 0, sizeof(*wc));
}

static void
per_auto_free(PerAutoTrack *at)
{
    if (!at)
        return;
    free(at->cand_vmin);
    free(at->cand_vmax);
    free(at->cand_cross);
    free(at->cand_prev);
    memset(at, 0, sizeof(*at));
}

static int
per_cache_alloc_dense(PerLatEngine *eng)
{
    PerWaveCache *wc = &eng->cache;
    PerLatExtra *ex = (PerLatExtra *)eng->extra;
    int n_rhs = eng->n_rhs;
    size_t max_bytes = (size_t)eng->cfg.max_cache_mb * (size_t)(1024ULL * 1024ULL);
    int max_s = eng->cfg.max_samples_per_period;

    /* Prefer double precision for N <= 100k when at least 128 samples fit */
    int use_fp32 = 0;
    int cap = max_s;
    size_t bytes_per_sample_f64 = 2ULL * (size_t)n_rhs * sizeof(double);
    size_t bytes_per_sample_f32 = 2ULL * (size_t)n_rhs * sizeof(float);

    if ((size_t)max_s * bytes_per_sample_f64 <= max_bytes) {
        use_fp32 = 0;
        cap = max_s;
    } else if (n_rhs <= 100000 && 128ULL * bytes_per_sample_f64 <= max_bytes) {
        use_fp32 = 0;
        cap = (int)(max_bytes / bytes_per_sample_f64);
        if (cap > max_s) cap = max_s;
        if (cap < 32) cap = 32;
    } else {
        use_fp32 = 1;
        cap = (int)(max_bytes / bytes_per_sample_f32);
        if (cap > max_s) cap = max_s;
        if (cap < 16)
            return 0;
    }

    wc->n_rhs       = n_rhs;
    wc->use_fp32    = use_fp32;
    wc->cap_samples = cap;
    wc->sparse_mode = 0;
    wc->n_osc       = 0;
    wc->curr_count  = 0;
    wc->prev_count  = 0;
    wc->ref_valid   = 0;
    wc->last_cursor = 0;

    wc->curr_phi = (double *)calloc((size_t)cap, sizeof(double));
    wc->prev_phi = (double *)calloc((size_t)cap, sizeof(double));
    ex->curr_sample_dv = (double *)calloc((size_t)cap, sizeof(double));
    if (!wc->curr_phi || !wc->prev_phi || !ex->curr_sample_dv)
        return 0;

    size_t elem_cnt = (size_t)cap * (size_t)n_rhs;
    if (!use_fp32) {
        wc->curr_v_f64 = (double *)malloc(elem_cnt * sizeof(double));
        wc->prev_v_f64 = (double *)malloc(elem_cnt * sizeof(double));
        if (!wc->curr_v_f64 || !wc->prev_v_f64)
            return 0;
        wc->cache_bytes = 2ULL * elem_cnt * sizeof(double) + 2ULL * (size_t)cap * sizeof(double);
    } else {
        wc->curr_v_f32 = (float *)malloc(elem_cnt * sizeof(float));
        wc->prev_v_f32 = (float *)malloc(elem_cnt * sizeof(float));
        if (!wc->curr_v_f32 || !wc->prev_v_f32)
            return 0;
        wc->cache_bytes = 2ULL * elem_cnt * sizeof(float) + 2ULL * (size_t)cap * sizeof(double);
    }

    return 1;
}

static int
per_cache_init_sparse(PerLatEngine *eng)
{
    PerWaveCache *wc = &eng->cache;
    PerLatExtra *ex = (PerLatExtra *)eng->extra;
    int n_rhs = eng->n_rhs;
    int cap = eng->cfg.max_samples_per_period;
    if (cap > 256)
        cap = 256; /* Bound sparse Cycle-0 node-major stride cleanly */

    wc->n_rhs       = n_rhs;
    wc->use_fp32    = 1;
    wc->cap_samples = cap;
    wc->sparse_mode = 1;
    wc->n_osc       = 0;
    wc->curr_count  = 0;
    wc->prev_count  = 0;
    wc->ref_valid   = 0;
    wc->last_cursor = 0;

    wc->node_to_osc = (int *)malloc((size_t)(n_rhs + 1) * sizeof(int));
    wc->v_dc_ref    = (double *)calloc((size_t)(n_rhs + 1), sizeof(double));
    ex->curr_sample_dv = (double *)calloc((size_t)cap, sizeof(double));
    if (!wc->node_to_osc || !wc->v_dc_ref || !ex->curr_sample_dv)
        return 0;
    for (int u = 0; u <= n_rhs; u++)
        wc->node_to_osc[u] = -1;

    /* Prepare Cycle-0 dynamic sparse oscillating-node recorder */
    size_t max_bytes = (size_t)eng->cfg.max_cache_mb * (size_t)(1024ULL * 1024ULL);
    size_t base_bytes = (size_t)(n_rhs + 1) * (sizeof(int) + sizeof(double));
    size_t avail = (max_bytes > base_bytes + 8ULL * 1024ULL * 1024ULL)
                   ? (max_bytes - base_bytes) : (16ULL * 1024ULL * 1024ULL);
    int osc_max = (int)(avail / (2ULL * (size_t)cap * sizeof(float)));
    if (osc_max < 1024) osc_max = 1024;
    if (osc_max > n_rhs) osc_max = n_rhs;

    PerSparseC0 *sc0 = &ex->sc0;
    sc0->active      = 1;
    sc0->cap_samples = cap;
    sc0->n_samples   = 0;
    sc0->n_osc       = 0;
    sc0->osc_cap     = (osc_max < 4096) ? osc_max : 4096;
    sc0->osc_max_cap = osc_max;
    sc0->phi         = (double *)calloc((size_t)cap, sizeof(double));
    sc0->osc_nodes   = (int *)malloc((size_t)sc0->osc_cap * sizeof(int));
    sc0->v_f32       = (float *)malloc((size_t)sc0->osc_cap * (size_t)cap * sizeof(float));
    sc0->last_rhs    = (double *)calloc((size_t)(n_rhs + 1), sizeof(double));
    if (!sc0->phi || !sc0->osc_nodes || !sc0->v_f32 || !sc0->last_rhs) {
        per_sc0_free(sc0);
        return 0;
    }

    wc->cache_bytes = base_bytes + (size_t)sc0->osc_cap * (size_t)cap * sizeof(float);
    return 1;
}

static int
per_cache_ensure_allocated(PerLatEngine *eng)
{
    if (!eng)
        return 0;
    if (eng->cache.cap_samples > 0)
        return 1;

    /* Use sparse oscillating-node cache for large SLS circuits (N > 100k)
     * or whenever dense float for 64 samples exceeds max_cache_mb */
    size_t max_bytes = (size_t)eng->cfg.max_cache_mb * (size_t)(1024ULL * 1024ULL);
    size_t min_dense_f32 = 2ULL * 64ULL * (size_t)eng->n_rhs * sizeof(float);
    if (eng->n_rhs > 100000 || min_dense_f32 > max_bytes)
        return per_cache_init_sparse(eng);
    return per_cache_alloc_dense(eng);
}

/* Finalize Cycle-0 dynamic sparse capture into phase-major PerWaveCache */
static int
per_cache_finalize_sparse_c0(PerLatEngine *eng)
{
    PerWaveCache *wc = &eng->cache;
    PerLatExtra *ex = (PerLatExtra *)eng->extra;
    PerSparseC0 *sc0 = &ex->sc0;
    if (!sc0->active)
        return 0;

    int n_osc = sc0->n_osc;
    int ns    = sc0->n_samples;
    int cap   = sc0->cap_samples;

    wc->n_osc = n_osc;
    wc->cap_samples = cap;
    wc->curr_phi = (double *)calloc((size_t)cap, sizeof(double));
    wc->prev_phi = (double *)calloc((size_t)cap, sizeof(double));
    if (!wc->curr_phi || !wc->prev_phi) {
        per_sc0_free(sc0);
        return 0;
    }

    if (ns > 0)
        memcpy(wc->prev_phi, sc0->phi, (size_t)ns * sizeof(double));
    wc->prev_count = ns;
    wc->curr_count = 0;

    if (n_osc > 0) {
        wc->osc_nodes = (int *)malloc((size_t)n_osc * sizeof(int));
        if (!wc->osc_nodes) {
            per_sc0_free(sc0);
            return 0;
        }
        memcpy(wc->osc_nodes, sc0->osc_nodes, (size_t)n_osc * sizeof(int));

        /* Check if double precision fits comfortably within max_cache_mb */
        size_t max_bytes = (size_t)eng->cfg.max_cache_mb * (size_t)(1024ULL * 1024ULL);
        size_t base_bytes = (size_t)(eng->n_rhs + 1) * (sizeof(int) + sizeof(double));
        size_t f64_bytes = 2ULL * (size_t)cap * (size_t)n_osc * sizeof(double);
        size_t f32_bytes = 2ULL * (size_t)cap * (size_t)n_osc * sizeof(float);

        if (base_bytes + f64_bytes <= max_bytes) {
            wc->use_fp32 = 0;
            wc->curr_v_f64 = (double *)malloc((size_t)cap * (size_t)n_osc * sizeof(double));
            wc->prev_v_f64 = (double *)malloc((size_t)cap * (size_t)n_osc * sizeof(double));
            if (!wc->curr_v_f64 || !wc->prev_v_f64) {
                per_sc0_free(sc0);
                return 0;
            }
            /* Transpose node-major sc0->v_f32[k * cap + s] -> phase-major prev_v_f64[s * n_osc + k] */
            for (int s = 0; s < ns; s++) {
                double *dst = wc->prev_v_f64 + (size_t)s * (size_t)n_osc;
                for (int k = 0; k < n_osc; k++)
                    dst[k] = (double)sc0->v_f32[(size_t)k * (size_t)cap + (size_t)s];
            }
            wc->cache_bytes = base_bytes + f64_bytes + (size_t)n_osc * sizeof(int);
        } else {
            wc->use_fp32 = 1;
            wc->curr_v_f32 = (float *)malloc((size_t)cap * (size_t)n_osc * sizeof(float));
            wc->prev_v_f32 = (float *)malloc((size_t)cap * (size_t)n_osc * sizeof(float));
            if (!wc->curr_v_f32 || !wc->prev_v_f32) {
                per_sc0_free(sc0);
                return 0;
            }
            for (int s = 0; s < ns; s++) {
                float *dst = wc->prev_v_f32 + (size_t)s * (size_t)n_osc;
                for (int k = 0; k < n_osc; k++)
                    dst[k] = sc0->v_f32[(size_t)k * (size_t)cap + (size_t)s];
            }
            wc->cache_bytes = base_bytes + f32_bytes + (size_t)n_osc * sizeof(int);
        }
    } else {
        wc->cache_bytes = (size_t)(eng->n_rhs + 1) * (sizeof(int) + sizeof(double));
    }

    wc->ref_valid = (ns >= 2) ? 1 : 0;
    wc->last_cursor = 0;
    per_sc0_free(sc0);
    return wc->ref_valid;
}

/* =========================================================================
 * Symmetric Non-Rail Adjacency Graph Builder
 * ========================================================================= */

static void
per_hist_slot_free(PerHistSlot *hs)
{
    if (!hs)
        return;
    free(hs->phi);
    free(hs->v_f64);
    free(hs->v_f32);
    free(hs->start_v);
    memset(hs, 0, sizeof(*hs));
}

static void
per_hist_free_all(PerLatExtra *ex)
{
    if (!ex)
        return;
    for (int i = 0; i < PER_HIST_MAX_SLOTS; i++)
        per_hist_slot_free(&ex->hist[i]);
    ex->hist_count = 0;
    ex->hist_alloc_ok = 0;
}

static int
per_hist_ensure_slot(PerLatEngine *eng, PerHistSlot *hs, int cap, int stride, int use_fp32)
{
    if (hs->phi && hs->cap >= cap && hs->stride == stride && hs->use_fp32 == use_fp32)
        return 1;
    per_hist_slot_free(hs);

    hs->cap = cap;
    hs->stride = stride;
    hs->use_fp32 = use_fp32;
    hs->phi = (double *)calloc((size_t)(cap > 0 ? cap : 1), sizeof(double));
    if (!hs->phi)
        return 0;

    /* For dense/medium circuits (N <= 100k), store start_v for K-state template matching */
    if (!eng->cache.sparse_mode) {
        hs->start_v = (double *)calloc((size_t)(eng->n_rhs + 1), sizeof(double));
        if (!hs->start_v) {
            per_hist_slot_free(hs);
            return 0;
        }
    }

    if (stride > 0 && cap > 0) {
        size_t elem = (size_t)cap * (size_t)stride;
        if (!use_fp32) {
            hs->v_f64 = (double *)malloc(elem * sizeof(double));
            if (!hs->v_f64) {
                per_hist_slot_free(hs);
                return 0;
            }
        } else {
            hs->v_f32 = (float *)malloc(elem * sizeof(float));
            if (!hs->v_f32) {
                per_hist_slot_free(hs);
                return 0;
            }
        }
    }
    return 1;
}

/* Snapshot prev_* into rolling history bank hist[0..max_slots-1] (hist[0] = most recent) */
static void
per_hist_push_prev(PerLatEngine *eng, int cycle_id, const double *start_v_opt)
{
    PerLatExtra *ex = (PerLatExtra *)eng->extra;
    PerWaveCache *wc = &eng->cache;
    int max_slots = eng->cfg.max_harm_mult;
    if (eng->cfg.max_templates > max_slots)
        max_slots = eng->cfg.max_templates;
    if (max_slots > PER_HIST_MAX_SLOTS)
        max_slots = PER_HIST_MAX_SLOTS;
    if (max_slots <= 1 || !wc->ref_valid || wc->prev_count <= 0)
        return;

    int stride = wc->sparse_mode ? wc->n_osc : wc->n_rhs;
    int cap = wc->prev_count;
    int use_fp32 = wc->use_fp32;

    /* Budget guard: keep total history bank <= 50% of max_cache_mb (use fp32 in hist if needed) */
    size_t max_bytes = (size_t)eng->cfg.max_cache_mb * (size_t)(512ULL * 1024ULL);
    size_t slot_f64 = (size_t)cap * (size_t)stride * sizeof(double);
    size_t slot_f32 = (size_t)cap * (size_t)stride * sizeof(float);
    if (!use_fp32 && (size_t)max_slots * slot_f64 > max_bytes)
        use_fp32 = 1;
    if (use_fp32 && (size_t)max_slots * slot_f32 > max_bytes) {
        max_slots = (slot_f32 > 0) ? (int)(max_bytes / slot_f32) : 0;
        if (max_slots < 2)
            return;
    }

    /* Rotate hist[max_slots - 1] to slot 0 (reuse allocation without malloc/free) */
    PerHistSlot recycled = ex->hist[max_slots - 1];
    for (int i = max_slots - 1; i > 0; i--)
        ex->hist[i] = ex->hist[i - 1];
    ex->hist[0] = recycled;

    if (!per_hist_ensure_slot(eng, &ex->hist[0], cap, stride, use_fp32)) {
        ex->hist[0].valid = 0;
        return;
    }

    PerHistSlot *dst = &ex->hist[0];
    dst->valid = 1;
    dst->cycle_id = cycle_id;
    dst->count = wc->prev_count;
    dst->cursor = 0;
    memcpy(dst->phi, wc->prev_phi, (size_t)wc->prev_count * sizeof(double));

    if (stride > 0) {
        size_t n_elem = (size_t)wc->prev_count * (size_t)stride;
        if (!use_fp32 && !wc->use_fp32) {
            memcpy(dst->v_f64, wc->prev_v_f64, n_elem * sizeof(double));
        } else if (use_fp32 && wc->use_fp32) {
            memcpy(dst->v_f32, wc->prev_v_f32, n_elem * sizeof(float));
        } else if (use_fp32 && !wc->use_fp32) {
            for (size_t k = 0; k < n_elem; k++)
                dst->v_f32[k] = (float)wc->prev_v_f64[k];
        } else {
            for (size_t k = 0; k < n_elem; k++)
                dst->v_f64[k] = (double)wc->prev_v_f32[k];
        }
    }

    if (dst->start_v) {
        if (start_v_opt) {
            memcpy(dst->start_v + 1, start_v_opt + 1, (size_t)(eng->n_rhs - 1) * sizeof(double));
        } else if (!wc->sparse_mode && !wc->use_fp32) {
            memcpy(dst->start_v + 1, wc->prev_v_f64 + 1, (size_t)(eng->n_rhs - 1) * sizeof(double));
        } else if (!wc->sparse_mode && wc->use_fp32) {
            for (int u = 1; u < eng->n_rhs; u++)
                dst->start_v[u] = (double)wc->prev_v_f32[u];
        }
    }

    if (ex->hist_count < max_slots)
        ex->hist_count++;
    eng->n_templates_stored = ex->hist_count;
    ex->hist_alloc_ok = 1;
}

/* Select the best matching historical K-state template for the cycle starting at rhs_start */
static int
per_hist_select_template(PerLatEngine *eng, const double *rhs_start)
{
    PerLatExtra *ex = (PerLatExtra *)eng->extra;
    if (!ex || ex->hist_count < 2 || eng->cfg.max_templates < 2 || eng->cache.sparse_mode)
        return -1;

    int n_rhs = eng->n_rhs;
    int best_slot = -1;
    double best_score = DBL_MAX;

    for (int s = 0; s < ex->hist_count; s++) {
        const PerHistSlot *hs = &ex->hist[s];
        if (!hs->valid || !hs->start_v)
            continue;
        /* L1 distance over non-rail digital/switching nodes at cycle start */
        double sum_d = 0.0;
        int cnt = 0;
        int step = (n_rhs > 8192) ? (n_rhs / 4096) : 1;
        for (int u = 1; u < n_rhs; u += step) {
            if (eng->is_rail[u])
                continue;
            sum_d += fabs(rhs_start[u] - hs->start_v[u]);
            cnt++;
        }
        double mean_d = (cnt > 0) ? (sum_d / (double)cnt) : DBL_MAX;
        if (mean_d < best_score) {
            best_score = mean_d;
            best_slot = s;
        }
    }

    /* Accept template hit ONLY if ALL analog nodes match tightly (<= 5e-5V) AND overall
     * non-rail mean difference is tiny (< 5e-3V) so continuous analog integrators (sdm16!)
     * never mismatch when discrete digital bits coincide. */
    if (best_slot >= 1 && best_score < 5.0e-3) {
        const PerHistSlot *hs = &ex->hist[best_slot];
        int ana_ok = 1;
        for (int u = 1; u < n_rhs; u++) {
            if (ex->is_analog[u] && fabs(rhs_start[u] - hs->start_v[u]) > 5.0e-5) {
                ana_ok = 0;
                break;
            }
        }
        if (ana_ok) {
            eng->active_template_id = best_slot;
            eng->stats.template_hits++;
            return best_slot;
        }
    }
    eng->active_template_id = 0;
    eng->stats.template_misses++;
    return -1;
}

/* =========================================================================
 * V2 Lightweight O(N) Channel-Connected Component (CCC) Builder
 * ========================================================================= */

static int
per_uf_find(int *parent, int x)
{
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

static void
per_uf_union(int *parent, int *sz, int a, int b)
{
    int ra = per_uf_find(parent, a);
    int rb = per_uf_find(parent, b);
    if (ra == rb)
        return;
    if (sz[ra] < sz[rb]) {
        int t = ra; ra = rb; rb = t;
    }
    parent[rb] = ra;
    sz[ra] += sz[rb];
}

static void
per_build_ccc_groups(PerLatEngine *eng, CKTcircuit *ckt)
{
    PerLatExtra *ex = (PerLatExtra *)eng->extra;
    int n_rhs = eng->n_rhs;
    if (!eng->cfg.use_ccc_groups || ex->ccc_built || !ckt)
        return;

    int *parent = (int *)malloc((size_t)(n_rhs + 1) * sizeof(int));
    int *usz    = (int *)malloc((size_t)(n_rhs + 1) * sizeof(int));
    if (!parent || !usz) {
        free(parent);
        free(usz);
        return;
    }
    for (int u = 0; u <= n_rhs; u++) {
        parent[u] = u;
        usz[u] = 1;
    }

    /* Union conducting channel terminals of BSIM4v5/v6 (D-S + internal primes, NOT gate/bulk) */
    int b5 = CKTtypelook("BSIM4v5");
    if (b5 >= 0 && ckt->CKThead[b5]) {
        for (BSIM4v5model *m = (BSIM4v5model *)ckt->CKThead[b5]; m; m = BSIM4v5nextModel(m)) {
            for (BSIM4v5instance *h = BSIM4v5instances(m); h; h = BSIM4v5nextInstance(h)) {
                int ch[6] = { h->BSIM4v5dNode, h->BSIM4v5sNode, h->BSIM4v5dNodePrime,
                              h->BSIM4v5sNodePrime, h->BSIM4v5gNodePrime, h->BSIM4v5gNodeMid };
                int anchor = -1;
                for (int k = 0; k < 4; k++) {
                    int u = ch[k];
                    if (u > 0 && u < n_rhs && !eng->is_rail[u]) {
                        if (anchor < 0) anchor = u;
                        else per_uf_union(parent, usz, anchor, u);
                    }
                }
            }
        }
    }
    int b6 = CKTtypelook("BSIM4v6");
    if (b6 >= 0 && ckt->CKThead[b6]) {
        for (BSIM4v6model *m = (BSIM4v6model *)ckt->CKThead[b6]; m; m = BSIM4v6nextModel(m)) {
            for (BSIM4v6instance *h = BSIM4v6instances(m); h; h = BSIM4v6nextInstance(h)) {
                int ch[4] = { h->BSIM4v6dNode, h->BSIM4v6sNode, h->BSIM4v6dNodePrime,
                              h->BSIM4v6sNodePrime };
                int anchor = -1;
                for (int k = 0; k < 4; k++) {
                    int u = ch[k];
                    if (u > 0 && u < n_rhs && !eng->is_rail[u]) {
                        if (anchor < 0) anchor = u;
                        else per_uf_union(parent, usz, anchor, u);
                    }
                }
            }
        }
    }
    /* Union floating resistors & strong capacitors (>= 10fF) */
    int rcode = CKTtypelook("Resistor");
    if (rcode >= 0 && ckt->CKThead[rcode]) {
        for (RESmodel *m = (RESmodel *)ckt->CKThead[rcode]; m; m = RESnextModel(m)) {
            for (RESinstance *h = RESinstances(m); h; h = RESnextInstance(h)) {
                int p = h->RESposNode, n = h->RESnegNode;
                if (p > 0 && p < n_rhs && n > 0 && n < n_rhs && !eng->is_rail[p] && !eng->is_rail[n])
                    per_uf_union(parent, usz, p, n);
            }
        }
    }
    int ccode = CKTtypelook("Capacitor");
    if (ccode >= 0 && ckt->CKThead[ccode]) {
        for (CAPmodel *m = (CAPmodel *)ckt->CKThead[ccode]; m; m = CAPnextModel(m)) {
            for (CAPinstance *h = CAPinstances(m); h; h = CAPnextInstance(h)) {
                double mfac = (h->CAPm > 0.0) ? h->CAPm : 1.0;
                if (fabs(h->CAPcapac) * mfac >= 1.0e-14) {
                    int p = h->CAPposNode, n = h->CAPnegNode;
                    if (p > 0 && p < n_rhs && n > 0 && n < n_rhs && !eng->is_rail[p] && !eng->is_rail[n])
                        per_uf_union(parent, usz, p, n);
                }
            }
        }
    }

    /* Assign compact CCC IDs 0 .. n_ccc - 1 and build CSR (only keep CCCs with size <= 64
     * so huge analog/RC nets aren't forced all-or-nothing) */
    int *root_to_id = (int *)malloc((size_t)(n_rhs + 1) * sizeof(int));
    int *ccc_cnt    = (int *)calloc((size_t)(n_rhs + 1), sizeof(int));
    if (!root_to_id || !ccc_cnt) {
        free(root_to_id); free(ccc_cnt); free(parent); free(usz);
        return;
    }
    for (int u = 0; u <= n_rhs; u++) {
        root_to_id[u] = -1;
        eng->node_ccc[u] = -1;
    }

    int n_ccc = 0;
    for (int u = 1; u < n_rhs; u++) {
        if (eng->is_rail[u])
            continue;
        int r = per_uf_find(parent, u);
        if (usz[r] < 2 || usz[r] > 64)
            continue;
        int id = root_to_id[r];
        if (id < 0) {
            id = n_ccc++;
            root_to_id[r] = id;
        }
        eng->node_ccc[u] = id;
        ccc_cnt[id]++;
    }

    if (n_ccc > 0) {
        int *ptr = (int *)malloc((size_t)(n_ccc + 1) * sizeof(int));
        if (ptr) {
            ptr[0] = 0;
            for (int g = 0; g < n_ccc; g++)
                ptr[g + 1] = ptr[g] + ccc_cnt[g];
            int total = ptr[n_ccc];
            int *nodes = (int *)malloc((size_t)(total > 0 ? total : 1) * sizeof(int));
            if (nodes) {
                memcpy(ccc_cnt, ptr, (size_t)n_ccc * sizeof(int));
                for (int u = 1; u < n_rhs; u++) {
                    int g = eng->node_ccc[u];
                    if (g >= 0)
                        nodes[ccc_cnt[g]++] = u;
                }
                ex->ccc_ptr = ptr;
                ex->ccc_nodes = nodes;
                eng->n_ccc_groups = n_ccc;
                eng->stats.ccc_total_groups = (unsigned long long)n_ccc;
                ex->ccc_built = 1;
            } else {
                free(ptr);
            }
        }
    }

    free(root_to_id);
    free(ccc_cnt);
    free(parent);
    free(usz);
}

static void
per_build_adjacency(PerLatEngine *eng, CKTcircuit *ckt)
{
    PerLatExtra *ex = (PerLatExtra *)eng->extra;
    int n_rhs = eng->n_rhs;
    if (!ex || ex->adj_built || !ckt)
        return;

#if defined(KLU)
    if (ckt->CKTmatrix && ckt->CKTmatrix->CKTkluMODE && ckt->CKTmatrix->SMPkluMatrix) {
        KLUmatrix *km = ckt->CKTmatrix->SMPkluMatrix;
        int n = (int)km->KLUmatrixN;
        const int *Ap = km->KLUmatrixAp;
        const int *Ai = km->KLUmatrixAi;
        const unsigned int *map = km->KLUmatrixNodeCollapsingNewToOld;
        if (n > 0 && Ap && Ai) {
            int *deg = (int *)calloc((size_t)(n_rhs + 1), sizeof(int));
            if (!deg)
                return;

            for (int j = 0; j < n; j++) {
                int cj = map ? (int)map[j + 1] : (j + 1);
                if (cj <= 0 || cj >= n_rhs || eng->is_rail[cj])
                    continue;
                int p0 = Ap[j];
                int p1 = Ap[j + 1];
                for (int p = p0; p < p1; p++) {
                    int i = Ai[p];
                    if (i == j)
                        continue;
                    int ri = map ? (int)map[i + 1] : (i + 1);
                    if (ri <= 0 || ri >= n_rhs || eng->is_rail[ri] || ri == cj)
                        continue;
                    deg[cj]++;
                    deg[ri]++;
                }
            }

            int *adj_p = (int *)malloc((size_t)(n_rhs + 2) * sizeof(int));
            if (!adj_p) {
                free(deg);
                return;
            }
            adj_p[0] = 0;
            for (int u = 0; u <= n_rhs; u++)
                adj_p[u + 1] = adj_p[u] + deg[u];
            int total = adj_p[n_rhs + 1];
            int *adj_i = (int *)malloc((size_t)(total > 0 ? total : 1) * sizeof(int));
            if (!adj_i) {
                free(deg);
                free(adj_p);
                return;
            }

            memcpy(deg, adj_p, (size_t)(n_rhs + 1) * sizeof(int));
            for (int j = 0; j < n; j++) {
                int cj = map ? (int)map[j + 1] : (j + 1);
                if (cj <= 0 || cj >= n_rhs || eng->is_rail[cj])
                    continue;
                int p0 = Ap[j];
                int p1 = Ap[j + 1];
                for (int p = p0; p < p1; p++) {
                    int i = Ai[p];
                    if (i == j)
                        continue;
                    int ri = map ? (int)map[i + 1] : (i + 1);
                    if (ri <= 0 || ri >= n_rhs || eng->is_rail[ri] || ri == cj)
                        continue;
                    adj_i[deg[cj]++] = ri;
                    adj_i[deg[ri]++] = cj;
                }
            }

            free(deg);
            ex->adj_ptr   = adj_p;
            ex->adj_idx   = adj_i;
            ex->adj_nnz   = total;
            ex->adj_built = 1;
            return;
        }
    }
#endif
}

/* =========================================================================
 * Phase Lookup & Interpolation Helpers
 * ========================================================================= */

static int
per_find_phase_bracket(const double *phi_arr, int n_samp, double phi, double T,
                       int *cursor_io, int *s0_out, int *s1_out, double *alpha_out)
{
    if (!phi_arr || n_samp <= 0)
        return 0;
    if (n_samp == 1) {
        *s0_out = 0;
        *s1_out = 0;
        *alpha_out = 0.0;
        return 1;
    }

    /* Wrap-around boundary region: phi < phi_arr[0] or phi > phi_arr[n_samp - 1] */
    if (phi < phi_arr[0] || phi > phi_arr[n_samp - 1]) {
        double span = (phi_arr[0] + T) - phi_arr[n_samp - 1];
        double a = 0.0;
        if (span > 1.0e-30) {
            if (phi >= phi_arr[n_samp - 1])
                a = (phi - phi_arr[n_samp - 1]) / span;
            else
                a = (phi + T - phi_arr[n_samp - 1]) / span;
            if (a < 0.0) a = 0.0;
            if (a > 1.0) a = 1.0;
        }
        *s0_out = n_samp - 1;
        *s1_out = 0;
        *alpha_out = a;
        if (cursor_io)
            *cursor_io = 0;
        return 1;
    }

    /* O(1) sequential cursor check */
    int c = cursor_io ? *cursor_io : 0;
    if (c < 0 || c >= n_samp - 1)
        c = 0;

    if (phi_arr[c] <= phi && phi <= phi_arr[c + 1]) {
        /* Exact cursor hit */
    } else if (c + 1 < n_samp - 1 && phi_arr[c + 1] <= phi && phi <= phi_arr[c + 2]) {
        c = c + 1;
    } else if (c > 0 && phi_arr[c - 1] <= phi && phi <= phi_arr[c]) {
        c = c - 1;
    } else {
        /* O(log S) binary search */
        int lo = 0;
        int hi = n_samp - 2;
        while (lo < hi) {
            int mid = lo + ((hi - lo) >> 1);
            if (phi_arr[mid + 1] < phi)
                lo = mid + 1;
            else
                hi = mid;
        }
        c = lo;
    }

    double denom = phi_arr[c + 1] - phi_arr[c];
    double a = 0.0;
    if (denom > 1.0e-30) {
        a = (phi - phi_arr[c]) / denom;
        if (a < 0.0) a = 0.0;
        if (a > 1.0) a = 1.0;
    }
    *s0_out = c;
    *s1_out = c + 1;
    *alpha_out = a;
    if (cursor_io)
        *cursor_io = c;
    return 1;
}

/* =========================================================================
 * Phase-Tube Distance Helpers (Time-Jitter & S-Curve Edge Tolerance)
 * ========================================================================= */

#define PER_TUBE_MAX_INT 8

typedef struct PerPhaseTube {
    int    s0;
    int    s1;
    double w0;
    double w1;
    int    lo_s0;
    int    lo_s1;
    double lo_w0;
    double lo_w1;
    int    hi_s0;
    int    hi_s1;
    double hi_w0;
    double hi_w1;
    int    n_mid;
    int    mid_idx[PER_TUBE_MAX_INT];
    int    valid;
} PerPhaseTube;

static double
per_effective_dt_jit(const PerLatEngine *eng)
{
    const PerLatExtra *ex = (const PerLatExtra *)eng->extra;
    if (ex && ex->dt_jit_override > 0.0)
        return ex->dt_jit_override;
    double T = eng->pinfo.period;
    double dt = 0.002 * T;
    if (dt < 1.5e-11) dt = 1.5e-11;
    if (dt > 2.5e-10) dt = 2.5e-10;
    if (dt > 0.05 * T) dt = 0.05 * T;
    return dt;
}

static int
per_build_phase_tube(const PerLatEngine *eng, double phi, int *cursor_io,
                     PerPhaseTube *tube)
{
    const PerWaveCache *wc = &eng->cache;
    double T = eng->pinfo.period;
    memset(tube, 0, sizeof(*tube));
    if (!wc->ref_valid || wc->prev_count <= 0 || T <= 0.0)
        return 0;

    int s0 = 0, s1 = 0;
    double a = 0.0;
    if (!per_find_phase_bracket(wc->prev_phi, wc->prev_count, phi, T,
                                cursor_io, &s0, &s1, &a))
        return 0;
    tube->s0 = s0;
    tube->s1 = s1;
    tube->w0 = 1.0 - a;
    tube->w1 = a;

    double dt_jit = per_effective_dt_jit(eng);
    double phi_lo = per_norm_phase(phi - dt_jit, 0.0, T);
    double phi_hi = per_norm_phase(phi + dt_jit, 0.0, T);

    int cur_lo = s0;
    double a_lo = 0.0;
    per_find_phase_bracket(wc->prev_phi, wc->prev_count, phi_lo, T,
                           &cur_lo, &tube->lo_s0, &tube->lo_s1, &a_lo);
    tube->lo_w0 = 1.0 - a_lo;
    tube->lo_w1 = a_lo;

    int cur_hi = s0;
    double a_hi = 0.0;
    per_find_phase_bracket(wc->prev_phi, wc->prev_count, phi_hi, T,
                           &cur_hi, &tube->hi_s0, &tube->hi_s1, &a_hi);
    tube->hi_w0 = 1.0 - a_hi;
    tube->hi_w1 = a_hi;

    /* Collect interior sample indices between lo_s1 and hi_s0 (wrapped modulo prev_count) */
    int ns = wc->prev_count;
    int idx = tube->lo_s1;
    int steps = 0;
    while (steps < ns && tube->n_mid < PER_TUBE_MAX_INT) {
        double p = wc->prev_phi[idx];
        double dp = p - phi;
        if (dp > 0.5 * T) dp -= T;
        if (dp < -0.5 * T) dp += T;
        if (fabs(dp) <= dt_jit) {
            tube->mid_idx[tube->n_mid++] = idx;
        } else if (dp > dt_jit) {
            break;
        }
        if (idx == tube->hi_s0)
            break;
        idx = (idx + 1 < ns) ? (idx + 1) : 0;
        steps++;
    }

    tube->valid = 1;
    return 1;
}

static inline double
per_tube_dist_f64(const double *base, size_t stride, int col,
                  const PerPhaseTube *tb, double v, double ref,
                  int is_analog, double fast_tol)
{
    double d_raw = fabs(v - ref);
    if (d_raw <= fast_tol || is_analog)
        return d_raw;

    double v_lo = tb->lo_w0 * base[(size_t)tb->lo_s0 * stride + (size_t)col]
                + tb->lo_w1 * base[(size_t)tb->lo_s1 * stride + (size_t)col];
    double v_hi = tb->hi_w0 * base[(size_t)tb->hi_s0 * stride + (size_t)col]
                + tb->hi_w1 * base[(size_t)tb->hi_s1 * stride + (size_t)col];

    double vmin = ref;
    double vmax = ref;
    if (v_lo < vmin) vmin = v_lo;
    if (v_lo > vmax) vmax = v_lo;
    if (v_hi < vmin) vmin = v_hi;
    if (v_hi > vmax) vmax = v_hi;

    for (int m = 0; m < tb->n_mid; m++) {
        double vm = base[(size_t)tb->mid_idx[m] * stride + (size_t)col];
        if (vm < vmin) vmin = vm;
        if (vm > vmax) vmax = vm;
    }

    /* Small S-curve chord pad ONLY on steep switching segments */
    double dv_seg = fabs(base[(size_t)tb->s1 * stride + (size_t)col]
                       - base[(size_t)tb->s0 * stride + (size_t)col]);
    if (dv_seg > 0.02) {
        double pad = 0.10 * dv_seg;
        vmin -= pad;
        vmax += pad;
    }

    if (v < vmin) return vmin - v;
    if (v > vmax) return v - vmax;
    return 0.0;
}

static inline double
per_tube_dist_f32(const float *base, size_t stride, int col,
                  const PerPhaseTube *tb, double v, double ref,
                  int is_analog, double fast_tol)
{
    double d_raw = fabs(v - ref);
    if (d_raw <= fast_tol || is_analog)
        return d_raw;

    double v_lo = tb->lo_w0 * (double)base[(size_t)tb->lo_s0 * stride + (size_t)col]
                + tb->lo_w1 * (double)base[(size_t)tb->lo_s1 * stride + (size_t)col];
    double v_hi = tb->hi_w0 * (double)base[(size_t)tb->hi_s0 * stride + (size_t)col]
                + tb->hi_w1 * (double)base[(size_t)tb->hi_s1 * stride + (size_t)col];

    double vmin = ref;
    double vmax = ref;
    if (v_lo < vmin) vmin = v_lo;
    if (v_lo > vmax) vmax = v_lo;
    if (v_hi < vmin) vmin = v_hi;
    if (v_hi > vmax) vmax = v_hi;

    for (int m = 0; m < tb->n_mid; m++) {
        double vm = (double)base[(size_t)tb->mid_idx[m] * stride + (size_t)col];
        if (vm < vmin) vmin = vm;
        if (vm > vmax) vmax = vm;
    }

    double dv_seg = fabs((double)base[(size_t)tb->s1 * stride + (size_t)col]
                       - (double)base[(size_t)tb->s0 * stride + (size_t)col]);
    if (dv_seg > 0.02) {
        double pad = 0.10 * dv_seg;
        vmin -= pad;
        vmax += pad;
    }

    if (v < vmin) return vmin - v;
    if (v > vmax) return v - vmax;
    return 0.0;
}

/* Blend W_prev(phi) into v_out[0..n_lim-1]. In sparse_mode, updates only osc_nodes
 * if seed_dc == 0, or copies v_dc_ref first if seed_dc != 0. */
static int
per_eval_prev_into(const PerLatEngine *eng, double phi, double *v_out,
                   int n_out, int seed_dc, int *cursor_io)
{
    const PerWaveCache *wc = &eng->cache;
    if (!wc->ref_valid || wc->prev_count <= 0)
        return 0;

    int s0 = 0, s1 = 0;
    double alpha = 0.0;
    if (!per_find_phase_bracket(wc->prev_phi, wc->prev_count, phi,
                                eng->pinfo.period, cursor_io, &s0, &s1, &alpha))
        return 0;

    double w1 = alpha;
    double w0 = 1.0 - alpha;
    int n_lim = (n_out < eng->n_rhs) ? n_out : eng->n_rhs;
    if (n_lim <= 0)
        return 0;
    v_out[0] = 0.0;

    if (!wc->sparse_mode) {
        int stride = wc->n_rhs;
        if (!wc->use_fp32) {
            const double *r0 = wc->prev_v_f64 + (size_t)s0 * (size_t)stride;
            const double *r1 = wc->prev_v_f64 + (size_t)s1 * (size_t)stride;
            if (per_use_omp(eng, n_lim)) {
#if defined(USE_OMP) && defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
                for (int u = 1; u < n_lim; u++)
                    v_out[u] = w0 * r0[u] + w1 * r1[u];
            } else {
                for (int u = 1; u < n_lim; u++)
                    v_out[u] = w0 * r0[u] + w1 * r1[u];
            }
        } else {
            const float *r0 = wc->prev_v_f32 + (size_t)s0 * (size_t)stride;
            const float *r1 = wc->prev_v_f32 + (size_t)s1 * (size_t)stride;
            if (per_use_omp(eng, n_lim)) {
#if defined(USE_OMP) && defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
                for (int u = 1; u < n_lim; u++)
                    v_out[u] = w0 * (double)r0[u] + w1 * (double)r1[u];
            } else {
                for (int u = 1; u < n_lim; u++)
                    v_out[u] = w0 * (double)r0[u] + w1 * (double)r1[u];
            }
        }
    } else {
        if (seed_dc && wc->v_dc_ref) {
            memcpy(v_out + 1, wc->v_dc_ref + 1, (size_t)(n_lim - 1) * sizeof(double));
        }
        int n_osc = wc->n_osc;
        const int *osc = wc->osc_nodes;
        if (n_osc > 0 && osc) {
            if (!wc->use_fp32) {
                const double *r0 = wc->prev_v_f64 + (size_t)s0 * (size_t)n_osc;
                const double *r1 = wc->prev_v_f64 + (size_t)s1 * (size_t)n_osc;
                if (per_use_omp(eng, n_osc)) {
#if defined(USE_OMP) && defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
                    for (int k = 0; k < n_osc; k++) {
                        int u = osc[k];
                        if (u > 0 && u < n_lim)
                            v_out[u] = w0 * r0[k] + w1 * r1[k];
                    }
                } else {
                    for (int k = 0; k < n_osc; k++) {
                        int u = osc[k];
                        if (u > 0 && u < n_lim)
                            v_out[u] = w0 * r0[k] + w1 * r1[k];
                    }
                }
            } else {
                const float *r0 = wc->prev_v_f32 + (size_t)s0 * (size_t)n_osc;
                const float *r1 = wc->prev_v_f32 + (size_t)s1 * (size_t)n_osc;
                if (per_use_omp(eng, n_osc)) {
#if defined(USE_OMP) && defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
                    for (int k = 0; k < n_osc; k++) {
                        int u = osc[k];
                        if (u > 0 && u < n_lim)
                            v_out[u] = w0 * (double)r0[k] + w1 * (double)r1[k];
                    }
                } else {
                    for (int k = 0; k < n_osc; k++) {
                        int u = osc[k];
                        if (u > 0 && u < n_lim)
                            v_out[u] = w0 * (double)r0[k] + w1 * (double)r1[k];
                    }
                }
            }
        }
    }
    return 1;
}

/* =========================================================================
 * Period Detection: Repeating PWL Helper & VSRC/ISRC Inventory
 * ========================================================================= */

typedef struct PerCandClock {
    PerClockDomain dom;
    int            tier;      /* 1 = PULSE/PWL clock, 2 = SINE */
    int            is_pwl;
} PerCandClock;

/* Detect a repeating PWL source (either explicit repeat r, or >= 3 regularly
 * spaced rising edges such as SAR master clock Vphis). Returns 1 if periodic. */
static int
per_detect_pwl_period(const double *coeffs, int order, int r_given,
                      double r_val, double r_delay, double t_final,
                      double *per_out, double *t0_out)
{
    if (!coeffs || order < 4)
        return 0;
    int npairs = order / 2;

    if (r_given && r_val >= 0.0 && npairs >= 2) {
        double t_last = coeffs[2 * (npairs - 1)];
        double per = t_last - r_val;
        if (per > 1.0e-15 && per < 0.85 * t_final) {
            *per_out = per;
            *t0_out  = r_val + (r_delay > 0.0 ? r_delay : 0.0);
            return 1;
        }
        return 0;
    }

    if (npairs < 8)
        return 0;

    double vmin = coeffs[1], vmax = coeffs[1];
    for (int k = 1; k < npairs; k++) {
        double v = coeffs[2 * k + 1];
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }
    if (vmax - vmin < 0.1)
        return 0;

    double vmid = 0.5 * (vmin + vmax);
    int max_rises = npairs;
    double *trise = (double *)malloc((size_t)max_rises * sizeof(double));
    double *tpre  = (double *)malloc((size_t)max_rises * sizeof(double));
    if (!trise || !tpre) {
        free(trise);
        free(tpre);
        return 0;
    }

    int n_rise = 0;
    for (int k = 1; k < npairs; k++) {
        double v0 = coeffs[2 * (k - 1) + 1];
        double v1 = coeffs[2 * k + 1];
        if (v0 < vmid && v1 >= vmid) {
            double t0 = coeffs[2 * (k - 1)];
            double t1 = coeffs[2 * k];
            double frac = (v1 > v0) ? ((vmid - v0) / (v1 - v0)) : 0.0;
            trise[n_rise] = t0 + frac * (t1 - t0);
            tpre[n_rise]  = t0;
            n_rise++;
        }
    }

    if (n_rise < 2) {
        free(trise);
        free(tpre);
        return 0;
    }

    if (n_rise == 2) {
        double dt0 = trise[1] - trise[0];
        int ok2 = (dt0 > 1.0e-15 && dt0 < 0.70 * t_final);
        if (ok2) {
            *per_out = dt0;
            *t0_out  = tpre[0];
        }
        free(trise);
        free(tpre);
        return ok2 ? 1 : 0;
    }

    /* Compute all inter-edge intervals and pick the MODE interval (within 0.5% tolerance)
     * so startup Cycle-0 offset (e.g. sar12_hero: 412.4 - 1.8 = 410.6ns vs steady 412.5ns!)
     * never corrupts the detected steady period T! */
    int n_dt = n_rise - 1;
    double *dts = (double *)malloc((size_t)n_dt * sizeof(double));
    if (!dts) {
        free(trise);
        free(tpre);
        return 0;
    }
    for (int i = 0; i < n_dt; i++)
        dts[i] = trise[i + 1] - trise[i];

    int best_cnt = 0;
    double best_ref = 0.0;
    for (int i = 0; i < n_dt; i++) {
        double cand = dts[i];
        if (cand <= 1.0e-15 || cand >= 0.85 * t_final)
            continue;
        int cnt = 0;
        for (int j = 0; j < n_dt; j++) {
            if (fabs(dts[j] - cand) <= 0.002 * cand)
                cnt++;
        }
        if (cnt > best_cnt) {
            best_cnt = cnt;
            best_ref = cand;
        }
    }

    int ok = (best_cnt >= 2 && best_cnt * 2 >= n_dt);
    if (ok) {
        double sum_dt = 0.0;
        int match_cnt = 0;
        int first_steady = -1;
        for (int i = 0; i < n_dt; i++) {
            if (fabs(dts[i] - best_ref) <= 0.002 * best_ref) {
                sum_dt += dts[i];
                match_cnt++;
                if (first_steady < 0)
                    first_steady = i;
            }
        }
        *per_out = (match_cnt > 0) ? (sum_dt / (double)match_cnt) : best_ref;
        *t0_out  = (first_steady >= 0) ? tpre[first_steady] : tpre[0];
    }

    free(dts);
    free(trise);
    free(tpre);
    return ok ? 1 : 0;
}

static int
per_is_harmonic_divisor(double T_master, double T_src)
{
    if (T_master <= 0.0 || T_src <= 0.0)
        return 0;
    double r = T_master / T_src;
    if (r < 0.99 || r > 64.01)
        return 0;
    double k = floor(r + 0.5);
    if (k < 1.0)
        return 0;
    return (fabs(r - k) <= 1.0e-3 * k) ? 1 : 0;
}

/* Try finding small rational ratio p/q (~T_b / T_a) with 1 <= p,q <= 16 */
static int
per_rational_lcm(double T_a, double T_b, double max_T, double *T_lcm_out)
{
    if (T_a <= 0.0 || T_b <= 0.0)
        return 0;
    double ratio = T_b / T_a;
    int best_p = 0, best_q = 0;
    double best_err = 1.0e-3;
    for (int q = 1; q <= 16; q++) {
        int p = (int)floor(ratio * (double)q + 0.5);
        if (p < 1 || p > 16)
            continue;
        double err = fabs(ratio - (double)p / (double)q) / ratio;
        if (err < best_err) {
            best_err = err;
            best_p = p;
            best_q = q;
        }
    }
    if (best_p == 0)
        return 0;
    int g = per_gcd_int(best_p, best_q);
    int mult = best_p / g;
    double cand = T_a * (double)mult;
    if (cand > max_T)
        return 0;
    *T_lcm_out = cand;
    return 1;
}

static void
per_add_triple(PerLatExtra *ex, int *tcap_io, int p, int n, int b)
{
    if (ex->n_triples >= *tcap_io) {
        int nc = (*tcap_io == 0) ? 16 : (*tcap_io * 2);
        PerVsrcTriple *nt = (PerVsrcTriple *)realloc(ex->triples, (size_t)nc * sizeof(PerVsrcTriple));
        if (!nt)
            return;
        ex->triples = nt;
        *tcap_io = nc;
    }
    ex->triples[ex->n_triples].pos = p;
    ex->triples[ex->n_triples].neg = n;
    ex->triples[ex->n_triples].br  = b;
    ex->n_triples++;
}

static void
per_add_pwl(PerLatExtra *ex, int *pcap_io, int p, int n, int b, double t_end)
{
    if (ex->n_pwl_srcs >= *pcap_io) {
        int nc = (*pcap_io == 0) ? 8 : (*pcap_io * 2);
        PerPwlSrc *np = (PerPwlSrc *)realloc(ex->pwl_srcs, (size_t)nc * sizeof(PerPwlSrc));
        if (!np)
            return;
        ex->pwl_srcs = np;
        *pcap_io = nc;
    }
    ex->pwl_srcs[ex->n_pwl_srcs].pos   = p;
    ex->pwl_srcs[ex->n_pwl_srcs].neg   = n;
    ex->pwl_srcs[ex->n_pwl_srcs].br    = b;
    ex->pwl_srcs[ex->n_pwl_srcs].t_end = t_end;
    ex->n_pwl_srcs++;
}

int
per_lat_detect_period(PerLatEngine *eng, CKTcircuit *ckt)
{
    if (!eng || !ckt || !eng->extra)
        return 0;

    PerLatExtra *ex = (PerLatExtra *)eng->extra;
    int n_rhs = eng->n_rhs;
    double t_final = (ckt->CKTfinalTime > 0.0) ? ckt->CKTfinalTime : 1.0;

    /* Reset source/rail/clock classification for clean idempotency */
    memset(eng->is_rail, 0, (size_t)(n_rhs + 1));
    memset(eng->always_active, 0, (size_t)(n_rhs + 1));
    memset(ex->is_analog, 0, (size_t)(n_rhs + 1));
    memset(ex->is_voltage_node, 0, (size_t)(n_rhs + 1));
    memset(ex->is_rc_coupled, 0, (size_t)(n_rhs + 1));
    free(ex->triples);
    ex->triples = NULL;
    ex->n_triples = 0;
    free(ex->pwl_srcs);
    ex->pwl_srcs = NULL;
    ex->n_pwl_srcs = 0;
    eng->n_rails = 0;
    eng->has_asrc = 0;

    memset(&eng->pinfo, 0, sizeof(eng->pinfo));

    /* Identify SP_VOLTAGE nodes */
    for (CKTnode *nd = ckt->CKTnodes; nd; nd = nd->next) {
        if (nd->number > 0 && nd->number < n_rhs && nd->type == SP_VOLTAGE)
            ex->is_voltage_node[nd->number] = 1;
    }

    PerCandClock cands[64];
    int n_cands = 0;
    int tcap = 0, pcap = 0;

    /* 1. Scan Vsource instances */
    int vcode = CKTtypelook("Vsource");
    if (vcode >= 0 && ckt->CKThead[vcode]) {
        for (VSRCmodel *m = (VSRCmodel *)ckt->CKThead[vcode]; m; m = VSRCnextModel(m)) {
            for (VSRCinstance *h = VSRCinstances(m); h; h = VSRCnextInstance(h)) {
                int p = h->VSRCposNode;
                int n = h->VSRCnegNode;
                int br = h->VSRCbranch;
                int is_dc = (h->VSRCfunctionType == 0 &&
                             h->VSRCtrnoise_state == NULL &&
                             h->VSRCtrrandom_state == NULL);
                if (is_dc && ((p > 0 && n == 0) || (n > 0 && p == 0))) {
                    int u = (p > 0) ? p : n;
                    if (u > 0 && u < n_rhs && !eng->is_rail[u]) {
                        eng->is_rail[u] = 1;
                        eng->n_rails++;
                    }
                    if (br > 0 && br < n_rhs && !eng->is_rail[br]) {
                        eng->is_rail[br] = 1;
                        eng->n_rails++;
                    }
                    continue;
                }

                if (p > 0 && n > 0)
                    per_add_triple(ex, &tcap, p, n, br);

                if (is_dc)
                    continue;

                int primary_node = (p > 0) ? p : n;
                int handled_periodic = 0;

                if (h->VSRCtrnoise_state == NULL && h->VSRCtrrandom_state == NULL && h->VSRCcoeffs) {
                    if (h->VSRCfunctionType == PULSE && h->VSRCfunctionOrder > 6) {
                        double v1 = h->VSRCcoeffs[0];
                        double v2 = h->VSRCcoeffs[1];
                        double td = (h->VSRCfunctionOrder > 2) ? h->VSRCcoeffs[2] : 0.0;
                        double tr = (h->VSRCfunctionOrder > 3 && h->VSRCcoeffs[3] > 0.0)
                                    ? h->VSRCcoeffs[3] : ckt->CKTstep;
                        double tf = (h->VSRCfunctionOrder > 4 && h->VSRCcoeffs[4] > 0.0)
                                    ? h->VSRCcoeffs[4] : ckt->CKTstep;
                        double pw = (h->VSRCfunctionOrder > 5 && h->VSRCcoeffs[5] >= 0.0)
                                    ? h->VSRCcoeffs[5] : t_final;
                        double per = h->VSRCcoeffs[6];
                        double npulses = (!newcompat.xs && h->VSRCfunctionOrder > 7)
                                         ? h->VSRCcoeffs[7] : 0.0;
                        if (fabs(v2 - v1) > 1.0e-9 && per > 1.0e-15 && per < 0.85 * t_final &&
                            (npulses <= 0.0 || npulses >= 2.0))
                        {
                            if (n_cands < 64) {
                                PerCandClock *cc = &cands[n_cands++];
                                cc->dom.period      = per;
                                cc->dom.t0          = (td > 0.0) ? td : 0.0;
                                cc->dom.rise_time   = tr;
                                cc->dom.fall_time   = tf;
                                cc->dom.pulse_width = pw;
                                cc->dom.src_node    = primary_node;
                                cc->dom.src_branch  = br;
                                cc->dom.is_sine     = 0;
                                cc->tier            = 1;
                                cc->is_pwl          = 0;
                            }
                            handled_periodic = 1;
                        }
                    } else if (h->VSRCfunctionType == SINE && h->VSRCfunctionOrder > 2) {
                        double va = h->VSRCcoeffs[1];
                        double freq = h->VSRCcoeffs[2];
                        double td = (h->VSRCfunctionOrder > 3) ? h->VSRCcoeffs[3] : 0.0;
                        double theta = (h->VSRCfunctionOrder > 4) ? h->VSRCcoeffs[4] : 0.0;
                        if (fabs(va) > 1.0e-9 && freq > 0.0 && fabs(theta) < 1.0e-12) {
                            double per = 1.0 / freq;
                            if (per > 1.0e-15 && per < 0.55 * t_final && n_cands < 64) {
                                PerCandClock *cc = &cands[n_cands++];
                                cc->dom.period      = per;
                                cc->dom.t0          = (td > 0.0) ? td : 0.0;
                                cc->dom.rise_time   = 0.0;
                                cc->dom.fall_time   = 0.0;
                                cc->dom.pulse_width = 0.0;
                                cc->dom.src_node    = primary_node;
                                cc->dom.src_branch  = br;
                                cc->dom.is_sine     = 1;
                                cc->tier            = 2;
                                cc->is_pwl          = 0;
                                handled_periodic = 1;
                            }
                        }
                    } else if (h->VSRCfunctionType == PWL && h->VSRCfunctionOrder >= 4) {
                        double per = 0.0, t0 = 0.0;
                        if (per_detect_pwl_period(h->VSRCcoeffs, h->VSRCfunctionOrder,
                                                  (int)h->VSRCrGiven, h->VSRCr, h->VSRCrdelay,
                                                  t_final, &per, &t0))
                        {
                            if (n_cands < 64) {
                                PerCandClock *cc = &cands[n_cands++];
                                cc->dom.period      = per;
                                cc->dom.t0          = t0;
                                cc->dom.rise_time   = 0.0;
                                cc->dom.fall_time   = 0.0;
                                cc->dom.pulse_width = 0.0;
                                cc->dom.src_node    = primary_node;
                                cc->dom.src_branch  = br;
                                cc->dom.is_sine     = 0;
                                cc->tier            = 1;
                                cc->is_pwl          = 1;
                            }
                            handled_periodic = 1;
                        } else if (!h->VSRCrGiven) {
                            int npairs = h->VSRCfunctionOrder / 2;
                            double t_end = h->VSRCcoeffs[2 * (npairs - 1)];
                            per_add_pwl(ex, &pcap, p, n, br, t_end);
                            handled_periodic = 1; /* Tracked via finite PWL end time */
                        }
                    }
                }

                if (!handled_periodic) {
                    if (p > 0 && p < n_rhs) eng->always_active[p] = 1;
                    if (n > 0 && n < n_rhs) eng->always_active[n] = 1;
                    if (br > 0 && br < n_rhs) eng->always_active[br] = 1;
                }
            }
        }
    }

    /* 2. Scan Isource instances */
    int icode = CKTtypelook("Isource");
    if (icode >= 0 && ckt->CKThead[icode]) {
        for (ISRCmodel *m = (ISRCmodel *)ckt->CKThead[icode]; m; m = ISRCnextModel(m)) {
            for (ISRCinstance *h = ISRCinstances(m); h; h = ISRCnextInstance(h)) {
                int is_dc = (h->ISRCfunctionType == 0 &&
                             h->ISRCtrnoise_state == NULL &&
                             h->ISRCtrrandom_state == NULL);
                if (is_dc)
                    continue;
                int p = h->ISRCposNode;
                int n = h->ISRCnegNode;
                int primary_node = (p > 0) ? p : n;
                int handled = 0;

                if (h->ISRCtrnoise_state == NULL && h->ISRCtrrandom_state == NULL && h->ISRCcoeffs) {
                    if (h->ISRCfunctionType == PULSE && h->ISRCfunctionOrder > 6) {
                        double i1 = h->ISRCcoeffs[0];
                        double i2 = h->ISRCcoeffs[1];
                        double td = (h->ISRCfunctionOrder > 2) ? h->ISRCcoeffs[2] : 0.0;
                        double per = h->ISRCcoeffs[6];
                        if (fabs(i2 - i1) > 1.0e-15 && per > 1.0e-15 && per < 0.85 * t_final) {
                            if (n_cands < 64) {
                                PerCandClock *cc = &cands[n_cands++];
                                memset(cc, 0, sizeof(*cc));
                                cc->dom.period   = per;
                                cc->dom.t0       = (td > 0.0) ? td : 0.0;
                                cc->dom.src_node = primary_node;
                                cc->tier         = 1;
                            }
                            handled = 1;
                        }
                    } else if (h->ISRCfunctionType == SINE && h->ISRCfunctionOrder > 2) {
                        double ia = h->ISRCcoeffs[1];
                        double freq = h->ISRCcoeffs[2];
                        double td = (h->ISRCfunctionOrder > 3) ? h->ISRCcoeffs[3] : 0.0;
                        double theta = (h->ISRCfunctionOrder > 4) ? h->ISRCcoeffs[4] : 0.0;
                        if (fabs(ia) > 1.0e-15 && freq > 0.0 && fabs(theta) < 1.0e-12) {
                            double per = 1.0 / freq;
                            if (per > 1.0e-15 && per < 0.55 * t_final && n_cands < 64) {
                                PerCandClock *cc = &cands[n_cands++];
                                memset(cc, 0, sizeof(*cc));
                                cc->dom.period   = per;
                                cc->dom.t0       = (td > 0.0) ? td : 0.0;
                                cc->dom.src_node = primary_node;
                                cc->dom.is_sine  = 1;
                                cc->tier         = 2;
                                handled = 1;
                            }
                        }
                    } else if (h->ISRCfunctionType == PWL && h->ISRCfunctionOrder >= 4) {
                        double per = 0.0, t0 = 0.0;
                        if (per_detect_pwl_period(h->ISRCcoeffs, h->ISRCfunctionOrder,
                                                  (int)h->ISRCrGiven, h->ISRCr, h->ISRCrdelay,
                                                  t_final, &per, &t0))
                        {
                            if (n_cands < 64) {
                                PerCandClock *cc = &cands[n_cands++];
                                memset(cc, 0, sizeof(*cc));
                                cc->dom.period   = per;
                                cc->dom.t0       = t0;
                                cc->dom.src_node = primary_node;
                                cc->tier         = 1;
                                cc->is_pwl       = 1;
                            }
                            handled = 1;
                        } else if (!h->ISRCrGiven) {
                            int npairs = h->ISRCfunctionOrder / 2;
                            double t_end = h->ISRCcoeffs[2 * (npairs - 1)];
                            per_add_pwl(ex, &pcap, p, n, 0, t_end);
                            handled = 1;
                        }
                    }
                }
                if (!handled) {
                    if (p > 0 && p < n_rhs) eng->always_active[p] = 1;
                    if (n > 0 && n < n_rhs) eng->always_active[n] = 1;
                }
            }
        }
    }

    /* 3. Pin ASRC, VCVS, DIO nodes in always_active + mark analog nodes */
    int acode = CKTtypelook("ASRC");
    if (acode >= 0 && ckt->CKThead[acode]) {
        for (ASRCmodel *m = (ASRCmodel *)ckt->CKThead[acode]; m; m = ASRCnextModel(m)) {
            for (ASRCinstance *h = ASRCinstances(m); h; h = (ASRCinstance *)h->gen.GENnextInstance) {
                eng->has_asrc = 1;
                if (h->ASRCposNode > 0 && h->ASRCposNode < n_rhs) {
                    eng->always_active[h->ASRCposNode] = 1;
                    ex->is_analog[h->ASRCposNode] = 1;
                }
                if (h->ASRCnegNode > 0 && h->ASRCnegNode < n_rhs) {
                    eng->always_active[h->ASRCnegNode] = 1;
                    ex->is_analog[h->ASRCnegNode] = 1;
                }
                if (h->ASRCbranch > 0 && h->ASRCbranch < n_rhs) {
                    eng->always_active[h->ASRCbranch] = 1;
                    ex->is_analog[h->ASRCbranch] = 1;
                }
                int nv_a = h->ASRCtree ? h->ASRCtree->numVars : 0;
                for (int k = 0; k < nv_a; k++) {
                    int u = h->ASRCvars[k];
                    if (u > 0 && u < n_rhs) {
                        eng->always_active[u] = 1;
                        ex->is_analog[u] = 1;
                    }
                }
            }
        }
    }

    int ecode = CKTtypelook("VCVS");
    if (ecode >= 0 && ckt->CKThead[ecode]) {
        for (VCVSmodel *m = (VCVSmodel *)ckt->CKThead[ecode]; m; m = VCVSnextModel(m)) {
            for (VCVSinstance *h = VCVSinstances(m); h; h = VCVSnextInstance(h)) {
                int enodes[5] = {
                    h->VCVSposNode, h->VCVSnegNode, h->VCVScontPosNode,
                    h->VCVScontNegNode, h->VCVSbranch
                };
                for (int k = 0; k < 5; k++) {
                    int u = enodes[k];
                    if (u > 0 && u < n_rhs) {
                        eng->always_active[u] = 1;
                        ex->is_analog[u] = 1;
                    }
                }
            }
        }
    }

    int dcode = CKTtypelook("Diode");
    if (dcode >= 0 && ckt->CKThead[dcode]) {
        for (DIOmodel *m = (DIOmodel *)ckt->CKThead[dcode]; m; m = DIOnextModel(m)) {
            for (DIOinstance *h = DIOinstances(m); h; h = DIOnextInstance(h)) {
                int dnodes[6] = {
                    h->DIOposNode, h->DIOnegNode, h->DIOposPrimeNode,
                    h->DIOposSwPrimeNode, h->DIOqpNode, h->DIOtempNode
                };
                for (int k = 0; k < 6; k++) {
                    int u = dnodes[k];
                    if (u > 0 && u < n_rhs) {
                        eng->always_active[u] = 1;
                        ex->is_analog[u] = 1;
                    }
                }
            }
        }
    }

    /* Mark nodes attached to large analog capacitors (>= 50 fF, e.g. CDAC / loop filter)
     * as analog-sensitive so they use tighter v_per_tol_analog */
    int ccode = CKTtypelook("Capacitor");
    if (ccode >= 0 && ckt->CKThead[ccode]) {
        for (CAPmodel *m = (CAPmodel *)ckt->CKThead[ccode]; m; m = CAPnextModel(m)) {
            for (CAPinstance *h = CAPinstances(m); h; h = CAPnextInstance(h)) {
                double mfac = (h->CAPm > 0.0) ? h->CAPm : 1.0;
                if (fabs(h->CAPcapac) * mfac >= 5.0e-14) {
                    if (h->CAPposNode > 0 && h->CAPposNode < n_rhs && !eng->is_rail[h->CAPposNode]) {
                        ex->is_analog[h->CAPposNode] = 1;
                        if (h->CAPnegNode > 0 && h->CAPnegNode < n_rhs && !eng->is_rail[h->CAPnegNode])
                            ex->is_rc_coupled[h->CAPposNode] = 1;
                    }
                    if (h->CAPnegNode > 0 && h->CAPnegNode < n_rhs && !eng->is_rail[h->CAPnegNode]) {
                        ex->is_analog[h->CAPnegNode] = 1;
                        if (h->CAPposNode > 0 && h->CAPposNode < n_rhs && !eng->is_rail[h->CAPposNode])
                            ex->is_rc_coupled[h->CAPnegNode] = 1;
                    }
                }
            }
        }
    }

    /* Analog nodes (ASRC/VCVS/DIO/large caps) already use tight v_per_tol_analog
     * (5e-5V) and v_wake_ana (1e-4V); keep digital nodes at cfg.v_per_tol/v_per_wake
     * so mixed-signal decks (ti12_full_300ns, pll_ring_150m_4us) get high digital replay. */

    /* 4. Resolve Primary Period T */
    if (eng->cfg.period_override > 0.0) {
        eng->pinfo.valid      = 1;
        eng->pinfo.source     = PER_DETECT_ENV;
        eng->pinfo.period     = eng->cfg.period_override;
        eng->pinfo.t0         = 0.0;
        eng->pinfo.confidence = 1.0;
    } else if (n_cands > 0) {
        /* Prefer Tier 1 (PULSE / repeating PWL clocks) over Tier 2 (SINE analog inputs) */
        int best_tier = 2;
        for (int i = 0; i < n_cands; i++) {
            if (cands[i].tier < best_tier)
                best_tier = cands[i].tier;
        }

        /* Collect clocks of best_tier and deduplicate by period */
        PerCandClock tier_cands[64];
        int nt = 0;
        for (int i = 0; i < n_cands; i++) {
            if (cands[i].tier == best_tier)
                tier_cands[nt++] = cands[i];
        }

        /* Sort ascending by period */
        for (int i = 0; i < nt; i++) {
            for (int j = i + 1; j < nt; j++) {
                if (tier_cands[j].dom.period < tier_cands[i].dom.period) {
                    PerCandClock tmp = tier_cands[i];
                    tier_cands[i] = tier_cands[j];
                    tier_cands[j] = tmp;
                }
            }
        }

        double T_sel = tier_cands[0].dom.period;
        double t0_sel = tier_cands[0].dom.t0;
        int is_lcm = 0;
        int any_pwl = tier_cands[0].is_pwl;

        for (int i = 1; i < nt; i++) {
            double Ti = tier_cands[i].dom.period;
            if (fabs(Ti - T_sel) <= 1.0e-4 * T_sel) {
                if (tier_cands[i].dom.t0 > t0_sel && tier_cands[i].dom.t0 < 0.35 * t_final)
                    t0_sel = tier_cands[i].dom.t0;
                continue;
            }
            double T_cand = 0.0;
            if (per_rational_lcm(T_sel, Ti, 0.35 * t_final, &T_cand)) {
                if (T_cand > T_sel * 1.001) {
                    T_sel = T_cand;
                    is_lcm = 1;
                }
            }
        }

        eng->pinfo.valid      = 1;
        eng->pinfo.period     = T_sel;
        eng->pinfo.t0         = t0_sel;
        eng->pinfo.confidence = 1.0;
        if (is_lcm)
            eng->pinfo.source = PER_DETECT_MULTI_LCM;
        else if (best_tier == 1)
            eng->pinfo.source = any_pwl ? PER_DETECT_VSRC_PWL : PER_DETECT_VSRC_PULSE;
        else
            eng->pinfo.source = PER_DETECT_VSRC_SINE;
    }

    /* Record detected clocks inventory & mark non-harmonic sources always_active */
    for (int i = 0; i < n_cands; i++) {
        if (eng->pinfo.n_clocks < PER_MAX_CLOCKS)
            eng->pinfo.clocks[eng->pinfo.n_clocks++] = cands[i].dom;
        if (eng->pinfo.valid && !per_is_harmonic_divisor(eng->pinfo.period, cands[i].dom.period)) {
            int u = cands[i].dom.src_node;
            int b = cands[i].dom.src_branch;
            if (u > 0 && u < n_rhs) eng->always_active[u] = 1;
            if (b > 0 && b < n_rhs) eng->always_active[b] = 1;
        }
    }

    /* Grounded DC rails are never marked always_active */
    for (int u = 1; u < n_rhs; u++) {
        if (eng->is_rail[u]) {
            eng->always_active[u] = 0;
            eng->node_class[u] = PER_NODE_RAIL;
        }
    }

    if (eng->pinfo.valid) {
        eng->stats.detected_period = eng->pinfo.period;

        /* Detect if any finite PWL reset finishes inside Cycle 0 [t0, t0 + T)
         * (e.g. riscv_picorv32 resetn @ 30.2ns inside [20ns, 60ns)) */
        ex->reset_in_c0 = 0;
        ex->reset_phi_cutoff = 0.0;
        double t0_p = eng->pinfo.t0;
        double T_p  = eng->pinfo.period;
        double max_c0_end = -1.0;
        for (int i = 0; i < ex->n_pwl_srcs; i++) {
            double te = ex->pwl_srcs[i].t_end;
            if (te > t0_p && te < t0_p + 0.80 * T_p && te > max_c0_end)
                max_c0_end = te;
        }
        if (max_c0_end > t0_p) {
            double cut = (max_c0_end - t0_p) + 0.15 * T_p;
            if (cut < 0.85 * T_p) {
                ex->reset_in_c0 = 1;
                ex->reset_phi_cutoff = cut;
            }
        }

        if (!per_cache_ensure_allocated(eng)) {
            eng->pinfo.valid = 0;
            return 0;
        }
    }

    per_build_adjacency(eng, ckt);
    per_build_ccc_groups(eng, ckt);
    return eng->pinfo.valid;
}

/* =========================================================================
 * Engine Lifecycle: per_lat_create / per_lat_destroy
 * ========================================================================= */

PerLatEngine *
per_lat_create(CKTcircuit *ckt)
{
    if (!ckt)
        return NULL;

    PerLatConfig cfg;
    per_lat_config_init(&cfg, ckt);
    if (!cfg.enabled)
        return NULL;

#ifdef XSPICE
    if (ckt->evt && ckt->evt->counts.num_insts > 0)
        return NULL;
#endif
    if (ckt->CKTsenInfo != NULL)
        return NULL;

    int n_rhs = ckt->CKTmaxEqNum;
#if defined(KLU)
    if (ckt->CKTmatrix && ckt->CKTmatrix->CKTkluMODE && ckt->CKTmatrix->SMPkluMatrix) {
        int kn = (int)ckt->CKTmatrix->SMPkluMatrix->KLUmatrixNrhs;
        if (kn > n_rhs)
            n_rhs = kn;
    }
#endif
    if (n_rhs < cfg.min_nodes || n_rhs > cfg.max_nodes)
        return NULL;

    PerLatEngine *eng = (PerLatEngine *)calloc(1, sizeof(PerLatEngine));
    PerLatExtra  *ex  = (PerLatExtra *)calloc(1, sizeof(PerLatExtra));
    if (!eng || !ex) {
        free(eng);
        free(ex);
        return NULL;
    }

    eng->cfg   = cfg;
    eng->n_rhs = n_rhs;
    eng->extra = ex;
    eng->verify_countdown = cfg.verify_interval;
    eng->last_t = -1.0;

    (void)per_env_double("NGSPICE_PER_VTOL", cfg.v_per_tol, &ex->user_vtol_given);
    (void)per_env_double("NGSPICE_PER_VWAKE", cfg.v_per_wake, &ex->user_vwake_given);
    ex->dt_jit_override = per_env_double("NGSPICE_PER_DT_JIT", 0.0, NULL);

    size_t sz = (size_t)(n_rhs + 1);
    eng->node_class    = (unsigned char *)calloc(sz, sizeof(unsigned char));
    eng->per_streak    = (unsigned char *)calloc(sz, sizeof(unsigned char));
    eng->is_rail       = (unsigned char *)calloc(sz, sizeof(unsigned char));
    eng->always_active = (unsigned char *)calloc(sz, sizeof(unsigned char));
    eng->is_replayed   = (unsigned char *)calloc(sz, sizeof(unsigned char));
    eng->wake_monitor  = (unsigned char *)calloc(sz, sizeof(unsigned char));
    eng->node_per_mult = (unsigned char *)calloc(sz, sizeof(unsigned char));
    eng->node_ccc      = (int *)malloc(sz * sizeof(int));
    eng->per_osc_list  = (int *)malloc(sz * sizeof(int));

    eng->v_replay      = (double *)calloc(sz, sizeof(double));
    eng->v_replay_prev = (double *)calloc(sz, sizeof(double));
    eng->v_period_min  = (double *)calloc(sz, sizeof(double));
    eng->v_period_max  = (double *)calloc(sz, sizeof(double));
    eng->v_max_diff    = (double *)calloc(sz, sizeof(double));

    ex->is_analog         = (unsigned char *)calloc(sz, sizeof(unsigned char));
    ex->is_voltage_node   = (unsigned char *)calloc(sz, sizeof(unsigned char));
    ex->is_periodic_safe  = (unsigned char *)calloc(sz, sizeof(unsigned char));
    ex->is_rc_coupled     = (unsigned char *)calloc(sz, sizeof(unsigned char));
    ex->wake_list         = (int *)malloc(sz * sizeof(int));
    ex->wake_has_per_nbr  = (unsigned char *)calloc(sz, sizeof(unsigned char));
    ex->active_list       = (int *)malloc(sz * sizeof(int));
    ex->v_max_diff_prev   = (double *)calloc(sz, sizeof(double));
    ex->v_burst_start     = (double *)calloc(sz, sizeof(double));
    ex->v_burst_offset    = (double *)calloc(sz, sizeof(double));
    ex->prev_end_v        = (double *)calloc(sz, sizeof(double));
    ex->v_post_reset_diff = (double *)calloc(sz, sizeof(double));
    ex->v_max_diff_2t     = (double *)calloc(sz, sizeof(double));
    ex->v_max_diff_4t     = (double *)calloc(sz, sizeof(double));
    ex->v_max_diff_tpl    = (double *)calloc(sz, sizeof(double));
    ex->harm_streak       = (unsigned char *)calloc(sz, sizeof(unsigned char));
    ex->curr_start_v      = (double *)calloc(sz, sizeof(double));
    ex->bfs_queue         = (int *)malloc(sz * sizeof(int));
    ex->bfs_dist          = (unsigned char *)calloc(sz, sizeof(unsigned char));
    ex->woken_list        = (int *)malloc(sz * sizeof(int));
    ex->selected_tpl_slot = -1;

    if (!eng->node_class || !eng->per_streak || !eng->is_rail ||
        !eng->always_active || !eng->is_replayed || !eng->wake_monitor ||
        !eng->node_per_mult || !eng->node_ccc || !eng->per_osc_list ||
        !eng->v_replay || !eng->v_replay_prev || !eng->v_period_min ||
        !eng->v_period_max || !eng->v_max_diff || !ex->is_analog ||
        !ex->is_voltage_node || !ex->is_periodic_safe || !ex->is_rc_coupled ||
        !ex->wake_list || !ex->wake_has_per_nbr || !ex->active_list ||
        !ex->v_max_diff_prev || !ex->v_burst_start || !ex->v_burst_offset ||
        !ex->prev_end_v || !ex->v_post_reset_diff || !ex->v_max_diff_2t ||
        !ex->v_max_diff_4t || !ex->v_max_diff_tpl || !ex->harm_streak ||
        !ex->curr_start_v || !ex->bfs_queue || !ex->bfs_dist || !ex->woken_list)
    {
        per_lat_destroy(eng);
        return NULL;
    }
    for (int u = 0; u <= n_rhs; u++)
        eng->node_ccc[u] = -1;

    eng->initialized = 1;
    per_lat_detect_period(eng, ckt);

    /* If no source-driven period found and autonomous tracking disabled, decline cleanly */
    if (!eng->pinfo.valid && !eng->cfg.allow_autonomous) {
        per_lat_destroy(eng);
        return NULL;
    }

    return eng;
}

void
per_lat_destroy(PerLatEngine *eng)
{
    if (!eng)
        return;

    per_cache_free(&eng->cache);
    free(eng->node_class);
    free(eng->per_streak);
    free(eng->is_rail);
    free(eng->always_active);
    free(eng->is_replayed);
    free(eng->wake_monitor);
    free(eng->node_per_mult);
    free(eng->node_ccc);
    free(eng->per_osc_list);
    free(eng->v_replay);
    free(eng->v_replay_prev);
    free(eng->v_period_min);
    free(eng->v_period_max);
    free(eng->v_max_diff);

    PerLatExtra *ex = (PerLatExtra *)eng->extra;
    if (ex) {
        free(ex->adj_ptr);
        free(ex->adj_idx);
        free(ex->is_analog);
        free(ex->is_voltage_node);
        free(ex->is_periodic_safe);
        free(ex->is_rc_coupled);
        free(ex->wake_list);
        free(ex->wake_has_per_nbr);
        free(ex->active_list);
        free(ex->v_max_diff_prev);
        free(ex->v_burst_start);
        free(ex->v_burst_offset);
        free(ex->ccc_ptr);
        free(ex->ccc_nodes);
        per_hist_free_all(ex);
        free(ex->v_max_diff_2t);
        free(ex->v_max_diff_4t);
        free(ex->v_max_diff_tpl);
        free(ex->harm_streak);
        free(ex->curr_start_v);
        free(ex->triples);
        free(ex->pwl_srcs);
        free(ex->curr_sample_dv);
        free(ex->prev_end_v);
        free(ex->v_post_reset_diff);
        free(ex->bfs_queue);
        free(ex->bfs_dist);
        free(ex->woken_list);
        per_auto_free(&ex->auto_trk);
        per_sc0_free(&ex->sc0);
        free(ex);
    }
    free(eng);
}

/* =========================================================================
 * Autonomous Period Detector (Fallback for Free-Running Oscillators)
 * ========================================================================= */

static int
per_auto_track_step(PerLatEngine *eng, CKTcircuit *ckt, double t, const double *rhs)
{
    PerLatExtra *ex = (PerLatExtra *)eng->extra;
    PerAutoTrack *at = &ex->auto_trk;
    int n_rhs = eng->n_rhs;
    double t_final = (ckt && ckt->CKTfinalTime > 0.0) ? ckt->CKTfinalTime : 1.0;

    if (at->phase == 0) {
        if (!at->cand_vmin) {
            size_t sz = (size_t)(n_rhs + 1);
            at->cand_vmin  = (double *)malloc(sz * sizeof(double));
            at->cand_vmax  = (double *)malloc(sz * sizeof(double));
            at->cand_cross = (int *)calloc(sz, sizeof(int));
            at->cand_prev  = (double *)malloc(sz * sizeof(double));
            if (!at->cand_vmin || !at->cand_vmax || !at->cand_cross || !at->cand_prev) {
                per_auto_free(at);
                eng->cfg.allow_autonomous = 0;
                return 0;
            }
            for (int u = 0; u < n_rhs; u++) {
                at->cand_vmin[u] = rhs[u];
                at->cand_vmax[u] = rhs[u];
                at->cand_prev[u] = rhs[u];
            }
            at->scan_t_end = 0.03 * t_final;
            at->scan_steps = 1;
            return 0;
        }

        for (int u = 1; u < n_rhs; u++) {
            if (eng->is_rail[u] || !ex->is_voltage_node[u])
                continue;
            double v = rhs[u];
            if (v < at->cand_vmin[u]) at->cand_vmin[u] = v;
            if (v > at->cand_vmax[u]) at->cand_vmax[u] = v;
            double span = at->cand_vmax[u] - at->cand_vmin[u];
            if (span > 0.3) {
                double mid = 0.5 * (at->cand_vmin[u] + at->cand_vmax[u]);
                if (at->cand_prev[u] < mid && v >= mid)
                    at->cand_cross[u]++;
            }
            at->cand_prev[u] = v;
        }
        at->scan_steps++;

        if (at->scan_steps >= 120 || t >= at->scan_t_end) {
            int best_u = -1;
            int best_c = 1;
            double best_span = 0.0;
            for (int u = 1; u < n_rhs; u++) {
                if (eng->is_rail[u] || !ex->is_voltage_node[u])
                    continue;
                double span = at->cand_vmax[u] - at->cand_vmin[u];
                if (span < 0.3)
                    continue;
                int c = at->cand_cross[u];
                if (c > best_c || (c == best_c && span > best_span)) {
                    best_c = c;
                    best_span = span;
                    best_u = u;
                }
            }
            if (best_u > 0) {
                eng->pinfo.auto_node  = best_u;
                eng->pinfo.auto_v_mid = 0.5 * (at->cand_vmin[best_u] + at->cand_vmax[best_u]);
                eng->pinfo.auto_prev_t = t;
                eng->pinfo.auto_prev_v = rhs[best_u];
                eng->pinfo.auto_cross_count = 0;
                at->phase = 1;
            } else {
                eng->cfg.allow_autonomous = 0;
            }
            free(at->cand_vmin); at->cand_vmin = NULL;
            free(at->cand_vmax); at->cand_vmax = NULL;
            free(at->cand_cross); at->cand_cross = NULL;
            free(at->cand_prev); at->cand_prev = NULL;
        }
        return 0;
    }

    if (at->phase == 1) {
        int u = eng->pinfo.auto_node;
        if (u <= 0 || u >= n_rhs)
            return 0;
        double v = rhs[u];
        double vmid = eng->pinfo.auto_v_mid;
        if (eng->pinfo.auto_prev_v < vmid && v >= vmid && t > eng->pinfo.auto_prev_t) {
            double frac = (v > eng->pinfo.auto_prev_v)
                          ? ((vmid - eng->pinfo.auto_prev_v) / (v - eng->pinfo.auto_prev_v))
                          : 0.0;
            double tc = eng->pinfo.auto_prev_t + frac * (t - eng->pinfo.auto_prev_t);
            eng->pinfo.auto_cross_count++;
            if (eng->pinfo.auto_cross_count >= 2) {
                double per = tc - eng->pinfo.auto_last_cross;
                if (per > 1.0e-15 && per < 0.25 * t_final) {
                    if (at->last_period > 0.0 &&
                        fabs(per - at->last_period) <= 0.02 * at->last_period)
                    {
                        at->period_match++;
                        if (at->period_match >= 2) {
                            eng->pinfo.valid      = 1;
                            eng->pinfo.source     = PER_DETECT_AUTONOMOUS;
                            eng->pinfo.period     = 0.5 * (per + at->last_period);
                            eng->pinfo.t0         = tc;
                            eng->pinfo.confidence = 0.85;
                            eng->stats.detected_period = eng->pinfo.period;
                            at->phase = 2;
                            if (!per_cache_ensure_allocated(eng)) {
                                eng->pinfo.valid = 0;
                                return 0;
                            }
                            return 1;
                        }
                    } else {
                        at->period_match = 0;
                    }
                    at->last_period = per;
                }
            }
            eng->pinfo.auto_last_cross = tc;
        }
        eng->pinfo.auto_prev_t = t;
        eng->pinfo.auto_prev_v = v;
    }
    return 0;
}

/* =========================================================================
 * Helper: Floating VSRC Triple Closure & Wake-Monitor Halo Rebuild
 * ========================================================================= */

static void
per_close_vsrc_triples_class(PerLatEngine *eng)
{
    PerLatExtra *ex = (PerLatExtra *)eng->extra;
    int n_rhs = eng->n_rhs;
    for (int ti = 0; ti < ex->n_triples; ti++) {
        int p = ex->triples[ti].pos;
        int n = ex->triples[ti].neg;
        int b = ex->triples[ti].br;
        int any_act = ((p > 0 && p < n_rhs && eng->node_class[p] == PER_NODE_ACTIVE) ||
                       (n > 0 && n < n_rhs && eng->node_class[n] == PER_NODE_ACTIVE) ||
                       (b > 0 && b < n_rhs && eng->node_class[b] == PER_NODE_ACTIVE));
        if (any_act) {
            if (p > 0 && p < n_rhs && !eng->is_rail[p]) {
                eng->node_class[p] = PER_NODE_ACTIVE;
                eng->is_replayed[p] = 0;
            }
            if (n > 0 && n < n_rhs && !eng->is_rail[n]) {
                eng->node_class[n] = PER_NODE_ACTIVE;
                eng->is_replayed[n] = 0;
            }
            if (b > 0 && b < n_rhs && !eng->is_rail[b]) {
                eng->node_class[b] = PER_NODE_ACTIVE;
                eng->is_replayed[b] = 0;
            }
        }
    }
}

static void
per_rebuild_wake_monitors(PerLatEngine *eng)
{
    PerLatExtra *ex = (PerLatExtra *)eng->extra;
    int n_rhs = eng->n_rhs;

    memset(eng->wake_monitor, 0, (size_t)(n_rhs + 1));
    ex->n_wake_list      = 0;
    ex->n_active_list    = 0;
    eng->n_per_osc_list  = 0;

    int n_per = 0, n_dc = 0, n_act = 0;
    unsigned long long n_2t = 0, n_4t = 0;
    for (int u = 1; u < n_rhs; u++) {
        switch ((PerNodeClass)eng->node_class[u]) {
        case PER_NODE_PER_LATENT:
            n_per++;
            if (eng->per_osc_list)
                eng->per_osc_list[eng->n_per_osc_list++] = u;
            if (eng->node_per_mult) {
                if (eng->node_per_mult[u] == 2) n_2t++;
                else if (eng->node_per_mult[u] == 4) n_4t++;
            }
            break;
        case PER_NODE_DC_LATENT:
            n_dc++;
            break;
        case PER_NODE_ACTIVE:
            n_act++;
            ex->active_list[ex->n_active_list++] = u;
            break;
        case PER_NODE_RAIL:
            break;
        }
    }
    eng->n_per_latent = n_per;
    eng->n_dc_latent  = n_dc;
    eng->n_active     = n_act;
    eng->stats.per_latent_nodes_last  = (unsigned long long)n_per;
    eng->stats.dc_latent_nodes_last   = (unsigned long long)n_dc;
    eng->stats.active_nodes_last      = (unsigned long long)n_act;
    eng->stats.harmonic_2t_nodes_last = n_2t;
    eng->stats.harmonic_4t_nodes_last = n_4t;

    if ((n_per + n_dc) == 0 || !ex->adj_built)
        return;

    const int *ap = ex->adj_ptr;
    const int *ai = ex->adj_idx;
    const unsigned char *rep = eng->is_replayed;
    const unsigned char *cls = eng->node_class;
    unsigned char *wm = eng->wake_monitor;
    double immune_thresh = 10.0 * eng->cfg.v_per_tol;

    for (int k = 0; k < ex->n_active_list; k++) {
        int u = ex->active_list[k];
        /* Skip non-voltage current branches and already-known large-swing aperiodic nodes
         * whose adjacent P nodes ALREADY proved immunity to u's swings throughout the
         * previous complete cycle (e.g. downstream loads of clock/bias drivers or off-FETs)! */
        if (!ex->is_voltage_node[u])
            continue;
        int proven_immune = (ex->v_max_diff_prev && ex->v_max_diff_prev[u] > immune_thresh);
        int e0 = ap[u];
        int e1 = ap[u + 1];
        int has_p = 0;
        int has_per = 0;
        for (int e = e0; e < e1; e++) {
            int v = ai[e];
            if (rep[v]) {
                /* Do not let downstream aperiodic nodes wake high-fanout clock/bias hubs */
                if (proven_immune && (ap[v + 1] - ap[v] > 16))
                    continue;
                has_p = 1;
                if (cls[v] == PER_NODE_PER_LATENT)
                    has_per = 1;
            }
        }
        if (has_p && !proven_immune) {
            wm[u] = 1;
            ex->wake_has_per_nbr[u] = (unsigned char)has_per;
            ex->wake_list[ex->n_wake_list++] = u;
        }
    }
}

/* =========================================================================
 * Edge-Preserving Sample Compaction & Recording
 * ========================================================================= */

/* Drop ~25% of lowest-activity interior samples from curr when buffer is full,
 * always keeping index 0 and curr_count - 1 intact so [0, T) coverage never drops. */
static void
per_compact_curr_buffer(PerLatEngine *eng)
{
    PerWaveCache *wc = &eng->cache;
    PerLatExtra *ex = (PerLatExtra *)eng->extra;
    int ns = wc->curr_count;
    if (ns < 8)
        return;

    int stride = wc->sparse_mode ? wc->n_osc : wc->n_rhs;
    int target_drop = ns / 4;
    if (target_drop < 2)
        target_drop = 2;

    /* Mark lowest-dv interior slots for removal using a simple adaptive threshold */
    unsigned char *drop = (unsigned char *)calloc((size_t)ns, 1);
    if (!drop)
        return;

    /* Compute median-like dv score over interior samples */
    double min_dv = DBL_MAX, max_dv = 0.0;
    for (int k = 1; k < ns - 1; k++) {
        double score = ex->curr_sample_dv[k];
        if (k + 1 < ns && ex->curr_sample_dv[k + 1] > score)
            score = ex->curr_sample_dv[k + 1];
        if (score < min_dv) min_dv = score;
        if (score > max_dv) max_dv = score;
    }

    int dropped = 0;
    double thresh = (min_dv < max_dv) ? (min_dv + 0.15 * (max_dv - min_dv)) : max_dv;
    /* Pass 1: drop alternate low-activity interior points */
    for (int k = 1; k < ns - 1 && dropped < target_drop; k += 2) {
        double score = ex->curr_sample_dv[k];
        if (k + 1 < ns && ex->curr_sample_dv[k + 1] > score)
            score = ex->curr_sample_dv[k + 1];
        if (score <= thresh) {
            drop[k] = 1;
            dropped++;
        }
    }
    /* Pass 2: if still need more slots, drop every 4th interior point */
    for (int k = 2; k < ns - 1 && dropped < target_drop; k += 4) {
        if (!drop[k]) {
            drop[k] = 1;
            dropped++;
        }
    }

    int dst = 0;
    for (int src = 0; src < ns; src++) {
        if (drop[src])
            continue;
        if (dst != src) {
            wc->curr_phi[dst] = wc->curr_phi[src];
            ex->curr_sample_dv[dst] = ex->curr_sample_dv[src];
            if (stride > 0) {
                if (!wc->use_fp32) {
                    memcpy(wc->curr_v_f64 + (size_t)dst * (size_t)stride,
                           wc->curr_v_f64 + (size_t)src * (size_t)stride,
                           (size_t)stride * sizeof(double));
                } else {
                    memcpy(wc->curr_v_f32 + (size_t)dst * (size_t)stride,
                           wc->curr_v_f32 + (size_t)src * (size_t)stride,
                           (size_t)stride * sizeof(float));
                }
            }
        }
        dst++;
    }
    wc->curr_count = dst;
    free(drop);
}

static void
per_store_curr_sample(PerLatEngine *eng, double phi, const double *rhs)
{
    PerWaveCache *wc = &eng->cache;
    PerLatExtra *ex = (PerLatExtra *)eng->extra;
    int n_rhs = eng->n_rhs;
    double T = eng->pinfo.period;

    /* Sparse Cycle-0 dynamic discovery mode (N > 100k, first cycle) */
    if (wc->sparse_mode && ex->sc0.active) {
        PerSparseC0 *sc0 = &ex->sc0;
        if (sc0->n_samples == 0) {
            memcpy(wc->v_dc_ref + 1, rhs + 1, (size_t)(n_rhs - 1) * sizeof(double));
            memcpy(sc0->last_rhs + 1, rhs + 1, (size_t)(n_rhs - 1) * sizeof(double));
            sc0->phi[0] = phi;
            sc0->n_samples = 1;
            ex->curr_sample_dv[0] = 1.0;
            return;
        }

        double max_dv = 0.0;
        for (int u = 1; u < n_rhs; u++) {
            if (eng->is_rail[u])
                continue;
            double dv = fabs(rhs[u] - sc0->last_rhs[u]);
            if (dv > max_dv)
                max_dv = dv;
        }

        int slot = sc0->n_samples;
        int replace_last = 0;
        if (sc0->n_samples >= 2 &&
            max_dv < eng->cfg.edge_dv_thresh &&
            ex->curr_sample_dv[sc0->n_samples - 1] < eng->cfg.edge_dv_thresh &&
            (phi - sc0->phi[sc0->n_samples - 2]) < T / 32.0)
        {
            slot = sc0->n_samples - 1;
            replace_last = 1;
        } else if (sc0->n_samples >= sc0->cap_samples) {
            /* Overwrite last slot if plateau, else drop every 2nd slot in-place */
            int new_ns = 1;
            for (int s = 2; s < sc0->n_samples; s += 2) {
                sc0->phi[new_ns] = sc0->phi[s];
                ex->curr_sample_dv[new_ns] = ex->curr_sample_dv[s];
                for (int k = 0; k < sc0->n_osc; k++) {
                    sc0->v_f32[(size_t)k * (size_t)sc0->cap_samples + (size_t)new_ns] =
                        sc0->v_f32[(size_t)k * (size_t)sc0->cap_samples + (size_t)s];
                }
                new_ns++;
            }
            sc0->n_samples = new_ns;
            slot = new_ns;
        }

        /* Discover any newly oscillating nodes (|rhs[u] - v_dc_ref[u]| > v_dc_tol) */
        double dc_tol = eng->cfg.v_dc_tol;
        for (int u = 1; u < n_rhs; u++) {
            if (eng->is_rail[u])
                continue;
            int k = wc->node_to_osc[u];
            if (k < 0) {
                if (fabs(rhs[u] - wc->v_dc_ref[u]) > dc_tol && sc0->n_osc < sc0->osc_max_cap) {
                    if (sc0->n_osc >= sc0->osc_cap) {
                        int ncap = sc0->osc_cap * 2;
                        if (ncap > sc0->osc_max_cap) ncap = sc0->osc_max_cap;
                        int *nn = (int *)realloc(sc0->osc_nodes, (size_t)ncap * sizeof(int));
                        float *nv = (float *)realloc(sc0->v_f32,
                                                     (size_t)ncap * (size_t)sc0->cap_samples * sizeof(float));
                        if (!nn || !nv) {
                            if (nn) sc0->osc_nodes = nn;
                            if (nv) sc0->v_f32 = nv;
                            continue;
                        }
                        sc0->osc_nodes = nn;
                        sc0->v_f32 = nv;
                        sc0->osc_cap = ncap;
                    }
                    k = sc0->n_osc++;
                    sc0->osc_nodes[k] = u;
                    wc->node_to_osc[u] = k;
                    float vdc = (float)wc->v_dc_ref[u];
                    float *row = sc0->v_f32 + (size_t)k * (size_t)sc0->cap_samples;
                    for (int s = 0; s < slot; s++)
                        row[s] = vdc;
                }
            }
            if (k >= 0) {
                sc0->v_f32[(size_t)k * (size_t)sc0->cap_samples + (size_t)slot] = (float)rhs[u];
            }
        }

        sc0->phi[slot] = phi;
        ex->curr_sample_dv[slot] = max_dv;
        if (!replace_last)
            sc0->n_samples = slot + 1;
        memcpy(sc0->last_rhs + 1, rhs + 1, (size_t)(n_rhs - 1) * sizeof(double));
        return;
    }

    /* Standard phase-major storage (dense or post-Cycle-0 sparse) */
    int stride = wc->sparse_mode ? wc->n_osc : n_rhs;
    int ns = wc->curr_count;

    double max_dv = 1.0;
    if (ns > 0) {
        max_dv = 0.0;
        if (!wc->sparse_mode) {
            if (!wc->use_fp32) {
                const double *last = wc->curr_v_f64 + (size_t)(ns - 1) * (size_t)stride;
                for (int u = 1; u < n_rhs; u++) {
                    if (eng->is_rail[u]) continue;
                    double dv = fabs(rhs[u] - last[u]);
                    if (dv > max_dv) max_dv = dv;
                }
            } else {
                const float *last = wc->curr_v_f32 + (size_t)(ns - 1) * (size_t)stride;
                for (int u = 1; u < n_rhs; u++) {
                    if (eng->is_rail[u]) continue;
                    double dv = fabs(rhs[u] - (double)last[u]);
                    if (dv > max_dv) max_dv = dv;
                }
            }
        } else if (stride > 0) {
            const int *osc = wc->osc_nodes;
            if (!wc->use_fp32) {
                const double *last = wc->curr_v_f64 + (size_t)(ns - 1) * (size_t)stride;
                for (int k = 0; k < stride; k++) {
                    double dv = fabs(rhs[osc[k]] - last[k]);
                    if (dv > max_dv) max_dv = dv;
                }
            } else {
                const float *last = wc->curr_v_f32 + (size_t)(ns - 1) * (size_t)stride;
                for (int k = 0; k < stride; k++) {
                    double dv = fabs(rhs[osc[k]] - (double)last[k]);
                    if (dv > max_dv) max_dv = dv;
                }
            }
        }
    }

    /* Flat-plateau thinning: overwrite last slot when both consecutive deltas are flat */
    int slot = ns;
    int replace_last = 0;
    if (ns >= 2 &&
        max_dv < eng->cfg.edge_dv_thresh &&
        ex->curr_sample_dv[ns - 1] < eng->cfg.edge_dv_thresh &&
        (phi - wc->curr_phi[ns - 2]) < T / 32.0)
    {
        slot = ns - 1;
        replace_last = 1;
    } else if (ns >= wc->cap_samples) {
        per_compact_curr_buffer(eng);
        slot = wc->curr_count;
        if (slot >= wc->cap_samples)
            slot = wc->cap_samples - 1;
    }

    wc->curr_phi[slot] = phi;
    ex->curr_sample_dv[slot] = max_dv;

    if (!wc->sparse_mode) {
        if (!wc->use_fp32) {
            double *dst = wc->curr_v_f64 + (size_t)slot * (size_t)stride;
            dst[0] = 0.0;
            memcpy(dst + 1, rhs + 1, (size_t)(n_rhs - 1) * sizeof(double));
        } else {
            float *dst = wc->curr_v_f32 + (size_t)slot * (size_t)stride;
            dst[0] = 0.0f;
            for (int u = 1; u < n_rhs; u++)
                dst[u] = (float)rhs[u];
        }
    } else if (stride > 0) {
        const int *osc = wc->osc_nodes;
        if (!wc->use_fp32) {
            double *dst = wc->curr_v_f64 + (size_t)slot * (size_t)stride;
            for (int k = 0; k < stride; k++)
                dst[k] = rhs[osc[k]];
        } else {
            float *dst = wc->curr_v_f32 + (size_t)slot * (size_t)stride;
            for (int k = 0; k < stride; k++)
                dst[k] = (float)rhs[osc[k]];
        }
    }

    if (!replace_last && slot + 1 > wc->curr_count)
        wc->curr_count = slot + 1;
}

/* =========================================================================
 * Period Boundary Classification & Drift-Free Cache Rollover
 * ========================================================================= */

static void
per_classify_on_rollover(PerLatEngine *eng, CKTcircuit *ckt, double t_now, const double *rhs_now)
{
    double t0_clk = per_mono_sec();
    PerWaveCache *wc = &eng->cache;
    PerLatExtra *ex = (PerLatExtra *)eng->extra;
    int n_rhs = eng->n_rhs;
    double T = eng->pinfo.period;

    /* Cycle 0 completion: finalize cache into prev_* (no classification yet) */
    if (!wc->ref_valid) {
        if (wc->sparse_mode && ex->sc0.active) {
            per_cache_finalize_sparse_c0(eng);
        } else if (wc->curr_count >= 2) {
            double *tp = wc->prev_phi;   wc->prev_phi   = wc->curr_phi;   wc->curr_phi   = tp;
            double *td = wc->prev_v_f64; wc->prev_v_f64 = wc->curr_v_f64; wc->curr_v_f64 = td;
            float  *tf = wc->prev_v_f32; wc->prev_v_f32 = wc->curr_v_f32; wc->curr_v_f32 = tf;
            wc->prev_count  = wc->curr_count;
            wc->curr_count  = 0;
            wc->ref_valid   = 1;
            wc->last_cursor = 0;
        }
        if (wc->ref_valid) {
            per_hist_push_prev(eng, eng->pinfo.cycle_index,
                               ex->curr_start_valid ? ex->curr_start_v : NULL);
        }
        memcpy(ex->prev_end_v + 1, rhs_now + 1, (size_t)(n_rhs - 1) * sizeof(double));
        ex->prev_end_valid = 1;
        ex->sparse_replay_seeded = 0;
        eng->stats.cycles_completed++;
        eng->stats.time_classify_s += (per_mono_sec() - t0_clk);
        return;
    }

    /* Check which finite PWL sources are still active (haven't finished by t_now - T) */
    unsigned char *pwl_active_mask = NULL;
    if (ex->n_pwl_srcs > 0) {
        pwl_active_mask = (unsigned char *)calloc((size_t)(n_rhs + 1), 1);
        if (pwl_active_mask) {
            for (int i = 0; i < ex->n_pwl_srcs; i++) {
                /* Active if PWL transitioned during the just-completed period [t_now - T, t_now] */
                if (ex->pwl_srcs[i].t_end > t_now - T - 1.0e-15) {
                    int p = ex->pwl_srcs[i].pos;
                    int n = ex->pwl_srcs[i].neg;
                    int b = ex->pwl_srcs[i].br;
                    if (p > 0 && p < n_rhs) pwl_active_mask[p] = 1;
                    if (n > 0 && n < n_rhs) pwl_active_mask[n] = 1;
                    if (b > 0 && b < n_rhs) pwl_active_mask[b] = 1;
                }
            }
        }
    }

    int req_streak = eng->cfg.per_streak;
    /* In sparse_mode (1.10M+ SLS), require >= 2 consecutive matching cycles for oscillating
     * PER_NODE_PER_LATENT nodes so uic startup cycles never replay inaccurate coarse waveforms! */
    int req_per_osc_streak = (wc->sparse_mode && req_streak < 2) ? 2 : req_streak;
    double v_tol_dig = eng->cfg.v_per_tol;
    double v_tol_ana = eng->cfg.v_per_tol_analog;
    double v_dc_tol  = eng->cfg.v_dc_tol;
    int n_newly_periodic = 0;
    int n_demoted = 0;

    int have_2t = (eng->cfg.max_harm_mult >= 2 && ex->hist_count >= 2 && ex->hist[1].valid &&
                   ex->n_samples_2t >= 10);
    int have_4t = (eng->cfg.max_harm_mult >= 4 && ex->hist_count >= 4 && ex->hist[3].valid &&
                   ex->n_samples_4t >= 10);
    int have_tpl = (ex->selected_tpl_slot >= 1 && ex->selected_tpl_slot < ex->hist_count &&
                    ex->hist[ex->selected_tpl_slot].valid && ex->n_samples_tpl >= 10);
    int hist_2t_stride = have_2t ? ex->hist[1].stride : 0;
    /* In sparse_mode (1.10M SLS), also preserve tighter periodic tolerance (1e-4V) for
     * PER_NODE_PER_LATENT so replayed clock-tree/oscillating waveforms match exact KCL! */
    double v_tol_per_osc = wc->sparse_mode ? ((v_tol_dig < 1.0e-4) ? v_tol_dig : 1.0e-4) : v_tol_dig;
    int hist_4t_stride = have_4t ? ex->hist[3].stride : 0;
    int hist_tpl_stride = have_tpl ? ex->hist[ex->selected_tpl_slot].stride : 0;

    unsigned char *newly_promoted = (unsigned char *)calloc((size_t)(n_rhs + 1), 1);
    unsigned char *fast_dc_prom   = (unsigned char *)calloc((size_t)(n_rhs + 1), 1);

    for (int u = 1; u < n_rhs; u++) {
        if (eng->is_rail[u]) {
            eng->node_class[u]  = PER_NODE_RAIL;
            eng->is_replayed[u] = 0;
            if (eng->node_per_mult) eng->node_per_mult[u] = 0;
            ex->is_periodic_safe[u] = 0;
            ex->harm_streak[u] = 0;
            continue;
        }
        int was_rep = eng->is_replayed[u];
        if (eng->always_active[u] || (pwl_active_mask && pwl_active_mask[u])) {
            eng->node_class[u]  = PER_NODE_ACTIVE;
            eng->is_replayed[u] = 0;
            eng->per_streak[u]  = 0;
            if (eng->node_per_mult) eng->node_per_mult[u] = 0;
            ex->is_periodic_safe[u] = 0;
            ex->harm_streak[u] = 0;
            if (was_rep) n_demoted++;
            continue;
        }

        double swing = eng->v_period_max[u] - eng->v_period_min[u];
        double diff  = eng->v_max_diff[u];
        double tol   = ex->is_analog[u] ? v_tol_ana : ((swing > v_dc_tol) ? v_tol_per_osc : v_tol_dig);

        /* In sparse_mode, a node can ONLY be classified as oscillating PER_NODE_PER_LATENT
         * if it is actually stored in osc_nodes[] (node_to_osc[u] >= 0)! Otherwise it has
         * no waveform samples and must stay ACTIVE if swing > v_dc_tol. */
        int osc_k = wc->sparse_mode ? (wc->node_to_osc ? wc->node_to_osc[u] : -1) : u;
        int has_wave = (!wc->sparse_mode || (osc_k >= 0 && osc_k < wc->n_osc));
        int has_2t_u = (have_2t && has_wave && (!wc->sparse_mode || osc_k < hist_2t_stride));
        int has_4t_u = (have_4t && has_wave && (!wc->sparse_mode || osc_k < hist_4t_stride));
        int has_tpl_u = (have_tpl && has_wave && (!wc->sparse_mode || osc_k < hist_tpl_stride));

        /* Fast-DC promotion for digital nodes settled flat across the ENTIRE period
         * (e.g. post-reset flops & finished PWL reset lines after Period 0 reset edge).
         * Use v_dc_tol for large SLS (sparse_mode) so drifting high-Z analog pins never
         * get promoted as DC-latent, and v_tol_dig for standard digital decks. */
        double fdc_tol = wc->sparse_mode ? v_dc_tol : v_tol_dig;
        int is_fast_dc = (!ex->is_analog[u] &&
                          swing <= fdc_tol &&
                          ex->prev_end_valid &&
                          fabs(rhs_now[u] - ex->prev_end_v[u]) <= fdc_tol);

        /* Post-reset Cycle-1 promotion: when a finite PWL reset ended inside Cycle 0,
         * digital nodes that did not toggle rail-to-rail in Cycle 1 (swing <= 0.25V)
         * and matched Cycle 0 throughout the post-reset tail promote using Cycle 1's
         * clean post-reset waveform (swapped into prev on Cycle 1 rollover). */
        int is_post_rst_ok = (ex->reset_in_c0 &&
                              eng->stats.cycles_completed == 1 &&
                              !ex->is_analog[u] &&
                              !wc->sparse_mode &&
                              swing <= 0.25 &&
                              ex->v_post_reset_diff[u] <= v_tol_dig &&
                              ex->prev_end_valid &&
                              fabs(rhs_now[u] - ex->prev_end_v[u]) <= v_tol_dig);

        /* V2 Multi-Period Harmonic (2T / 4T) & K-State Template Classification:
         * - 2T/4T requires >= 2 consecutive matching harmonic cycles (harm_streak >= 2)
         *   so transient non-periodic nodes (e.g. SDM PDM 0/1 flips or SLS settling) never
         *   get falsely promoted on a single lucky lag-2 match!
         * - Nodes with swing > v_dc_tol MUST have actual waveform storage (has_wave == 1). */
        unsigned char det_mult = 0;
        if (diff <= tol || is_fast_dc || is_post_rst_ok) {
            det_mult = 1;
            ex->harm_streak[u] = 0;
        } else if (has_2t_u && ex->v_max_diff_2t[u] <= tol) {
            if (ex->harm_streak[u] < 255) ex->harm_streak[u]++;
            if (ex->harm_streak[u] >= 2)
                det_mult = 2;
        } else if (has_4t_u && ex->v_max_diff_4t[u] <= tol) {
            if (ex->harm_streak[u] < 255) ex->harm_streak[u]++;
            if (ex->harm_streak[u] >= 2)
                det_mult = 4;
        } else if (has_tpl_u && !ex->is_analog[u] && ex->v_max_diff_tpl[u] <= tol) {
            if (ex->harm_streak[u] < 255) ex->harm_streak[u]++;
            if (ex->harm_streak[u] >= 2)
                det_mult = 1;
        } else {
            ex->harm_streak[u] = 0;
        }

        if (det_mult > 0 && (swing <= v_dc_tol || has_wave)) {
            if (eng->per_streak[u] < 255)
                eng->per_streak[u]++;
            int need_st = (swing <= v_dc_tol) ? req_streak : req_per_osc_streak;
            if ((int)eng->per_streak[u] >= need_st) {
                if (swing <= v_dc_tol) {
                    eng->node_class[u] = PER_NODE_DC_LATENT;
                } else {
                    eng->node_class[u] = PER_NODE_PER_LATENT;
                }
                eng->is_replayed[u] = 1;
                if (eng->node_per_mult) eng->node_per_mult[u] = det_mult;
                ex->is_periodic_safe[u] = 1;
                if (!was_rep) {
                    n_newly_periodic++;
                    if (newly_promoted) newly_promoted[u] = 1;
                }
                if (is_fast_dc && swing <= v_dc_tol && diff > tol && fast_dc_prom)
                    fast_dc_prom[u] = 1;
            } else {
                eng->node_class[u]  = PER_NODE_ACTIVE;
                eng->is_replayed[u] = 0;
                if (eng->node_per_mult) eng->node_per_mult[u] = 0;
                ex->is_periodic_safe[u] = 0;
                if (was_rep) n_demoted++;
            }
        } else {
            eng->per_streak[u]  = 0;
            eng->node_class[u]  = PER_NODE_ACTIVE;
            eng->is_replayed[u] = 0;
            if (eng->node_per_mult) eng->node_per_mult[u] = 0;
            ex->is_periodic_safe[u] = 0;
            if (was_rep) n_demoted++;
        }
    }

    free(pwl_active_mask);

    /* V2 CCC Partition-Level Coherence:
     * Keep small conducting channel components (<= 64 nodes) coherent: if ANY node in a
     * CCC is genuinely active (aperiodic), keep the whole CCC active so internal R/C/channel
     * KCL is 100% exact without splitting a standard cell or switched-cap stage mid-channel! */
    if (eng->cfg.use_ccc_groups && ex->ccc_built && eng->n_ccc_groups > 0) {
        unsigned long long frozen_grps = 0;
        for (int g = 0; g < eng->n_ccc_groups; g++) {
            int p0 = ex->ccc_ptr[g];
            int p1 = ex->ccc_ptr[g + 1];
            int any_act = 0;
            for (int k = p0; k < p1; k++) {
                int u = ex->ccc_nodes[k];
                if (!eng->is_replayed[u]) {
                    any_act = 1;
                    break;
                }
            }
            if (any_act) {
                for (int k = p0; k < p1; k++) {
                    int u = ex->ccc_nodes[k];
                    if (eng->is_replayed[u]) {
                        eng->node_class[u]  = PER_NODE_ACTIVE;
                        eng->is_replayed[u] = 0;
                    }
                }
            } else {
                frozen_grps++;
            }
        }
        eng->stats.ccc_frozen_groups_last = frozen_grps;
    }

    /* Ensure floating VSRC triples stay consistent */
    per_close_vsrc_triples_class(eng);

    /* Selective Analog-Coupled Safety Halo:
     * Directional A_{P,A} WakeScale in SMPkluSubPreparePeriodic() already handles unilateral
     * MOSFET gate boundaries without shrinking P on dense CMOS decks (riscv, sdm16, sar12).
     * Keep a 1-hop safety halo ONLY for strongly RC/analog-coupled nodes (is_rc_coupled[v])
     * touching an aperiodic node so switched-cap / loop-filter boundaries stay clean. */
    if (ex->adj_built) {
        unsigned char *halo_move = (unsigned char *)calloc((size_t)(n_rhs + 1), 1);
        if (halo_move) {
            const int *ap = ex->adj_ptr;
            const int *ai = ex->adj_idx;
            for (int u = 1; u < n_rhs; u++) {
                if (eng->is_rail[u] || ex->is_periodic_safe[u])
                    continue;
                int e0 = ap[u];
                int e1 = ap[u + 1];
                for (int e = e0; e < e1; e++) {
                    int v = ai[e];
                    if (v > 0 && v < n_rhs && eng->is_replayed[v] &&
                        !eng->is_rail[v] && ex->is_rc_coupled[v] &&
                        (ap[v + 1] - ap[v] <= 24))
                    {
                        halo_move[v] = 1;
                    }
                }
            }
            for (int v = 1; v < n_rhs; v++) {
                if (halo_move[v]) {
                    eng->node_class[v]  = PER_NODE_ACTIVE;
                    eng->is_replayed[v] = 0;
                }
            }
            free(halo_move);
            per_close_vsrc_triples_class(eng);
        }
    }

    /* Update reference waveform prev_* cleanly without accumulating replay drift */
    if (ex->replay_in_cycle == 0 && wc->curr_count >= 2) {
        /* Pure full-transient cycle: O(1) swap gives freshest exact reference */
        double *tp = wc->prev_phi;   wc->prev_phi   = wc->curr_phi;   wc->curr_phi   = tp;
        double *td = wc->prev_v_f64; wc->prev_v_f64 = wc->curr_v_f64; wc->curr_v_f64 = td;
        float  *tf = wc->prev_v_f32; wc->prev_v_f32 = wc->curr_v_f32; wc->curr_v_f32 = tf;
        wc->prev_count  = wc->curr_count;
        wc->curr_count  = 0;
        wc->last_cursor = 0;

        /* For sparse mode, refresh v_dc_ref for DC-latent nodes */
        if (wc->sparse_mode && wc->v_dc_ref) {
            for (int u = 1; u < n_rhs; u++) {
                if (eng->node_class[u] == PER_NODE_DC_LATENT)
                    wc->v_dc_ref[u] = rhs_now[u];
            }
        }
    } else if (wc->curr_count >= 2 && (n_newly_periodic > 0 || fast_dc_prom != NULL)) {
        /* Mixed replay cycle: preserve exact prev_* for already-periodic nodes,
         * and install fresh waveforms ONLY for newly-promoted or fast-DC nodes! */
        int cur_c = 0;
        int stride = wc->sparse_mode ? wc->n_osc : n_rhs;
        for (int s = 0; s < wc->prev_count; s++) {
            double phi_s = wc->prev_phi[s];
            int c0 = 0, c1 = 0;
            double alpha = 0.0;
            if (!per_find_phase_bracket(wc->curr_phi, wc->curr_count, phi_s, T,
                                        &cur_c, &c0, &c1, &alpha))
                break;
            double w0 = 1.0 - alpha, w1 = alpha;

            if (!wc->sparse_mode) {
                if (!wc->use_fp32) {
                    double *dst = wc->prev_v_f64 + (size_t)s * (size_t)stride;
                    const double *r0 = wc->curr_v_f64 + (size_t)c0 * (size_t)stride;
                    const double *r1 = wc->curr_v_f64 + (size_t)c1 * (size_t)stride;
                    for (int u = 1; u < n_rhs; u++) {
                        if (fast_dc_prom && fast_dc_prom[u])
                            dst[u] = rhs_now[u];
                        else if (newly_promoted && newly_promoted[u])
                            dst[u] = w0 * r0[u] + w1 * r1[u];
                    }
                } else {
                    float *dst = wc->prev_v_f32 + (size_t)s * (size_t)stride;
                    const float *r0 = wc->curr_v_f32 + (size_t)c0 * (size_t)stride;
                    const float *r1 = wc->curr_v_f32 + (size_t)c1 * (size_t)stride;
                    for (int u = 1; u < n_rhs; u++) {
                        if (fast_dc_prom && fast_dc_prom[u])
                            dst[u] = (float)rhs_now[u];
                        else if (newly_promoted && newly_promoted[u])
                            dst[u] = (float)(w0 * (double)r0[u] + w1 * (double)r1[u]);
                    }
                }
            } else if (stride > 0) {
                const int *osc = wc->osc_nodes;
                if (!wc->use_fp32) {
                    double *dst = wc->prev_v_f64 + (size_t)s * (size_t)stride;
                    const double *r0 = wc->curr_v_f64 + (size_t)c0 * (size_t)stride;
                    const double *r1 = wc->curr_v_f64 + (size_t)c1 * (size_t)stride;
                    for (int k = 0; k < stride; k++) {
                        int u = osc[k];
                        if (fast_dc_prom && fast_dc_prom[u])
                            dst[k] = rhs_now[u];
                        else if (newly_promoted && newly_promoted[u])
                            dst[k] = w0 * r0[k] + w1 * r1[k];
                    }
                } else {
                    float *dst = wc->prev_v_f32 + (size_t)s * (size_t)stride;
                    const float *r0 = wc->curr_v_f32 + (size_t)c0 * (size_t)stride;
                    const float *r1 = wc->curr_v_f32 + (size_t)c1 * (size_t)stride;
                    for (int k = 0; k < stride; k++) {
                        int u = osc[k];
                        if (fast_dc_prom && fast_dc_prom[u])
                            dst[k] = (float)rhs_now[u];
                        else if (newly_promoted && newly_promoted[u])
                            dst[k] = (float)(w0 * (double)r0[k] + w1 * (double)r1[k]);
                    }
                }
            }
        }
        if (wc->sparse_mode && wc->v_dc_ref) {
            for (int u = 1; u < n_rhs; u++) {
                if ((fast_dc_prom && fast_dc_prom[u]) ||
                    (newly_promoted && newly_promoted[u] && eng->node_class[u] == PER_NODE_DC_LATENT))
                    wc->v_dc_ref[u] = rhs_now[u];
            }
        }
        wc->curr_count = 0;
    } else {
        wc->curr_count = 0;
    }

    /* Even after a pure swap, if a node was promoted via fast_dc (meaning it was flat in
     * Period m, which is now in prev!), its prev entries are already flat = rhs_now[u]. */
    free(newly_promoted);
    free(fast_dc_prom);

    /* Push completed cycle into V2 rolling multi-period / template history bank */
    if (wc->ref_valid) {
        per_hist_push_prev(eng, eng->pinfo.cycle_index,
                           ex->curr_start_valid ? ex->curr_start_v : NULL);
    }

    /* Select best K-state template for the UPCOMING cycle starting at rhs_now */
    ex->selected_tpl_slot = per_hist_select_template(eng, rhs_now);

    /* Track cycle stability for adaptive burst sizing */
    if (ex->wakes_this_cycle <= 2) {
        if (ex->stable_cycles < 100) ex->stable_cycles++;
    } else {
        ex->stable_cycles = 0;
    }
    ex->wakes_this_cycle = 0;

    /* Save completed cycle's v_max_diff BEFORE rebuild_wake_monitors so downstream
     * aperiodic nodes whose adjacent P nodes stayed periodic-clean are recognized as immune! */
    if (ex->v_max_diff_prev)
        memcpy(ex->v_max_diff_prev + 1, eng->v_max_diff + 1, (size_t)(n_rhs - 1) * sizeof(double));

    /* Rebuild wake monitors & update summary counts */
    per_rebuild_wake_monitors(eng);
    /* In sparse_mode (1.10M+ SLS), require dense edge coverage (prev_count >= 128) and
     * meaningful oscillating periodic set (n_per_latent >= 64) before enabling periodic
     * waveform replay; otherwise DC-COMPFAST handles pure DC latency cleanly with zero
     * coarse-interpolation KCL mismatch on clock edges! */
    int sparse_replay_ok = (!wc->sparse_mode ||
                            (wc->prev_count >= 128 && eng->n_per_latent >= 64));
    eng->replay_ready = (wc->ref_valid && sparse_replay_ok &&
                         (eng->n_per_latent + eng->n_dc_latent) > 0) ? 1 : 0;
    if (n_demoted > 0 && ckt && ckt->CKTperLatActive)
        per_lat_end_replay(eng, ckt);

    memcpy(ex->prev_end_v + 1, rhs_now + 1, (size_t)(n_rhs - 1) * sizeof(double));
    ex->prev_end_valid = 1;
    ex->sparse_replay_seeded = 0;
    eng->n_woken_this_cycle = 0;
    eng->stats.cycles_completed++;
    eng->stats.per_latent_nodes_sum += (unsigned long long)(eng->n_per_latent + eng->n_dc_latent);
    eng->stats.time_classify_s += (per_mono_sec() - t0_clk);

    if (eng->cfg.debug) {
        fprintf(stderr,
                "[PER_LAT_DBG] cyc=%llu t=%.6e per=%d(2T=%llu,4T=%llu) dc=%d act=%d rail=%d "
                "ccc=%llu/%llu tpl=%d/%d prev_S=%d sparse=%d(osc=%d)\n",
                eng->stats.cycles_completed, t_now,
                eng->n_per_latent, eng->stats.harmonic_2t_nodes_last, eng->stats.harmonic_4t_nodes_last,
                eng->n_dc_latent, eng->n_active, eng->n_rails,
                eng->stats.ccc_frozen_groups_last, eng->stats.ccc_total_groups,
                eng->active_template_id, eng->n_templates_stored,
                wc->prev_count, wc->sparse_mode, wc->n_osc);
    }
}

static void
per_reset_cycle_accumulators(PerLatEngine *eng, const double *rhs)
{
    PerLatExtra *ex = (PerLatExtra *)eng->extra;
    int n_rhs = eng->n_rhs;
    for (int u = 1; u < n_rhs; u++) {
        eng->v_period_min[u] = rhs[u];
        eng->v_period_max[u] = rhs[u];
        eng->v_max_diff[u]   = 0.0;
        if (ex) {
            if (ex->v_post_reset_diff) ex->v_post_reset_diff[u] = 0.0;
            /* Initialize harmonic diffs to 0 ONLY for nodes that will actually be compared;
             * in sparse_mode, non-osc nodes are NOT compared against hist[], so initialize
             * them to DBL_MAX to prevent false 0.0 <= tol promotion! */
            int in_osc = (!eng->cache.sparse_mode ||
                          (eng->cache.node_to_osc && eng->cache.node_to_osc[u] >= 0));
            double init_h = in_osc ? 0.0 : 1.0e9;
            if (ex->v_max_diff_2t)     ex->v_max_diff_2t[u]     = init_h;
            if (ex->v_max_diff_4t)     ex->v_max_diff_4t[u]     = init_h;
            if (ex->v_max_diff_tpl)    ex->v_max_diff_tpl[u]    = init_h;
        }
    }
    if (ex) {
        ex->n_samples_2t  = 0;
        ex->n_samples_4t  = 0;
        ex->n_samples_tpl = 0;
        if (ex->curr_start_v) {
            memcpy(ex->curr_start_v + 1, rhs + 1, (size_t)(n_rhs - 1) * sizeof(double));
            ex->curr_start_valid = 1;
        }
    }
}

/* Compare rhs against a historical slot (for 2T, 4T, or K-state template matching)
 * ONLY for nodes that haven't already exceeded tol in diff_arr (fast skip!). */
static void
per_compare_hist_slot(const PerLatEngine *eng, PerHistSlot *hs,
                      double phi, const double *rhs,
                      double *diff_arr, int is_full_step)
{
    if (!hs || !hs->valid || hs->count <= 0)
        return;

    const PerWaveCache *wc = &eng->cache;
    const PerLatExtra *ex = (const PerLatExtra *)eng->extra;
    int n_rhs = eng->n_rhs;
    double T = eng->pinfo.period;

    int s0 = 0, s1 = 0;
    double a = 0.0;
    if (!per_find_phase_bracket(hs->phi, hs->count, phi, T, &hs->cursor, &s0, &s1, &a))
        return;

    /* Build lightweight local phase tube in hs->phi */
    PerPhaseTube tb;
    memset(&tb, 0, sizeof(tb));
    tb.s0 = s0; tb.s1 = s1; tb.w0 = 1.0 - a; tb.w1 = a;
    double dt_jit = per_effective_dt_jit(eng);
    double phi_lo = per_norm_phase(phi - dt_jit, 0.0, T);
    double phi_hi = per_norm_phase(phi + dt_jit, 0.0, T);
    int c_lo = s0, c_hi = s0;
    double a_lo = 0.0, a_hi = 0.0;
    per_find_phase_bracket(hs->phi, hs->count, phi_lo, T, &c_lo, &tb.lo_s0, &tb.lo_s1, &a_lo);
    tb.lo_w0 = 1.0 - a_lo; tb.lo_w1 = a_lo;
    per_find_phase_bracket(hs->phi, hs->count, phi_hi, T, &c_hi, &tb.hi_s0, &tb.hi_s1, &a_hi);
    tb.hi_w0 = 1.0 - a_hi; tb.hi_w1 = a_hi;

    const unsigned char *rep = eng->is_replayed;
    const unsigned char *ana = ex->is_analog;
    double v_tol_dig = eng->cfg.v_per_tol;
    double v_tol_ana = eng->cfg.v_per_tol_analog;
    double w0 = tb.w0, w1 = tb.w1;
    size_t stride = (size_t)hs->stride;

    if (!wc->sparse_mode) {
        if (!hs->use_fp32 && hs->v_f64) {
            const double *base = hs->v_f64;
            const double *r0 = base + (size_t)s0 * stride;
            const double *r1 = base + (size_t)s1 * stride;
            for (int u = 1; u < n_rhs; u++) {
                if (!is_full_step && rep[u]) continue;
                double ftol = ana[u] ? v_tol_ana : v_tol_dig;
                if (diff_arr[u] > ftol) continue; /* Already disqualified for this lag */
                double ref = w0 * r0[u] + w1 * r1[u];
                double d = per_tube_dist_f64(base, stride, u, &tb, rhs[u], ref, ana[u], ftol);
                if (d > diff_arr[u]) diff_arr[u] = d;
            }
        } else if (hs->v_f32) {
            const float *base = hs->v_f32;
            const float *r0 = base + (size_t)s0 * stride;
            const float *r1 = base + (size_t)s1 * stride;
            for (int u = 1; u < n_rhs; u++) {
                if (!is_full_step && rep[u]) continue;
                double ftol = ana[u] ? v_tol_ana : v_tol_dig;
                if (diff_arr[u] > ftol) continue;
                double ref = w0 * (double)r0[u] + w1 * (double)r1[u];
                double d = per_tube_dist_f32(base, stride, u, &tb, rhs[u], ref, ana[u], ftol);
                if (d > diff_arr[u]) diff_arr[u] = d;
            }
        }
    } else if (hs->stride > 0 && wc->osc_nodes) {
        /* Sparse mode: O(n_osc) — zero O(N) work! */
        const int *osc = wc->osc_nodes;
        int n_osc = (hs->stride < wc->n_osc) ? hs->stride : wc->n_osc;
        if (!hs->use_fp32 && hs->v_f64) {
            const double *base = hs->v_f64;
            const double *r0 = base + (size_t)s0 * stride;
            const double *r1 = base + (size_t)s1 * stride;
            for (int k = 0; k < n_osc; k++) {
                int u = osc[k];
                if (!is_full_step && rep[u]) continue;
                double ftol = ana[u] ? v_tol_ana : v_tol_dig;
                if (diff_arr[u] > ftol) continue;
                double ref = w0 * r0[k] + w1 * r1[k];
                double d = per_tube_dist_f64(base, stride, k, &tb, rhs[u], ref, ana[u], ftol);
                if (d > diff_arr[u]) diff_arr[u] = d;
            }
        } else if (hs->v_f32) {
            const float *base = hs->v_f32;
            const float *r0 = base + (size_t)s0 * stride;
            const float *r1 = base + (size_t)s1 * stride;
            for (int k = 0; k < n_osc; k++) {
                int u = osc[k];
                if (!is_full_step && rep[u]) continue;
                double ftol = ana[u] ? v_tol_ana : v_tol_dig;
                if (diff_arr[u] > ftol) continue;
                double ref = w0 * (double)r0[k] + w1 * (double)r1[k];
                double d = per_tube_dist_f32(base, stride, k, &tb, rhs[u], ref, ana[u], ftol);
                if (d > diff_arr[u]) diff_arr[u] = d;
            }
        }
    }
}

/* Blend a specific PerHistSlot into v_out ONLY for nodes matching target_mult (2 or 4)
 * or template match, in O(n_per_osc_list) or O(n_osc). */
static void
per_eval_hist_harmonics_into(PerLatEngine *eng, double phi, double *v_out, int n_lim)
{
    PerLatExtra *ex = (PerLatExtra *)eng->extra;
    const PerWaveCache *wc = &eng->cache;
    if (!ex || !eng->node_per_mult || eng->n_per_osc_list <= 0)
        return;

    /* For lag-2 (2T): replay from hist[1] (which was 2 cycles ago);
     * For lag-4 (4T): replay from hist[3] (which was 4 cycles ago). */
    const int lags[2] = { 2, 4 };
    const int slots[2] = { 1, 3 };
    for (int li = 0; li < 2; li++) {
        int mult = lags[li];
        int si = slots[li];
        if (eng->cfg.max_harm_mult < mult || si >= ex->hist_count)
            continue;
        PerHistSlot *hs = &ex->hist[si];
        if (!hs->valid || hs->count <= 0)
            continue;
        if (mult == 2 && eng->stats.harmonic_2t_nodes_last == 0)
            continue;
        if (mult == 4 && eng->stats.harmonic_4t_nodes_last == 0)
            continue;

        int s0 = 0, s1 = 0;
        double alpha = 0.0;
        if (!per_find_phase_bracket(hs->phi, hs->count, phi, eng->pinfo.period,
                                    &hs->cursor, &s0, &s1, &alpha))
            continue;
        double w0 = 1.0 - alpha, w1 = alpha;
        size_t stride = (size_t)hs->stride;

        for (int idx = 0; idx < eng->n_per_osc_list; idx++) {
            int u = eng->per_osc_list[idx];
            if (u <= 0 || u >= n_lim || eng->node_per_mult[u] != (unsigned char)mult)
                continue;
            int col = wc->sparse_mode ? (wc->node_to_osc ? wc->node_to_osc[u] : -1) : u;
            if (col < 0 || col >= hs->stride)
                continue;
            if (!hs->use_fp32 && hs->v_f64) {
                v_out[u] = w0 * hs->v_f64[(size_t)s0 * stride + (size_t)col]
                         + w1 * hs->v_f64[(size_t)s1 * stride + (size_t)col];
            } else if (hs->v_f32) {
                v_out[u] = w0 * (double)hs->v_f32[(size_t)s0 * stride + (size_t)col]
                         + w1 * (double)hs->v_f32[(size_t)s1 * stride + (size_t)col];
            }
        }
    }
}

/* =========================================================================
 * Public Step Recording API: per_lat_record_step
 * ========================================================================= */

int
per_lat_record_step(PerLatEngine *eng, CKTcircuit *ckt, double t, const double *rhs)
{
    if (!eng || !eng->initialized || !rhs)
        return 0;

    double t0_clk = per_mono_sec();
    PerLatExtra *ex = (PerLatExtra *)eng->extra;
    int n_rhs = eng->n_rhs;

    if (!ckt || !ckt->CKTperLatActive) {
        eng->stats.full_steps++;
        eng->verify_countdown = eng->cfg.verify_interval;
    } else {
        ex->replay_in_cycle++;
    }

    if (!eng->pinfo.valid) {
        if (eng->cfg.allow_autonomous)
            per_auto_track_step(eng, ckt, t, rhs);
        eng->stats.time_record_s += (per_mono_sec() - t0_clk);
        return 0;
    }

    if (t < eng->pinfo.t0 - 1.0e-18) {
        eng->last_t = t;
        eng->stats.time_record_s += (per_mono_sec() - t0_clk);
        return 0;
    }

    double T = eng->pinfo.period;
    double rel = t - eng->pinfo.t0;
    int cyc = (int)floor(rel / T + 1.0e-12);
    if (cyc < 0) cyc = 0;
    double phi = rel - (double)cyc * T;
    if (phi < 0.0) phi = 0.0;
    if (phi >= T) phi = fmod(phi, T);

    int rolled_over = 0;

    /* Handle rollback (t moved backward, e.g. Pillar B rollback) */
    if (ex->curr_started && t < eng->last_t - 1.0e-18) {
        eng->cache.curr_count = 0;
        eng->pinfo.cycle_index = cyc;
        ex->replay_in_cycle = 0;
        per_reset_cycle_accumulators(eng, rhs);
        eng->last_t = t;
        eng->last_phi = phi;
        eng->stats.time_record_s += (per_mono_sec() - t0_clk);
        return 0;
    }

    if (!ex->curr_started) {
        eng->pinfo.cycle_index = cyc;
        ex->curr_started = 1;
        ex->replay_in_cycle = 0;
        per_reset_cycle_accumulators(eng, rhs);
    } else if (cyc > eng->pinfo.cycle_index) {
        if (cyc == eng->pinfo.cycle_index + 1) {
            /* Clean consecutive period boundary rollover */
            per_classify_on_rollover(eng, ckt, t, rhs);
            rolled_over = 1;
        } else {
            /* Multi-cycle jump (e.g. Pillar B envelope jump): reset partial curr buffer */
            eng->cache.curr_count = 0;
            if (ex->sc0.active) {
                ex->sc0.n_samples = 0;
            }
        }
        eng->pinfo.cycle_index = cyc;
        ex->replay_in_cycle = 0;
        per_reset_cycle_accumulators(eng, rhs);
    }

    /* Update per-node min/max and compare against W_prev(phi) when ref_valid */
    PerWaveCache *wc = &eng->cache;
    int is_full_step = (!ckt || !ckt->CKTperLatActive);

    if (wc->ref_valid) {
        PerPhaseTube tb;
        if (per_build_phase_tube(eng, phi, &wc->last_cursor, &tb)) {
            int s0 = tb.s0, s1 = tb.s1;
            double w0 = tb.w0, w1 = tb.w1;
            double *vmin = eng->v_period_min;
            double *vmax = eng->v_period_max;
            double *vmd  = eng->v_max_diff;
            double *vprd = ex->v_post_reset_diff;
            int track_post_rst = (ex->reset_in_c0 && eng->stats.cycles_completed == 1 &&
                                  phi >= ex->reset_phi_cutoff && vprd != NULL);
            const unsigned char *rep = eng->is_replayed;
            const unsigned char *ana = ex->is_analog;
            double v_tol_dig = eng->cfg.v_per_tol;
            double v_tol_ana = eng->cfg.v_per_tol_analog;

            if (!wc->sparse_mode) {
                size_t stride = (size_t)wc->n_rhs;
                if (!wc->use_fp32) {
                    const double *base = wc->prev_v_f64;
                    const double *r0 = base + (size_t)s0 * stride;
                    const double *r1 = base + (size_t)s1 * stride;
                    if (per_use_omp(eng, n_rhs)) {
#if defined(USE_OMP) && defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
                        for (int u = 1; u < n_rhs; u++) {
                            double v = rhs[u];
                            if (v < vmin[u]) vmin[u] = v;
                            if (v > vmax[u]) vmax[u] = v;
                            if (is_full_step || !rep[u]) {
                                double ref = w0 * r0[u] + w1 * r1[u];
                                double ftol = ana[u] ? v_tol_ana : v_tol_dig;
                                double d = per_tube_dist_f64(base, stride, u, &tb, v, ref, ana[u], ftol);
                                if (d > vmd[u]) vmd[u] = d;
                                if (track_post_rst && d > vprd[u]) vprd[u] = d;
                            }
                        }
                    } else {
                        for (int u = 1; u < n_rhs; u++) {
                            double v = rhs[u];
                            if (v < vmin[u]) vmin[u] = v;
                            if (v > vmax[u]) vmax[u] = v;
                            if (is_full_step || !rep[u]) {
                                double ref = w0 * r0[u] + w1 * r1[u];
                                double ftol = ana[u] ? v_tol_ana : v_tol_dig;
                                double d = per_tube_dist_f64(base, stride, u, &tb, v, ref, ana[u], ftol);
                                if (d > vmd[u]) vmd[u] = d;
                                if (track_post_rst && d > vprd[u]) vprd[u] = d;
                            }
                        }
                    }
                } else {
                    const float *base = wc->prev_v_f32;
                    const float *r0 = base + (size_t)s0 * stride;
                    const float *r1 = base + (size_t)s1 * stride;
                    if (per_use_omp(eng, n_rhs)) {
#if defined(USE_OMP) && defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
                        for (int u = 1; u < n_rhs; u++) {
                            double v = rhs[u];
                            if (v < vmin[u]) vmin[u] = v;
                            if (v > vmax[u]) vmax[u] = v;
                            if (is_full_step || !rep[u]) {
                                double ref = w0 * (double)r0[u] + w1 * (double)r1[u];
                                double ftol = ana[u] ? v_tol_ana : v_tol_dig;
                                double d = per_tube_dist_f32(base, stride, u, &tb, v, ref, ana[u], ftol);
                                if (d > vmd[u]) vmd[u] = d;
                                if (track_post_rst && d > vprd[u]) vprd[u] = d;
                            }
                        }
                    } else {
                        for (int u = 1; u < n_rhs; u++) {
                            double v = rhs[u];
                            if (v < vmin[u]) vmin[u] = v;
                            if (v > vmax[u]) vmax[u] = v;
                            if (is_full_step || !rep[u]) {
                                double ref = w0 * (double)r0[u] + w1 * (double)r1[u];
                                double ftol = ana[u] ? v_tol_ana : v_tol_dig;
                                double d = per_tube_dist_f32(base, stride, u, &tb, v, ref, ana[u], ftol);
                                if (d > vmd[u]) vmd[u] = d;
                                if (track_post_rst && d > vprd[u]) vprd[u] = d;
                            }
                        }
                    }
                }
            } else {
                /* Sparse mode: on replay micro-steps scan ONLY active_list (O(|A|))!
                 * On full steps scan all nodes so full verification catches any drift. */
                const int *n2o = wc->node_to_osc;
                const double *vdc = wc->v_dc_ref;
                int n_osc = wc->n_osc;
                size_t stride = (size_t)n_osc;
                if (!wc->use_fp32) {
                    const double *base = wc->prev_v_f64;
                    const double *r0 = (n_osc > 0) ? (base + (size_t)s0 * stride) : NULL;
                    const double *r1 = (n_osc > 0) ? (base + (size_t)s1 * stride) : NULL;
                    if (!is_full_step && ex->n_active_list > 0) {
                        for (int ai = 0; ai < ex->n_active_list; ai++) {
                            int u = ex->active_list[ai];
                            double v = rhs[u];
                            if (v < vmin[u]) vmin[u] = v;
                            if (v > vmax[u]) vmax[u] = v;
                            int k = n2o[u];
                            double d;
                            if (k >= 0 && r0) {
                                double ref = w0 * r0[k] + w1 * r1[k];
                                double ftol = ana[u] ? v_tol_ana : v_tol_dig;
                                d = per_tube_dist_f64(base, stride, k, &tb, v, ref, ana[u], ftol);
                            } else {
                                d = fabs(v - vdc[u]);
                            }
                            if (d > vmd[u]) vmd[u] = d;
                            if (track_post_rst && d > vprd[u]) vprd[u] = d;
                        }
                    } else if (per_use_omp(eng, n_rhs)) {
#if defined(USE_OMP) && defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
                        for (int u = 1; u < n_rhs; u++) {
                            double v = rhs[u];
                            if (v < vmin[u]) vmin[u] = v;
                            if (v > vmax[u]) vmax[u] = v;
                            int k = n2o[u];
                            double d;
                            if (k >= 0 && r0) {
                                double ref = w0 * r0[k] + w1 * r1[k];
                                double ftol = ana[u] ? v_tol_ana : v_tol_dig;
                                d = per_tube_dist_f64(base, stride, k, &tb, v, ref, ana[u], ftol);
                            } else {
                                d = fabs(v - vdc[u]);
                            }
                            if (d > vmd[u]) vmd[u] = d;
                            if (track_post_rst && d > vprd[u]) vprd[u] = d;
                        }
                    } else {
                        for (int u = 1; u < n_rhs; u++) {
                            double v = rhs[u];
                            if (v < vmin[u]) vmin[u] = v;
                            if (v > vmax[u]) vmax[u] = v;
                            int k = n2o[u];
                            double d;
                            if (k >= 0 && r0) {
                                double ref = w0 * r0[k] + w1 * r1[k];
                                double ftol = ana[u] ? v_tol_ana : v_tol_dig;
                                d = per_tube_dist_f64(base, stride, k, &tb, v, ref, ana[u], ftol);
                            } else {
                                d = fabs(v - vdc[u]);
                            }
                            if (d > vmd[u]) vmd[u] = d;
                            if (track_post_rst && d > vprd[u]) vprd[u] = d;
                        }
                    }
                } else {
                    const float *base = wc->prev_v_f32;
                    const float *r0 = (n_osc > 0) ? (base + (size_t)s0 * stride) : NULL;
                    const float *r1 = (n_osc > 0) ? (base + (size_t)s1 * stride) : NULL;
                    if (!is_full_step && ex->n_active_list > 0) {
                        for (int ai = 0; ai < ex->n_active_list; ai++) {
                            int u = ex->active_list[ai];
                            double v = rhs[u];
                            if (v < vmin[u]) vmin[u] = v;
                            if (v > vmax[u]) vmax[u] = v;
                            int k = n2o[u];
                            double d;
                            if (k >= 0 && r0) {
                                double ref = w0 * (double)r0[k] + w1 * (double)r1[k];
                                double ftol = ana[u] ? v_tol_ana : v_tol_dig;
                                d = per_tube_dist_f32(base, stride, k, &tb, v, ref, ana[u], ftol);
                            } else {
                                d = fabs(v - vdc[u]);
                            }
                            if (d > vmd[u]) vmd[u] = d;
                            if (track_post_rst && d > vprd[u]) vprd[u] = d;
                        }
                    } else if (per_use_omp(eng, n_rhs)) {
#if defined(USE_OMP) && defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
                        for (int u = 1; u < n_rhs; u++) {
                            double v = rhs[u];
                            if (v < vmin[u]) vmin[u] = v;
                            if (v > vmax[u]) vmax[u] = v;
                            int k = n2o[u];
                            double d;
                            if (k >= 0 && r0) {
                                double ref = w0 * (double)r0[k] + w1 * (double)r1[k];
                                double ftol = ana[u] ? v_tol_ana : v_tol_dig;
                                d = per_tube_dist_f32(base, stride, k, &tb, v, ref, ana[u], ftol);
                            } else {
                                d = fabs(v - vdc[u]);
                            }
                            if (d > vmd[u]) vmd[u] = d;
                            if (track_post_rst && d > vprd[u]) vprd[u] = d;
                        }
                    } else {
                        for (int u = 1; u < n_rhs; u++) {
                            double v = rhs[u];
                            if (v < vmin[u]) vmin[u] = v;
                            if (v > vmax[u]) vmax[u] = v;
                            int k = n2o[u];
                            double d;
                            if (k >= 0 && r0) {
                                double ref = w0 * (double)r0[k] + w1 * (double)r1[k];
                                double ftol = ana[u] ? v_tol_ana : v_tol_dig;
                                d = per_tube_dist_f32(base, stride, k, &tb, v, ref, ana[u], ftol);
                            } else {
                                d = fabs(v - vdc[u]);
                            }
                            if (d > vmd[u]) vmd[u] = d;
                            if (track_post_rst && d > vprd[u]) vprd[u] = d;
                        }
                    }
                }
            }
            /* V2 Multi-Period Harmonic (2T, 4T) & K-State Template comparison */
            if (eng->cfg.max_harm_mult >= 2 && ex->hist_count >= 2 && ex->hist[1].valid) {
                per_compare_hist_slot(eng, &ex->hist[1], phi, rhs, ex->v_max_diff_2t, is_full_step);
                ex->n_samples_2t++;
            }
            if (eng->cfg.max_harm_mult >= 4 && ex->hist_count >= 4 && ex->hist[3].valid) {
                per_compare_hist_slot(eng, &ex->hist[3], phi, rhs, ex->v_max_diff_4t, is_full_step);
                ex->n_samples_4t++;
            }
            if (ex->selected_tpl_slot >= 1 && ex->selected_tpl_slot < ex->hist_count &&
                ex->hist[ex->selected_tpl_slot].valid)
            {
                per_compare_hist_slot(eng, &ex->hist[ex->selected_tpl_slot], phi, rhs,
                                      ex->v_max_diff_tpl, is_full_step);
                ex->n_samples_tpl++;
            }
        }
    } else {
        /* Cycle 0: update min/max only */
        double *vmin = eng->v_period_min;
        double *vmax = eng->v_period_max;
        for (int u = 1; u < n_rhs; u++) {
            double v = rhs[u];
            if (v < vmin[u]) vmin[u] = v;
            if (v > vmax[u]) vmax[u] = v;
        }
    }

    /* Store sample into current period buffer */
    per_store_curr_sample(eng, phi, rhs);

    eng->last_t   = t;
    eng->last_phi = phi;
    eng->stats.steps_recorded++;
    eng->stats.time_record_s += (per_mono_sec() - t0_clk);
    return rolled_over;
}

/* =========================================================================
 * Active Mask Construction for COMPFAST-Periodic
 * ========================================================================= */

int
per_lat_build_active_mask(PerLatEngine *eng, const CKTcircuit *ckt,
                          unsigned char *is_fast_out, int n_rhs,
                          int *n_active_out)
{
    (void)ckt;
    if (n_active_out)
        *n_active_out = 0;
    if (!eng || !eng->initialized || !eng->replay_ready || !eng->cache.ref_valid ||
        !is_fast_out || n_rhs <= 1)
        return 0;

    /* Periodic full-circuit KCL verification guard */
    if (eng->cfg.verify_interval > 0 && eng->verify_countdown <= 0) {
        eng->verify_countdown = eng->cfg.verify_interval;
        eng->stats.verify_steps++;
        return 0;
    }

    PerLatExtra *ex = (PerLatExtra *)eng->extra;
    int n_lim = (n_rhs < eng->n_rhs) ? n_rhs : eng->n_rhs;

    /* Live motion check: NEVER freeze a node as PER_NODE_DC_LATENT if it moved by more
     * than live_dc_tol on the immediately preceding step (CKTmrVprev1 vs CKTmrVprev2)!
     * On 1.10M SLS, this keeps all ~13k currently-drifting ECG/pad nodes active alongside
     * DC-COMPFAST's exact 10uV discipline while STILL allowing true oscillating
     * PER_NODE_PER_LATENT nodes (clock tree!) to replay cleanly! */
    const double *v1 = (ckt && ckt->CKTmrVprev1 && ckt->CKTmrSubVlen >= n_lim) ? ckt->CKTmrVprev1 : NULL;
    const double *v2 = (ckt && ckt->CKTmrVprev2 && ckt->CKTmrSubVlen >= n_lim) ? ckt->CKTmrVprev2 : NULL;
    double live_dc_tol = eng->cache.sparse_mode ? 1.0e-5 : eng->cfg.v_dc_tol;
    const unsigned char *cls = eng->node_class;

    is_fast_out[0] = 0;
    int n_non_rail = 0;
    if (v1 && v2) {
        for (int u = 1; u < n_lim; u++) {
            if (eng->is_rail[u]) {
                is_fast_out[u] = 0;
            } else {
                n_non_rail++;
                if (!eng->is_replayed[u]) {
                    is_fast_out[u] = 1;
                } else if (cls[u] == PER_NODE_DC_LATENT && fabs(v1[u] - v2[u]) > live_dc_tol) {
                    is_fast_out[u] = 1;
                } else {
                    is_fast_out[u] = 0;
                }
            }
        }
    } else {
        for (int u = 1; u < n_lim; u++) {
            if (eng->is_rail[u]) {
                is_fast_out[u] = 0;
            } else {
                n_non_rail++;
                is_fast_out[u] = eng->is_replayed[u] ? 0 : 1;
            }
        }
    }
    for (int u = n_lim; u < n_rhs; u++) {
        is_fast_out[u] = 1;
        n_non_rail++;
    }

    /* In sparse_mode (1.10M SLS), expand active set by 1 hop into DC_LATENT neighbors
     * (matching DC-COMPFAST's exact 1-hop safety buffer!) without expanding into
     * oscillating PER_NODE_PER_LATENT clock-tree nodes! */
    if (eng->cache.sparse_mode && ex->adj_built) {
        const int *ap = ex->adj_ptr;
        const int *ai = ex->adj_idx;
        for (int u = 1; u < n_lim; u++) {
            if (is_fast_out[u] != 1)
                continue;
            int e0 = ap[u];
            int e1 = ap[u + 1];
            for (int e = e0; e < e1; e++) {
                int v = ai[e];
                if (v > 0 && v < n_lim && is_fast_out[v] == 0 &&
                    !eng->is_rail[v] && cls[v] == PER_NODE_DC_LATENT)
                {
                    is_fast_out[v] = 2;
                }
            }
        }
        for (int u = 1; u < n_lim; u++) {
            if (is_fast_out[u] == 2)
                is_fast_out[u] = 1;
        }
    }

    /* Close floating VSRC triples */
    for (int ti = 0; ti < ex->n_triples; ti++) {
        int p = ex->triples[ti].pos;
        int n = ex->triples[ti].neg;
        int b = ex->triples[ti].br;
        int any = ((p > 0 && p < n_rhs && is_fast_out[p]) ||
                   (n > 0 && n < n_rhs && is_fast_out[n]) ||
                   (b > 0 && b < n_rhs && is_fast_out[b]));
        if (any) {
            if (p > 0 && p < n_rhs && !eng->is_rail[p]) is_fast_out[p] = 1;
            if (n > 0 && n < n_rhs && !eng->is_rail[n]) is_fast_out[n] = 1;
            if (b > 0 && b < n_rhs && !eng->is_rail[b]) is_fast_out[b] = 1;
        }
    }

    int n_act = 0;
    int first_non_rail = -1;
    for (int u = 1; u < n_rhs; u++) {
        if (u < eng->n_rhs && eng->is_rail[u]) {
            is_fast_out[u] = 0;
        } else {
            if (first_non_rail < 0)
                first_non_rail = u;
            if (is_fast_out[u])
                n_act++;
        }
    }

    /* If 100% of non-rail nodes are periodic/DC-latent, pin 1 anchor node so
     * COMPFAST-Periodic solves a trivial 1x1 submatrix while replaying 99.99% */
    if (n_act == 0 && first_non_rail > 0) {
        is_fast_out[first_non_rail] = 1;
        eng->is_replayed[first_non_rail] = 0;
        eng->node_class[first_non_rail] = PER_NODE_ACTIVE;
        n_act = 1;
    }

    if (n_non_rail <= 0 || n_act <= 0)
        return 0;

    /* Periodic-mask KLU cache stability guard for large dense circuits (N >= 16k, e.g. riscv):
     * Rebuilding a 35k-row KLU symbolic factorization takes ~150ms per miss! Only enter
     * periodic replay if latency savings exceed 50% (active_frac <= 0.50) OR we have a
     * sparse SLS circuit (where active_frac is ~2-5%) or compact circuit (N < 16k). */
    double eff_max_frac = eng->cfg.max_active_frac;
    if (!eng->cache.sparse_mode && n_non_rail >= 16384 && eff_max_frac > 0.50)
        eff_max_frac = 0.50;
    int max_nA = (int)(eff_max_frac * (double)n_non_rail);
    if (n_act > max_nA)
        return 0;

    if (n_active_out)
        *n_active_out = n_act;
    return 1;
}

/* =========================================================================
 * Live Waveform Phase Evaluation & Replay Step API
 * ========================================================================= */

int
per_lat_eval_phase(const PerLatEngine *eng, double t_query,
                   double *v_out, int n_rhs)
{
    if (!eng || !eng->initialized || !eng->pinfo.valid || !eng->cache.ref_valid ||
        !v_out || n_rhs <= 1)
        return 0;

    PerLatExtra *ex = (PerLatExtra *)eng->extra;
    double phi = per_norm_phase(t_query, eng->pinfo.t0, eng->pinfo.period);
    int cur = ex ? ex->eval_cursor : eng->cache.last_cursor;
    int ok = per_eval_prev_into(eng, phi, v_out, n_rhs, 1, &cur);
    if (ex)
        ex->eval_cursor = cur;
    return ok;
}

int
per_lat_begin_replay_step(PerLatEngine *eng, CKTcircuit *ckt,
                          double t_next, double dt)
{
    if (!eng || !eng->initialized || !eng->pinfo.valid || !eng->cache.ref_valid || !ckt)
        return 0;

    double t0_clk = per_mono_sec();
    PerLatExtra *ex = (PerLatExtra *)eng->extra;
    PerWaveCache *wc = &eng->cache;
    int n_rhs = eng->n_rhs;
    double T = eng->pinfo.period;
    double t_prev = t_next - dt;

    /* Seed DC reference once in sparse_mode so per-step replay is O(n_osc) */
    int need_seed_dc = 0;
    if (wc->sparse_mode && !ex->sparse_replay_seeded) {
        if (wc->v_dc_ref) {
            memcpy(eng->v_replay + 1, wc->v_dc_ref + 1, (size_t)(n_rhs - 1) * sizeof(double));
            memcpy(eng->v_replay_prev + 1, wc->v_dc_ref + 1, (size_t)(n_rhs - 1) * sizeof(double));
        }
        ex->sparse_replay_seeded = 1;
        need_seed_dc = 0; /* Already seeded */
    }

    /* Populate v_replay_prev = W(phi(t_next - dt)) */
    if (ex->last_replay_valid && fabs(t_prev - ex->last_replay_t) <= 1.0e-15 * T) {
        if (!wc->sparse_mode) {
            memcpy(eng->v_replay_prev + 1, eng->v_replay + 1, (size_t)(n_rhs - 1) * sizeof(double));
        } else {
            const int *osc = wc->osc_nodes;
            int n_osc = wc->n_osc;
            for (int k = 0; k < n_osc; k++) {
                int u = osc[k];
                eng->v_replay_prev[u] = eng->v_replay[u];
            }
        }
    } else {
        double phi_prev = per_norm_phase(t_prev, eng->pinfo.t0, T);
        int cur_p = wc->last_cursor;
        if (!per_eval_prev_into(eng, phi_prev, eng->v_replay_prev, n_rhs, need_seed_dc, &cur_p))
            return 0;
    }

    /* Populate v_replay = W(phi(t_next)) for oscillating/active nodes */
    double phi_next = per_norm_phase(t_next, eng->pinfo.t0, T);
    if (!per_eval_prev_into(eng, phi_next, eng->v_replay, n_rhs, need_seed_dc, &wc->last_cursor))
        return 0;

    /* V2 Multi-Period Harmonic (2T/4T) overlay for divider/sub-harmonic nodes */
    if (eng->cfg.max_harm_mult >= 2 &&
        (eng->stats.harmonic_2t_nodes_last > 0 || eng->stats.harmonic_4t_nodes_last > 0))
    {
        per_eval_hist_harmonics_into(eng, phi_next, eng->v_replay, n_rhs);
        if (!ex->last_replay_valid) {
            double phi_prev = per_norm_phase(t_prev, eng->pinfo.t0, T);
            per_eval_hist_harmonics_into(eng, phi_prev, eng->v_replay_prev, n_rhs);
        }
    }

    /* Anchor DC-latent nodes to live CKTmrVmacro on burst entry ONLY (never O(N) on every
     * micro-step on 1.10M SLS!). In sparse_mode, DC-latent nodes are never overwritten by
     * per_eval_prev_into(), so seeding once per burst keeps every micro-step O(n_osc)! */
    const unsigned char *cls = eng->node_class;
    if (!ex->last_replay_valid && ckt->CKTrhsOld) {
        const double *live_v = ckt->CKTrhsOld;
        int ckt_lim = (ckt->CKTmaxEqNum < n_rhs) ? ckt->CKTmaxEqNum : n_rhs;
        if (per_use_omp(eng, ckt_lim)) {
#if defined(USE_OMP) && defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (int u = 1; u < ckt_lim; u++) {
                if (cls[u] == PER_NODE_DC_LATENT) {
                    eng->v_replay[u]      = live_v[u];
                    eng->v_replay_prev[u] = live_v[u];
                }
            }
        } else {
            for (int u = 1; u < ckt_lim; u++) {
                if (cls[u] == PER_NODE_DC_LATENT) {
                    eng->v_replay[u]      = live_v[u];
                    eng->v_replay_prev[u] = live_v[u];
                }
            }
        }
    } else if (!wc->sparse_mode && ckt->CKTrhsOld) {
        /* Dense mode (N <= 100k): keep DC-latent nodes pinned to burst-start value */
        const double *live_v = ckt->CKTrhsOld;
        int ckt_lim = (ckt->CKTmaxEqNum < n_rhs) ? ckt->CKTmaxEqNum : n_rhs;
        for (int u = 1; u < ckt_lim; u++) {
            if (cls[u] == PER_NODE_DC_LATENT) {
                eng->v_replay[u]      = live_v[u];
                eng->v_replay_prev[u] = live_v[u];
            }
        }
    }

    /* On burst entry (!last_replay_valid), snapshot wake_list live baseline & burst-entry
     * offset in O(n_wake_list) so pre-existing aperiodic offsets NEVER trigger step-1 wakes!
     * Also seed v_replay / v_replay_prev for PER_NODE_PER_LATENT nodes on sparse_mode so
     * rejected/retried micro-steps stay strictly consistent with t_prev. */
    if (!ex->last_replay_valid && ckt->CKTrhsOld && ex->n_wake_list > 0) {
        const double *live_v = ckt->CKTrhsOld;
        const double *vrep_p = eng->v_replay_prev;
        int ckt_lim = (ckt->CKTmaxEqNum < n_rhs) ? ckt->CKTmaxEqNum : n_rhs;
        for (int wi = 0; wi < ex->n_wake_list; wi++) {
            int u = ex->wake_list[wi];
            if (u > 0 && u < ckt_lim) {
                ex->v_burst_start[u]  = live_v[u];
                ex->v_burst_offset[u] = live_v[u] - vrep_p[u];
            }
        }
    }

    /* Update CKTrhsOld[p] = W_p(phi(t_next)) in O(n_per_osc_list) ONLY for oscillating
     * PER_LATENT nodes whose waveform is valid (never overwrite with uncached garbage!) */
    if (ckt->CKTrhsOld && eng->n_per_osc_list > 0 && eng->per_osc_list) {
        double *rhs_old = ckt->CKTrhsOld;
        const double *vrep = eng->v_replay;
        const int *plist = eng->per_osc_list;
        int np = eng->n_per_osc_list;
        int ckt_lim = (ckt->CKTmaxEqNum < n_rhs) ? ckt->CKTmaxEqNum : n_rhs;
        for (int k = 0; k < np; k++) {
            int u = plist[k];
            if (u > 0 && u < ckt_lim &&
                (!wc->sparse_mode || (wc->node_to_osc && wc->node_to_osc[u] >= 0)))
            {
                rhs_old[u] = vrep[u];
            }
        }
    }

    ex->last_replay_t     = t_next;
    ex->last_replay_valid = 1;

    ckt->CKTperLatActive   = 1;
    ckt->CKTperReplayV     = eng->v_replay;
    ckt->CKTperReplayVprev = eng->v_replay_prev;
    ckt->CKTperIsReplayed  = eng->is_replayed;

#if defined(KLU) && NGSPICE_OPT_GENERAL
    if (ckt->CKTmatrix && ckt->CKTmatrix->CKTkluMODE) {
        SMPkluSubSetPeriodicReplay(ckt->CKTmatrix, 1,
                                   eng->v_replay, eng->v_replay_prev,
                                   eng->is_replayed, n_rhs);
    }
#endif

    eng->stats.replay_steps++;
    if (eng->verify_countdown > 0)
        eng->verify_countdown--;
    eng->stats.time_replay_s += (per_mono_sec() - t0_clk);
    return 1;
}

/* =========================================================================
 * Periodicity-Disturbance Wake-Up (NOT Single-State Disturbance!)
 * ========================================================================= */

int
per_lat_check_disturbance(PerLatEngine *eng, CKTcircuit *ckt,
                          double t_now, const double *rhs_now,
                          int *n_woken_out)
{
    if (n_woken_out)
        *n_woken_out = 0;
    if (!eng || !eng->initialized || !eng->pinfo.valid || !eng->cache.ref_valid || !rhs_now)
        return 0;

    double t0_clk = per_mono_sec();
    PerLatExtra *ex = (PerLatExtra *)eng->extra;
    int n_rhs = eng->n_rhs;
    double T = eng->pinfo.period;

    /* Ensure v_replay matches t_now */
    if (!ex->last_replay_valid || fabs(t_now - ex->last_replay_t) > 1.0e-15 * T) {
        double phi = per_norm_phase(t_now, eng->pinfo.t0, T);
        int seed = (eng->cache.sparse_mode && !ex->sparse_replay_seeded) ? 1 : 0;
        if (!per_eval_prev_into(eng, phi, eng->v_replay, n_rhs, seed, &eng->cache.last_cursor)) {
            eng->stats.time_wake_s += (per_mono_sec() - t0_clk);
            return 0;
        }
        if (seed)
            ex->sparse_replay_seeded = 1;
        ex->last_replay_t = t_now;
        ex->last_replay_valid = 1;
    }

    double v_wake_dig = eng->cfg.v_per_wake;
    double v_wake_ana = 2.0 * eng->cfg.v_per_tol_analog;
    if (v_wake_ana > v_wake_dig)
        v_wake_ana = v_wake_dig;

    const unsigned char *ana  = ex->is_analog;
    const double        *vrep = eng->v_replay;
    const PerWaveCache  *wc   = &eng->cache;

    double phi_now = per_norm_phase(t_now, eng->pinfo.t0, T);
    PerPhaseTube tb;
    int cur_w = wc->last_cursor;
    int have_tube = per_build_phase_tube(eng, phi_now, &cur_w, &tb);

    int qhead = 0, qtail = 0;
    int *q = ex->bfs_queue;
    unsigned char *dist = ex->bfs_dist;

    /* Collect all disturbed boundary wake-monitor nodes in O(n_wake_list):
     * - For nodes bordering ONLY DC_LATENT nodes (99% of SLS!): check NEW movement since
     *   burst entry |rhs_now[u] - v_burst_start[u]| > thr (exact DC-boundary disturbance,
     *   NEVER false-waking on pre-existing cycle-to-cycle drift!).
     * - For nodes bordering PER_LATENT nodes: subtract burst-entry offset so only a NEW
     *   periodicity disturbance relative to W_u(phi) wakes the neighbor (with phase-tube)! */
    for (int wi = 0; wi < ex->n_wake_list; wi++) {
        int u = ex->wake_list[wi];
        double thr = ana[u] ? v_wake_ana : v_wake_dig;
        double d;
        if (!ex->wake_has_per_nbr[u]) {
            d = fabs(rhs_now[u] - ex->v_burst_start[u]);
        } else {
            double v_adj = rhs_now[u] - ex->v_burst_offset[u];
            if (!have_tube || ana[u]) {
                d = fabs(v_adj - vrep[u]);
            } else if (!wc->sparse_mode) {
                if (!wc->use_fp32)
                    d = per_tube_dist_f64(wc->prev_v_f64, (size_t)wc->n_rhs, u, &tb, v_adj, vrep[u], 0, thr);
                else
                    d = per_tube_dist_f32(wc->prev_v_f32, (size_t)wc->n_rhs, u, &tb, v_adj, vrep[u], 0, thr);
            } else {
                int k = wc->node_to_osc ? wc->node_to_osc[u] : -1;
                if (k >= 0 && wc->n_osc > 0) {
                    if (!wc->use_fp32)
                        d = per_tube_dist_f64(wc->prev_v_f64, (size_t)wc->n_osc, k, &tb, v_adj, vrep[u], 0, thr);
                    else
                        d = per_tube_dist_f32(wc->prev_v_f32, (size_t)wc->n_osc, k, &tb, v_adj, vrep[u], 0, thr);
                } else {
                    d = fabs(v_adj - vrep[u]);
                }
            }
        }
        if (d > thr) {
            if (dist[u] == 0) {
                dist[u] = 1; /* depth 0 encoded as 1 */
                q[qtail++] = u;
            }
        }
    }

    if (qtail == 0) {
        eng->stats.time_wake_s += (per_mono_sec() - t0_clk);
        return 0;
    }

    /* Targeted 1-hop wake propagation into direct low-degree periodic/DC-latent
     * neighbors, capped tightly per wake event (<= 32 nodes) so active masks remain
     * monotonic & stable across KLU submatrix cache lookups (fixing 631/669 cache misses!) */
    int n_woken = 0;
    int max_wake_per_event = 32;
    int *wlist = ex->woken_list;
    const int *ap = ex->adj_ptr;
    const int *ai = ex->adj_idx;

    if (ex->adj_built) {
        while (qhead < qtail && n_woken < max_wake_per_event) {
            int u = q[qhead++];
            unsigned char du = dist[u];
            if (du >= 2) /* 1-hop only into direct neighbors in P */
                continue;
            int e0 = ap[u];
            int e1 = ap[u + 1];
            for (int e = e0; e < e1 && n_woken < max_wake_per_event; e++) {
                int v = ai[e];
                if (v <= 0 || v >= n_rhs || eng->is_rail[v])
                    continue;
                /* Do not wake high-fanout global clock/bias hubs from a single disturbed cell */
                int deg_v = ap[v + 1] - ap[v];
                if (deg_v > 24)
                    continue;
                if (eng->is_replayed[v] && dist[v] == 0) {
                    dist[v] = (unsigned char)(du + 1);
                    q[qtail++] = v;
                    eng->node_class[v]  = PER_NODE_ACTIVE;
                    eng->is_replayed[v] = 0;
                    eng->per_streak[v]  = 0;
                    if (eng->node_per_mult) eng->node_per_mult[v] = 0;
                    ex->is_periodic_safe[v] = 0;
                    wlist[n_woken++] = v;
                }
            }
        }
    }

    /* Clean BFS visited marks in O(qtail) */
    for (int i = 0; i < qtail; i++)
        dist[q[i]] = 0;

    if (n_woken > 0) {
        per_close_vsrc_triples_class(eng);
        per_rebuild_wake_monitors(eng);
        if (eng->n_per_latent + eng->n_dc_latent == 0)
            eng->replay_ready = 0;

        eng->stats.wake_events++;
        eng->stats.wake_nodes_total += (unsigned long long)n_woken;
        eng->n_woken_this_cycle += n_woken;
        ex->wakes_this_cycle++;

        if (ckt)
            per_lat_end_replay(eng, ckt);
    }

    if (n_woken_out)
        *n_woken_out = n_woken;
    eng->stats.time_wake_s += (per_mono_sec() - t0_clk);
    return (n_woken > 0) ? 1 : 0;
}

/* =========================================================================
 * V2 Pillar A Extensions: Warm-Start Predictor, Phase Queries, Burst Limit
 * ========================================================================= */

int
per_lat_predict_step(PerLatEngine *eng, CKTcircuit *ckt,
                     double t_next, double *rhs_pred_io, int n_rhs)
{
    (void)ckt;
    if (!eng || !eng->initialized || !eng->cfg.use_predictor ||
        !eng->pinfo.valid || !eng->cache.ref_valid || !rhs_pred_io || n_rhs <= 1)
        return 0;
    if (t_next < eng->pinfo.t0)
        return 0;

    PerWaveCache *wc = &eng->cache;
    PerLatExtra *ex = (PerLatExtra *)eng->extra;
    double T = eng->pinfo.period;
    double phi = per_norm_phase(t_next, eng->pinfo.t0, T);

    int s0 = 0, s1 = 0;
    double alpha = 0.0;
    int cur = wc->last_cursor;
    if (!per_find_phase_bracket(wc->prev_phi, wc->prev_count, phi, T, &cur, &s0, &s1, &alpha))
        return 0;
    double w0 = 1.0 - alpha, w1 = alpha;

    int n_lim = (n_rhs < eng->n_rhs) ? n_rhs : eng->n_rhs;
    int predicted = 0;
    const unsigned char *safe = ex->is_periodic_safe;
    const unsigned char *rail = eng->is_rail;
    const unsigned char *ana  = ex->is_analog;

    /* Warm-start ONLY periodic-safe digital/oscillating nodes (never perturb rails or
     * sensitive analog nodes), using cached W_u(phi(t_next)) across sharp clock edges! */
    if (!wc->sparse_mode) {
        size_t stride = (size_t)wc->n_rhs;
        if (!wc->use_fp32 && wc->prev_v_f64) {
            const double *r0 = wc->prev_v_f64 + (size_t)s0 * stride;
            const double *r1 = wc->prev_v_f64 + (size_t)s1 * stride;
            for (int u = 1; u < n_lim; u++) {
                if (rail[u] || ana[u] || !safe[u])
                    continue;
                if (eng->node_per_mult && eng->node_per_mult[u] != 1)
                    continue;
                double v_w = w0 * r0[u] + w1 * r1[u];
                if (fabs(v_w - rhs_pred_io[u]) > 1.0e-3) {
                    rhs_pred_io[u] = v_w;
                    predicted++;
                }
            }
        } else if (wc->prev_v_f32) {
            const float *r0 = wc->prev_v_f32 + (size_t)s0 * stride;
            const float *r1 = wc->prev_v_f32 + (size_t)s1 * stride;
            for (int u = 1; u < n_lim; u++) {
                if (rail[u] || ana[u] || !safe[u])
                    continue;
                if (eng->node_per_mult && eng->node_per_mult[u] != 1)
                    continue;
                double v_w = w0 * (double)r0[u] + w1 * (double)r1[u];
                if (fabs(v_w - rhs_pred_io[u]) > 1.0e-3) {
                    rhs_pred_io[u] = v_w;
                    predicted++;
                }
            }
        }
    } else if (wc->n_osc > 0 && wc->osc_nodes) {
        /* Sparse mode (1.10M SLS): strictly O(n_osc) — NEVER O(N)! */
        int n_osc = wc->n_osc;
        size_t stride = (size_t)n_osc;
        const int *osc = wc->osc_nodes;
        if (!wc->use_fp32 && wc->prev_v_f64) {
            const double *r0 = wc->prev_v_f64 + (size_t)s0 * stride;
            const double *r1 = wc->prev_v_f64 + (size_t)s1 * stride;
            for (int k = 0; k < n_osc; k++) {
                int u = osc[k];
                if (u <= 0 || u >= n_lim || rail[u] || ana[u] || !safe[u])
                    continue;
                if (eng->node_per_mult && eng->node_per_mult[u] != 1)
                    continue;
                double v_w = w0 * r0[k] + w1 * r1[k];
                if (fabs(v_w - rhs_pred_io[u]) > 1.0e-3) {
                    rhs_pred_io[u] = v_w;
                    predicted++;
                }
            }
        } else if (wc->prev_v_f32) {
            const float *r0 = wc->prev_v_f32 + (size_t)s0 * stride;
            const float *r1 = wc->prev_v_f32 + (size_t)s1 * stride;
            for (int k = 0; k < n_osc; k++) {
                int u = osc[k];
                if (u <= 0 || u >= n_lim || rail[u] || ana[u] || !safe[u])
                    continue;
                if (eng->node_per_mult && eng->node_per_mult[u] != 1)
                    continue;
                double v_w = w0 * (double)r0[k] + w1 * (double)r1[k];
                if (fabs(v_w - rhs_pred_io[u]) > 1.0e-3) {
                    rhs_pred_io[u] = v_w;
                    predicted++;
                }
            }
        }
    }

    if (predicted > 0) {
        eng->stats.predict_steps++;
        eng->stats.predict_nodes_sum += (unsigned long long)predicted;
    }
    return predicted;
}

double
per_lat_get_phase(const PerLatEngine *eng, double t_query)
{
    if (!eng || !eng->initialized || !eng->pinfo.valid || eng->pinfo.period <= 0.0)
        return -1.0;
    if (t_query < eng->pinfo.t0 - 1.0e-18)
        return -1.0;
    double phi = per_norm_phase(t_query, eng->pinfo.t0, eng->pinfo.period);
    double u = phi / eng->pinfo.period;
    if (u < 0.0) u = 0.0;
    if (u >= 1.0) u = 0.0;
    return u;
}

int
per_lat_get_phase_bucket(const PerLatEngine *eng, double t_query, int n_buckets)
{
    if (n_buckets <= 0)
        return -1;
    double u = per_lat_get_phase(eng, t_query);
    if (u < 0.0)
        return -1;
    int b = (int)(u * (double)n_buckets);
    if (b < 0) b = 0;
    if (b >= n_buckets) b = n_buckets - 1;
    return b;
}

int
per_lat_get_burst_limit(const PerLatEngine *eng)
{
    if (!eng || !eng->initialized)
        return 16;
    int cap = eng->cfg.max_per_burst_len;
    if (cap < 16) cap = 16;
    const PerLatExtra *ex = (const PerLatExtra *)eng->extra;
    /* In sparse_mode (1.10M SLS), cap bursts at 32 so periodic replay syncs cleanly across
     * 40ns clock edges without accumulating drift or timestep collapse! */
    if (eng->cache.sparse_mode)
        return (cap < 32) ? cap : 32;
    if (!ex || eng->stats.cycles_completed < 2)
        return (cap < 32) ? cap : 32;
    if (ex->wakes_this_cycle > 4)
        return (cap < 16) ? cap : 16;
    return cap;
}

void
per_lat_end_replay(PerLatEngine *eng, CKTcircuit *ckt)
{
    if (ckt) {
        ckt->CKTperLatActive   = 0;
        ckt->CKTperReplayV     = NULL;
        ckt->CKTperReplayVprev = NULL;
        ckt->CKTperIsReplayed  = NULL;
#if defined(KLU) && NGSPICE_OPT_GENERAL
        if (ckt->CKTmatrix && ckt->CKTmatrix->CKTkluMODE) {
            SMPkluSubSetPeriodicReplay(ckt->CKTmatrix, 0, NULL, NULL, NULL, 0);
        }
#endif
    }
    if (eng && eng->extra) {
        PerLatExtra *ex = (PerLatExtra *)eng->extra;
        ex->last_replay_valid = 0;
    }
}

/* =========================================================================
 * Telemetry & Statistics Reporting
 * ========================================================================= */

void
per_lat_print_stats(const PerLatEngine *eng, FILE *fp)
{
    if (!eng || !fp)
        return;
    const PerLatStats *st = &eng->stats;
    const PerWaveCache *wc = &eng->cache;
    double mb = (double)wc->cache_bytes / (1024.0 * 1024.0);
    unsigned long long tot_steps = st->replay_steps + st->full_steps;
    double rep_pct = (tot_steps > 0) ? (100.0 * (double)st->replay_steps / (double)tot_steps) : 0.0;
    int n_non_rail = eng->n_rhs - 1 - eng->n_rails;
    double per_pct = (n_non_rail > 0)
                     ? (100.0 * (double)(eng->n_per_latent + eng->n_dc_latent) / (double)n_non_rail)
                     : 0.0;

    fprintf(fp,
            "[PER_LAT] N=%d src=%s T=%.6g t0=%.6g cyc=%llu rec=%llu replay=%llu/%llu (%.1f%%) "
            "ver=%llu wake=%llu(nodes=%llu) class(per=%d[2T=%llu,4T=%llu] dc=%d act=%d rail=%d lat=%.1f%%) "
            "ccc=%llu/%llu tpl(hit=%llu,miss=%llu) pred=%llu "
            "cache=%.1fMB(%s%s,S=%d,osc=%d) time(rec=%.3fs cls=%.3fs rep=%.3fs wake=%.3fs)\n",
            eng->n_rhs - 1,
            per_detect_source_name(eng->pinfo.source),
            eng->pinfo.period,
            eng->pinfo.t0,
            st->cycles_completed,
            st->steps_recorded,
            st->replay_steps,
            tot_steps,
            rep_pct,
            st->verify_steps,
            st->wake_events,
            st->wake_nodes_total,
            eng->n_per_latent,
            st->harmonic_2t_nodes_last,
            st->harmonic_4t_nodes_last,
            eng->n_dc_latent,
            eng->n_active,
            eng->n_rails,
            per_pct,
            st->ccc_frozen_groups_last,
            st->ccc_total_groups,
            st->template_hits,
            st->template_misses,
            st->predict_steps,
            mb,
            wc->sparse_mode ? "sparse-" : "dense-",
            wc->use_fp32 ? "fp32" : "fp64",
            wc->prev_count,
            wc->n_osc,
            st->time_record_s,
            st->time_classify_s,
            st->time_replay_s,
            st->time_wake_s);
}

#else /* !NGSPICE_OPT_LATENCY_PERIODIC */

typedef int per_lat_empty_tu_guard_t;

#endif /* NGSPICE_OPT_LATENCY_PERIODIC */
