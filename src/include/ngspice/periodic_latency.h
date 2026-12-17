/*
 * periodic_latency.h -- Shared Public Contract for Periodic Latency &
 *                       Synchronized Envelope-Following Simulation
 *
 * Two-pillar architecture built on top of opt/latency + COMPFAST:
 *
 *   Pillar A (lat_periodic.c):
 *     Periodic waveform caching W_u(phi) over detected period T, node/partition
 *     classification into ACTIVE / DC_LATENT / PER_LATENT / RAIL, live O(1)
 *     edge-preserving phase interpolation into CKTperReplayV, and wake-up
 *     exclusively on periodicity disturbance |v_j(t) - W_j(phi(t))| > v_per_wake.
 *
 *   Pillar B (lat_envelope.c — US 8,326,591 B1):
 *     Synchronized envelope-following and M-cycle jump engine for multi-cycle
 *     periodic and quasi-periodic circuits (PLLs, long clocked ADCs, locked SoC
 *     phases), with exact intra-cycle waveform replay to output, slow-envelope
 *     extrapolation, and post-jump transient verification with automatic rollback.
 *
 *   Solver Bridge (klusmp.c, cktload.c, bsim4_*_glue.h):
 *     COMPFAST-Periodic active-submatrix solve:
 *       A_AA x_A(t) = b_A(t) - A_AP W_P(phi(t))
 *     with live time-varying periodic boundary values, accurate boundary
 *     capacitor displacement current, BSIM4 periodic-block skipping, and
 *     periodicity-disturbance wake monitoring.
 *
 * Strictly ISO C99 compliant; zero circular dependencies with cktdefs.h.
 */
#ifndef NGSPICE_PERIODIC_LATENCY_H
#define NGSPICE_PERIODIC_LATENCY_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "ngspice/opt_config.h"
#include "ngspice/cktdefs.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Constants & Enumerations
 * ========================================================================= */

#define PER_MAX_CLOCKS      8   /* Maximum distinct periodic sources tracked */
#define PER_ENV_HIST_DEPTH  4   /* Recent cycle history slots for envelope curvature */
#define PER_MAX_HARMONICS   4   /* V2: Sub-harmonic lags tracked (1T, 2T, 3T, 4T) */
#define PER_MAX_TEMPLATES   4   /* V2: K-state conditional waveform templates per period */
#define PER_LU_MAX_BUCKETS 32   /* V2: Phase-indexed periodic LU / Chord cache buckets */

typedef enum PerNodeClass {
    PER_NODE_ACTIVE     = 0,    /* Aperiodic / active unknown solved every step (set A) */
    PER_NODE_DC_LATENT  = 1,    /* Quasi-static DC-latent node (constant within period) */
    PER_NODE_PER_LATENT = 2,    /* Periodic-latent node replayed from W_u(phi(t)) (set P) */
    PER_NODE_RAIL       = 3     /* Grounded DC supply/ground rail or rail branch */
} PerNodeClass;

typedef enum PerDetectSource {
    PER_DETECT_NONE       = 0,  /* No periodic behavior detected yet */
    PER_DETECT_ENV        = 1,  /* User override via NGSPICE_PER_PERIOD */
    PER_DETECT_VSRC_PULSE = 2,  /* Independent PULSE voltage/current source */
    PER_DETECT_VSRC_SINE  = 3,  /* Independent SINE voltage/current source */
    PER_DETECT_MULTI_LCM  = 4,  /* Rational/harmonic LCM of multiple periodic sources */
    PER_DETECT_AUTONOMOUS = 5,  /* Self-oscillating autonomous crossing detector (e.g. VCO) */
    PER_DETECT_VSRC_PWL   = 6   /* Repeating PWL voltage/current source (e.g. SAR master clk) */
} PerDetectSource;

typedef enum PerEnvStatus {
    PER_ENV_NONE      = 0,      /* Idle / envelope skipping not engaged */
    PER_ENV_RECORDING = 1,      /* Recording transient reference cycle(s) */
    PER_ENV_JUMPED    = 2,      /* Executed synchronized M-cycle jump & waveform replay */
    PER_ENV_VERIFYING = 3,      /* Running post-jump full transient verification cycle */
    PER_ENV_ROLLBACK  = 4       /* Verification mismatch; shrank stride / cooldown */
} PerEnvStatus;

typedef enum PerEnvJumpMode {
    PER_ENV_MODE_NONE          = 0,
    PER_ENV_MODE_LOCK_REPLAY   = 1, /* Mode 1: Exact periodic steady-state / lock replay */
    PER_ENV_MODE_SLOW_ENVELOPE = 2  /* Mode 2: Synchronized slow-envelope extrapolation */
} PerEnvJumpMode;

/* =========================================================================
 * Pillar A -- Periodic Waveform Cache & Periodic-Latency Engine
 * ========================================================================= */

typedef struct PerLatConfig {
    int    enabled;               /* NGSPICE_LAT_PERIODIC=1 or --opt-profile=latency-periodic */
    int    stats;                 /* NGSPICE_PER_STATS=1 */
    int    debug;                 /* NGSPICE_PER_DEBUG=1 */

    /* Eligibility & sizing */
    int    min_nodes;             /* NGSPICE_PER_MIN_N (default 64) */
    int    max_nodes;             /* NGSPICE_PER_MAX_N (default 2000000) */
    int    phase_bins;            /* NGSPICE_PER_BINS (default 256) */
    int    max_samples_per_period;/* NGSPICE_PER_MAX_SAMPLES (default 512) */
    int    max_cache_mb;          /* NGSPICE_PER_MAX_MB (default 256) */
    int    per_streak;            /* NGSPICE_PER_STREAK (default 1) */
    int    verify_interval;       /* NGSPICE_PER_VERIFY_INT (default 16) */
    int    allow_autonomous;      /* NGSPICE_PER_AUTO (default 1) */
    int    use_mt;                /* NGSPICE_PER_MT (default 1 if USE_OMP) */

    /* Tolerances & overrides */
    double period_override;       /* NGSPICE_PER_PERIOD (0.0 => auto-detect) */
    double v_per_tol;             /* NGSPICE_PER_VTOL (default 5e-4 V, digital/clock) */
    double v_per_tol_analog;      /* NGSPICE_PER_VTOL_ANA (default 5e-5 V, analog) */
    double v_per_wake;            /* NGSPICE_PER_VWAKE (default 5e-4 V, periodicity wake) */
    double v_dc_tol;              /* NGSPICE_PER_DC_TOL (default 2e-5 V, DC-latent tol) */
    double edge_dv_thresh;        /* NGSPICE_PER_EDGE_DV (default 1e-3 V, edge preservation) */
    double max_active_frac;       /* NGSPICE_PER_MAX_ACTIVE_FRAC (default 0.70) */

    /* V2 Advanced Periodicity & Replay controls */
    int    max_harm_mult;         /* NGSPICE_PER_MAX_MULT (1..4, default 4: 1T/2T/4T) */
    int    max_templates;         /* NGSPICE_PER_TEMPLATES (1..4, default 4: K-state cache) */
    int    use_ccc_groups;        /* NGSPICE_PER_CCC (default 1: CCC partition classification) */
    int    use_predictor;         /* NGSPICE_PER_PREDICT (default 1: periodic warm-start) */
    int    max_per_burst_len;     /* NGSPICE_PER_MAX_BURST (default 256: long periodic bursts) */
    int    lu_phase_buckets;      /* NGSPICE_PER_LU_BUCKETS (0..32, default 16: phase LU cache) */
} PerLatConfig;

typedef struct PerClockDomain {
    double period;                /* Period T in seconds */
    double t0;                    /* Initial delay / phase origin in seconds */
    double rise_time;             /* PULSE rise time (0 for SINE) */
    double fall_time;             /* PULSE fall time (0 for SINE) */
    double pulse_width;           /* PULSE width (0 for SINE) */
    int    src_node;              /* Primary driven node (1-based) */
    int    src_branch;            /* VSRC branch equation (1-based, or 0 for ISRC) */
    int    is_sine;               /* 1 if SINE, 0 if PULSE */
} PerClockDomain;

typedef struct PerPeriodInfo {
    int             valid;        /* 1 if a valid period T > 0 is established */
    PerDetectSource source;       /* How the period was detected */
    double          period;       /* Active fundamental/LCM period T (seconds) */
    double          t0;           /* Phase origin t0 (seconds) */
    double          confidence;   /* Confidence score in [0.0, 1.0] */

    /* Detected periodic source inventory */
    int             n_clocks;
    PerClockDomain  clocks[PER_MAX_CLOCKS];

    /* Autonomous oscillator crossing tracker */
    int             auto_node;        /* 1-based node monitored for autonomous crossings */
    double          auto_v_mid;       /* Mid-rail crossing voltage */
    double          auto_last_cross;  /* Timestamp of previous rising crossing */
    double          auto_prev_t;      /* Previous sample time */
    double          auto_prev_v;      /* Previous sample voltage */
    int             auto_cross_count; /* Number of crossings observed */

    /* Cycle tracking */
    int             cycle_index;      /* Completed periods m = floor((t - t0) / T) */
} PerPeriodInfo;

/*
 * Phase-indexed waveform cache storing exact accepted transient samples
 * (phi_s, v_s[0..stride-1]) in phase-major contiguous layout so one O(1) cursor
 * lookup finds (s0, s1, alpha) for the entire circuit simultaneously.
 *
 * For large SLS circuits (e.g. 1M+ nodes where 95%+ of SRAM nodes are DC-latent),
 * sparse_mode=1 stores 0 waveform bytes for DC-latent/rail nodes (using v_dc_ref[u])
 * and caches timestamped samples ONLY for the n_osc oscillating nodes (stride = n_osc),
 * keeping memory < 20 MB even at 1.35M equations.
 */
typedef struct PerWaveCache {
    int     n_rhs;                /* Global equation count (CKTmaxEqNum / KLUmatrixNrhs) */
    int     use_fp32;             /* 0 => double arrays, 1 => float arrays */
    int     cap_samples;          /* Allocated sample capacity per period buffer */

    /* Sparse oscillating-node storage (0 waveform bytes for DC-latent/rail nodes) */
    int     sparse_mode;          /* 0 => dense stride=n_rhs, 1 => sparse stride=n_osc */
    int     n_osc;                /* Number of oscillating nodes stored when sparse_mode=1 */
    int    *osc_nodes;            /* [n_osc] 1-based global node index per sparse slot */
    int    *node_to_osc;          /* [n_rhs + 1] sparse slot index 0..n_osc-1, or -1 if DC/rail */
    double *v_dc_ref;             /* [n_rhs + 1] constant DC reference for non-oscillating nodes */

    /* Current period being recorded (stride = sparse_mode ? n_osc : n_rhs) */
    int     curr_count;
    double *curr_phi;             /* [cap_samples] monotonically increasing in [0, T) */
    double *curr_v_f64;           /* [cap_samples * stride] when !use_fp32 */
    float  *curr_v_f32;           /* [cap_samples * stride] when use_fp32 */

    /* Most recently completed period (active replay reference W^{(m-1)}) */
    int     prev_count;
    double *prev_phi;             /* [cap_samples] */
    double *prev_v_f64;           /* [cap_samples * stride] when !use_fp32 */
    float  *prev_v_f32;           /* [cap_samples * stride] when use_fp32 */

    int     ref_valid;            /* 1 once prev_* holds a complete period */
    int     last_cursor;          /* O(1) sequential phase search cursor into prev_phi */
    size_t  cache_bytes;          /* Total allocated cache bytes */
} PerWaveCache;

typedef struct PerLatStats {
    unsigned long long steps_recorded;
    unsigned long long cycles_completed;
    unsigned long long replay_steps;
    unsigned long long full_steps;
    unsigned long long wake_events;
    unsigned long long wake_nodes_total;
    unsigned long long verify_steps;
    unsigned long long per_latent_nodes_last;
    unsigned long long dc_latent_nodes_last;
    unsigned long long active_nodes_last;
    unsigned long long per_latent_nodes_sum;
    double             detected_period;
    double             time_record_s;
    double             time_classify_s;
    double             time_replay_s;
    double             time_wake_s;

    /* V2 telemetry */
    unsigned long long harmonic_2t_nodes_last;
    unsigned long long harmonic_4t_nodes_last;
    unsigned long long template_hits;
    unsigned long long template_misses;
    unsigned long long ccc_frozen_groups_last;
    unsigned long long ccc_total_groups;
    unsigned long long predict_steps;
    unsigned long long predict_nodes_sum;
    unsigned long long lu_phase_hits;
    unsigned long long lu_phase_misses;
} PerLatStats;

typedef struct PerLatEngine {
    PerLatConfig   cfg;
    PerPeriodInfo  pinfo;
    PerWaveCache   cache;
    PerLatStats    stats;

    uint64_t       ckt_uid;
    int            n_rhs;
    int            initialized;
    int            replay_ready;      /* 1 once >= 1 period cached and n_per_latent > 0 */
    int            verify_countdown;  /* Full-step health check countdown */

    /* Per-node tables (1-based indexing: valid range 0 .. n_rhs) */
    unsigned char *node_class;        /* PerNodeClass per node */
    unsigned char *per_streak;        /* Consecutive matching periods per node */
    unsigned char *is_rail;           /* 1 if grounded DC rail or rail branch */
    unsigned char *always_active;     /* 1 if non-periodic time-varying src / ASRC / pinned */
    unsigned char *is_replayed;       /* 1 if replayed from W_P(phi) (PER_LATENT or DC_LATENT) */
    unsigned char *wake_monitor;      /* 1 if active boundary node checked for wake */
    unsigned char *node_per_mult;     /* V2: detected period multiplier (0=aper, 1=1T, 2=2T, 4=4T) */
    int           *node_ccc;          /* V2: CCC group ID per node (-1 if ungrouped/rail) */

    /* V2 O(|osc_boundary|) compact oscillating-replayed node list (zero O(N) scan on 1M+ SLS!) */
    int            n_per_osc_list;    /* Count of oscillating PER_LATENT nodes in per_osc_list */
    int           *per_osc_list;      /* [n_per_osc_list] 1-based global node indices to update */

    /* Live interpolated replay buffers (1-based indexing: 0 .. n_rhs) */
    double        *v_replay;          /* W_u(phi(t_next)) */
    double        *v_replay_prev;     /* W_u(phi(t_next - dt)) for boundary capacitors */
    double        *v_period_min;      /* Per-node min voltage within current period */
    double        *v_period_max;      /* Per-node max voltage within current period */
    double        *v_max_diff;        /* Per-node max |W^{(m)} - W^{(m-1)}| over period */

    double         last_t;
    double         last_phi;
    int            n_per_latent;
    int            n_dc_latent;
    int            n_active;
    int            n_rails;
    int            n_woken_this_cycle;
    int            has_asrc;          /* 1 if circuit contains ASRC (pinned in always_active) */
    int            active_template_id;/* V2: selected K-state template index (0..max_templates-1) */
    int            n_templates_stored;/* V2: number of distinct cycle templates cached */
    int            n_ccc_groups;      /* V2: total CCC groups discovered */

    void          *extra;             /* Opaque private extension owned by lat_periodic.c */
} PerLatEngine;

/* =========================================================================
 * Pillar B -- Synchronized Envelope-Following & Cycle-Jump Engine
 *             (US 8,326,591 B1)
 * ========================================================================= */

/*
 * Callback provided by dctran.c to emit replayed intra-cycle output points
 * (e.g., via CKTdump) in strictly monotonic time order.
 * Returns 0 (OK) on success, non-zero on error.
 */
typedef int (*PerEnvOutputFn)(CKTcircuit *ckt, double t_out,
                              const double *rhs_out, void *user_ctx);

typedef struct PerEnvConfig {
    int    enabled;                 /* NGSPICE_PER_ENVELOPE=1 or --opt-profile=latency-periodic */
    int    stats;                   /* NGSPICE_PER_STATS=1 */
    int    debug;                   /* NGSPICE_PER_DEBUG=1 */

    int    allow_lock_replay;       /* NGSPICE_PER_ENV_LOCK (default 1) */
    int    allow_slow_envelope;     /* NGSPICE_PER_ENV_FOLLOW (default 1) */
    int    min_cycles_before_jump;  /* NGSPICE_PER_ENV_MIN_CYC (default 3) */
    int    max_jump_cycles;         /* NGSPICE_PER_ENV_MAX_JUMP (default 32) */
    int    max_env_jump_cycles;     /* NGSPICE_PER_ENV_MAX_EJUMP (default 8) */
    int    max_samples_per_cycle;   /* NGSPICE_PER_ENV_MAX_SAMP (default 1024) */
    int    max_nodes;               /* NGSPICE_PER_ENV_MAX_N (default 100000) */

    double period_rel_tol;          /* NGSPICE_PER_ENV_PTOL (default 1e-4, lock mode) */
    double period_env_tol;          /* NGSPICE_PER_ENV_EPTOL (default 5e-3, envelope mode) */
    double lock_vtol;               /* NGSPICE_PER_ENV_LOCK_VTOL (default 5e-4 V) */
    double env_vtol;                /* NGSPICE_PER_ENV_VTOL (default 2e-2 V) */
    double env_curv_ratio;          /* NGSPICE_PER_ENV_CURV (default 0.15) */
    double verify_vtol;             /* NGSPICE_PER_ENV_VER_TOL (default 5e-3 V) */
    double verify_ptol;             /* NGSPICE_PER_ENV_VER_PTOL (default 2e-3) */

    /* V2 exact boundary alignment & predictor-corrector envelope controls */
    int    align_cycle_boundary;    /* NGSPICE_PER_ENV_ALIGN (default 1: clamp dt to t_k) */
    int    allow_afc_accel;         /* NGSPICE_PER_ENV_AFC (default 1: PLL AFC window accel) */
    int    use_corrector_accept;    /* NGSPICE_PER_ENV_CORR (default 1: accept & correct) */
} PerEnvConfig;

typedef struct PerEnvStats {
    unsigned long long cycles_observed;
    unsigned long long jumps_lock;
    unsigned long long jumps_envelope;
    unsigned long long cycles_skipped_lock;
    unsigned long long cycles_skipped_envelope;
    unsigned long long points_replayed;
    unsigned long long verify_passed;
    unsigned long long verify_failed;
    unsigned long long rollbacks;
    double             last_period;
    double             time_skipped_s;
    double             wall_overhead_s;
} PerEnvStats;

typedef struct PerEnvEngine {
    PerEnvConfig   cfg;
    PerEnvStatus   status;
    PerEnvJumpMode last_mode;
    PerEnvStats    stats;

    uint64_t       ckt_uid;
    int            n_rhs;
    int            n_states;
    int            initialized;
    int            active;

    /* Cycle detection state (forced clock or autonomous oscillator crossing) */
    int            forced_mode;     /* 1 = forced periodic source, 0 = autonomous crossing */
    double         forced_period;
    double         forced_t0;
    int            osc_node;        /* 1-based tracked oscillator node */
    double         osc_v_mid;
    double         osc_v_min;
    double         osc_v_max;

    /* Jump stride & cycle history */
    int            cur_jump_m;
    int            cooldown_cycles;
    int            cycle_count;
    double         t_cycle_start[PER_ENV_HIST_DEPTH];
    double         period_hist[PER_ENV_HIST_DEPTH];

    void          *priv;            /* Opaque internal buffers owned by lat_envelope.c */
} PerEnvEngine;

/* =========================================================================
 * Public API Prototypes
 * ========================================================================= */

#if NGSPICE_OPT_LATENCY_PERIODIC

/* --- Pillar A: Periodic Waveform Cache & Periodic-Latency Engine (lat_periodic.c) --- */

int  per_lat_is_enabled(void);
void per_lat_config_init(PerLatConfig *cfg, const CKTcircuit *ckt);
PerLatEngine *per_lat_create(CKTcircuit *ckt);
void per_lat_destroy(PerLatEngine *eng);
int  per_lat_detect_period(PerLatEngine *eng, CKTcircuit *ckt);
int  per_lat_record_step(PerLatEngine *eng, CKTcircuit *ckt,
                         double t, const double *rhs);
int  per_lat_build_active_mask(PerLatEngine *eng, const CKTcircuit *ckt,
                               unsigned char *is_fast_out, int n_rhs,
                               int *n_active_out);
int  per_lat_begin_replay_step(PerLatEngine *eng, CKTcircuit *ckt,
                               double t_next, double dt);
int  per_lat_eval_phase(const PerLatEngine *eng, double t_query,
                        double *v_out, int n_rhs);
int  per_lat_check_disturbance(PerLatEngine *eng, CKTcircuit *ckt,
                               double t_now, const double *rhs_now,
                               int *n_woken_out);
void per_lat_end_replay(PerLatEngine *eng, CKTcircuit *ckt);
void per_lat_print_stats(const PerLatEngine *eng, FILE *fp);

/* V2 Pillar A Extensions (lat_periodic.c):
 * - per_lat_predict_step(): fills Newton warm-start guess rhs_pred_io[u] from
 *   cached multi-harmonic/multi-template waveform W_u(phi(t_next)) (+ envelope
 *   delta) for active/quasi-periodic nodes across sharp clock edges.
 *   Returns number of nodes predicted (0 if unavailable).
 * - per_lat_get_phase(): returns normalized phase phi/T in [0.0, 1.0), or
 *   -1.0 if no valid period is established.
 * - per_lat_get_phase_bucket(): maps simulation time t_query to quantized
 *   periodic phase bucket 0 .. (n_buckets - 1), or -1 if period not valid.
 * - per_lat_get_burst_limit(): returns recommended periodic micro-step burst
 *   length M_per (up to cfg.max_per_burst_len) given current cache confidence.
 */
int    per_lat_predict_step(PerLatEngine *eng, CKTcircuit *ckt,
                            double t_next, double *rhs_pred_io, int n_rhs);
double per_lat_get_phase(const PerLatEngine *eng, double t_query);
int    per_lat_get_phase_bucket(const PerLatEngine *eng, double t_query,
                                int n_buckets);
int    per_lat_get_burst_limit(const PerLatEngine *eng);

/* --- Pillar B: Synchronized Envelope-Following & Cycle-Jump Engine (lat_envelope.c) --- */

int  per_env_is_enabled(void);
void per_env_config_init(PerEnvConfig *cfg, const CKTcircuit *ckt);
PerEnvEngine *per_env_create(CKTcircuit *ckt, const PerLatEngine *per_lat_hint);
void per_env_destroy(PerEnvEngine *env);
PerEnvStatus per_env_on_accepted_step(PerEnvEngine *env,
                                      CKTcircuit *ckt,
                                      double t_now,
                                      double dt_used,
                                      const double *rhs_now,
                                      PerEnvOutputFn out_fn,
                                      void *out_ctx,
                                      int *jumped_cycles_out);
int  per_env_flush_pending_output(PerEnvEngine *env, CKTcircuit *ckt,
                                  PerEnvOutputFn out_fn, void *out_ctx);
void per_env_print_stats(const PerEnvEngine *env, FILE *fp);

/* V2 Pillar B Extension (lat_envelope.c):
 * - per_env_clamp_delta(): gently clamps proposed timestep *delta_io so the
 *   next accepted step lands directly on the upcoming cycle boundary t_k
 *   (zero boundary phase jitter). Returns 1 if clamped, 0 otherwise.
 */
int  per_env_clamp_delta(PerEnvEngine *env, const CKTcircuit *ckt,
                         double *delta_io);

/* --- Solver Bridge: COMPFAST-Periodic (klusmp.c) --- */

#if defined(KLU) && NGSPICE_OPT_GENERAL

int  SMPkluSubSetPeriodicReplay(SMPmatrix *Matrix,
                                int enable,
                                const double *v_replay,
                                const double *v_replay_prev,
                                const unsigned char *is_replayed,
                                int n_rhs);

int  SMPkluSubPreparePeriodic(SMPmatrix *Matrix,
                              const unsigned char *is_active,
                              const unsigned char *is_replayed,
                              int n_rhs,
                              const unsigned char *is_rail,
                              const int *rail_nodes,
                              int n_rails,
                              int max_nA,
                              int *n_active_out,
                              const int **active_rhs_out,
                              int *same_as_prev_out,
                              unsigned long long *cache_hits_out,
                              unsigned long long *cache_misses_out);

void SMPkluSubInitLoadPeriodic(SMPmatrix *Matrix,
                               double *ax_main,
                               double *rhs_main,
                               const double *v_replay,
                               const double *v_replay_prev,
                               const double *res_base,
                               const double *cap_unit,
                               const double *cap_rhs,
                               const double *lat_dc,
                               const double *lat_cap,
                               const double *lat_rhs_dc,
                               const double *lat_rhs_cap,
                               double ag0);

int  SMPkluSubSolvePeriodic(SMPmatrix *Matrix,
                            double RHS[],
                            const double Xold[],
                            const double Vreplay[],
                            int rhs_len,
                            double Gmin,
                            double ag0,
                            int iterno,
                            double prev_dx_norm,
                            int chord_disabled,
                            double (*sec_fn)(void),
                            int *used_chord_out,
                            double *dx_norm_out,
                            double *decomp_time_out,
                            double *solve_time_out,
                            int *lu_valid_io,
                            double *lu_ag0_io,
                            double *lu_gmin_io,
                            int *chord_cnt_io);

int  SMPkluSubCheckPeriodicWake(SMPmatrix *Matrix,
                                const double *rhs_now,
                                const double *v_replay,
                                const double *v_macro,
                                const unsigned char *is_replayed,
                                double v_per_wake,
                                double v_dc_wake,
                                int *first_wake_node_out);

/* V2 Solver Bridge: Phase-Indexed Periodic LU / Chord Cache (klusmp.c)
 * Caches numeric KLU factorizations (or active-submatrix L/U factors) indexed
 * by quantized cycle phase bucket 0..(n_buckets-1) so subsequent cycles reuse
 * L(phi)U(phi) via Shamanskii/Chord without full KLU refactorization.
 */
int  SMPkluPerLuConfig(SMPmatrix *Matrix, int enable, int n_buckets);
void SMPkluPerLuSetBucket(SMPmatrix *Matrix, int phase_bucket);
void SMPkluPerLuInvalidate(SMPmatrix *Matrix);
int  SMPkluPerLuGetStats(SMPmatrix *Matrix,
                         unsigned long long *hits_out,
                         unsigned long long *misses_out);

#endif /* KLU && NGSPICE_OPT_GENERAL */

#else /* !NGSPICE_OPT_LATENCY_PERIODIC -- zero-overhead inline stubs */

static inline int per_lat_is_enabled(void) { return 0; }
static inline void per_lat_config_init(PerLatConfig *cfg, const CKTcircuit *ckt)
{
    (void)cfg; (void)ckt;
}
static inline PerLatEngine *per_lat_create(CKTcircuit *ckt) { (void)ckt; return NULL; }
static inline void per_lat_destroy(PerLatEngine *eng) { (void)eng; }
static inline int per_lat_detect_period(PerLatEngine *eng, CKTcircuit *ckt)
{
    (void)eng; (void)ckt; return 0;
}
static inline int per_lat_record_step(PerLatEngine *eng, CKTcircuit *ckt,
                                      double t, const double *rhs)
{
    (void)eng; (void)ckt; (void)t; (void)rhs; return 0;
}
static inline int per_lat_build_active_mask(PerLatEngine *eng, const CKTcircuit *ckt,
                                            unsigned char *is_fast_out, int n_rhs,
                                            int *n_active_out)
{
    (void)eng; (void)ckt; (void)is_fast_out; (void)n_rhs;
    if (n_active_out) *n_active_out = 0;
    return 0;
}
static inline int per_lat_begin_replay_step(PerLatEngine *eng, CKTcircuit *ckt,
                                            double t_next, double dt)
{
    (void)eng; (void)ckt; (void)t_next; (void)dt; return 0;
}
static inline int per_lat_eval_phase(const PerLatEngine *eng, double t_query,
                                     double *v_out, int n_rhs)
{
    (void)eng; (void)t_query; (void)v_out; (void)n_rhs; return 0;
}
static inline int per_lat_check_disturbance(PerLatEngine *eng, CKTcircuit *ckt,
                                            double t_now, const double *rhs_now,
                                            int *n_woken_out)
{
    (void)eng; (void)ckt; (void)t_now; (void)rhs_now;
    if (n_woken_out) *n_woken_out = 0;
    return 0;
}
static inline void per_lat_end_replay(PerLatEngine *eng, CKTcircuit *ckt)
{
    (void)eng; (void)ckt;
}
static inline void per_lat_print_stats(const PerLatEngine *eng, FILE *fp)
{
    (void)eng; (void)fp;
}
static inline int per_lat_predict_step(PerLatEngine *eng, CKTcircuit *ckt,
                                       double t_next, double *rhs_pred_io, int n_rhs)
{
    (void)eng; (void)ckt; (void)t_next; (void)rhs_pred_io; (void)n_rhs; return 0;
}
static inline double per_lat_get_phase(const PerLatEngine *eng, double t_query)
{
    (void)eng; (void)t_query; return -1.0;
}
static inline int per_lat_get_phase_bucket(const PerLatEngine *eng, double t_query,
                                           int n_buckets)
{
    (void)eng; (void)t_query; (void)n_buckets; return -1;
}
static inline int per_lat_get_burst_limit(const PerLatEngine *eng)
{
    (void)eng; return 0;
}

static inline int per_env_is_enabled(void) { return 0; }
static inline void per_env_config_init(PerEnvConfig *cfg, const CKTcircuit *ckt)
{
    (void)cfg; (void)ckt;
}
static inline PerEnvEngine *per_env_create(CKTcircuit *ckt, const PerLatEngine *per_lat_hint)
{
    (void)ckt; (void)per_lat_hint; return NULL;
}
static inline void per_env_destroy(PerEnvEngine *env) { (void)env; }
static inline PerEnvStatus per_env_on_accepted_step(PerEnvEngine *env,
                                                    CKTcircuit *ckt,
                                                    double t_now,
                                                    double dt_used,
                                                    const double *rhs_now,
                                                    PerEnvOutputFn out_fn,
                                                    void *out_ctx,
                                                    int *jumped_cycles_out)
{
    (void)env; (void)ckt; (void)t_now; (void)dt_used;
    (void)rhs_now; (void)out_fn; (void)out_ctx;
    if (jumped_cycles_out) *jumped_cycles_out = 0;
    return PER_ENV_NONE;
}
static inline int per_env_flush_pending_output(PerEnvEngine *env, CKTcircuit *ckt,
                                               PerEnvOutputFn out_fn, void *out_ctx)
{
    (void)env; (void)ckt; (void)out_fn; (void)out_ctx; return 0;
}
static inline void per_env_print_stats(const PerEnvEngine *env, FILE *fp)
{
    (void)env; (void)fp;
}
static inline int per_env_clamp_delta(PerEnvEngine *env, const CKTcircuit *ckt,
                                      double *delta_io)
{
    (void)env; (void)ckt; (void)delta_io; return 0;
}

#if defined(KLU) && NGSPICE_OPT_GENERAL
static inline int SMPkluSubSetPeriodicReplay(SMPmatrix *Matrix, int enable,
                                             const double *v_replay,
                                             const double *v_replay_prev,
                                             const unsigned char *is_replayed,
                                             int n_rhs)
{
    (void)Matrix; (void)enable; (void)v_replay;
    (void)v_replay_prev; (void)is_replayed; (void)n_rhs;
    return 0;
}
static inline int SMPkluSubPreparePeriodic(SMPmatrix *Matrix,
                                           const unsigned char *is_active,
                                           const unsigned char *is_replayed,
                                           int n_rhs,
                                           const unsigned char *is_rail,
                                           const int *rail_nodes,
                                           int n_rails,
                                           int max_nA,
                                           int *n_active_out,
                                           const int **active_rhs_out,
                                           int *same_as_prev_out,
                                           unsigned long long *cache_hits_out,
                                           unsigned long long *cache_misses_out)
{
    (void)Matrix; (void)is_active; (void)is_replayed; (void)n_rhs;
    (void)is_rail; (void)rail_nodes; (void)n_rails; (void)max_nA;
    (void)cache_hits_out; (void)cache_misses_out;
    if (n_active_out) *n_active_out = 0;
    if (active_rhs_out) *active_rhs_out = NULL;
    if (same_as_prev_out) *same_as_prev_out = 0;
    return 0;
}
static inline void SMPkluSubInitLoadPeriodic(SMPmatrix *Matrix,
                                             double *ax_main, double *rhs_main,
                                             const double *v_replay,
                                             const double *v_replay_prev,
                                             const double *res_base,
                                             const double *cap_unit,
                                             const double *cap_rhs,
                                             const double *lat_dc,
                                             const double *lat_cap,
                                             const double *lat_rhs_dc,
                                             const double *lat_rhs_cap,
                                             double ag0)
{
    (void)Matrix; (void)ax_main; (void)rhs_main; (void)v_replay; (void)v_replay_prev;
    (void)res_base; (void)cap_unit; (void)cap_rhs; (void)lat_dc;
    (void)lat_cap; (void)lat_rhs_dc; (void)lat_rhs_cap; (void)ag0;
}
static inline int SMPkluSubSolvePeriodic(SMPmatrix *Matrix,
                                         double RHS[], const double Xold[],
                                         const double Vreplay[], int rhs_len,
                                         double Gmin, double ag0, int iterno,
                                         double prev_dx_norm, int chord_disabled,
                                         double (*sec_fn)(void),
                                         int *used_chord_out, double *dx_norm_out,
                                         double *decomp_time_out, double *solve_time_out,
                                         int *lu_valid_io, double *lu_ag0_io,
                                         double *lu_gmin_io, int *chord_cnt_io)
{
    (void)Matrix; (void)RHS; (void)Xold; (void)Vreplay; (void)rhs_len;
    (void)Gmin; (void)ag0; (void)iterno; (void)prev_dx_norm;
    (void)chord_disabled; (void)sec_fn; (void)used_chord_out;
    (void)dx_norm_out; (void)decomp_time_out; (void)solve_time_out;
    (void)lu_valid_io; (void)lu_ag0_io; (void)lu_gmin_io; (void)chord_cnt_io;
    return 0;
}
static inline int SMPkluSubCheckPeriodicWake(SMPmatrix *Matrix,
                                             const double *rhs_now,
                                             const double *v_replay,
                                             const double *v_macro,
                                             const unsigned char *is_replayed,
                                             double v_per_wake,
                                             double v_dc_wake,
                                             int *first_wake_node_out)
{
    (void)Matrix; (void)rhs_now; (void)v_replay; (void)v_macro;
    (void)is_replayed; (void)v_per_wake; (void)v_dc_wake;
    if (first_wake_node_out) *first_wake_node_out = 0;
    return 0;
}
static inline int SMPkluPerLuConfig(SMPmatrix *Matrix, int enable, int n_buckets)
{
    (void)Matrix; (void)enable; (void)n_buckets; return 0;
}
static inline void SMPkluPerLuSetBucket(SMPmatrix *Matrix, int phase_bucket)
{
    (void)Matrix; (void)phase_bucket;
}
static inline void SMPkluPerLuInvalidate(SMPmatrix *Matrix)
{
    (void)Matrix;
}
static inline int SMPkluPerLuGetStats(SMPmatrix *Matrix,
                                      unsigned long long *hits_out,
                                      unsigned long long *misses_out)
{
    (void)Matrix;
    if (hits_out) *hits_out = 0;
    if (misses_out) *misses_out = 0;
    return 0;
}
#endif /* KLU && NGSPICE_OPT_GENERAL */

#endif /* NGSPICE_OPT_LATENCY_PERIODIC */

#ifdef __cplusplus
}
#endif

#endif /* NGSPICE_PERIODIC_LATENCY_H */
