/*
 * latency_engine.h -- Shared Public Contract for the FastSPICE Latency Engine
 *
 * Subsystems implemented against this header:
 *   1. lat_partition.c  : Rail-torn CCC partitioning, analog/digital classification,
 *                         fanout/fanin CSR wake graph, device ownership lists,
 *                         isomorphic structural template hashing.
 *   2. lat_subsolver.c  : Partition-local compact MNA matrix + KLU/small-dense
 *                         solver with shared isomorphic klu_symbolic, thread-safe
 *                         partition-scoped device evaluation & local state history,
 *                         local Newton/Chord loop & local LTE estimation.
 *   3. lat_scheduler.c  : Event-driven multirate scheduler with per-partition
 *                         local time/dt/status, OpenMP wavefront execution,
 *                         port waveform interpolation, selective-trace fanout
 *                         wake-up, latency freezing, macro-window sync/fallback.
 *   4. klusmp.c / klu_dd: Multi-threaded large-N COMPFAST active-submatrix and
 *                         DD latent-subdomain solve skipping hooks.
 *
 * Strictly ISO C99 compliant; zero circular dependencies with cktdefs.h.
 */
#ifndef NGSPICE_LATENCY_ENGINE_H
#define NGSPICE_LATENCY_ENGINE_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "ngspice/opt_config.h"
#include "ngspice/cktdefs.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Constants & Enums
 * ========================================================================= */

#define LAT_WAVE_HIST_CAP   8   /* Ring buffer depth per partition for port interpolation */
#define LAT_LOCAL_STATES    4   /* Local timepoint history slots (curr, prev1, prev2, prev3) */

typedef enum LatPartClass {
    LAT_CLASS_DIGITAL = 0,  /* Digital/CCC partition: aggressive latency & multirate */
    LAT_CLASS_MIXED   = 1,  /* Mixed-signal / pass-gate / RC-coupled partition */
    LAT_CLASS_ANALOG  = 2,  /* Analog-sensitive / feedback / oscillator / tight-tol block */
    LAT_CLASS_DRIVER  = 3   /* Owns time-varying independent voltage/current sources */
} LatPartClass;

typedef enum LatPartStatus {
    LAT_STATUS_LATENT  = 0, /* Frozen: zero CPU until woken by port/source/sync */
    LAT_STATUS_ACTIVE  = 1, /* Active: scheduled to step forward in current macro-window */
    LAT_STATUS_COUPLED = 2  /* Tightly coupled: synced via WR or global Newton at boundary */
} LatPartStatus;

typedef enum LatDevKind {
    LAT_DEV_BSIM4V5 = 0,
    LAT_DEV_BSIM4V6 = 1,
    LAT_DEV_CAP     = 2,
    LAT_DEV_RES     = 3,
    LAT_DEV_DIO     = 4,
    LAT_DEV_VSRC    = 5,
    LAT_DEV_ISRC    = 6,
    LAT_DEV_OTHER   = 7,
    LAT_DEV_KIND_COUNT = 8
} LatDevKind;

/* Bitflags on LatDevRef.flags */
#define LAT_DEV_FLAG_INTERNAL  0x01 /* All conducting terminals inside owning partition */
#define LAT_DEV_FLAG_BOUNDARY  0x02 /* Device couples across partition boundary (gate or pass/RC) */
#define LAT_DEV_FLAG_TIMEVAR   0x04 /* Time-varying independent source (PULSE/SIN/PWL/EXP/SFFM) */
#define LAT_DEV_FLAG_PRIMARY   0x08 /* Owning partition is primary accounting owner */
#define LAT_DEV_FLAG_RAIL      0x10 /* Grounded DC rail source */

typedef enum LatStepResult {
    LAT_STEP_OK               =  0, /* Local step converged and LTE accepted */
    LAT_STEP_RETRY_SMALLER_DT =  1, /* Newton/LTE rejected; caller should retry with out->dt_next */
    LAT_STEP_FALLBACK_GLOBAL  =  2, /* Cannot safely step locally; trigger global fallback */
    LAT_STEP_ERROR            = -1  /* Fatal allocation/internal error */
} LatStepResult;

typedef enum LatEngineStepStatus {
    LAT_ENG_ADVANCED =  0, /* Macro-window advanced and synced cleanly into CKTcircuit */
    LAT_ENG_FALLBACK =  1, /* Engine declined window; DCtran runs standard global step */
    LAT_ENG_ERROR    = -1  /* Fatal error */
} LatEngineStepStatus;

/* =========================================================================
 * Runtime Configuration (populated from NGSPICE_LAT_* env vars & CKTcircuit)
 * ========================================================================= */

typedef struct LatConfig {
    int    enabled;             /* NGSPICE_LATENCY=1 or --opt-profile=latency */
    int    stats;               /* NGSPICE_LAT_STATS=1 */
    int    debug;               /* NGSPICE_LAT_DEBUG=1 */

    /* Partitioner controls */
    int    min_nodes;           /* NGSPICE_LAT_MIN_N (default 64) */
    int    min_part_size;       /* NGSPICE_LAT_MIN_PART (default 4) */
    int    max_part_size;       /* NGSPICE_LAT_MAX_PART (default 256) */
    int    hub_degree_thresh;   /* NGSPICE_LAT_HUB_DEG (default 32) */
    double max_analog_frac;     /* NGSPICE_LAT_MAX_ANALOG_FRAC (default 0.85) */

    /* Subsolver controls */
    int    use_mt;              /* NGSPICE_LAT_MT (default 1 if USE_OMP) */
    int    use_small_dense;     /* NGSPICE_LAT_SMALL_DENSE (default 1) */
    int    small_dense_thresh;  /* NGSPICE_LAT_DENSE_THRESH (default 8) */
    int    use_isomorphic_sym;  /* NGSPICE_LAT_ISO_SYM (default 1) */
    int    use_chord;           /* NGSPICE_LAT_CHORD (default 1) */
    int    max_local_iter;      /* NGSPICE_LAT_MAX_ITER (default 20) */

    /* Scheduler & latency thresholds */
    int    max_macro_substeps;  /* NGSPICE_LAT_MAX_SUBSTEPS (default 32) */
    int    lat_streak;          /* NGSPICE_LAT_STREAK (default 3) */
    int    max_wr_iters;        /* NGSPICE_LAT_MAX_WR (default 2) */
    int    sync_verify;         /* NGSPICE_LAT_SYNC_VERIFY (default 1) */
    double v_lat;               /* NGSPICE_LAT_VTOL (default max(5*vntol, 1e-5)) */
    double v_wake;              /* NGSPICE_LAT_VWAKE (default max(20*vntol, 5e-5)) */
    double i_lat;               /* NGSPICE_LAT_ITOL (default max(10*abstol, 1e-11)) */
    double max_win_dt;          /* NGSPICE_LAT_MAX_WIN (0.0 => auto) */
    double lookahead_ratio;     /* NGSPICE_LAT_LOOKAHEAD (default 1.0) */

    /* MT COMPFAST & DD latent-solve controls */
    int    compfast_mt;         /* NGSPICE_MR_COMPFAST_MT (1 when NGSPICE_LATENCY=1) */
    int    compfast_par_nz;     /* NGSPICE_MR_CF_PAR_NZ (default 32768) */
    int    dd_lat_solve;        /* NGSPICE_DD_LAT_SOLVE (1 when NGSPICE_LATENCY=1) */
    double dd_lat_rhs_tol;      /* NGSPICE_DD_LAT_RHS_TOL (default 1e-12) */
    double dd_lat_sep_tol;      /* NGSPICE_DD_LAT_SEP_TOL (default 1e-9) */
} LatConfig;

/* =========================================================================
 * 1. Partitioner Data Structures (lat_partition.c)
 * ========================================================================= */

typedef struct LatDevRef {
    LatDevKind   kind;          /* Device kind */
    int          dev_type;      /* ngspice DEVices[] type code */
    GENmodel    *model;         /* Owning GENmodel */
    GENinstance *inst;          /* Device GENinstance */
    int          flags;         /* LAT_DEV_FLAG_* bitmask */
} LatDevRef;

typedef struct LatPartition {
    int            id;              /* Partition index 0 .. n_parts - 1 */
    LatPartClass   pclass;          /* DIGITAL / MIXED / ANALOG / DRIVER */
    int            template_id;     /* Isomorphic template index 0 .. n_templates - 1 */
    uint64_t       struct_hash;     /* Canonical structural topology hash */

    /* Internal unknowns (1-based global RHS/node indices) */
    int            n_int;
    int           *int_nodes;       /* [n_int] slice into graph->int_node_pool */

    /* External Dirichlet port nodes (gates, rails, boundary coupling nodes) */
    int            n_ports;
    int           *port_nodes;      /* [n_ports] global 1-based node/eq numbers */
    int           *port_driver;     /* [n_ports] driving partition id, or -1 if rail/global */
    unsigned char *port_is_rail;    /* [n_ports] 1 if grounded DC rail, 0 if signal */

    /* Devices evaluated by this partition */
    int            n_devs;
    LatDevRef     *devs;            /* [n_devs] slice into graph->dev_pool */

    /* Device counts by kind */
    int            n_mos;
    int            n_cap;
    int            n_res;
    int            n_dio;
    int            n_vsrc;
    int            n_isrc;

    /* Graph & classification metadata */
    int            has_timevar_src; /* 1 if owns time-varying VSRC/ISRC */
    int            is_in_feedback;  /* 1 if member of a multi-node SCC cycle */
    int            scc_id;          /* Strongly connected component ID */
    int            topo_level;      /* Topological level across condensed SCC DAG */
} LatPartition;

typedef struct LatTemplate {
    int           id;               /* 0 .. n_templates - 1 */
    uint64_t      struct_hash;      /* Structural hash */
    int           n_int;            /* Internal equation count */
    int           n_ports;          /* Port count */
    int           n_devs;           /* Device count */
    int           ref_part_id;      /* First/representative partition ID */
    int           member_count;     /* Number of partitions sharing this template */

    /* Shared read-only CSC sparsity pattern & symbolic KLU (filled by lat_subsolver_init) */
    int           nz;
    int          *Ap;               /* [n_int + 1] CSC column pointers */
    int          *Ai;               /* [nz] CSC row indices */
#ifdef KLU
    klu_symbolic *klu_sym;          /* Read-only shared symbolic LU (OpenMP thread-safe) */
#else
    void         *klu_sym;
#endif
} LatTemplate;

typedef struct LatPartitionGraph {
    int            n_rhs;           /* Global RHS size (CKTmaxEqNum / KLUmatrixNrhs) */
    int            n_parts;         /* Total partitions */
    int            n_templates;     /* Unique isomorphic templates */
    int            n_rails;         /* Torn grounded DC power/ground rails */
    int            n_hubs;          /* Torn high-degree global hub nodes */
    int            n_unsupported;   /* Count of unsupported stateful device types */
    int            eligible;        /* 1 if eligible for full latency engine, 0 => fallback */
    char           ineligible_reason[128];

    /* Global node maps (1-based indexing: valid indices 0 .. n_rhs) */
    int           *node_to_part;    /* [n_rhs + 1] owning partition id, or -1 if rail/ground/hub */
    int           *node_to_local;   /* [n_rhs + 1] local index 0..n_int-1 in owning part, or -1 */
    unsigned char *is_rail;         /* [n_rhs + 1] 1 if grounded DC rail node or rail branch */
    unsigned char *is_hub;          /* [n_rhs + 1] 1 if torn high-degree hub node */
    unsigned char *is_timevar_node; /* [n_rhs + 1] 1 if driven by a time-varying VSRC/ISRC */

    /* Torn DC rail descriptors */
    int           *rail_nodes;      /* [n_rails] 1-based voltage node index */
    int           *rail_branches;   /* [n_rails] 1-based VSRC branch index (or -1) */
    double        *rail_dc_val;     /* [n_rails] nominal DC voltage */

    /* Partition & template tables */
    LatPartition  *parts;           /* [n_parts] */
    LatTemplate   *templates;       /* [n_templates] */

    /* Contiguous backing pools (freed in lat_graph_destroy) */
    int           *int_node_pool;
    int           *port_node_pool;
    int           *port_driver_pool;
    unsigned char *port_rail_pool;
    LatDevRef     *dev_pool;
    int            total_int_nodes;
    int            total_port_nodes;
    int            total_dev_refs;

    /* Partition-to-partition directed fanout CSR (driver -> driven) */
    int           *fanout_ptr;      /* [n_parts + 1] */
    int           *fanout_idx;      /* [fanout_nnz] */
    int            fanout_nnz;

    /* Partition-to-partition directed fanin CSR (driven -> drivers) */
    int           *fanin_ptr;       /* [n_parts + 1] */
    int           *fanin_idx;       /* [fanin_nnz] */
    int            fanin_nnz;

    /* Global node-to-port-consumer CSR (node u -> partitions with u as port) */
    int           *node_fanout_ptr; /* [n_rhs + 2] */
    int           *node_fanout_part;/* [node_fanout_nnz] */
    int            node_fanout_nnz;

    /* Classification summary */
    int            n_digital_parts;
    int            n_mixed_parts;
    int            n_analog_parts;
    int            n_driver_parts;
    int            max_part_n_int;
    double         build_time_s;
} LatPartitionGraph;

/* =========================================================================
 * 2. Partition-Local Subsolver Data Structures (lat_subsolver.c)
 * ========================================================================= */

typedef struct LatPartState {
    double        t_curr;                       /* Current committed local time */
    double        dt_curr;                      /* Last accepted local timestep */
    double        dt_next;                      /* LTE-recommended next local timestep */
    double        dt_old[LAT_LOCAL_STATES];     /* Recent accepted local timesteps */
    int           order;                        /* Local integration order (1=BE, 2=Trap/Gear2) */
    LatPartStatus status;                       /* LATENT / ACTIVE / COUPLED */
    int           quiet_streak;                 /* Consecutive quiet local steps */

    /* Internal node voltage vectors (size n_int) */
    double       *v_curr;                       /* Committed voltages at t_curr */
    double       *v_prev;                       /* Committed voltages at previous local step */
    double       *v_trial;                      /* Trial/working Newton vector */
    double       *v_wake_ref;                   /* Reference snapshot for fanout wake check */
    double       *v_win_start;                  /* Snapshot at macro-window start (rollback) */
    double        t_win_start;
    double        dt_win_start;
    int           order_win_start;

    /* Per-partition waveform ring buffer for downstream port interpolation */
    double        wave_t[LAT_WAVE_HIST_CAP];
    double       *wave_v;                       /* [LAT_WAVE_HIST_CAP * n_int] */
    int           wave_head;                    /* Slot index of most recent sample */
    int           wave_count;                   /* Valid sample count (0 .. LAT_WAVE_HIST_CAP) */

    /* Thread-isolated per-partition device state history (NEVER shares ckt->CKTstates!) */
    int           n_dev_states;                 /* Doubles per timepoint for partition devices */
    int          *dev_state_off;                /* [n_devs] starting offset per device in dev_state */
    double       *dev_state[LAT_LOCAL_STATES];  /* [0]=trial, [1]=t_curr, [2]=prev1, [3]=prev2 */
    double       *dev_state_win_start;          /* Rollback snapshot of dev_state[1] */
} LatPartState;

typedef struct LatPartSolver {
    int            part_id;
    int            n_int;
    int            n_ports;
    int            nz;
    int            owns_pattern;    /* 1 if Ap/Ai owned here, 0 if borrowed from template */
    int            use_dense;       /* 1 if using inline dense LU (n_int <= small_dense_thresh) */

    /* Local CSC matrix (n_int x n_int) */
    int           *Ap;              /* [n_int + 1] */
    int           *Ai;              /* [nz] */
    double        *Ax;              /* [nz] */
    double        *rhs;             /* [n_int] */
    double        *rhs_work;        /* [n_int] */

    /* Optional inline dense LU workspace (only when use_dense == 1) */
    double        *dense_A;         /* [n_int * n_int] */
    double        *dense_LU;        /* [n_int * n_int] */
    int           *dense_piv;       /* [n_int] */

    /* External port Dirichlet voltage scratch (filled per step, size n_ports) */
    double        *port_v;          /* [n_ports] */

    /* Optional precomputed stamp-offset table for fast O(1) device stamping */
    int           *stamp_map;
    int            stamp_map_len;

    /* Local LU & Chord reuse state */
    int            lu_valid;
    int            chord_count;
    double         lu_ag0;
    double         lu_gmin;

    /* Per-partition KLU handles (thread-private numeric & common, shared read-only sym) */
#ifdef KLU
    klu_symbolic  *klu_sym;         /* Borrowed from template (or owned if owns_pattern) */
    klu_numeric   *klu_num;         /* Owned per partition */
    klu_common     klu_com;         /* Thread-private per partition */
#else
    void          *klu_sym;
    void          *klu_num;
#endif
    int            owns_klu_sym;

    /* Dynamic local integration state */
    LatPartState   state;

    /* Thread-local per-partition telemetry (no atomics needed; reduced at stats time) */
    unsigned long long stat_steps_accepted;
    unsigned long long stat_steps_rejected;
    unsigned long long stat_newton_iters;
    unsigned long long stat_lu_factors;
    unsigned long long stat_lu_refactors;
    unsigned long long stat_chord_reuses;
    unsigned long long stat_wake_events;
    unsigned long long stat_latent_skips;
} LatPartSolver;

typedef struct LatSubsolverCtx {
    LatPartitionGraph *graph;           /* Borrowed reference */
    int                n_parts;
    LatPartSolver     *solvers;         /* [n_parts] */
    int                n_dense_parts;
    int                n_klu_parts;
    int                n_sym_shared;    /* Partitions reusing shared template klu_symbolic */
    double             init_time_s;
} LatSubsolverCtx;

typedef struct LatStepOut {
    LatStepResult status;
    double        dt_next;          /* LTE-recommended next local timestep */
    double        max_dv;           /* max |v_new - v_prev| over internal nodes */
    double        max_port_dv;      /* max |v_new - v_wake_ref| over internal nodes */
    double        max_res;          /* Final local KCL residual infinity-norm */
    int           newton_iters;     /* Local Newton iterations performed */
    int           is_quiet;         /* 1 if internal changes & currents are within latency tol */
} LatStepOut;

/* =========================================================================
 * 3. Event-Driven Multirate Scheduler Data Structures (lat_scheduler.c)
 * ========================================================================= */

typedef struct LatStats {
    unsigned long long macro_windows;
    unsigned long long macro_fallbacks;
    unsigned long long macro_sync_iters;
    unsigned long long part_steps_accepted;
    unsigned long long part_steps_rejected;
    unsigned long long part_steps_latent_skipped;
    unsigned long long wake_events;
    unsigned long long freeze_events;
    unsigned long long wr_iters_total;
    unsigned long long newton_iters_total;
    unsigned long long lu_factors_total;
    unsigned long long lu_refactors_total;
    unsigned long long chord_reuses_total;
    double             time_partition_s;
    double             time_subsolver_init_s;
    double             time_subsolve_s;
    double             time_sync_s;
    double             time_total_s;
} LatStats;

typedef struct LatEngine {
    LatConfig          cfg;
    LatPartitionGraph *graph;
    LatSubsolverCtx   *sub;
    LatStats           stats;

    uint64_t           ckt_uid;
    int                initialized;
    int                active;          /* 1 if graph->eligible && sub != NULL */
    double             t_sync;          /* Last globally synchronized simulation time */
    double             dt_sync_prev;    /* Last macro-window delta */
    unsigned long long window_epoch;

    /* Active wavefront / event min-heap scratch (sized n_parts) */
    int               *active_list;     /* [n_parts] */
    int               *next_active_list;/* [n_parts] */
    unsigned char     *in_queue;        /* [n_parts] */
    unsigned char     *woken_mark;      /* [n_parts] */
    double            *next_time;       /* [n_parts] next scheduled target time */
    int               *heap_pos;        /* [n_parts] binary min-heap position (-1 if absent) */
    int               *heap_part;       /* [n_parts] binary min-heap partition IDs */
    int                heap_size;

    /* Global synced node vectors at t_sync (sized n_rhs + 1) */
    double            *v_sync;          /* [n_rhs + 1] */
    double            *v_sync_prev;     /* [n_rhs + 1] */
    double            *t_node_last;     /* [n_rhs + 1] */
} LatEngine;

/* =========================================================================
 * 4. MT-Latency & KLU-DD Latent-Solve Hook Structures (klusmp.c / klu_dd.h)
 * ========================================================================= */

typedef struct LatDdSolveStats {
    unsigned long long dom_solve_total;
    unsigned long long dom_solve_skipped;
    unsigned long long fallback_exact;
} LatDdSolveStats;

/* =========================================================================
 * Public API Prototypes
 * ========================================================================= */

#if NGSPICE_OPT_LATENCY

/* Config helpers (lat_scheduler.c) */
void lat_config_init(LatConfig *cfg, const CKTcircuit *ckt);
int  lat_is_enabled(void);

/* Partitioner API (lat_partition.c) */
LatPartitionGraph *lat_graph_build(CKTcircuit *ckt, const LatConfig *cfg);
void lat_graph_destroy(LatPartitionGraph *g);
void lat_graph_print_summary(const LatPartitionGraph *g, FILE *fp);

/* Subsolver API (lat_subsolver.c) */
LatSubsolverCtx *lat_subsolver_init(CKTcircuit *ckt, LatPartitionGraph *g, const LatConfig *cfg);
void lat_subsolver_destroy(LatSubsolverCtx *ctx);
void lat_subsolver_sync_from_ckt(LatSubsolverCtx *ctx, const CKTcircuit *ckt, double t_sync);
void lat_subsolver_export_to_ckt(const LatSubsolverCtx *ctx, CKTcircuit *ckt, double t_target);
void lat_part_save_window_snapshot(LatPartSolver *ps);
void lat_part_rollback_window(LatPartSolver *ps);
void lat_part_commit_step(LatPartSolver *ps, double t_new, double dt_used, double dt_next);
void lat_part_interp_node(const LatPartSolver *ps, int local_idx, double t_query, double *v_out);
double lat_eval_src_at_time(const CKTcircuit *ckt, const LatDevRef *dref, double t_query);
LatStepResult lat_part_step(const CKTcircuit *ckt,
                            const LatConfig *cfg,
                            const LatPartitionGraph *g,
                            LatPartSolver *ps,
                            double t_target,
                            double dt,
                            const double *port_voltages,
                            LatStepOut *out);

/* Scheduler / Engine API (lat_scheduler.c) */
LatEngine *lat_engine_create(CKTcircuit *ckt);
void lat_engine_destroy(LatEngine *eng);
void lat_engine_sync_dcop(LatEngine *eng, CKTcircuit *ckt);
LatEngineStepStatus lat_engine_step(LatEngine *eng,
                                    CKTcircuit *ckt,
                                    double t_win_end,
                                    double *t_reached_out,
                                    double *dt_next_out);
void lat_engine_print_stats(const LatEngine *eng, FILE *fp);

/* MT COMPFAST & KLU-DD Latent-Solve Hooks (klusmp.c / klu_dd.h) */
#if defined(KLU) && NGSPICE_OPT_GENERAL
int  SMPkluSubSetMtConfig(SMPmatrix *Matrix, int mt_enable, int par_nz_thresh);
void SMPkluDdSetLatencyConfig(SMPmatrix *Matrix, int enable, double rhs_tol, double sep_tol);
int  SMPkluDdGetLatencyStats(SMPmatrix *Matrix, LatDdSolveStats *out);
#endif

#else /* !NGSPICE_OPT_LATENCY -- clean zero-overhead compile-out stubs */

static inline int lat_is_enabled(void) { return 0; }
static inline LatEngine *lat_engine_create(CKTcircuit *ckt) { (void)ckt; return NULL; }
static inline void lat_engine_destroy(LatEngine *eng) { (void)eng; }
static inline void lat_engine_sync_dcop(LatEngine *eng, CKTcircuit *ckt) { (void)eng; (void)ckt; }
static inline LatEngineStepStatus lat_engine_step(LatEngine *eng, CKTcircuit *ckt,
                                                  double t_win_end, double *t_reached_out,
                                                  double *dt_next_out)
{
    (void)eng; (void)ckt; (void)t_win_end; (void)t_reached_out; (void)dt_next_out;
    return LAT_ENG_FALLBACK;
}
static inline void lat_engine_print_stats(const LatEngine *eng, FILE *fp) { (void)eng; (void)fp; }

#endif /* NGSPICE_OPT_LATENCY */

#ifdef __cplusplus
}
#endif

#endif /* NGSPICE_LATENCY_ENGINE_H */
