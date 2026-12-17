/*
 * opt_runtime.h -- Centralized Runtime Optimization Config & Task Profiles
 *
 * Parses NGSPICE_* environment variables, CLI --opt-profile=<name>, and
 * .option opt_profile=<name> into a single ngspice_opt_cfg_t struct with
 * deterministic precedence:
 *   CLI / .option > explicit user env var > profile preset > built-in default
 *
 * Also reconciles legacy environment variable aliases across all unified
 * opt branches (BSIM4 FP32/SIMD/LUT, MR_PACK, affinity, DD/Parareal, CUDA).
 */
#ifndef NGSPICE_OPT_RUNTIME_H
#define NGSPICE_OPT_RUNTIME_H

#include <stdio.h>
#include "ngspice/opt_config.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    NGSPICE_PROF_DEFAULT = 0,
    NGSPICE_PROF_STRICT,        /* strict / std-ref */
    NGSPICE_PROF_STD_1T,        /* std-1t */
    NGSPICE_PROF_FAST_1T,       /* fast-1t / exp_fast */
    NGSPICE_PROF_PVT_BATCH,     /* pvt-batch */
    NGSPICE_PROF_MT_HYBRID,     /* mt-hybrid */
    NGSPICE_PROF_SLS_MC,        /* sls-mc */
    NGSPICE_PROF_SLS_MANYCORE,  /* sls-manycore / sls-dd */
    NGSPICE_PROF_SLS_GPU,       /* sls-gpu */
    NGSPICE_PROF_LATENCY,       /* latency / fastspice */
    NGSPICE_PROF_LATENCY_PERIODIC /* latency-periodic / periodic / per-lat */
} ngspice_opt_profile_id_t;

typedef struct {
    int                      initialized;
    ngspice_opt_profile_id_t profile_id;
    const char              *profile_name;

    /* Core accuracy / mode flags */
    int                      exp_fast;
    int                      bsim4_simd;
    int                      bsim4_fp32;
    int                      bsim4_lut;
    int                      block_bypass;
    int                      step0;
    int                      rail_clamp;

    /* Multirate / latency */
    int                      mr_latent;
    int                      mr_trunc;
    int                      mr_pack;
    int                      mr_defcap;
    int                      mr_compfast;
    int                      mr_compfast_mt;
    int                      latency;
    int                      lat_periodic;
    int                      per_envelope;
    int                      per_stats;
    int                      dd_lat_solve;

    /* Solvers (KLU, JIT, DD, Sparse) */
    int                      sparse_flat;
    int                      klu_par;
    int                      klu_jit;
    int                      klu_fp32;
    int                      klu_linfirst;
    int                      klu_inc;
    int                      klu_ir;
    int                      klu_strict_div;
    int                      chord;
    int                      dd_mode;          /* 0=off, 1=on, -1=auto */
    const char              *dd_method;

    /* Frontend / Analysis / Parallel Engines */
    int                      circ_stash;
    int                      probe_fast;
    int                      pvt_par;
    int                      parareal_mode;    /* 0=off, 1=on, -1=auto */
    int                      fast_ac;
    int                      lti_tran;
    int                      mna_compiler;
    int                      msd_liberty;

    /* Topology / Affinity / Accelerators */
    const char              *affinity_mode;    /* "auto"|"off"|"ccd"|"heal"|"qos" */
    int                      apple_sme2_klu;
    int                      apple_metal_klu;
    int                      apple_metal_lu;
    int                      cuda_klu;
    const char              *cuda_mode;        /* "fp32"|"ozaki"|"fp64" */
} ngspice_opt_cfg_t;

/* Reconcile legacy env aliases & initialize runtime config from NGSPICE_OPT_PROFILE / env. */
void ngspice_opt_init_from_env(void);

/* Apply one of the 10 named user-facing profiles (returns 0 on success, -1 on unknown name). */
int ngspice_opt_apply_profile(const char *name);

/* Return immutable pointer to active runtime configuration (auto-initializes if needed). */
const ngspice_opt_cfg_t *ngspice_opt_get_cfg(void);

/* Return canonical name string for a profile ID. */
const char *ngspice_opt_profile_name(ngspice_opt_profile_id_t id);

/* Print the 10 supported task profiles and their aliases/descriptions. */
void ngspice_opt_print_profiles(FILE *fp);

/* Print compiled Layer 1/2/3 configuration + live OptPlatformTopology summary. */
void ngspice_opt_print_build_info(FILE *fp);

#ifdef __cplusplus
}
#endif

#endif /* NGSPICE_OPT_RUNTIME_H */
