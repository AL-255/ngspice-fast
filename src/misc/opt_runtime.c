/*
 * opt_runtime.c -- Centralized Runtime Optimization Registry & Task Profiles
 */
#include "ngspice/ngspice.h"
#include "ngspice/opt_config.h"
#include "ngspice/opt_runtime.h"
#include "ngspice/opt_topology.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static ngspice_opt_cfg_t g_ngspice_opt_cfg;
static int g_ngspice_opt_env_reconciled = 0;

/* Portable setenv wrapper: overwrite=0 preserves explicit user env vars. */
static void
ng_setenv_ex(const char *key, const char *val, int overwrite)
{
    if (!key || !val)
        return;
    if (!overwrite && getenv(key) != NULL)
        return;
#ifdef _WIN32
    _putenv_s(key, val);
#else
    setenv(key, val, overwrite ? 1 : 0);
#endif
}

static void
ng_setenv_default(const char *key, const char *val)
{
    ng_setenv_ex(key, val, 0);
}

static int
ng_env_is_true(const char *key)
{
    const char *v = getenv(key);
    if (!v || !*v)
        return 0;
    if (strcmp(v, "0") == 0 || strcasecmp(v, "no") == 0 ||
        strcasecmp(v, "false") == 0 || strcasecmp(v, "off") == 0)
        return 0;
    return 1;
}

static int
ng_env_is_false(const char *key)
{
    const char *v = getenv(key);
    if (!v || !*v)
        return 0;
    return (strcmp(v, "0") == 0 || strcasecmp(v, "no") == 0 ||
            strcasecmp(v, "false") == 0 || strcasecmp(v, "off") == 0);
}

/*
 * Reconcile all 7 legacy env-var naming/polarity conflicts across branches
 * (OPT_BRANCH_UNIFICATION_SURVEY.md Section 4.3) so every subsystem sees
 * consistent canonical + legacy variables.
 */
static void
ng_reconcile_legacy_env(void)
{
    if (g_ngspice_opt_env_reconciled)
        return;
    g_ngspice_opt_env_reconciled = 1;

    /* 1. BSIM4 FP32: NGSPICE_BSIM4_FP32 <-> NGSPICE_NO_BSIM4_FP32 / NGSPICE_NO_FP32_BSIM4 */
    if (ng_env_is_true("NGSPICE_NO_BSIM4_FP32") ||
        ng_env_is_true("NGSPICE_NO_FP32_BSIM4") ||
        ng_env_is_false("NGSPICE_BSIM4_FP32")) {
        ng_setenv_ex("NGSPICE_NO_BSIM4_FP32", "1", 1);
        ng_setenv_ex("NGSPICE_NO_FP32_BSIM4", "1", 1);
        ng_setenv_default("NGSPICE_BSIM4_FP32", "0");
    }

    /* 2. BSIM4 SIMD: NGSPICE_BSIM4_SIMD <-> NGSPICE_NO_{SIMD,AVX512,NEON} */
    if (ng_env_is_true("NGSPICE_NO_SIMD") ||
        ng_env_is_true("NGSPICE_NO_AVX512") ||
        ng_env_is_true("NGSPICE_NO_NEON") ||
        ng_env_is_false("NGSPICE_BSIM4_SIMD")) {
        ng_setenv_ex("NGSPICE_NO_SIMD", "1", 1);
        ng_setenv_ex("NGSPICE_NO_AVX512", "1", 1);
        ng_setenv_ex("NGSPICE_NO_NEON", "1", 1);
        ng_setenv_default("NGSPICE_BSIM4_SIMD", "0");
    }

    /* 3. MR_PACK polarity: NGSPICE_MR_PACK=0 <-> NGSPICE_NO_MR_PACK=1 */
    if (ng_env_is_true("NGSPICE_NO_MR_PACK") || ng_env_is_false("NGSPICE_MR_PACK")) {
        ng_setenv_ex("NGSPICE_NO_MR_PACK", "1", 1);
        ng_setenv_ex("NGSPICE_MR_PACK", "0", 1);
    }

    /* 4. BSIM4 LUT: NGSPICE_BSIM4_LUT=0 <-> NGSPICE_NO_BSIM4_LUT=1 */
    if (ng_env_is_true("NGSPICE_NO_BSIM4_LUT") || ng_env_is_false("NGSPICE_BSIM4_LUT")) {
        ng_setenv_ex("NGSPICE_NO_BSIM4_LUT", "1", 1);
        ng_setenv_default("NGSPICE_BSIM4_LUT", "0");
    }

    /* 5. Affinity opt-outs: NGSPICE_AFFINITY_MODE <-> NGSPICE_NO_{CCD_REBIND,ARM64_REBIND,APPLE_QOS} */
    {
        const char *am = getenv("NGSPICE_AFFINITY_MODE");
        if (am && (strcasecmp(am, "off") == 0 || strcmp(am, "0") == 0)) {
            ng_setenv_ex("NGSPICE_NO_CCD_REBIND", "1", 1);
            ng_setenv_ex("NGSPICE_NO_ARM64_REBIND", "1", 1);
            ng_setenv_ex("NGSPICE_NO_APPLE_QOS", "1", 1);
        }
    }

    /* 6. Dual positive/negative pairs (fail-safe: explicit NO_* or =0 disables) */
    if (ng_env_is_true("NGSPICE_NO_DD") || ng_env_is_false("NGSPICE_DD")) {
        ng_setenv_ex("NGSPICE_NO_DD", "1", 1);
        ng_setenv_ex("NGSPICE_DD", "0", 1);
    }
    if (ng_env_is_true("NGSPICE_NO_PARAREAL") || ng_env_is_false("NGSPICE_PARAREAL")) {
        ng_setenv_ex("NGSPICE_NO_PARAREAL", "1", 1);
        ng_setenv_ex("NGSPICE_PARAREAL", "0", 1);
    }
    if (ng_env_is_true("NGSPICE_NO_MR_LATENT") || ng_env_is_false("NGSPICE_MR_LATENT")) {
        ng_setenv_ex("NGSPICE_NO_MR_LATENT", "1", 1);
        ng_setenv_ex("NGSPICE_MR_LATENT", "0", 1);
    }
    if (ng_env_is_true("NGSPICE_NO_MR_TRUNC") || ng_env_is_false("NGSPICE_MR_TRUNC")) {
        ng_setenv_ex("NGSPICE_NO_MR_TRUNC", "1", 1);
        ng_setenv_ex("NGSPICE_MR_TRUNC", "0", 1);
    }
    if (ng_env_is_true("NGSPICE_NO_MR_DEFCAP") || ng_env_is_false("NGSPICE_MR_DEFCAP")) {
        ng_setenv_ex("NGSPICE_NO_MR_DEFCAP", "1", 1);
        ng_setenv_ex("NGSPICE_MR_DEFCAP", "0", 1);
    }
    if (ng_env_is_true("NGSPICE_NO_MR_COMPFAST") || ng_env_is_false("NGSPICE_MR_COMPFAST")) {
        ng_setenv_ex("NGSPICE_NO_MR_COMPFAST", "1", 1);
        ng_setenv_ex("NGSPICE_MR_COMPFAST", "0", 1);
    }
    if (ng_env_is_true("NGSPICE_NO_LATENCY") || ng_env_is_false("NGSPICE_LATENCY")) {
        ng_setenv_ex("NGSPICE_NO_LATENCY", "1", 1);
        ng_setenv_ex("NGSPICE_LATENCY", "0", 1);
    }
    if (ng_env_is_true("NGSPICE_NO_LAT_PERIODIC") || ng_env_is_false("NGSPICE_LAT_PERIODIC")) {
        ng_setenv_ex("NGSPICE_NO_LAT_PERIODIC", "1", 1);
        ng_setenv_ex("NGSPICE_LAT_PERIODIC", "0", 1);
    }
    if (ng_env_is_true("NGSPICE_NO_PER_ENVELOPE") || ng_env_is_false("NGSPICE_PER_ENVELOPE")) {
        ng_setenv_ex("NGSPICE_NO_PER_ENVELOPE", "1", 1);
        ng_setenv_ex("NGSPICE_PER_ENVELOPE", "0", 1);
    }
    if (ng_env_is_true("NGSPICE_NO_MR_COMPFAST_MT") || ng_env_is_false("NGSPICE_MR_COMPFAST_MT")) {
        ng_setenv_ex("NGSPICE_NO_MR_COMPFAST_MT", "1", 1);
        ng_setenv_ex("NGSPICE_MR_COMPFAST_MT", "0", 1);
    }
    if (ng_env_is_true("NGSPICE_NO_DD_LAT_SOLVE") || ng_env_is_false("NGSPICE_DD_LAT_SOLVE")) {
        ng_setenv_ex("NGSPICE_NO_DD_LAT_SOLVE", "1", 1);
        ng_setenv_ex("NGSPICE_DD_LAT_SOLVE", "0", 1);
    }

    /* 7. CUDA mode: NGSPICE_CUDA_FP64_NATIVE=1 <-> NGSPICE_CUDA_MODE=fp64 */
    if (ng_env_is_true("NGSPICE_CUDA_FP64_NATIVE")) {
        ng_setenv_ex("NGSPICE_CUDA_MODE", "fp64", 1);
    } else {
        const char *cm = getenv("NGSPICE_CUDA_MODE");
        if (cm && (strcasecmp(cm, "fp64") == 0 || strcasecmp(cm, "native") == 0)) {
            ng_setenv_default("NGSPICE_CUDA_FP64_NATIVE", "1");
        }
    }

    /* 8. Strict IEEE division alias: NGSPICE_STRICT_IEEE_DIV <-> NGSPICE_KLU_STRICT_DIV */
    if (ng_env_is_true("NGSPICE_STRICT_IEEE_DIV") || ng_env_is_true("NGSPICE_KLU_STRICT_DIV")) {
        ng_setenv_ex("NGSPICE_STRICT_IEEE_DIV", "1", 1);
        ng_setenv_ex("NGSPICE_KLU_STRICT_DIV", "1", 1);
    }
}

/* Refresh struct snapshot from current effective environment + compile-time capabilities. */
static void
ng_refresh_cfg_snapshot(ngspice_opt_profile_id_t prof_id)
{
    ngspice_opt_cfg_t *c = &g_ngspice_opt_cfg;
    const char *v;

    c->initialized   = 1;
    c->profile_id    = prof_id;
    c->profile_name  = ngspice_opt_profile_name(prof_id);

    c->exp_fast      = NGSPICE_OPT_EXP_FAST && ng_env_is_true("NGSPICE_EXP_FAST");
    c->bsim4_simd    = NGSPICE_OPT_BSIM4_SIMD && !ng_env_is_true("NGSPICE_NO_SIMD") &&
                       !ng_env_is_true("NGSPICE_NO_AVX512") && !ng_env_is_true("NGSPICE_NO_NEON");
    c->bsim4_fp32    = NGSPICE_OPT_BSIM4_FP32 && c->exp_fast &&
                       !ng_env_is_true("NGSPICE_NO_BSIM4_FP32") && !ng_env_is_true("NGSPICE_NO_FP32_BSIM4");
    c->bsim4_lut     = NGSPICE_OPT_BSIM4_LUT && c->exp_fast && !ng_env_is_true("NGSPICE_NO_BSIM4_LUT");
    c->block_bypass  = NGSPICE_OPT_GENERAL && !ng_env_is_true("NGSPICE_NO_BLOCK_BYPASS");
    c->step0         = NGSPICE_OPT_BSIM4_MRLATENT && !ng_env_is_true("NGSPICE_NO_STEP0");
    c->rail_clamp    = NGSPICE_OPT_EXP_FAST && c->exp_fast && !ng_env_is_true("NGSPICE_NO_RAIL_CLAMP");

    c->mr_latent     = NGSPICE_OPT_BSIM4_MRLATENT && !ng_env_is_true("NGSPICE_NO_MR_LATENT");
    c->mr_trunc      = NGSPICE_OPT_FAST_TRAN && !ng_env_is_true("NGSPICE_NO_MR_TRUNC");
    c->mr_pack       = NGSPICE_OPT_BSIM4_MRLATENT && !ng_env_is_true("NGSPICE_NO_MR_PACK");
    c->mr_defcap     = NGSPICE_OPT_FAST_DEVICES && !ng_env_is_true("NGSPICE_NO_MR_DEFCAP");
    c->mr_compfast   = NGSPICE_OPT_EXP_FAST && c->exp_fast && !ng_env_is_true("NGSPICE_NO_MR_COMPFAST");
    c->latency       = NGSPICE_OPT_LATENCY && ng_env_is_true("NGSPICE_LATENCY") &&
                       !ng_env_is_true("NGSPICE_NO_LATENCY");
    c->lat_periodic  = NGSPICE_OPT_LATENCY_PERIODIC && ng_env_is_true("NGSPICE_LAT_PERIODIC") &&
                       !ng_env_is_true("NGSPICE_NO_LAT_PERIODIC");
    c->per_envelope  = NGSPICE_OPT_LATENCY_PERIODIC && ng_env_is_true("NGSPICE_PER_ENVELOPE") &&
                       !ng_env_is_true("NGSPICE_NO_PER_ENVELOPE");
    c->per_stats     = NGSPICE_OPT_LATENCY_PERIODIC && ng_env_is_true("NGSPICE_PER_STATS");
    c->mr_compfast_mt = NGSPICE_OPT_LATENCY && !ng_env_is_true("NGSPICE_NO_MR_COMPFAST") &&
                        !ng_env_is_true("NGSPICE_NO_MR_COMPFAST_MT") &&
                        (ng_env_is_true("NGSPICE_MR_COMPFAST_MT") || c->latency || c->lat_periodic);
    c->dd_lat_solve  = NGSPICE_OPT_KLU_DD && !ng_env_is_true("NGSPICE_NO_DD") &&
                       !ng_env_is_true("NGSPICE_NO_DD_LAT_SOLVE") &&
                       (ng_env_is_true("NGSPICE_DD_LAT_SOLVE") || c->latency || c->lat_periodic);

    c->sparse_flat   = NGSPICE_OPT_SPARSE_FLAT && !ng_env_is_true("NGSPICE_NO_SPARSE_FLAT");
    c->klu_par       = NGSPICE_OPT_KLU_PAR && !ng_env_is_true("NGSPICE_NO_PAR_KLU");
    c->klu_jit       = NGSPICE_OPT_KLU_JIT && !ng_env_is_true("NGSPICE_NO_KLU_JIT");
    c->klu_fp32      = NGSPICE_OPT_KLU_JIT && (ng_env_is_true("NGSPICE_KLU_FP32") || c->exp_fast);
    c->klu_linfirst  = NGSPICE_OPT_KLU_JIT && !ng_env_is_true("NGSPICE_NO_KLU_LINFIRST");
    c->klu_inc       = NGSPICE_OPT_KLU_PAR && !ng_env_is_true("NGSPICE_NO_KLU_INC");
    c->klu_ir        = NGSPICE_OPT_KLU_PAR && !ng_env_is_true("NGSPICE_NO_KLU_IR");
    c->klu_strict_div = ng_env_is_true("NGSPICE_STRICT_IEEE_DIV") ||
                        ng_env_is_true("NGSPICE_KLU_STRICT_DIV");
    c->chord         = NGSPICE_OPT_FAST_TRAN && !ng_env_is_true("NGSPICE_NO_CHORD");

    if (!NGSPICE_OPT_KLU_DD || ng_env_is_true("NGSPICE_NO_DD"))
        c->dd_mode = 0;
    else if (ng_env_is_true("NGSPICE_DD"))
        c->dd_mode = 1;
    else
        c->dd_mode = -1;
    v = getenv("NGSPICE_DD_METHOD");
    c->dd_method = (v && *v) ? v : "hub_ccc_v9";

    c->circ_stash    = NGSPICE_OPT_PVT_VM && !ng_env_is_true("NGSPICE_NO_CIRC_STASH");
    c->probe_fast    = NGSPICE_OPT_PVT_VM && !ng_env_is_true("NGSPICE_NO_PROBE_FAST");
    c->pvt_par       = NGSPICE_OPT_PAR_FOREACH && !ng_env_is_true("NGSPICE_NO_PVT_PAR");

    if (!NGSPICE_OPT_PARAREAL || ng_env_is_true("NGSPICE_NO_PARAREAL"))
        c->parareal_mode = 0;
    else if (ng_env_is_true("NGSPICE_PARAREAL"))
        c->parareal_mode = 1;
    else
        c->parareal_mode = -1;

    c->fast_ac       = NGSPICE_OPT_AC_BATCH && !ng_env_is_true("NGSPICE_NO_FAST_AC");
    c->lti_tran      = NGSPICE_OPT_FAST_TRAN && !ng_env_is_true("NGSPICE_NO_LTI_TRAN");
    c->mna_compiler  = NGSPICE_OPT_MNA_COMPILER && c->exp_fast;
    c->msd_liberty   = NGSPICE_OPT_MSD_LIBERTY && c->exp_fast && !ng_env_is_true("NGSPICE_NO_MSD");

    v = getenv("NGSPICE_AFFINITY_MODE");
    c->affinity_mode = (v && *v) ? v : (NGSPICE_OPT_TOPOLOGY_AFFINITY ? "auto" : "off");

    c->apple_sme2_klu  = (NGSPICE_OPT_KLU_DENSE_TAIL && ACCEL_HAS_SME2) &&
                         !ng_env_is_true("NGSPICE_NO_APPLE_SME2_KLU");
    c->apple_metal_klu = (NGSPICE_OPT_KLU_GPU_OFFLOAD && ACCEL_HAS_METAL4) &&
                         !ng_env_is_true("NGSPICE_NO_APPLE_METAL_KLU");
    c->apple_metal_lu  = c->apple_metal_klu && !ng_env_is_true("NGSPICE_NO_APPLE_METAL_LU");
    c->cuda_klu        = (NGSPICE_OPT_KLU_GPU_OFFLOAD && ACCEL_HAS_CUDA) &&
                         !ng_env_is_true("NGSPICE_NO_CUDA_KLU");
    v = getenv("NGSPICE_CUDA_MODE");
    c->cuda_mode = (v && *v) ? v : "fp32";
}

const char *
ngspice_opt_profile_name(ngspice_opt_profile_id_t id)
{
    switch (id) {
    case NGSPICE_PROF_STRICT:       return "strict";
    case NGSPICE_PROF_STD_1T:       return "std-1t";
    case NGSPICE_PROF_FAST_1T:      return "fast-1t";
    case NGSPICE_PROF_PVT_BATCH:    return "pvt-batch";
    case NGSPICE_PROF_MT_HYBRID:    return "mt-hybrid";
    case NGSPICE_PROF_SLS_MC:       return "sls-mc";
    case NGSPICE_PROF_SLS_MANYCORE: return "sls-manycore";
    case NGSPICE_PROF_SLS_GPU:      return "sls-gpu";
    case NGSPICE_PROF_LATENCY:          return "latency";
    case NGSPICE_PROF_LATENCY_PERIODIC: return "latency-periodic";
    case NGSPICE_PROF_DEFAULT:
    default:                        return "default";
    }
}

static ngspice_opt_profile_id_t
ng_parse_profile_name(const char *name)
{
    if (!name || !*name)
        return NGSPICE_PROF_DEFAULT;
    if (strcasecmp(name, "strict") == 0 || strcasecmp(name, "std-ref") == 0 ||
        strcasecmp(name, "std_ref") == 0)
        return NGSPICE_PROF_STRICT;
    if (strcasecmp(name, "std-1t") == 0 || strcasecmp(name, "std_1t") == 0)
        return NGSPICE_PROF_STD_1T;
    if (strcasecmp(name, "fast-1t") == 0 || strcasecmp(name, "fast_1t") == 0 ||
        strcasecmp(name, "exp_fast") == 0 || strcasecmp(name, "exp-fast") == 0)
        return NGSPICE_PROF_FAST_1T;
    if (strcasecmp(name, "pvt-batch") == 0 || strcasecmp(name, "pvt_batch") == 0)
        return NGSPICE_PROF_PVT_BATCH;
    if (strcasecmp(name, "mt-hybrid") == 0 || strcasecmp(name, "mt_hybrid") == 0)
        return NGSPICE_PROF_MT_HYBRID;
    if (strcasecmp(name, "sls-mc") == 0 || strcasecmp(name, "sls_mc") == 0)
        return NGSPICE_PROF_SLS_MC;
    if (strcasecmp(name, "sls-manycore") == 0 || strcasecmp(name, "sls_manycore") == 0 ||
        strcasecmp(name, "sls-dd") == 0 || strcasecmp(name, "sls_dd") == 0)
        return NGSPICE_PROF_SLS_MANYCORE;
    if (strcasecmp(name, "sls-gpu") == 0 || strcasecmp(name, "sls_gpu") == 0)
        return NGSPICE_PROF_SLS_GPU;
    if (strcasecmp(name, "latency") == 0 || strcasecmp(name, "fastspice") == 0 ||
        strcasecmp(name, "fast-spice") == 0 || strcasecmp(name, "fast_spice") == 0)
        return NGSPICE_PROF_LATENCY;
    if (strcasecmp(name, "latency-periodic") == 0 || strcasecmp(name, "latency_periodic") == 0 ||
        strcasecmp(name, "periodic") == 0 || strcasecmp(name, "per-lat") == 0 ||
        strcasecmp(name, "per_lat") == 0)
        return NGSPICE_PROF_LATENCY_PERIODIC;
    if (strcasecmp(name, "default") == 0 || strcasecmp(name, "auto") == 0)
        return NGSPICE_PROF_DEFAULT;
    return (ngspice_opt_profile_id_t)-1;
}

static void
ng_apply_std_1t_defaults(void)
{
    ng_setenv_default("NGSPICE_EXP_FAST", "0");
    ng_setenv_default("NGSPICE_KLU_FP32", "0");
    ng_setenv_default("NGSPICE_NO_DD", "1");
    ng_setenv_default("NGSPICE_NO_PARAREAL", "1");
    ng_setenv_default("NGSPICE_NO_BSIM4_FP32", "1");
    ng_setenv_default("NGSPICE_NO_FP32_BSIM4", "1");
    ng_setenv_default("NGSPICE_NO_BSIM4_LUT", "1");
    ng_setenv_default("NGSPICE_MR_LATENT", "1");
    ng_setenv_default("NGSPICE_MR_TRUNC", "1");
}

static void
ng_apply_sls_mc_defaults(void)
{
    ng_setenv_default("NGSPICE_EXP_FAST", "0");
    ng_setenv_default("NGSPICE_NO_DD", "1");
    ng_setenv_default("NGSPICE_NO_PARAREAL", "1");
    ng_setenv_default("NGSPICE_KLU_INC_REL", "1.5e-3");
}

int
ngspice_opt_apply_profile(const char *name)
{
    ngspice_opt_profile_id_t id;

    ng_reconcile_legacy_env();

    id = ng_parse_profile_name(name);
    if ((int)id < 0) {
        fprintf(stderr,
                "[ngspice-opt] Unknown profile '%s' (run --list-opt-profiles to see valid profiles)\n",
                name ? name : "");
        return -1;
    }

    switch (id) {
    case NGSPICE_PROF_DEFAULT:
        break;

    case NGSPICE_PROF_STRICT:
        ng_setenv_default("NGSPICE_EXP_FAST", "0");
        ng_setenv_default("NGSPICE_NO_KLU_JIT", "1");
        ng_setenv_default("NGSPICE_KLU_FP32", "0");
        ng_setenv_default("NGSPICE_NO_KLU_INC", "1");
        ng_setenv_default("NGSPICE_NO_CHORD", "1");
        ng_setenv_default("NGSPICE_NO_DD", "1");
        ng_setenv_default("NGSPICE_NO_PARAREAL", "1");
        ng_setenv_default("NGSPICE_NO_MR_LATENT", "1");
        ng_setenv_default("NGSPICE_NO_MR_COMPFAST", "1");
        ng_setenv_default("NGSPICE_LATENCY", "0");
        ng_setenv_default("NGSPICE_NO_LATENCY", "1");
        ng_setenv_default("NGSPICE_LAT_PERIODIC", "0");
        ng_setenv_default("NGSPICE_NO_LAT_PERIODIC", "1");
        ng_setenv_default("NGSPICE_PER_ENVELOPE", "0");
        ng_setenv_default("NGSPICE_NO_PER_ENVELOPE", "1");
        ng_setenv_default("NGSPICE_MR_COMPFAST_MT", "0");
        ng_setenv_default("NGSPICE_NO_MR_COMPFAST_MT", "1");
        ng_setenv_default("NGSPICE_DD_LAT_SOLVE", "0");
        ng_setenv_default("NGSPICE_NO_DD_LAT_SOLVE", "1");
        ng_setenv_default("NGSPICE_NO_BSIM4_FP32", "1");
        ng_setenv_default("NGSPICE_NO_FP32_BSIM4", "1");
        ng_setenv_default("NGSPICE_NO_BSIM4_LUT", "1");
        ng_setenv_default("NGSPICE_STRICT_IEEE_DIV", "1");
        ng_setenv_default("NGSPICE_KLU_STRICT_DIV", "1");
        break;

    case NGSPICE_PROF_STD_1T:
        ng_apply_std_1t_defaults();
        break;

    case NGSPICE_PROF_FAST_1T:
#if !NGSPICE_OPT_EXP_FAST
        fprintf(stderr,
                "[ngspice-opt] profile 'fast-1t' requested but NGSPICE_OPT_EXP_FAST=0; degrading to std-1t\n");
        id = NGSPICE_PROF_STD_1T;
        ng_apply_std_1t_defaults();
#else
        ng_setenv_default("NGSPICE_EXP_FAST", "1");
        ng_setenv_default("NGSPICE_KLU_FP32", "1");
        ng_setenv_default("NGSPICE_NO_DD", "1");
        ng_setenv_default("NGSPICE_NO_PARAREAL", "1");
#  if !NGSPICE_OPT_MSD_LIBERTY
        fprintf(stderr,
                "[ngspice-opt] profile 'fast-1t': NGSPICE_OPT_MSD_LIBERTY=0 (XSPICE disabled); skipping digital partitioner\n");
        ng_setenv_default("NGSPICE_NO_MSD", "1");
#  endif
#endif
        break;

    case NGSPICE_PROF_PVT_BATCH:
        if (!ng_env_is_true("NGSPICE_EXP_FAST"))
            ng_apply_std_1t_defaults();
        ng_setenv_default("NGSPICE_NO_DD", "1");
        ng_setenv_default("NGSPICE_NO_PARAREAL", "1");
#if !NGSPICE_OPT_PVT_VM
        fprintf(stderr,
                "[ngspice-opt] profile 'pvt-batch': NGSPICE_OPT_PVT_VM=0; circuit stash disabled\n");
#endif
#if !NGSPICE_OPT_PAR_FOREACH
        fprintf(stderr,
                "[ngspice-opt] profile 'pvt-batch': NGSPICE_OPT_PAR_FOREACH=0; foreach will run sequentially\n");
#endif
        break;

    case NGSPICE_PROF_MT_HYBRID:
        ng_setenv_default("NGSPICE_EXP_FAST", "0");
        ng_setenv_default("NGSPICE_NO_DD", "1");
        break;

    case NGSPICE_PROF_SLS_MC:
        ng_apply_sls_mc_defaults();
        break;

    case NGSPICE_PROF_SLS_MANYCORE:
#if !NGSPICE_OPT_KLU_DD
        fprintf(stderr,
                "[ngspice-opt] profile 'sls-manycore' requested but NGSPICE_OPT_KLU_DD=0; degrading to sls-mc\n");
        id = NGSPICE_PROF_SLS_MC;
        ng_apply_sls_mc_defaults();
#else
        ng_setenv_default("NGSPICE_EXP_FAST", "0");
        ng_setenv_default("NGSPICE_DD", "1");
        ng_setenv_default("NGSPICE_DD_METHOD", "hub_ccc_v9");
        ng_setenv_default("NGSPICE_NO_PARAREAL", "1");
        ng_setenv_default("NGSPICE_KLU_INC_REL", "1.5e-3");
#endif
        break;

    case NGSPICE_PROF_SLS_GPU:
        ng_apply_sls_mc_defaults();
#if NGSPICE_OPT_KLU_GPU_OFFLOAD && ACCEL_HAS_CUDA
        ng_setenv_default("NGSPICE_CUDA_MODE", "tf32");
        ng_setenv_default("NGSPICE_CUDA_TAIL_DENS", "20");
#elif NGSPICE_OPT_KLU_GPU_OFFLOAD && ACCEL_HAS_METAL4
        /* Metal 4 Ozaki-II FP64 + SME2 active by default unless disabled via env */
#elif NGSPICE_OPT_KLU_DENSE_TAIL && ACCEL_HAS_SME2
        fprintf(stderr,
                "[ngspice-opt] profile 'sls-gpu': GPU offload compiled out; falling back to CPU SME2 dense-tail\n");
#else
        fprintf(stderr,
                "[ngspice-opt] profile 'sls-gpu' requested but no GPU accelerator (CUDA/Metal4) compiled in; degrading to sls-mc\n");
#endif
        break;

    case NGSPICE_PROF_LATENCY:
#if !NGSPICE_OPT_LATENCY
        fprintf(stderr,
                "[ngspice-opt] profile 'latency' requested but NGSPICE_OPT_LATENCY=0; degrading to std-1t\n");
        id = NGSPICE_PROF_STD_1T;
        ng_apply_std_1t_defaults();
#else
        ng_setenv_default("NGSPICE_LATENCY", "1");
        ng_setenv_default("NGSPICE_MR_LATENT", "1");
        ng_setenv_default("NGSPICE_MR_TRUNC", "1");
        ng_setenv_default("NGSPICE_MR_COMPFAST", "1");
        ng_setenv_default("NGSPICE_MR_COMPFAST_MT", "1");
        ng_setenv_default("NGSPICE_DD_LAT_SOLVE", "1");
        ng_setenv_default("NGSPICE_NO_PARAREAL", "1");
#endif
        break;

    case NGSPICE_PROF_LATENCY_PERIODIC:
#if !NGSPICE_OPT_LATENCY_PERIODIC
        fprintf(stderr,
                "[ngspice-opt] profile 'latency-periodic' requested but NGSPICE_OPT_LATENCY_PERIODIC=0; degrading to std-1t\n");
        id = NGSPICE_PROF_STD_1T;
        ng_apply_std_1t_defaults();
#else
        ng_setenv_default("NGSPICE_LAT_PERIODIC", "1");
        ng_setenv_default("NGSPICE_PER_ENVELOPE", "1");
        ng_setenv_default("NGSPICE_MR_LATENT", "1");
        ng_setenv_default("NGSPICE_MR_TRUNC", "1");
        ng_setenv_default("NGSPICE_MR_COMPFAST", "1");
        ng_setenv_default("NGSPICE_MR_COMPFAST_MT", "1");
        ng_setenv_default("NGSPICE_DD_LAT_SOLVE", "1");
        ng_setenv_default("NGSPICE_NO_PARAREAL", "1");
#endif
        break;
    }

    ng_refresh_cfg_snapshot(id);
    return 0;
}

void
ngspice_opt_init_from_env(void)
{
    if (g_ngspice_opt_cfg.initialized)
        return;

    ng_reconcile_legacy_env();
    {
        const char *env_prof = getenv("NGSPICE_OPT_PROFILE");
        if (env_prof && *env_prof) {
            if (ngspice_opt_apply_profile(env_prof) == 0)
                return;
        }
    }
    ng_refresh_cfg_snapshot(NGSPICE_PROF_DEFAULT);
}

const ngspice_opt_cfg_t *
ngspice_opt_get_cfg(void)
{
    if (!g_ngspice_opt_cfg.initialized)
        ngspice_opt_init_from_env();
    return &g_ngspice_opt_cfg;
}

void
ngspice_opt_print_profiles(FILE *fp)
{
    if (!fp)
        fp = stdout;
    fprintf(fp,
            "Available --opt-profile / .option opt_profile / NGSPICE_OPT_PROFILE presets:\n"
            "  strict       (alias: std-ref)   Golden-exact IEEE-754 reference; zero heuristics\n"
            "  std-1t                          Standard-accuracy 1T (SIMD FP64 + KLU JIT + strict Chord)\n"
            "  fast-1t      (alias: exp_fast)  Fast 1T mixed-signal (exp_fast + MNA/MSD + LUT/FP32 + KLU FP32-IR)\n"
            "  pvt-batch                       Multi-corner PVT sweeps (PVT-VM stash + fork-parallel foreach)\n"
            "  mt-hybrid                       Hybrid 4-20c workstations (big.LITTLE guided + 1-LLC SpTRSV clamp + QoS)\n"
            "  sls-mc                          Super-large-scale 1M+ eqns on 8-32c (Wave 3B KLU + Step0 + zero-TLS)\n"
            "  sls-manycore (alias: sls-dd)    Super-large-scale 32-256c (Hub-CCC V9 DD GMRES + >64c KLU cap lift)\n"
            "  sls-gpu                         Super-large-scale dense-tail GPU offload (CUDA / Apple Metal 4 + SME2)\n"
            "  latency      (alias: fastspice) FastSPICE event-driven multirate latency engine + MT COMPFAST + DD latent solve skip\n"
            "  latency-periodic (aliases: periodic, per-lat) Periodic-latency waveform caching + COMPFAST-Periodic + synchronized envelope\n");
}

static const char *
ng_default_plat_name(void)
{
    switch (NGSPICE_DEFAULT_PLATFORM) {
    case PLAT_EPYC_9B45:       return "PLAT_EPYC_9B45";
    case PLAT_EPYC_9684X:      return "PLAT_EPYC_9684X";
    case PLAT_RYZEN_9955HX:    return "PLAT_RYZEN_9955HX";
    case PLAT_RYZEN_7940HX:    return "PLAT_RYZEN_7940HX";
    case PLAT_XEON_E5_1650V4:  return "PLAT_XEON_E5_1650V4";
    case PLAT_N1X:             return "PLAT_N1X";
    case PLAT_APPLE_M1:        return "PLAT_APPLE_M1";
    case PLAT_APPLE_M6:        return "PLAT_APPLE_M6";
    case PLAT_GRACE_72C:       return "PLAT_GRACE_72C";
    case PLAT_GENERIC:
    default:                   return "PLAT_GENERIC";
    }
}

void
ngspice_opt_print_build_info(FILE *fp)
{
    if (!fp)
        fp = stdout;

    fprintf(fp, "opt/universal build: Platform=%s  Core ARCH=[", ng_default_plat_name());
    {
        int first = 1;
#define NG_PRINT_ARCH(flag, label) \
        do { if (flag) { fprintf(fp, "%s%s", first ? "" : ",", label); first = 0; } } while (0)
        NG_PRINT_ARCH(ARCH_PORTABLE, "PORTABLE");
        NG_PRINT_ARCH(ARCH_X86_AVX2, "X86_AVX2");
        NG_PRINT_ARCH(ARCH_X86_AVX512, "X86_AVX512");
        NG_PRINT_ARCH(ARCH_ZEN4, "ZEN4");
        NG_PRINT_ARCH(ARCH_ZEN5, "ZEN5");
        NG_PRINT_ARCH(ARCH_ARM64_NEON, "ARM64_NEON");
        NG_PRINT_ARCH(ARCH_ARM64_SVE2, "ARM64_SVE2");
        NG_PRINT_ARCH(ARCH_CORTEX_A725, "CORTEX_A725");
        NG_PRINT_ARCH(ARCH_CORTEX_X925, "CORTEX_X925");
        NG_PRINT_ARCH(ARCH_APPLE_ICESTORM, "APPLE_ICESTORM");
        NG_PRINT_ARCH(ARCH_APPLE_FIRESTORM, "APPLE_FIRESTORM");
        NG_PRINT_ARCH(ARCH_APPLE_EFFICIENCY, "APPLE_EFFICIENCY");
        NG_PRINT_ARCH(ARCH_APPLE_PERFORMANCE, "APPLE_PERFORMANCE");
        NG_PRINT_ARCH(ARCH_APPLE_SUPER, "APPLE_SUPER");
#undef NG_PRINT_ARCH
        if (first)
            fprintf(fp, "NONE");
    }
    fprintf(fp, "]  Accel=[SME2=%d,Metal4=%d,CUDA=%d]\n",
            ACCEL_HAS_SME2, ACCEL_HAS_METAL4, ACCEL_HAS_CUDA);

    fprintf(fp,
            "  Opts: general=%d simd=%d exp_fast=%d klu_par=%d klu_jit=%d klu_dd=%d "
            "dense_tail=%d gpu=%d pvt_vm=%d par_foreach=%d parareal=%d mna=%d msd=%d topo=%d latency=%d lat_per=%d\n",
            NGSPICE_OPT_GENERAL, NGSPICE_OPT_SIMD, NGSPICE_OPT_EXP_FAST,
            NGSPICE_OPT_KLU_PAR, NGSPICE_OPT_KLU_JIT, NGSPICE_OPT_KLU_DD,
            NGSPICE_OPT_KLU_DENSE_TAIL, NGSPICE_OPT_KLU_GPU_OFFLOAD,
            NGSPICE_OPT_PVT_VM, NGSPICE_OPT_PAR_FOREACH, NGSPICE_OPT_PARAREAL,
            NGSPICE_OPT_MNA_COMPILER, NGSPICE_OPT_MSD_LIBERTY, NGSPICE_OPT_TOPOLOGY_AFFINITY,
            NGSPICE_OPT_LATENCY, NGSPICE_OPT_LATENCY_PERIODIC);

    {
        const OptPlatformTopology *topo = ngspice_get_topo();
        if (topo) {
            fprintf(fp,
                    "  Live Topology: %s (cores=%d big=%d primary_llc_big=%d hybrid=%d NPS%d nodes=%d)\n",
                    topo->platform_name ? topo->platform_name : "unknown",
                    topo->total_phys_cores,
                    topo->big_core_count,
                    topo->primary_llc_big_cores,
                    topo->is_hybrid,
                    topo->active_numa.nps_mode > 0 ? topo->active_numa.nps_mode : 1,
                    topo->active_numa.numa_nodes > 0 ? topo->active_numa.numa_nodes : 1);
        }
    }
}
