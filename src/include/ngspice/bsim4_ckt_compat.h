/*
 * bsim4_ckt_compat.h -- Thin inline accessors decoupling BSIM4 SIMD/LUT/FP32
 * headers from NGSPICE_OPT_GENERAL / NGSPICE_OPT_EXP_FAST / XSPICE fields
 * on CKTcircuit and dctran.c rail globals.
 *
 * Guarantees that NGSPICE_OPT_SIMD=1 compiles cleanly with ZERO errors when
 * NGSPICE_OPT_GENERAL=0, NGSPICE_OPT_EXP_FAST=0, or XSPICE is disabled:
 * disabled fields fold to compile-time constants 0 / NULL.
 */
#ifndef NGSPICE_BSIM4_CKT_COMPAT_H
#define NGSPICE_BSIM4_CKT_COMPAT_H

#include "ngspice/opt_config.h"
#include "ngspice/cktdefs.h"

#if NGSPICE_OPT_GENERAL && NGSPICE_OPT_EXP_FAST
extern const void    *g_exp_rail_ckt;
extern int            g_exp_rail_len;
extern double         g_exp_rail_vdd;
extern unsigned char *g_exp_rail_flags;
extern unsigned char *exp_rail_flags_ensure(const void *ckt, int len, double vdd);
#endif

static inline int
B4_CKT_EXP_FAST(const CKTcircuit *ckt)
{
#if NGSPICE_OPT_GENERAL && NGSPICE_OPT_EXP_FAST
    return ckt ? ckt->CKTexpFast : 0;
#else
    (void)ckt;
    return 0;
#endif
}

static inline unsigned int
B4_CKT_JOB_EPOCH(const CKTcircuit *ckt)
{
#if NGSPICE_OPT_GENERAL
    return ckt ? ckt->CKTjobEpoch : 0u;
#else
    (void)ckt;
    return 0u;
#endif
}

static inline int
B4_CKT_LOAD_RHS_ONLY(const CKTcircuit *ckt)
{
#if NGSPICE_OPT_GENERAL && NGSPICE_OPT_FAST_TRAN
    return ckt ? ckt->CKTrhsOnlyEligible : 0;
#else
    (void)ckt;
    return 0;
#endif
}

static inline int
B4_CKT_MR_SUB_ACTIVE(const CKTcircuit *ckt)
{
#if NGSPICE_OPT_GENERAL && NGSPICE_OPT_BSIM4_MRLATENT
    return ckt ? ckt->CKTmrSubActive : 0;
#else
    (void)ckt;
    return 0;
#endif
}

static inline unsigned int
B4_CKT_MR_SUB_EPOCH(const CKTcircuit *ckt)
{
#if NGSPICE_OPT_GENERAL && NGSPICE_OPT_BSIM4_MRLATENT
    return ckt ? ckt->CKTmrSubEpoch : 0u;
#else
    (void)ckt;
    return 0u;
#endif
}

static inline int
B4_CKT_MR_SUB_NFAST(const CKTcircuit *ckt)
{
#if NGSPICE_OPT_GENERAL && NGSPICE_OPT_BSIM4_MRLATENT
    return ckt ? ckt->CKTmrSubNFast : 0;
#else
    (void)ckt;
    return 0;
#endif
}

static inline const int *
B4_CKT_MR_FAST_NODES(const CKTcircuit *ckt)
{
#if NGSPICE_OPT_GENERAL && NGSPICE_OPT_BSIM4_MRLATENT
    return ckt ? ckt->CKTmrFastNodes : NULL;
#else
    (void)ckt;
    return NULL;
#endif
}

static inline int
B4_CKT_ADEV_FLAG(const CKTcircuit *ckt)
{
#ifdef XSPICE
    return ckt ? (int)ckt->CKTadevFlag : 0;
#else
    (void)ckt;
    return 0;
#endif
}

static inline int
B4_CKT_TA_PRED_ACTIVE(const CKTcircuit *ckt)
{
#if NGSPICE_OPT_GENERAL && NGSPICE_OPT_FAST_TRAN
    return ckt ? ckt->CKTtaPredActive : 0;
#else
    (void)ckt;
    return 0;
#endif
}

static inline double *
B4_CKT_TA_SOL(const CKTcircuit *ckt, int idx)
{
#if NGSPICE_OPT_GENERAL && NGSPICE_OPT_FAST_TRAN
    return (ckt && idx >= 0 && idx < 4) ? ckt->CKTtaSol[idx] : NULL;
#else
    (void)ckt;
    (void)idx;
    return NULL;
#endif
}

static inline unsigned char *
B4_RAIL_FLAGS(const CKTcircuit *ckt)
{
#if NGSPICE_OPT_GENERAL && NGSPICE_OPT_EXP_FAST
    return (g_exp_rail_ckt == (const void *)ckt) ? g_exp_rail_flags : NULL;
#else
    (void)ckt;
    return NULL;
#endif
}

static inline int
B4_RAIL_LEN(const CKTcircuit *ckt)
{
#if NGSPICE_OPT_GENERAL && NGSPICE_OPT_EXP_FAST
    return (g_exp_rail_ckt == (const void *)ckt) ? g_exp_rail_len : 0;
#else
    (void)ckt;
    return 0;
#endif
}

static inline double
B4_RAIL_VDD(const CKTcircuit *ckt)
{
#if NGSPICE_OPT_GENERAL && NGSPICE_OPT_EXP_FAST
    return (g_exp_rail_ckt == (const void *)ckt) ? g_exp_rail_vdd : 0.0;
#else
    (void)ckt;
    return 0.0;
#endif
}

static inline unsigned char *
B4_RAIL_ENSURE(const CKTcircuit *ckt, int len, double vdd)
{
#if NGSPICE_OPT_GENERAL && NGSPICE_OPT_EXP_FAST
    return exp_rail_flags_ensure((const void *)ckt, len, vdd);
#else
    (void)ckt;
    (void)len;
    (void)vdd;
    return NULL;
#endif
}

/* Unified BSIM4 runtime env-var helpers (honoring canonical + legacy aliases) */
static inline int
b4_env_simd_disabled(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("NGSPICE_BSIM4_SIMD");
        if (v && v[0] == '0' && v[1] == '\0') {
            cached = 1;
        } else if (getenv("NGSPICE_NO_SIMD") != NULL ||
                   getenv("NGSPICE_NO_AVX512") != NULL ||
                   getenv("NGSPICE_NO_NEON") != NULL) {
            cached = 1;
        } else {
            cached = 0;
        }
    }
    return cached;
}

static inline int
b4_env_fp32_disabled(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("NGSPICE_BSIM4_FP32");
        if (v && v[0] == '0' && v[1] == '\0') {
            cached = 1;
        } else if (getenv("NGSPICE_NO_BSIM4_FP32") != NULL ||
                   getenv("NGSPICE_NO_FP32_BSIM4") != NULL) {
            cached = 1;
        } else {
            cached = 0;
        }
    }
    return cached;
}

static inline int
b4_env_lut_disabled(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("NGSPICE_BSIM4_LUT");
        if (v && v[0] == '0' && v[1] == '\0') {
            cached = 1;
        } else if (getenv("NGSPICE_NO_BSIM4_LUT") != NULL) {
            cached = 1;
        } else {
            cached = 0;
        }
    }
    return cached;
}

#endif /* NGSPICE_BSIM4_CKT_COMPAT_H */
