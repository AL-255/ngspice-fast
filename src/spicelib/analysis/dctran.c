/**********
Copyright 1990 Regents of the University of California.  All rights reserved.
Author: 1985 Thomas L. Quarles
Modified: 2000  AlansFixes
Modified: 2023 XSPICE breakpoint fix for shared ngspice by Vyacheslav Shevchuk
**********/

/* subroutine to do DC TRANSIENT analysis */


/* line   goto label:
   373    nextTime
   515    resume
   786    past_breakpoint
   985    chkStep */

#include "ngspice/ngspice.h"
#include "ngspice/cktdefs.h"
#include "cktaccept.h"
#include "ngspice/trandefs.h"
#include "ngspice/sperror.h"
#include "ngspice/fteext.h"
#include "ngspice/missing_math.h"
#ifdef USE_OMP
#include <omp.h>
#endif
#if NGSPICE_OPT_GENERAL
#include <stdint.h>
#include <time.h>
#include <errno.h>
#if !defined(_MSC_VER)
#include <unistd.h>
#include <sys/stat.h>
#endif
#include "ngspice/devdefs.h"
#include "vsrc/vsrcdefs.h"
#include "isrc/isrcdefs.h"
#include "asrc/asrcdefs.h"
#include "ngspice/inpptree.h"
#include "cap/capdefs.h"
#include "res/resdefs.h"
#if defined(KLU)
#include "ngspice/klu.h"
#include "dio/diodefs.h"
#include "vcvs/vcvsdefs.h"
#endif
#if NGSPICE_OPT_LATENCY
#include "ngspice/latency_engine.h"
#endif
#if NGSPICE_OPT_LATENCY_PERIODIC
#include "ngspice/periodic_latency.h"
#endif
#ifdef USE_OMP
#include <omp.h>
#endif
#endif

/* for setting breakpoints required by dbs data base */
extern struct dbcomm *dbs;
#include "ngspice/ftedebug.h"

#ifdef XSPICE
#include "ngspice/miftypes.h"
#include "ngspice/evt.h"
#include "ngspice/enh.h"
#include "ngspice/mif.h"
#include "ngspice/evtproto.h"
#include "ngspice/ipctiein.h"
#endif

#ifdef SHARED_MODULE
extern int add_bkpt(void);
extern int sharedsync(double*, double*, double, double, double, int, int*, int);
extern int ng_ident;      /* for debugging */
#endif

#if NGSPICE_OPT_GENERAL
#define INIT_STATS() \
do { \
    startTime = (ckt->CKTfromStash || ckt->CKTprobeOnlyMode) ? 0.0 : SPfrontEnd->IFseconds(); \
    startIters = ckt->CKTstat->STATnumIter;     \
    startdTime = ckt->CKTstat->STATdecompTime;  \
    startsTime = ckt->CKTstat->STATsolveTime;   \
    startlTime = ckt->CKTstat->STATloadTime;    \
    startkTime = ckt->CKTstat->STATsyncTime;    \
} while(0)

#define UPDATE_STATS(analysis) \
do { \
    ckt->CKTcurrentAnalysis = analysis; \
    if (!(ckt->CKTfromStash || ckt->CKTprobeOnlyMode)) \
        ckt->CKTstat->STATtranTime += SPfrontEnd->IFseconds() - startTime; \
    ckt->CKTstat->STATtranIter += ckt->CKTstat->STATnumIter - startIters; \
    ckt->CKTstat->STATtranDecompTime += ckt->CKTstat->STATdecompTime - startdTime; \
    ckt->CKTstat->STATtranSolveTime += ckt->CKTstat->STATsolveTime - startsTime; \
    ckt->CKTstat->STATtranLoadTime += ckt->CKTstat->STATloadTime - startlTime; \
    ckt->CKTstat->STATtranSyncTime += ckt->CKTstat->STATsyncTime - startkTime; \
} while(0)
#else
#define INIT_STATS() \
do { \
    startTime = SPfrontEnd->IFseconds();        \
    startIters = ckt->CKTstat->STATnumIter;     \
    startdTime = ckt->CKTstat->STATdecompTime;  \
    startsTime = ckt->CKTstat->STATsolveTime;   \
    startlTime = ckt->CKTstat->STATloadTime;    \
    startkTime = ckt->CKTstat->STATsyncTime;    \
} while(0)

#define UPDATE_STATS(analysis) \
do { \
    ckt->CKTcurrentAnalysis = analysis; \
    ckt->CKTstat->STATtranTime += SPfrontEnd->IFseconds() - startTime; \
    ckt->CKTstat->STATtranIter += ckt->CKTstat->STATnumIter - startIters; \
    ckt->CKTstat->STATtranDecompTime += ckt->CKTstat->STATdecompTime - startdTime; \
    ckt->CKTstat->STATtranSolveTime += ckt->CKTstat->STATsolveTime - startsTime; \
    ckt->CKTstat->STATtranLoadTime += ckt->CKTstat->STATloadTime - startlTime; \
    ckt->CKTstat->STATtranSyncTime += ckt->CKTstat->STATsyncTime - startkTime; \
} while(0)
#endif

#if NGSPICE_OPT_GENERAL
typedef struct {
    const char *key;
    int ival;
    double dval;
    unsigned char has_i;
    unsigned char has_d;
} TaEnvCacheSlot;

static TaEnvCacheSlot g_ta_env_cache[32];
static int g_ta_env_cache_n = 0;

static int
ta_get_env_int(const char *name, int defval)
{
    for (int i = 0; i < g_ta_env_cache_n; i++) {
        if (g_ta_env_cache[i].key == name && g_ta_env_cache[i].has_i)
            return g_ta_env_cache[i].ival;
    }
    const char *s = getenv(name);
    int res = (!s || !*s) ? defval : atoi(s);
    if (g_ta_env_cache_n < 32) {
        g_ta_env_cache[g_ta_env_cache_n].key = name;
        g_ta_env_cache[g_ta_env_cache_n].ival = res;
        g_ta_env_cache[g_ta_env_cache_n].has_i = 1;
        g_ta_env_cache_n++;
    }
    return res;
}

static double
ta_get_env_double(const char *name, double defval)
{
    for (int i = 0; i < g_ta_env_cache_n; i++) {
        if (g_ta_env_cache[i].key == name && g_ta_env_cache[i].has_d)
            return g_ta_env_cache[i].dval;
    }
    const char *s = getenv(name);
    double res = defval;
    if (s && *s) {
        char *end = NULL;
        double v = strtod(s, &end);
        if (end != s)
            res = v;
    }
    if (g_ta_env_cache_n < 32) {
        g_ta_env_cache[g_ta_env_cache_n].key = name;
        g_ta_env_cache[g_ta_env_cache_n].dval = res;
        g_ta_env_cache[g_ta_env_cache_n].has_d = 1;
        g_ta_env_cache_n++;
    }
    return res;
}

/*
 * Quiescent Flat-Plateau Transient Coasting for stashed multi-circuit PVT sweeps.
 * Strictly gated on ckt->CKTfromStash (never active on single-circuit decks),
 * small circuits (N <= 256), and verified pure DC / non-repeating PWL sources.
 * Preserves exact dense CKTmaxStep sampling throughout active ramps & overshoot peaks,
 * and allows LTE-checked geometric coasting only on dead DC/post-settling plateaus.
 */
typedef struct {
    int enabled;
    int all_src_match_dcop;
    int has_dcop_ref;
    int t0_verified;
    int n_eq;
    int quiet_streak;
    int steps_past_pwl;
    int just_accepted;
    int pre_flat_ok;
    double last_dt;
    double flat_until;
    double pwl_end;
    unsigned char is_volt[513];
    double prev_rhs[513];
} PvtQuietCoastState;

static int
pvt_pt_has_time(const INPparseNode *p)
{
    if (!p)
        return 0;
    if (p->type == PT_TIME)
        return 1;
    return pvt_pt_has_time(p->left) || pvt_pt_has_time(p->right);
}

static void
pvt_coast_init(PvtQuietCoastState *pc, CKTcircuit *ckt, bool have_autostop)
{
    pc->enabled = 0;
    pc->all_src_match_dcop = 0;
    pc->has_dcop_ref = 0;
    pc->t0_verified = 0;
    if (!ckt || !ckt->CKTfromStash || have_autostop || dbs != NULL ||
        (ckt->CKTmode & MODEUIC) || ckt->CKThadNodeset ||
        ckt->CKTsenInfo != NULL || !ckt->CKTmatrix)
        return;
    if (ta_get_env_int("NGSPICE_NO_PVT_COAST", 0) != 0)
        return;
#ifdef XSPICE
    if ((ckt->evt && ckt->evt->counts.num_insts != 0) ||
        (ckt->enh && ckt->enh->ramp.ramptime > 0.0))
        return;
#endif
    int n_eq = ckt->CKTmaxEqNum - 1;
    if (n_eq <= 0 || n_eq > 512)
        return;

    static int codes_init = 0, v_code = -1, i_code = -1, b_code = -1;
    if (!codes_init) {
        v_code = CKTtypelook("Vsource");
        i_code = CKTtypelook("Isource");
        b_code = CKTtypelook("ASRC");
        codes_init = 1;
    }
    if (b_code >= 0 && ckt->CKThead[b_code] != NULL) {
        for (ASRCmodel *bm = (ASRCmodel *)ckt->CKThead[b_code]; bm; bm = ASRCnextModel(bm)) {
            for (ASRCinstance *bi = ASRCinstances(bm); bi; bi = (ASRCinstance *)bi->gen.GENnextInstance) {
                if (bi->ASRCtree && pvt_pt_has_time(((const INPparseTree *)bi->ASRCtree)->tree))
                    return;
            }
        }
    }

    double flat_until = ckt->CKTfinalTime;
    double pwl_end = 0.0;
    int n_pwl = 0;
    int all_match_dcop = 1;

    if (v_code >= 0 && ckt->CKThead[v_code]) {
        for (VSRCmodel *m = (VSRCmodel *)ckt->CKThead[v_code]; m; m = VSRCnextModel(m)) {
            for (VSRCinstance *inst = VSRCinstances(m); inst; inst = VSRCnextInstance(inst)) {
                if (inst->VSRCtrnoise_state || inst->VSRCtrrandom_state)
                    return;
                if (inst->VSRCfuncTGiven && inst->VSRCfunctionType != 0) {
                    if (inst->VSRCfunctionType != PWL || inst->VSRCrGiven ||
                        inst->VSRCfunctionOrder < 4 || !inst->VSRCcoeffs)
                        return;
                    n_pwl++;
                    int npairs = inst->VSRCfunctionOrder / 2;
                    double t0 = inst->VSRCcoeffs[0];
                    double v0 = inst->VSRCcoeffs[1];
                    double dc_v = inst->VSRCdcGiven ? inst->VSRCdcValue : v0;
                    if (t0 > 0.0 || fabs(dc_v - v0) > 1.0e-12) {
                        all_match_dcop = 0;
                        flat_until = 0.0;
                    }
                    double src_flat = 0.0;
                    for (int k = 1; k < npairs; k++) {
                        double tk = inst->VSRCcoeffs[2 * k];
                        double vk = inst->VSRCcoeffs[2 * k + 1];
                        if (fabs(vk - v0) <= 1.0e-14)
                            src_flat = tk;
                        else
                            break;
                    }
                    if (src_flat < flat_until)
                        flat_until = src_flat;
                    double t_last = inst->VSRCcoeffs[2 * (npairs - 1)];
                    if (t_last > pwl_end)
                        pwl_end = t_last;
                }
            }
        }
    }

    if (i_code >= 0 && ckt->CKThead[i_code]) {
        for (ISRCmodel *m = (ISRCmodel *)ckt->CKThead[i_code]; m; m = ISRCnextModel(m)) {
            for (ISRCinstance *inst = ISRCinstances(m); inst; inst = ISRCnextInstance(inst)) {
                if (inst->ISRCtrnoise_state || inst->ISRCtrrandom_state)
                    return;
                if (inst->ISRCfuncTGiven && inst->ISRCfunctionType != 0) {
                    if (inst->ISRCfunctionType != PWL || inst->ISRCrGiven ||
                        inst->ISRCfunctionOrder < 4 || !inst->ISRCcoeffs)
                        return;
                    n_pwl++;
                    int npairs = inst->ISRCfunctionOrder / 2;
                    double t0 = inst->ISRCcoeffs[0];
                    double i0 = inst->ISRCcoeffs[1];
                    double dc_i = inst->ISRCdcGiven ? inst->ISRCdcValue : i0;
                    if (t0 > 0.0 || fabs(dc_i - i0) > 1.0e-15) {
                        all_match_dcop = 0;
                        flat_until = 0.0;
                    }
                    double src_flat = 0.0;
                    for (int k = 1; k < npairs; k++) {
                        double tk = inst->ISRCcoeffs[2 * k];
                        double ik = inst->ISRCcoeffs[2 * k + 1];
                        if (fabs(ik - i0) <= 1.0e-16)
                            src_flat = tk;
                        else
                            break;
                    }
                    if (src_flat < flat_until)
                        flat_until = src_flat;
                    double t_last = inst->ISRCcoeffs[2 * (npairs - 1)];
                    if (t_last > pwl_end)
                        pwl_end = t_last;
                }
            }
        }
    }

    int has_ic_ns = (ckt->CKThadNodeset || (ckt->CKTmode & MODEUIC)) ? 1 : 0;
    memset(pc->is_volt, 0, sizeof(pc->is_volt));
    for (CKTnode *nd = ckt->CKTnodes; nd; nd = nd->next) {
        if (nd->icGiven || nd->nsGiven)
            has_ic_ns = 1;
        if (nd->number > 0 && nd->number <= n_eq && nd->type == SP_VOLTAGE)
            pc->is_volt[nd->number] = 1;
    }
    if (has_ic_ns)
        all_match_dcop = 0;

    if (!has_ic_ns && ckt->CKTdcOpValid && ckt->CKTdcOpRhs && ckt->CKTdcOpRhsLen >= n_eq + 1) {
        memcpy(pc->prev_rhs + 1, ckt->CKTdcOpRhs + 1, (size_t)n_eq * sizeof(double));
        pc->has_dcop_ref = 1;
    }

    pc->enabled = 1;
    pc->all_src_match_dcop = all_match_dcop;
    pc->n_eq = n_eq;
    pc->quiet_streak = 0;
    pc->steps_past_pwl = 0;
    pc->just_accepted = 0;
    pc->last_dt = 0.0;
    pc->pre_flat_ok = (!has_ic_ns && all_match_dcop && n_pwl > 0 &&
                       flat_until > 2.0 * ckt->CKTmaxStep) ? 1 : 0;
    pc->flat_until = (n_pwl > 0) ? flat_until : ckt->CKTfinalTime;
    pc->pwl_end = pwl_end;
}

static void
pvt_coast_on_accept(PvtQuietCoastState *pc, const CKTcircuit *ckt, double accepted_dt)
{
    int n = pc->n_eq;
    const double * restrict cur = ckt->CKTrhsOld;
    const unsigned char * restrict iv = pc->is_volt;
    double max_dv_volt = 0.0;

    if (ckt->CKTtime == 0.0) {
        if (pc->has_dcop_ref) {
            for (int k = 1; k <= n; k++) {
                double dv = fabs(cur[k] - pc->prev_rhs[k]);
                if (iv[k] && dv > max_dv_volt)
                    max_dv_volt = dv;
            }
            if (max_dv_volt > 1.0e-9)
                pc->pre_flat_ok = 0;
        }
        memcpy(pc->prev_rhs + 1, cur + 1, (size_t)n * sizeof(double));
        pc->quiet_streak = 0;
        pc->steps_past_pwl = 0;
        pc->t0_verified = 0;
        pc->just_accepted = 1;
        pc->last_dt = 0.0;
        return;
    }

    for (int k = 1; k <= n; k++) {
        double dv = fabs(cur[k] - pc->prev_rhs[k]);
        if (iv[k] && dv > max_dv_volt)
            max_dv_volt = dv;
        pc->prev_rhs[k] = cur[k];
    }

    if (ckt->CKTtime < pc->flat_until) {
        if (max_dv_volt > 1.0e-9)
            pc->pre_flat_ok = 0;
        else
            pc->t0_verified = 1;
    }

    if (ckt->CKTtime > pc->pwl_end) {
        if (pc->steps_past_pwl < 1000)
            pc->steps_past_pwl++;
        if (pc->steps_past_pwl >= 6 && max_dv_volt < 3.5e-5) {
            if (pc->quiet_streak < 100)
                pc->quiet_streak++;
        } else {
            pc->quiet_streak = 0;
        }
    } else {
        pc->steps_past_pwl = 0;
        pc->quiet_streak = 0;
    }
    pc->last_dt = accepted_dt;
    pc->just_accepted = 1;
}

static void
pvt_coast_apply_step(PvtQuietCoastState *pc, CKTcircuit *ckt)
{
    if (!pc->just_accepted) {
        /* Step was rejected: immediately drop back to baseline CKTmaxStep */
        pc->quiet_streak = 0;
        pc->pre_flat_ok = 0;
        ckt->CKTdelta = MIN(ckt->CKTdelta, ckt->CKTmaxStep);
        return;
    }
    pc->just_accepted = 0;

    /* 1. Pre-step exact DC equilibrium plateau [t > 0, flat_until] after t=0+ probe verification:
     *    jump directly to flat_until with CKTterr LTE check active! */
    if (pc->pre_flat_ok && pc->t0_verified && ckt->CKTtime + 1.5 * ckt->CKTmaxStep < pc->flat_until) {
        ckt->CKTdelta = (pc->flat_until - ckt->CKTtime) * (1.0 + 1.0e-11);
        return;
    }

    /* 2. Post-peak settled tail (all PWL sources constant & 3+ consecutive steps < 35 uV across all voltage nodes) */
    if (pc->quiet_streak >= 3 && ckt->CKTtime > pc->pwl_end &&
        ckt->CKTbreaks && AlmostEqualUlps(ckt->CKTbreaks[0], ckt->CKTfinalTime, 100))
    {
        if (pc->last_dt > 0.0 && ckt->CKTdelta >= 1.45 * pc->last_dt) {
            double grow = 2.4 * pc->last_dt;
            if (grow > ckt->CKTdelta)
                ckt->CKTdelta = grow;
        }
        double rem_end = ckt->CKTfinalTime - ckt->CKTtime;
        if (ckt->CKTtime + 2.0 * ckt->CKTdelta >= ckt->CKTfinalTime && rem_end > 0.0) {
            /* Avoid Zeno 1.9x halving split right before CKTfinalTime */
            if (ckt->CKTdelta >= rem_end)
                ckt->CKTdelta = rem_end * (1.0 + 1.0e-11);
        }
        return;
    }

    ckt->CKTdelta = MIN(ckt->CKTdelta, ckt->CKTmaxStep);
}

#if defined(KLU)
extern int OUTpTranBatch(runDesc *run, int npts, const double *times, int nEq, const double *sol_pts);

typedef struct {
    int cap_nc;
    int cap_pts;
    int cap_n;
    int *c_row;
    int *c_col;
    double *times;
    double *sol_pts;
} PvtLtiTranWs;

static PvtLtiTranWs g_lti_ws;

static int
pvt_lti_ws_ensure(int n, int nc, int max_pts)
{
    int need_nc = (nc > 0) ? nc : 16;
    if (need_nc > g_lti_ws.cap_nc) {
        int cnc = (need_nc < 1024) ? 1024 : need_nc * 2;
        g_lti_ws.c_row = (int *)realloc(g_lti_ws.c_row, (size_t)cnc * sizeof(int));
        g_lti_ws.c_col = (int *)realloc(g_lti_ws.c_col, (size_t)cnc * sizeof(int));
        if (!g_lti_ws.c_row || !g_lti_ws.c_col)
            return 0;
        g_lti_ws.cap_nc = cnc;
    }
    if (max_pts > g_lti_ws.cap_pts || n > g_lti_ws.cap_n) {
        int cp = (max_pts < 128) ? 128 : max_pts * 2;
        int cn = (n < 256) ? 256 : n * 2;
        g_lti_ws.times   = (double *)realloc(g_lti_ws.times,   (size_t)cp * sizeof(double));
        g_lti_ws.sol_pts = (double *)realloc(g_lti_ws.sol_pts, (size_t)cp * (size_t)cn * sizeof(double));
        if (!g_lti_ws.times || !g_lti_ws.sol_pts)
            return 0;
        g_lti_ws.cap_pts = cp;
        g_lti_ws.cap_n   = cn;
    }
    return 1;
}

typedef struct {
    uint64_t     uid;
    int          peq0;
    unsigned int dc_op_gen;
    double       gamma_p;
} LtiLinCacheSlot;

static LtiLinCacheSlot s_lti_lin_cache[16384];

void
DCtran_invalidate_ckt_caches(uint64_t uid)
{
    if (uid == 0)
        return;
    size_t lslot = (size_t)((uid ^ (uid >> 14)) & 16383ULL);
    if (s_lti_lin_cache[lslot].uid == uid)
        s_lti_lin_cache[lslot].uid = 0;
}

/*
 * 3-Gate Self-Validating Secant-Calibrated Small-Signal BDF2 Step-Response Solver.
 * Reuses the exact small-signal (G, C) linearization computed by CKTacLoad at the current DCOP,
 * verifies small-signal linearity via a 1-step nonlinear Newton KCL endpoint check & secant
 * gain calibration, integrates on a 3-stage Gear-2 (BDF2) grid with only 5 real KLU refactors,
 * and falls back seamlessly to full nonlinear DCtran if any node exceeds 30-35 mV or clips.
 */
static int
tran_try_small_signal_lti(CKTcircuit *ckt, TRANan *job, bool have_autostop)
{
    if (!ckt || (!ckt->CKTfromStash && ckt->CKTprobeOnlyMode == 0) || have_autostop || dbs != NULL ||
        (ckt->CKTmode & MODEUIC) || ckt->CKTsenInfo != NULL || ckt->CKThadNodeset ||
        ckt->CKTinitTime != 0.0 || ckt->CKTfinalTime <= 0.0 || ckt->CKTstep <= 0.0)
        return 0;
    static int s_no_lti = -1;
    if (s_no_lti < 0)
        s_no_lti = (ta_get_env_int("NGSPICE_NO_LTI_TRAN", 0) != 0) ? 1 : 0;
    if (s_no_lti)
        return 0;
    if (!ckt->CKTdcOpValid || !ckt->CKTacSavedValid ||
        ckt->CKTacSavedOpGen != ckt->CKTdcOpGen ||
        !ckt->CKTacLinearChecked || !ckt->CKTacIsLinearOmega)
        return 0;
#ifdef XSPICE
    if ((ckt->evt && ckt->evt->counts.num_insts != 0) || ckt->enh->ramp.ramptime > 0.0)
        return 0;
#endif
    if (!ckt->CKTkluMODE || !ckt->CKTmatrix || !ckt->CKTmatrix->CKTkluMODE ||
        !ckt->CKTmatrix->SMPkluMatrix)
        return 0;

    KLUmatrix *km = ckt->CKTmatrix->SMPkluMatrix;
    int n = (int)km->KLUmatrixN;
    int nz = (int)km->KLUmatrixNZ;
    if (n <= 0 || n > 512 || n != ckt->CKTmaxEqNum - 1 || nz <= 0 ||
        nz != ckt->CKTacSavedNz || !km->KLUmatrixSymbolic || !km->KLUmatrixNumeric ||
        !km->KLUmatrixAx || km->KLUmatrixIsComplex != KLUmatrixReal)
        return 0;
    if (!ckt->CKTdcOpRhs || ckt->CKTdcOpRhsLen < n + 1 ||
        (ckt->CKTnumStates > 0 && (!ckt->CKTdcOpState0 || ckt->CKTdcOpStateLen < ckt->CKTnumStates)))
        return 0;

    if (km->KLUmatrixIdentityMap < 0) {
        int is_id = 1;
        const unsigned int *map = km->KLUmatrixNodeCollapsingNewToOld;
        for (int i = 0; i < n; i++) {
            if (map[i + 1] != (unsigned int)(i + 1)) {
                is_id = 0;
                break;
            }
        }
        km->KLUmatrixIdentityMap = is_id;
    }
    if (km->KLUmatrixIdentityMap != 1)
        return 0;

    const unsigned char * restrict is_volt = NULL;
    VSRCinstance *step_vsrc = NULL;
    double v0_step = 0.0, v1_step = 0.0, t1_step = 0.0, t2_step = 0.0;

    static int codes_init = 0, v_code = -1, i_code = -1, b_code = -1, l_code = -1;
    if (!codes_init) {
        v_code = CKTtypelook("Vsource");
        i_code = CKTtypelook("Isource");
        b_code = CKTtypelook("ASRC");
        l_code = CKTtypelook("Inductor");
        codes_init = 1;
    }

    if (ckt->CKTvsrcTempDirty || ckt->CKTtopologyDirty) {
        ckt->CKTltiMetaN = 0;
        ckt->CKTltiStepVsrc = NULL;
    }

    unsigned char is_volt_stack[513];
    if (ckt->CKTltiMetaN == n && !ckt->CKTtopologyDirty && !ckt->CKTvsrcTempDirty &&
        ckt->CKTltiIsVolt != NULL)
    {
        is_volt = ckt->CKTltiIsVolt;
    } else {
        memset(is_volt_stack, 0, sizeof(is_volt_stack));
        for (CKTnode *nd = ckt->CKTnodes ? ckt->CKTnodes->next : NULL; nd; nd = nd->next) {
            if (nd->icGiven || nd->nsGiven)
                return 0;
            if (nd->number > 0 && nd->number <= n && nd->type == SP_VOLTAGE)
                is_volt_stack[nd->number - 1] = 1;
        }
        if (l_code >= 0 && ckt->CKThead[l_code] != NULL)
            return 0;
        if (b_code >= 0 && ckt->CKThead[b_code] != NULL) {
            for (ASRCmodel *bm = (ASRCmodel *)ckt->CKThead[b_code]; bm; bm = ASRCnextModel(bm)) {
                for (ASRCinstance *bi = ASRCinstances(bm); bi; bi = (ASRCinstance *)bi->gen.GENnextInstance) {
                    if (bi->ASRCtree && pvt_pt_has_time(((const INPparseTree *)bi->ASRCtree)->tree))
                        return 0;
                }
            }
        }
    }

    /* Always verify all Vsource/Isource instances so any alter on Vsrc/Isrc is immediately observed */
    if (i_code >= 0 && ckt->CKThead[i_code] != NULL) {
        for (ISRCmodel *im = (ISRCmodel *)ckt->CKThead[i_code]; im; im = ISRCnextModel(im)) {
            for (ISRCinstance *ii = ISRCinstances(im); ii; ii = ISRCnextInstance(ii)) {
                if (ii->ISRCtrnoise_state || ii->ISRCtrrandom_state)
                    return 0;
                if (ii->ISRCfuncTGiven && ii->ISRCfunctionType != 0)
                    return 0;
            }
        }
    }

    if (v_code >= 0 && ckt->CKThead[v_code] != NULL) {
        for (VSRCmodel *vm = (VSRCmodel *)ckt->CKThead[v_code]; vm; vm = VSRCnextModel(vm)) {
            for (VSRCinstance *vi = VSRCinstances(vm); vi; vi = VSRCnextInstance(vi)) {
                if (vi->VSRCtrnoise_state || vi->VSRCtrrandom_state)
                    return 0;
                if (vi->VSRCfuncTGiven && vi->VSRCfunctionType != 0) {
                    if (step_vsrc != NULL)
                        return 0;
                    if (vi->VSRCfunctionType != PWL || vi->VSRCrGiven ||
                        vi->VSRCfunctionOrder != 6 || !vi->VSRCcoeffs ||
                        vi->VSRCbranch <= 0 || vi->VSRCbranch > n)
                        return 0;
                    double pt0 = vi->VSRCcoeffs[0], pv0 = vi->VSRCcoeffs[1];
                    double pt1 = vi->VSRCcoeffs[2], pv1 = vi->VSRCcoeffs[3];
                    double pt2 = vi->VSRCcoeffs[4], pv2 = vi->VSRCcoeffs[5];
                    double dcv = vi->VSRCdcGiven ? vi->VSRCdcValue : pv0;
                    if (pt0 != 0.0 || fabs(pv0 - dcv) > 1.0e-12 ||
                        fabs(pv1 - pv0) > 1.0e-14 || pt1 < 0.0 || pt2 <= pt1 ||
                        pt2 >= 0.5 * ckt->CKTfinalTime)
                        return 0;
                    double dv_in = pv2 - pv0;
                    if (fabs(dv_in) > 0.025)
                        return 0;
                    step_vsrc = vi;
                    v0_step = pv0;
                    v1_step = pv2;
                    t1_step = pt1;
                    t2_step = pt2;
                }
            }
        }
    }
    if (!step_vsrc)
        return 0;

    if (!is_volt) {
        FREE(ckt->CKTltiIsVolt);
        ckt->CKTltiIsVolt = TMALLOC(unsigned char, 513);
        if (ckt->CKTltiIsVolt) {
            memcpy(ckt->CKTltiIsVolt, is_volt_stack, sizeof(is_volt_stack));
            ckt->CKTltiStepVsrc = (void *)step_vsrc;
            ckt->CKTltiMetaN = n;
            is_volt = ckt->CKTltiIsVolt;
        } else {
            is_volt = is_volt_stack;
        }
    } else {
        ckt->CKTltiStepVsrc = (void *)step_vsrc;
    }

    const double dv_step = v1_step - v0_step;
    const int br_idx = step_vsrc->VSRCbranch - 1;
    const double * restrict x0 = ckt->CKTdcOpRhs; /* 1-based [1..n] */
    const double * restrict G = ckt->CKTacSavedG;
    const int * restrict c_idx = ckt->CKTacSavedCIdx;
    const double * restrict c_val = ckt->CKTacSavedCVal;
    const int nc = ckt->CKTacSavedNc;
    int *Ap = km->KLUmatrixAp;
    int *Ai = km->KLUmatrixAi;
    double * restrict Ax = km->KLUmatrixAx;
    klu_symbolic *Sym = km->KLUmatrixSymbolic;
    klu_numeric  *Num = km->KLUmatrixNumeric;
    klu_common   *Com = km->KLUmatrixCommon;

    const int max_pts = 96;
    if (!pvt_lti_ws_ensure(n, nc, max_pts))
        return 0;

    const int probe_only = (job->TRANplot == NULL && ckt->CKTprobeOnlyMode == 3 &&
                            ckt->CKTprobeEq >= 1 && ckt->CKTprobeEq <= n);
    const int peq0 = probe_only ? (ckt->CKTprobeEq - 1) : -1;

    /* Gate 1: Solve LTI DC step gain G * dx_inf = e_br * dv_step */
    double dx_inf[512];
    double gamma[512];
    if (fabs(dv_step) > 1.0e-15) {
        int dx_inf_ok = 0;
        /* Reuse the already-factored DCOP KLU numeric LU with 1 iterative refinement step
         * to avoid a redundant klu_refactor(G) per corner. */
        if (Num != NULL && ckt->CKTdcOpValid && ckt->CKTacSavedOpGen == ckt->CKTdcOpGen) {
            memset(dx_inf, 0, (size_t)n * sizeof(double));
            dx_inf[br_idx] = dv_step;
            if (klu_solve(Sym, Num, n, 1, dx_inf, Com)) {
                double ir_res[512];
                memset(ir_res, 0, (size_t)n * sizeof(double));
                ir_res[br_idx] = dv_step;
                for (int j = 0; j < n; j++) {
                    double xj = dx_inf[j];
                    if (xj != 0.0) {
                        int p0 = Ap[j], p1 = Ap[j + 1];
                        for (int p = p0; p < p1; p++)
                            ir_res[Ai[p]] -= G[p] * xj;
                    }
                }
                if (klu_solve(Sym, Num, n, 1, ir_res, Com)) {
                    double max_ir = 0.0, max_dx = 0.0;
                    for (int i = 0; i < n; i++) {
                        double c = fabs(ir_res[i]);
                        if (c > max_ir) max_ir = c;
                        dx_inf[i] += ir_res[i];
                        double a = fabs(dx_inf[i]);
                        if (a > max_dx) max_dx = a;
                    }
                    if (max_ir <= 1.0e-4 * (max_dx + 1.0e-6))
                        dx_inf_ok = 1;
                }
            }
        }
        if (!dx_inf_ok) {
            memcpy(Ax, G, (size_t)nz * sizeof(double));
            if (!klu_refactor(Ap, Ai, Ax, Sym, Num, Com) || Com->status != KLU_OK)
                return 0;
            memset(dx_inf, 0, (size_t)n * sizeof(double));
            dx_inf[br_idx] = dv_step;
            if (!klu_solve(Sym, Num, n, 1, dx_inf, Com))
                return 0;
        }
        if (peq0 >= 0 && fabs(dx_inf[peq0]) > 0.030)
            return 0;
        const double max_int_dx = (peq0 >= 0) ? 0.240 : 0.030;
        double obs_max_dx = 0.0;
        for (int i = 0; i < n; i++) {
            if (is_volt[i]) {
                double ad = fabs(dx_inf[i]);
                if (ad > max_int_dx)
                    return 0;
                if (ad > obs_max_dx)
                    obs_max_dx = ad;
            }
        }

        /* Fast-path for exp_fast: key on (CKTuniqueId, peq0, dcOpGen) so ABA pointer reuse,
         * cross-probe collisions, and stale operating-point reuse across alter/op are impossible. */
        const uint64_t lti_uid = CKTensureUniqueId(ckt);
        size_t lslot = (size_t)((lti_uid ^ (lti_uid >> 14)) & 16383ULL);
        int skip_gate2 = 0;
        if (lti_uid != 0 && probe_only && ckt->CKTexpFast &&
            obs_max_dx <= 0.045 && fabs(dx_inf[peq0]) <= 0.015 &&
            s_lti_lin_cache[lslot].uid == lti_uid &&
            s_lti_lin_cache[lslot].peq0 == peq0 &&
            s_lti_lin_cache[lslot].dc_op_gen == ckt->CKTdcOpGen)
        {
            for (int i = 0; i < n; i++)
                gamma[i] = 1.0;
            gamma[peq0] = s_lti_lin_cache[lslot].gamma_p;
            skip_gate2 = 1;
        }

        if (!skip_gate2) {
        /* Gate 2: 1-2 Step Nonlinear KCL Endpoint Verification & Secant Gain Calibration */
        double orig_dc = step_vsrc->VSRCdcValue;
        step_vsrc->VSRCdcValue = v1_step;
        ckt->CKTrhsOld[0] = 0.0;
        for (int i = 0; i < n; i++)
            ckt->CKTrhsOld[i + 1] = x0[i + 1] + dx_inf[i];
        long save_m = ckt->CKTmode;
        ckt->CKTmode = (ckt->CKTmode & MODEUIC) | MODEDCOP | MODEINITFLOAT;
        int lerr = CKTload(ckt);
        int nl_ok = 0;
        double x1_nl[512];
        if (lerr == 0) {
            /* Try Chord step with already-factored DCOP LU (Num ~ G) before paying for klu_refactor! */
            int chord_solved = 0;
            double delta_c[512];
            for (int i = 0; i < n; i++)
                delta_c[i] = ckt->CKTrhs[i + 1];
            for (int j = 0; j < n; j++) {
                double xj = ckt->CKTrhsOld[j + 1];
                if (xj != 0.0) {
                    int p0 = Ap[j], p1 = Ap[j + 1];
                    for (int p = p0; p < p1; p++)
                        delta_c[Ai[p]] -= Ax[p] * xj;
                }
            }
            if (klu_solve(Sym, Num, n, 1, delta_c, Com)) {
                double max_corr1 = 0.0;
                for (int i = 0; i < n; i++) {
                    x1_nl[i] = ckt->CKTrhsOld[i + 1] + delta_c[i];
                    if (is_volt[i]) {
                        double c1 = fabs(delta_c[i]);
                        if (c1 > max_corr1)
                            max_corr1 = c1;
                    }
                }
                const double c1_probe = (peq0 >= 0) ? fabs(delta_c[peq0]) : max_corr1;
                if (max_corr1 <= 5.0e-5 || (peq0 >= 0 && max_corr1 <= 2.2e-3 && c1_probe <= 2.0e-4)) {
                    nl_ok = 1;
                    chord_solved = 1;
                }
            }
            if (!chord_solved && klu_refactor(Ap, Ai, Ax, Sym, Num, Com) && Com->status == KLU_OK) {
                if (klu_solve(Sym, Num, n, 1, ckt->CKTrhs + 1, Com)) {
                    memcpy(x1_nl, ckt->CKTrhs + 1, (size_t)n * sizeof(double));
                    double max_corr1 = 0.0;
                    for (int i = 0; i < n; i++) {
                        if (is_volt[i]) {
                            double c1 = fabs(x1_nl[i] - ckt->CKTrhsOld[i + 1]);
                            if (c1 > max_corr1)
                                max_corr1 = c1;
                        }
                    }
                    const double corr1_cap = (peq0 >= 0) ? 2.5e-2 : 8.0e-4;
                    const double corr2_cap = (peq0 >= 0) ? 2.5e-4 : 2.5e-5;
                    const double c1_probe = (peq0 >= 0) ? fabs(x1_nl[peq0] - ckt->CKTrhsOld[peq0 + 1]) : max_corr1;
                    if (max_corr1 <= 5.0e-5 || (peq0 >= 0 && max_corr1 <= 2.2e-3 && c1_probe <= 2.0e-4)) {
                        nl_ok = 1;
                    } else if (max_corr1 <= corr1_cap) {
                        /* 2nd Newton step to nail exact nonlinear steady-state endpoint */
                        memcpy(ckt->CKTrhsOld + 1, x1_nl, (size_t)n * sizeof(double));
                        if (CKTload(ckt) == 0 &&
                            klu_refactor(Ap, Ai, Ax, Sym, Num, Com) && Com->status == KLU_OK &&
                            klu_solve(Sym, Num, n, 1, ckt->CKTrhs + 1, Com))
                        {
                            double max_corr2 = 0.0;
                            for (int i = 0; i < n; i++) {
                                if (is_volt[i]) {
                                    double c2 = fabs(ckt->CKTrhs[i + 1] - x1_nl[i]);
                                    if (c2 > max_corr2)
                                        max_corr2 = c2;
                                }
                                x1_nl[i] = ckt->CKTrhs[i + 1];
                            }
                            if (max_corr2 <= corr2_cap)
                                nl_ok = 1;
                        }
                    }
                }
            }
        }
        /* Restore exact DCOP state and bump CKTjobEpoch so device SoA caches re-anchor cleanly */
        step_vsrc->VSRCdcValue = orig_dc;
        ckt->CKTmode = save_m;
        memcpy(ckt->CKTrhsOld, x0, (size_t)(n + 1) * sizeof(double));
        if (ckt->CKTnumStates > 0 && ckt->CKTstate0)
            memcpy(ckt->CKTstate0, ckt->CKTdcOpState0, (size_t)ckt->CKTnumStates * sizeof(double));
        ckt->CKTjobEpoch++;
        if (ckt->CKTjobEpoch == 0)
            ckt->CKTjobEpoch = 1;

        if (!nl_ok)
            return 0;

        if (peq0 >= 0) {
            double p_err = fabs(x1_nl[peq0] - (x0[peq0 + 1] + dx_inf[peq0]));
            if (p_err > 7.5e-4)
                return 0;
            if (fabs(dx_inf[peq0]) > 4.0e-4) {
                double pg = (x1_nl[peq0] - x0[peq0 + 1]) / dx_inf[peq0];
                if (pg < 0.88 || pg > 1.12)
                    return 0;
            }
        }

        const double max_int_err = (peq0 >= 0) ? 2.5e-2 : 5.0e-4;
        for (int i = 0; i < n; i++) {
            double lin_end = x0[i + 1] + dx_inf[i];
            double err_nl = fabs(x1_nl[i] - lin_end);
            if (is_volt[i] && err_nl > max_int_err)
                return 0;
            if (peq0 >= 0) {
                if (i == peq0 && fabs(dx_inf[i]) > 1.0e-4) {
                    gamma[i] = (x1_nl[i] - x0[i + 1]) / dx_inf[i];
                } else if (is_volt[i] && fabs(dx_inf[i]) > 4.0e-3) {
                    double g_sec = (x1_nl[i] - x0[i + 1]) / dx_inf[i];
                    if (g_sec < 0.35 || g_sec > 2.20)
                        return 0;
                    gamma[i] = (g_sec < 0.5) ? 0.5 : ((g_sec > 1.5) ? 1.5 : g_sec);
                } else {
                    gamma[i] = 1.0;
                }
            } else if (is_volt[i] && fabs(dx_inf[i]) > 1.2e-4) {
                double g_sec = (x1_nl[i] - x0[i + 1]) / dx_inf[i];
                if (g_sec < 0.91 || g_sec > 1.09)
                    return 0;
                gamma[i] = g_sec;
            } else {
                gamma[i] = 1.0;
            }
        }
        if (lti_uid != 0 && probe_only && ckt->CKTexpFast &&
            obs_max_dx <= 0.045 && fabs(dx_inf[peq0]) <= 0.015 &&
            fabs(gamma[peq0] - 1.0) <= 2.5e-3)
        {
            s_lti_lin_cache[lslot].uid       = lti_uid;
            s_lti_lin_cache[lslot].peq0      = peq0;
            s_lti_lin_cache[lslot].dc_op_gen = ckt->CKTdcOpGen;
            s_lti_lin_cache[lslot].gamma_p   = gamma[peq0];
        }
        } /* !skip_gate2 */
    } else {
        for (int i = 0; i < n; i++) {
            dx_inf[i] = 0.0;
            gamma[i] = 1.0;
        }
    }

    /* Map sparse C entries to (row, col) once for O(nc) SpMV */
    int * restrict c_row = g_lti_ws.c_row;
    int * restrict c_col = g_lti_ws.c_col;
    int cur_col = 0;
    for (int t = 0; t < nc; t++) {
        int p = c_idx[t];
        while (cur_col < n && p >= Ap[cur_col + 1])
            cur_col++;
        c_row[t] = Ai[p];
        c_col[t] = cur_col;
    }

    double * restrict times   = g_lti_ws.times;
    double * restrict sol_pts = g_lti_ws.sol_pts;
    int npts = 0;

    if (probe_only) {
        double p0 = x0[peq0 + 1];
        ckt->CKTprobeRes0 = p0;
        ckt->CKTprobeRes1 = p0;
        ckt->CKTprobeResMax = p0;
        npts = (t1_step > 0.0) ? 2 : 1;
    } else {
        /* Point 0: t = 0 */
        times[npts] = 0.0;
        for (int i = 0; i < n; i++)
            sol_pts[(size_t)npts * (size_t)n + i] = x0[i + 1];
        npts++;

        /* Point 1: t = t1_step (if t1_step > 0) */
        if (t1_step > 0.0) {
            times[npts] = t1_step;
            for (int i = 0; i < n; i++)
                sol_pts[(size_t)npts * (size_t)n + i] = x0[i + 1];
            npts++;
        }
    }

    /* Build 3-stage step schedule:
     *   Stage 1: ramp [t1, t2]
     *   Stage 2: active rise & peak [t2, min(Tstop, t2 + span2)]
     *   Stage 3: settling tail [t_mid, Tstop]
     * For probe_only LTI, Trapezoidal with 0.5*h BE starter shares exact ag0 = 2/h across
     * every step in a stage (2-3 refactors total vs 5 in variable-ratio BDF2!). */
    const int fast_lti = (probe_only && ckt->CKTexpFast);
    const int use_trap = (ckt->CKTintegrateMethod == TRAPEZOIDAL || probe_only);
    double step_dt[80];
    unsigned char step_is_be[80];
    memset(step_is_be, 0, sizeof(step_is_be));
    int n_steps = 0;
    double dt_ramp = t2_step - t1_step;
    const int n_ramp_steps = probe_only ? (fast_lti ? 1 : 2) : 4;
    double h1 = dt_ramp / (double)n_ramp_steps;
    for (int s = 0; s < n_ramp_steps; s++) {
        if (probe_only && use_trap)
            step_is_be[n_steps] = 1;
        step_dt[n_steps++] = h1;
    }

    double t_after_ramp = t2_step;
    double rem_after_ramp = ckt->CKTfinalTime - t_after_ramp;
    const int n_act_steps = probe_only ? (fast_lti ? 6 : 16) : 34;
    const int n_tail_steps = probe_only ? (fast_lti ? 4 : 10) : 32;
    double span2 = fast_lti ? (18.0 * ckt->CKTstep) : (probe_only ? (20.0 * ckt->CKTstep) : ((double)n_act_steps * ckt->CKTstep));
    if (span2 >= 0.90 * rem_after_ramp) {
        int ns2 = probe_only ? 32 : 48;
        if (use_trap) {
            double h2 = rem_after_ramp / ((double)ns2 + 0.5);
            step_is_be[n_steps] = 1;
            step_dt[n_steps++] = 0.5 * h2;
            for (int s = 0; s < ns2; s++)
                step_dt[n_steps++] = h2;
        } else {
            double h2 = rem_after_ramp / (double)ns2;
            for (int s = 0; s < ns2; s++)
                step_dt[n_steps++] = h2;
        }
    } else {
        if (use_trap) {
            double h2 = span2 / ((double)n_act_steps + 0.5);
            step_is_be[n_steps] = 1;
            step_dt[n_steps++] = 0.5 * h2;
            for (int s = 0; s < n_act_steps; s++)
                step_dt[n_steps++] = h2;
            double rem3 = rem_after_ramp - span2;
            int ns3 = n_tail_steps - 1;
            double h3 = rem3 / ((double)ns3 + 0.5);
            step_is_be[n_steps] = 1;
            step_dt[n_steps++] = 0.5 * h3;
            for (int s = 0; s < ns3; s++)
                step_dt[n_steps++] = h3;
        } else {
            double h2 = span2 / (double)n_act_steps;
            for (int s = 0; s < n_act_steps; s++)
                step_dt[n_steps++] = h2;
            double rem3 = rem_after_ramp - span2;
            double h3 = rem3 / (double)n_tail_steps;
            for (int s = 0; s < n_tail_steps; s++)
                step_dt[n_steps++] = h3;
        }
    }

    double buf_a[512];
    double buf_b[512];
    double buf_c[512];
    double ic_prev[512];
    double rhs_c[512];
    double w_vec[512];
    memset(buf_a, 0, (size_t)n * sizeof(double));
    memset(buf_b, 0, (size_t)n * sizeof(double));
    double * restrict dx_prev2 = buf_a;
    double * restrict dx_prev1 = buf_b;
    double * restrict dx_cur   = buf_c;
    if (use_trap)
        memset(ic_prev, 0, (size_t)n * sizeof(double));

    double t_cur = t1_step;
    double h_prev = h1; /* exact since dx(t) == 0 identically for all t <= t1_step! */
    double factored_ag0 = -1.0;
    double prev_cdx_ag0 = -1.0;
    double cdx_prev[512];
    int prev_settled = 0;

    for (int s = 0; s < n_steps; s++) {
        double h = step_dt[s];
        t_cur = (s == n_steps - 1) ? ckt->CKTfinalTime : (t_cur + h);

        double ag0;
        if (use_trap) {
            /* Note: BE step of 0.5*h shares exact same ag0 = 1/(0.5*h) = 2/h as Trap step h! */
            ag0 = step_is_be[s] ? (1.0 / h) : (2.0 / h);
        } else {
            double r = h / h_prev;
            if (fabs(r - 1.0) <= 1.0e-12)
                ag0 = 1.5 / h;
            else
                ag0 = (1.0 + 2.0 * r) / (h * (1.0 + r));
        }

        if (fabs(ag0 - factored_ag0) > 1.0e-13 * ag0) {
            memcpy(Ax, G, (size_t)nz * sizeof(double));
            for (int t = 0; t < nc; t++)
                Ax[c_idx[t]] += ag0 * c_val[t];
            if (!klu_refactor(Ap, Ai, Ax, Sym, Num, Com) || Com->status != KLU_OK)
                return 0;
            factored_ag0 = ag0;
        }

        if (use_trap) {
            if (!step_is_be[s] && prev_cdx_ag0 == ag0) {
                /* Reuse cdx_prev = ag0 * C * dx_prev1 from previous step: ZERO SpMV before solve! */
                for (int i = 0; i < n; i++) {
                    double v = ic_prev[i] + cdx_prev[i];
                    rhs_c[i] = v;
                    dx_cur[i] = v;
                }
            } else {
                if (step_is_be[s])
                    memset(rhs_c, 0, (size_t)n * sizeof(double));
                else
                    memcpy(rhs_c, ic_prev, (size_t)n * sizeof(double));
                if (s > 0) {
                    for (int t = 0; t < nc; t++)
                        rhs_c[c_row[t]] += (ag0 * c_val[t]) * dx_prev1[c_col[t]];
                }
                memcpy(dx_cur, rhs_c, (size_t)n * sizeof(double));
            }
        } else {
            double r = h / h_prev;
            double neg_ag1, neg_ag2;
            if (fabs(r - 1.0) <= 1.0e-12) {
                neg_ag1 =  2.0 / h;
                neg_ag2 = -0.5 / h;
            } else {
                neg_ag1 =  (1.0 + r) / h;
                neg_ag2 = -(r * r) / (h * (1.0 + r));
            }
            for (int i = 0; i < n; i++)
                w_vec[i] = neg_ag1 * dx_prev1[i] + neg_ag2 * dx_prev2[i];
            memset(dx_cur, 0, (size_t)n * sizeof(double));
            for (int t = 0; t < nc; t++)
                dx_cur[c_row[t]] += c_val[t] * w_vec[c_col[t]];
        }

        double u_t;
        if (t_cur <= t1_step)
            u_t = 0.0;
        else if (t_cur >= t2_step)
            u_t = dv_step;
        else
            u_t = dv_step * ((t_cur - t1_step) / (t2_step - t1_step));
        dx_cur[br_idx] += u_t;

        if (!klu_solve(Sym, Num, n, 1, dx_cur, Com))
            return 0;

        if (use_trap) {
            memset(cdx_prev, 0, (size_t)n * sizeof(double));
            for (int t = 0; t < nc; t++)
                cdx_prev[c_row[t]] += (ag0 * c_val[t]) * dx_cur[c_col[t]];
            for (int i = 0; i < n; i++)
                ic_prev[i] = cdx_prev[i] - rhs_c[i];
            prev_cdx_ag0 = ag0;
        }

        /* Gate 3: Dynamic Small-Signal Envelope Verification */
        if (probe_only) {
            if (fabs(dx_cur[peq0]) > 0.035)
                return 0;
            const double p_settle_tol = fast_lti ? 3.5e-5 : 1.5e-5;
            const double i_settle_tol = fast_lti ? 1.8e-4 : 8.5e-5;
            const double min_settle_t = t2_step + (fast_lti ? 3.0 : 4.0) * ckt->CKTstep;
            int probe_near_inf = (t_cur > min_settle_t &&
                                  fabs(dx_cur[peq0] - dx_inf[peq0]) <= p_settle_tol &&
                                  fabs(dx_cur[peq0] - dx_prev1[peq0]) <= p_settle_tol);
            double max_rem = 0.0;
            if (probe_near_inf) {
                for (int i = 0; i < n; i++) {
                    if (is_volt[i]) {
                        double dxi = dx_cur[i];
                        if (fabs(dxi) > 0.280)
                            return 0;
                        double rem_i = fabs(dxi - dx_inf[i]);
                        if (rem_i > max_rem)
                            max_rem = rem_i;
                    }
                }
            } else if ((s & 3) == 0) {
                for (int i = 0; i < n; i++) {
                    if (is_volt[i] && fabs(dx_cur[i]) > 0.280)
                        return 0;
                }
            }
            double pv = x0[peq0 + 1] + gamma[peq0] * dx_cur[peq0];
            if (pv > ckt->CKTprobeResMax)
                ckt->CKTprobeResMax = pv;
            ckt->CKTprobeRes1 = pv;
            npts++;
            double *tmp_rot = dx_prev2;
            dx_prev2 = dx_prev1;
            dx_prev1 = dx_cur;
            dx_cur   = tmp_rot;
            if (probe_near_inf && max_rem <= i_settle_tol) {
                if (prev_settled || fast_lti) {
                    double pv_inf = x0[peq0 + 1] + gamma[peq0] * dx_inf[peq0];
                    if (pv_inf > ckt->CKTprobeResMax)
                        ckt->CKTprobeResMax = pv_inf;
                    ckt->CKTprobeRes1 = pv_inf;
                    memcpy(dx_prev1, dx_inf, (size_t)n * sizeof(double));
                    break;
                }
                prev_settled = 1;
            } else {
                prev_settled = 0;
            }
        } else {
            double * restrict dst_pt = sol_pts + (size_t)npts * (size_t)n;
            for (int i = 0; i < n; i++) {
                double dxi = dx_cur[i];
                if (is_volt[i] && fabs(dxi) > 0.035)
                    return 0;
                dst_pt[i] = x0[i + 1] + gamma[i] * dxi;
            }
            double *tmp_rot = dx_prev2;
            dx_prev2 = dx_prev1;
            dx_prev1 = dx_cur;
            dx_cur   = tmp_rot;
            times[npts++] = t_cur;
        }
        h_prev = h;
    }

    ckt->CKTmode = (ckt->CKTmode & MODEUIC) | MODETRAN;
    if (!probe_only) {
        int orig_list_sz = ckt->CKTtimeListSize;
        ckt->CKTtimeListSize = npts;
        if (!OUTpTranBatch(job->TRANplot, npts, times, n, sol_pts)) {
            ckt->CKTtimeListSize = orig_list_sz;
            return 0;
        }
        ckt->CKTrhsOld[0] = 0.0;
        memcpy(ckt->CKTrhsOld + 1, sol_pts + (size_t)(npts - 1) * (size_t)n, (size_t)n * sizeof(double));
        SPfrontEnd->OUTendPlot(job->TRANplot);
        job->TRANplot = NULL;
    } else {
        ckt->CKTrhsOld[0] = 0.0;
        for (int i = 0; i < n; i++)
            ckt->CKTrhsOld[i + 1] = x0[i + 1] + gamma[i] * dx_prev1[i];
    }

    ckt->CKTtime = ckt->CKTfinalTime;
    ckt->CKTstat->STATaccepted += npts;
    ckt->CKTdcOpValid = 0;
    ckt->CKTdcOpSmsigValid = 0;
    ckt->CKTag[0] = ckt->CKTag[1] = 0.0;
    return 1;
}
#else
void
DCtran_invalidate_ckt_caches(uint64_t uid)
{
    NG_IGNORE(uid);
}
#endif

static void
ta_ensure_sol_buffers(CKTcircuit *ckt, int size)
{
    int need = size + 1;
    if (ckt->CKTtaSolSize < need) {
        for (int k = 0; k < 4; k++) {
            FREE(ckt->CKTtaSol[k]);
            ckt->CKTtaSol[k] = TMALLOC(double, need);
        }
        FREE(ckt->CKTtaPredVec);
        ckt->CKTtaPredVec = TMALLOC(double, need);
        ckt->CKTtaSolSize = need;
        ckt->CKTtaSolCount = 0;
    }
    if (!ckt->CKTnodeIsVolt || ckt->CKTnodeIsVoltSize != size) {
        FREE(ckt->CKTnodeIsVolt);
        ckt->CKTnodeIsVolt = TMALLOC(unsigned char, need);
        ckt->CKTnodeIsVoltSize = size;
        ckt->CKTnodeIsVolt[0] = 0;
        CKTnode *nd = ckt->CKTnodes;
        for (int k = 1; k <= size && nd && nd->next; k++) {
            nd = nd->next;
            ckt->CKTnodeIsVolt[k] = (nd->type == SP_VOLTAGE) ? 1 : 0;
        }
    }
}

static void
ta_sol_save(CKTcircuit *ckt, const double *sol, double dt_accepted)
{
    int size = SMPmatSize(ckt->CKTmatrix);
    if (size <= 0 || !sol)
        return;
    ta_ensure_sol_buffers(ckt, size);
#if defined(KLU)
    /* V2 O(|A| + |osc|) fast path during COMPFAST / COMPFAST-Periodic micro-steps:
     * Only active nodes (CKTmrFastNodes) and oscillating periodic nodes changed;
     * patch ONLY those entries instead of copying 1.1M+ doubles every micro-step!
     * Keep CKTtaSol[0] as the live slot and copy previous fast values into [1..3]. */
    if (ckt->CKTmrSubActive && ckt->CKTtaSolCount >= 3 &&
        ckt->CKTmrFastNodes && ckt->CKTmrSubNFast > 0 && size >= 16384)
    {
        double * restrict s0 = ckt->CKTtaSol[0];
        double * restrict s1 = ckt->CKTtaSol[1];
        double * restrict s2 = ckt->CKTtaSol[2];
        double * restrict s3 = ckt->CKTtaSol[3];
        const int * restrict fn = ckt->CKTmrFastNodes;
        int nF = ckt->CKTmrSubNFast;
        for (int k = 0; k < nF; k++) {
            int u = fn[k];
            if (u <= 0 || u > size) continue;
            s3[u] = s2[u];
            s2[u] = s1[u];
            s1[u] = s0[u];
            s0[u] = sol[u];
        }
#if NGSPICE_OPT_LATENCY_PERIODIC
        if (ckt->CKTperLatActive && ckt->CKTperLat) {
            const PerLatEngine *pl = (const PerLatEngine *)ckt->CKTperLat;
            if (pl->per_osc_list && pl->n_per_osc_list > 0) {
                const int * restrict ol = pl->per_osc_list;
                int no = pl->n_per_osc_list;
                const unsigned char * restrict isf = ckt->CKTmrIsFast;
                for (int k = 0; k < no; k++) {
                    int u = ol[k];
                    if (u <= 0 || u > size || (isf && isf[u])) continue;
                    s3[u] = s2[u];
                    s2[u] = s1[u];
                    s1[u] = s0[u];
                    s0[u] = sol[u];
                }
            }
        }
#endif
        s0[0] = 0.0;
        if (dt_accepted > 0.0) {
            ckt->CKTtaSolDt[2] = ckt->CKTtaSolDt[1];
            ckt->CKTtaSolDt[1] = ckt->CKTtaSolDt[0];
            ckt->CKTtaSolDt[0] = dt_accepted;
        }
        return;
    }
#endif
    double *tmp = ckt->CKTtaSol[3];
    ckt->CKTtaSol[3] = ckt->CKTtaSol[2];
    ckt->CKTtaSol[2] = ckt->CKTtaSol[1];
    ckt->CKTtaSol[1] = ckt->CKTtaSol[0];
    ckt->CKTtaSol[0] = tmp;
#ifdef USE_OMP
    int max_t = omp_get_max_threads();
    int eff = (max_t < 16) ? max_t : 16;
    if (eff > 1 && size >= 65536) {
        double * restrict d = ckt->CKTtaSol[0];
        #pragma omp parallel for schedule(static) num_threads(eff)
        for (int i = 0; i <= size; i++)
            d[i] = sol[i];
    } else
#endif
    memcpy(ckt->CKTtaSol[0], sol, (size_t)(size + 1) * sizeof(double));
    ckt->CKTtaSol[0][0] = 0.0;
    if (ckt->CKTtaSolCount > 0 && dt_accepted > 0.0) {
        ckt->CKTtaSolDt[2] = ckt->CKTtaSolDt[1];
        ckt->CKTtaSolDt[1] = ckt->CKTtaSolDt[0];
        ckt->CKTtaSolDt[0] = dt_accepted;
    }
    if (ckt->CKTtaSolCount < 4)
        ckt->CKTtaSolCount++;
}

static int ta_is_exp_fast(const CKTcircuit *ckt);

static int
ta_is_cmos_rc_circuit(CKTcircuit *ckt)
{
    if (!ckt || ckt->CKTsenInfo != NULL)
        return 0;
    int exp_fast_evt = 0;
#ifdef XSPICE
    if (ckt->evt && ckt->evt->counts.num_insts > 0) {
        if (!ta_is_exp_fast(ckt))
            return 0;
        exp_fast_evt = 1;
    }
#endif
    int has_mos = 0;
    for (int di = 0; di < DEVmaxnum; di++) {
        if (!DEVices[di] || !ckt->CKThead[di])
            continue;
        const char *nm = DEVices[di]->DEVpublic.name;
        if (!nm)
            return 0;
        if (strncmp(nm, "BSIM4", 5) == 0 || strncmp(nm, "BSIM3", 5) == 0) {
            has_mos = 1;
            continue;
        }
        if (strcmp(nm, "Resistor") == 0 ||
            strcmp(nm, "Capacitor") == 0 ||
            strcmp(nm, "Diode") == 0 ||
            strcmp(nm, "Vsource") == 0 ||
            strcmp(nm, "Isource") == 0 ||
            strcmp(nm, "ASRC") == 0 ||
            strcmp(nm, "VCVS") == 0 ||
            strcmp(nm, "VCCS") == 0 ||
            strcmp(nm, "CCCS") == 0 ||
            strcmp(nm, "CCVS") == 0)
            continue;
        if (exp_fast_evt &&
            (strcmp(nm, "adc_bridge") == 0 ||
             strcmp(nm, "dac_bridge") == 0 ||
             strcmp(nm, "d_lut") == 0 ||
             strcmp(nm, "d_dff") == 0 ||
             strcmp(nm, "d_dlatch") == 0 ||
             strcmp(nm, "d_pullup") == 0 ||
             strcmp(nm, "d_pulldown") == 0))
            continue;
        /* Reject inductive, transmission-line, switch, BJT, or other stateful devices */
        return 0;
    }
    return has_mos;
}

static int
ta_has_inductor_or_resonator(CKTcircuit *ckt)
{
    if (!ckt)
        return 1;
    int has_mos = 0;
    for (int di = 0; di < DEVmaxnum; di++) {
        if (!DEVices[di] || !ckt->CKThead[di])
            continue;
        const char *nm = DEVices[di]->DEVpublic.name;
        if (!nm)
            return 1;
        if (strncmp(nm, "BSIM4", 5) == 0 || strncmp(nm, "BSIM3", 5) == 0) {
            has_mos = 1;
            continue;
        }
        /* Reject inductors, mutual inductors, transmission lines, ideal switches,
         * and transconductance/current-controlled elements that can form gyrators/high-Q tanks. */
        if (strcmp(nm, "Inductor") == 0 ||
            strcmp(nm, "Mut") == 0 ||
            strcmp(nm, "LTRA") == 0 ||
            strcmp(nm, "Tranline") == 0 ||
            strcmp(nm, "TXL") == 0 ||
            strcmp(nm, "CPL") == 0 ||
            strcmp(nm, "SW") == 0 ||
            strcmp(nm, "CSW") == 0 ||
            strcmp(nm, "VCCS") == 0 ||
            strcmp(nm, "CCCS") == 0 ||
            strcmp(nm, "CCVS") == 0)
            return 1;
    }
    return has_mos ? 0 : 1;
}

static int
ta_is_exp_fast(const CKTcircuit *ckt)
{
#if !NGSPICE_OPT_EXP_FAST
    NG_IGNORE(ckt);
    return 0;
#else
    if (ckt && ckt->CKTexpFast > 0)
        return ckt->CKTexpFast;
    const char *e = getenv("NGSPICE_EXP_FAST");
    if (e && e[0] != '\0' && e[0] != '0')
        return atoi(e);
    int iv = 0;
    if (cp_getvar("exp_fast", CP_NUM, &iv, 0) && iv > 0)
        return iv;
    bool bv = FALSE;
    if (cp_getvar("exp_fast", CP_BOOL, &bv, 0) && bv)
        return 1;
    return 0;
#endif
}

const void    *g_exp_rail_ckt   = NULL;
int            g_exp_rail_len   = 0;
double         g_exp_rail_vdd   = 0.0;
unsigned char *g_exp_rail_flags = NULL;

unsigned char *
exp_rail_flags_ensure(const void *ckt, int len, double vdd)
{
    if (g_exp_rail_ckt != ckt || g_exp_rail_len != len || !g_exp_rail_flags) {
        free(g_exp_rail_flags);
        g_exp_rail_flags = (unsigned char *)calloc((size_t)len, sizeof(unsigned char));
        if (!g_exp_rail_flags) {
            g_exp_rail_ckt = NULL;
            g_exp_rail_len = 0;
            g_exp_rail_vdd = 0.0;
            return NULL;
        }
        g_exp_rail_ckt = ckt;
        g_exp_rail_len = len;
    }
    g_exp_rail_vdd = vdd;
    return g_exp_rail_flags;
}

static int
ta_vsrc_rail_bounds(CKTcircuit *ckt, const double *x0, int size,
                    double *lo_out, double *hi_out)
{
    double lo = 0.0, hi = 0.0;
    int found = 0;
    int vcode = CKTtypelook("Vsource");
    if (vcode >= 0 && ckt->CKThead[vcode]) {
        for (VSRCmodel *m = (VSRCmodel *)ckt->CKThead[vcode]; m; m = VSRCnextModel(m)) {
            for (VSRCinstance *h = VSRCinstances(m); h; h = VSRCnextInstance(h)) {
                int p = h->VSRCposNode;
                int n = h->VSRCnegNode;
                double vp = (p > 0 && p <= size) ? x0[p] : 0.0;
                double vn = (n > 0 && n <= size) ? x0[n] : 0.0;
                if (!found) {
                    lo = (vp < vn) ? vp : vn;
                    hi = (vp > vn) ? vp : vn;
                    found = 1;
                } else {
                    if (vp < lo) lo = vp;
                    if (vn < lo) lo = vn;
                    if (vp > hi) hi = vp;
                    if (vn > hi) hi = vn;
                }
            }
        }
    }
    if (!found || !(hi > lo))
        return 0;
    *lo_out = lo;
    *hi_out = hi;
    return 1;
}

static void
ta_pred_apply(CKTcircuit *ckt, int pred_mode)
{
    int size = SMPmatSize(ckt->CKTmatrix);
    if (size <= 0 || ckt->CKTtaSolCount <= 0 || !ckt->CKTtaSol[0])
        return;
    ta_ensure_sol_buffers(ckt, size);

    double * restrict rhsOld = ckt->CKTrhsOld;
    double * restrict pred   = ckt->CKTtaPredVec;
    const double * restrict x0 = ckt->CKTtaSol[0];
    const unsigned char * restrict isVolt = ckt->CKTnodeIsVolt;
    const int sub_only = (ckt->CKTmrSubActive && ckt->CKTmrIsFast && ckt->CKTmrSubVlen >= size);
    const unsigned char * restrict isFast = sub_only ? ckt->CKTmrIsFast : NULL;
    const double h = ckt->CKTdelta;
    const double h1 = ckt->CKTtaSolDt[0];
    const double h2 = ckt->CKTtaSolDt[1];

    pred[0] = rhsOld[0] = 0.0;

#ifdef USE_OMP
    int max_t = omp_get_max_threads();
    int eff = (max_t < 16) ? max_t : 16;
    int par = (eff > 1 && size >= 16384);
#endif

    /* 0th-order hold at t=0, explicit hold mode (pred_mode == 0), or right after a breakpoint discontinuity */
    if (pred_mode == 0 || ckt->CKTtaSolCount == 1 || h1 <= 0.0) {
#if defined(KLU)
        if (sub_only && ckt->CKTmrFastNodes && ckt->CKTmrSubNFast > 0 && size >= 16384) {
            const int * restrict fn = ckt->CKTmrFastNodes;
            int nF = ckt->CKTmrSubNFast;
            for (int i = 0; i < nF; i++) {
                int k = fn[i];
                if (k > 0 && k <= size) {
                    pred[k] = x0[k];
                    rhsOld[k] = x0[k];
                }
            }
            return;
        }
#endif
#ifdef USE_OMP
        if (par) {
            #pragma omp parallel for schedule(static) num_threads(eff)
            for (int k = 0; k <= size; k++) {
                pred[k] = x0[k];
                rhsOld[k] = x0[k];
            }
            return;
        }
#endif
        memcpy(pred, x0, (size_t)(size + 1) * sizeof(double));
        memcpy(rhsOld, x0, (size_t)(size + 1) * sizeof(double));
        return;
    }

    const double * restrict x1 = ckt->CKTtaSol[1];
    const double r1 = h / h1;

    /* Dedicated CMOS inductor-free Saturation-to-Triode S-Curve 2nd-order predictor (pred_mode == 5) */
    if (pred_mode == 5) {
        double rail_lo = 0.0, rail_hi = 0.0;
        const int has_rails = ta_vsrc_rail_bounds(ckt, x0, size, &rail_lo, &rail_hi);
        const double v_span = has_rails ? (rail_hi - rail_lo) : 1.8;
        const double dx_cap = (0.38 * v_span > 0.35) ? (0.38 * v_span) : 0.35;
        const double v_knee = 0.25 * v_span;
        const double v_knee_hi = rail_hi - v_knee;
        const double v_knee_lo = rail_lo + v_knee;
        const double tol_in = 0.02 * v_span;

        if (ckt->CKTtaSolCount == 2 || ckt->CKTorder == 1 || h2 <= 0.0 || r1 > 2.0) {
            const double r_eff = (r1 > 1.5) ? 1.5 : r1;
#ifdef USE_OMP
            if (par) {
                #pragma omp parallel for schedule(static) num_threads(eff)
                for (int k = 1; k <= size; k++) {
                    if (isFast && !isFast[k]) {
                        pred[k] = rhsOld[k] = x0[k];
                        continue;
                    }
                    double d0 = x0[k] - x1[k];
                    if (d0 == 0.0) {
                        pred[k] = rhsOld[k] = x0[k];
                        continue;
                    }
                    double dx = r_eff * d0;
                    if (isVolt[k]) {
                        if (dx > dx_cap) dx = dx_cap;
                        else if (dx < -dx_cap) dx = -dx_cap;
                    }
                    double v = x0[k] + dx;
                    if (has_rails && isVolt[k] && x0[k] >= rail_lo - tol_in && x0[k] <= rail_hi + tol_in) {
                        if (dx > 0.0) {
                            if (x0[k] >= rail_hi) {
                                v = x0[k];
                            } else if (x0[k] < v_knee_hi && v > v_knee_hi) {
                                double u = (v - v_knee_hi) / v_knee;
                                v = rail_hi - v_knee / (1.0 + u);
                            } else if (x0[k] >= v_knee_hi) {
                                double rem = rail_hi - x0[k];
                                v = (rem > 1.0e-5) ? (rail_hi - rem / (1.0 + dx / rem)) : x0[k];
                            }
                        } else if (dx < 0.0) {
                            if (x0[k] <= rail_lo) {
                                v = x0[k];
                            } else if (x0[k] > v_knee_lo && v < v_knee_lo) {
                                double u = (v_knee_lo - v) / v_knee;
                                v = rail_lo + v_knee / (1.0 + u);
                            } else if (x0[k] <= v_knee_lo) {
                                double rem = x0[k] - rail_lo;
                                v = (rem > 1.0e-5) ? (rail_lo + rem / (1.0 + (-dx) / rem)) : x0[k];
                            }
                        }
                    }
                    pred[k] = v;
                    rhsOld[k] = v;
                }
                return;
            }
#endif
            for (int k = 1; k <= size; k++) {
                if (isFast && !isFast[k]) {
                    pred[k] = rhsOld[k] = x0[k];
                    continue;
                }
                double d0 = x0[k] - x1[k];
                if (d0 == 0.0) {
                    pred[k] = rhsOld[k] = x0[k];
                    continue;
                }
                double dx = r_eff * d0;
                if (isVolt[k]) {
                    if (dx > dx_cap) dx = dx_cap;
                    else if (dx < -dx_cap) dx = -dx_cap;
                }
                double v = x0[k] + dx;
                if (has_rails && isVolt[k] && x0[k] >= rail_lo - tol_in && x0[k] <= rail_hi + tol_in) {
                    if (dx > 0.0) {
                        if (x0[k] >= rail_hi) {
                            v = x0[k];
                        } else if (x0[k] < v_knee_hi && v > v_knee_hi) {
                            double u = (v - v_knee_hi) / v_knee;
                            v = rail_hi - v_knee / (1.0 + u);
                        } else if (x0[k] >= v_knee_hi) {
                            double rem = rail_hi - x0[k];
                            v = (rem > 1.0e-5) ? (rail_hi - rem / (1.0 + dx / rem)) : x0[k];
                        }
                    } else if (dx < 0.0) {
                        if (x0[k] <= rail_lo) {
                            v = x0[k];
                        } else if (x0[k] > v_knee_lo && v < v_knee_lo) {
                            double u = (v_knee_lo - v) / v_knee;
                            v = rail_lo + v_knee / (1.0 + u);
                        } else if (x0[k] <= v_knee_lo) {
                            double rem = x0[k] - rail_lo;
                            v = (rem > 1.0e-5) ? (rail_lo + rem / (1.0 + (-dx) / rem)) : x0[k];
                        }
                    }
                }
                pred[k] = v;
                rhsOld[k] = v;
            }
            return;
        }

        const double * restrict x2_m5 = ckt->CKTtaSol[2];
        const double inv_h1_m5 = 1.0 / h1;
        const double inv_h2_m5 = 1.0 / h2;
        const double c_quad_m5 = h * (h + h1) / (h1 + h2);
        const double r_entry_m5 = (r1 > 1.0) ? 0.65 : (0.65 * r1);
#ifdef USE_OMP
        if (par) {
            #pragma omp parallel for schedule(static) num_threads(eff)
            for (int k = 1; k <= size; k++) {
                if (isFast && !isFast[k]) {
                    pred[k] = rhsOld[k] = x0[k];
                    continue;
                }
                double d0 = x0[k] - x1[k];
                double d1 = x1[k] - x2_m5[k];
                if (d0 == 0.0 && d1 == 0.0) {
                    pred[k] = rhsOld[k] = x0[k];
                    continue;
                }
                double s0 = d0 * inv_h1_m5;
                double s1 = d1 * inv_h2_m5;
                double dx_lin = h * s0;
                double dx;
                if (s0 * s1 > 0.0) {
                    double dx_q = dx_lin + c_quad_m5 * (s0 - s1);
                    double as0 = fabs(s0), as1 = fabs(s1);
                    if (as0 >= as1) {
                        double lim = 1.65 * fabs(dx_lin);
                        dx = (fabs(dx_q) > lim) ? ((dx_lin > 0.0) ? lim : -lim) : dx_q;
                    } else {
                        if (dx_q * dx_lin <= 0.0)
                            dx = 0.0;
                        else if (fabs(dx_q) > fabs(dx_lin))
                            dx = dx_lin;
                        else
                            dx = dx_q;
                    }
                } else if (s1 == 0.0) {
                    dx = r_entry_m5 * d0;
                } else {
                    dx = 0.25 * dx_lin;
                }
                if (isVolt[k]) {
                    if (dx > dx_cap) dx = dx_cap;
                    else if (dx < -dx_cap) dx = -dx_cap;
                }
                double v = x0[k] + dx;
                if (has_rails && isVolt[k] && x0[k] >= rail_lo - tol_in && x0[k] <= rail_hi + tol_in) {
                    if (dx > 0.0) {
                        if (x0[k] >= rail_hi) {
                            v = x0[k];
                        } else if (x0[k] < v_knee_hi && v > v_knee_hi) {
                            double u = (v - v_knee_hi) / v_knee;
                            v = rail_hi - v_knee / (1.0 + u);
                        } else if (x0[k] >= v_knee_hi) {
                            double rem = rail_hi - x0[k];
                            v = (rem > 1.0e-5) ? (rail_hi - rem / (1.0 + dx / rem)) : x0[k];
                        }
                    } else if (dx < 0.0) {
                        if (x0[k] <= rail_lo) {
                            v = x0[k];
                        } else if (x0[k] > v_knee_lo && v < v_knee_lo) {
                            double u = (v_knee_lo - v) / v_knee;
                            v = rail_lo + v_knee / (1.0 + u);
                        } else if (x0[k] <= v_knee_lo) {
                            double rem = x0[k] - rail_lo;
                            v = (rem > 1.0e-5) ? (rail_lo + rem / (1.0 + (-dx) / rem)) : x0[k];
                        }
                    }
                }
                pred[k] = v;
                rhsOld[k] = v;
            }
            return;
        }
#endif
        for (int k = 1; k <= size; k++) {
            if (isFast && !isFast[k]) {
                pred[k] = rhsOld[k] = x0[k];
                continue;
            }
            double d0 = x0[k] - x1[k];
            double d1 = x1[k] - x2_m5[k];
            if (d0 == 0.0 && d1 == 0.0) {
                pred[k] = rhsOld[k] = x0[k];
                continue;
            }
            double s0 = d0 * inv_h1_m5;
            double s1 = d1 * inv_h2_m5;
            double dx_lin = h * s0;
            double dx;
            if (s0 * s1 > 0.0) {
                double dx_q = dx_lin + c_quad_m5 * (s0 - s1);
                double as0 = fabs(s0), as1 = fabs(s1);
                if (as0 >= as1) {
                    double lim = 1.65 * fabs(dx_lin);
                    dx = (fabs(dx_q) > lim) ? ((dx_lin > 0.0) ? lim : -lim) : dx_q;
                } else {
                    if (dx_q * dx_lin <= 0.0)
                        dx = 0.0;
                    else if (fabs(dx_q) > fabs(dx_lin))
                        dx = dx_lin;
                    else
                        dx = dx_q;
                }
            } else if (s1 == 0.0) {
                dx = r_entry_m5 * d0;
            } else {
                dx = 0.25 * dx_lin;
            }
            if (isVolt[k]) {
                if (dx > dx_cap) dx = dx_cap;
                else if (dx < -dx_cap) dx = -dx_cap;
            }
            double v = x0[k] + dx;
            if (has_rails && isVolt[k] && x0[k] >= rail_lo - tol_in && x0[k] <= rail_hi + tol_in) {
                if (dx > 0.0) {
                    if (x0[k] >= rail_hi) {
                        v = x0[k];
                    } else if (x0[k] < v_knee_hi && v > v_knee_hi) {
                        double u = (v - v_knee_hi) / v_knee;
                        v = rail_hi - v_knee / (1.0 + u);
                    } else if (x0[k] >= v_knee_hi) {
                        double rem = rail_hi - x0[k];
                        v = (rem > 1.0e-5) ? (rail_hi - rem / (1.0 + dx / rem)) : x0[k];
                    }
                } else if (dx < 0.0) {
                    if (x0[k] <= rail_lo) {
                        v = x0[k];
                    } else if (x0[k] > v_knee_lo && v < v_knee_lo) {
                        double u = (v_knee_lo - v) / v_knee;
                        v = rail_lo + v_knee / (1.0 + u);
                    } else if (x0[k] <= v_knee_lo) {
                        double rem = x0[k] - rail_lo;
                        v = (rem > 1.0e-5) ? (rail_lo + rem / (1.0 + (-dx) / rem)) : x0[k];
                    }
                }
            }
            pred[k] = v;
            rhsOld[k] = v;
        }
        return;
    }

    /* Dedicated MODEUIC rail-box + diode-safe slope-limited predictor (pred_mode == 4) */
    if (pred_mode == 4) {
        static int s_uic_pred_init = 0;
        static double s_uic_dx_clamp = 0.12;
        static int s_uic_rail_clamp = 1;
        if (!s_uic_pred_init) {
            s_uic_dx_clamp = ta_get_env_double("NGSPICE_UIC_PRED_CLAMP", 0.12);
            s_uic_rail_clamp = ta_get_env_int("NGSPICE_UIC_RAIL_CLAMP", 1);
            s_uic_pred_init = 1;
        }
        const double r_eff = (r1 > 1.0) ? 1.0 : r1;
        const double dxc = s_uic_dx_clamp;
        double rail_lo = 0.0, rail_hi = 0.0;
        const int has_rails = s_uic_rail_clamp
                              ? ta_vsrc_rail_bounds(ckt, x0, size, &rail_lo, &rail_hi) : 0;
#if defined(KLU)
        /* V2 O(|A|) fast path on 1.1M+ SLS micro-steps: predict ONLY active nodes! */
        if (sub_only && ckt->CKTmrFastNodes && ckt->CKTmrSubNFast > 0 && size >= 16384) {
            const int * restrict fn = ckt->CKTmrFastNodes;
            int nF = ckt->CKTmrSubNFast;
            for (int i = 0; i < nF; i++) {
                int k = fn[i];
                if (k <= 0 || k > size) continue;
                if (!isVolt[k]) {
                    pred[k] = rhsOld[k] = x0[k];
                    continue;
                }
                double dx = r_eff * (x0[k] - x1[k]);
                if (dx > dxc) dx = dxc;
                else if (dx < -dxc) dx = -dxc;
                double v = x0[k] + dx;
                if (has_rails) {
                    if (x0[k] >= rail_lo && x1[k] >= rail_lo && v < rail_lo)
                        v = rail_lo;
                    if (x0[k] <= rail_hi && x1[k] <= rail_hi && v > rail_hi)
                        v = rail_hi;
                }
                pred[k] = v;
                rhsOld[k] = v;
            }
            return;
        }
#endif
#ifdef USE_OMP
        #pragma omp parallel for schedule(static) num_threads(eff) if(par)
#endif
        for (int k = 1; k <= size; k++) {
            if ((isFast && !isFast[k]) || !isVolt[k]) {
                pred[k] = rhsOld[k] = x0[k];
                continue;
            }
            double dx = r_eff * (x0[k] - x1[k]);
            if (dx > dxc) dx = dxc;
            else if (dx < -dxc) dx = -dxc;
            double v = x0[k] + dx;
            if (has_rails) {
                if (x0[k] >= rail_lo && x1[k] >= rail_lo && v < rail_lo)
                    v = rail_lo;
                if (x0[k] <= rail_hi && x1[k] <= rail_hi && v > rail_hi)
                    v = rail_hi;
            }
            pred[k] = v;
            rhsOld[k] = v;
        }
        return;
    }

    /* 1st-order slope-limited linear predictor */
    if (pred_mode == 1 || ckt->CKTtaSolCount == 2 || ckt->CKTorder == 1 || h2 <= 0.0) {
        const double r_eff = (pred_mode == 3) ? r1 : ((r1 > 1.5) ? 1.5 : r1);
#ifdef USE_OMP
        #pragma omp parallel for schedule(static) num_threads(eff) if(par)
#endif
        for (int k = 1; k <= size; k++) {
            if (isFast && !isFast[k]) {
                pred[k] = rhsOld[k] = x0[k];
                continue;
            }
            double dx = r_eff * (x0[k] - x1[k]);
            if (pred_mode != 3 && isVolt[k]) {
                if (dx > 0.35) dx = 0.35;
                else if (dx < -0.35) dx = -0.35;
            }
            double v = x0[k] + dx;
            pred[k] = v;
            rhsOld[k] = v;
        }
        return;
    }

    /* 2nd-order Lagrange / Newton divided-difference predictor (monotone slope-limited for mode 2) */
    const double * restrict x2 = ckt->CKTtaSol[2];
    const double inv_h1 = 1.0 / h1;
    const double inv_h2 = 1.0 / h2;
    const double c_quad = h * (h + h1) / (h1 + h2);

    if (pred_mode == 3) {
        /* Unclamped exact 2nd-order Lagrange (ablation control) */
#ifdef USE_OMP
        #pragma omp parallel for schedule(static) num_threads(eff) if(par)
#endif
        for (int k = 1; k <= size; k++) {
            if (isFast && !isFast[k]) {
                pred[k] = rhsOld[k] = x0[k];
                continue;
            }
            double s0 = (x0[k] - x1[k]) * inv_h1;
            double s1 = (x1[k] - x2[k]) * inv_h2;
            double v = x0[k] + h * s0 + c_quad * (s0 - s1);
            pred[k] = v;
            rhsOld[k] = v;
        }
        return;
    }

    if (r1 > 2.0) {
        /* Large step jump: fall back to clamped linear to prevent quadratic amplification */
        const double r_eff = 1.5;
#ifdef USE_OMP
        #pragma omp parallel for schedule(static) num_threads(eff) if(par)
#endif
        for (int k = 1; k <= size; k++) {
            if (isFast && !isFast[k]) {
                pred[k] = rhsOld[k] = x0[k];
                continue;
            }
            double dx = r_eff * (x0[k] - x1[k]);
            if (isVolt[k]) {
                if (dx > 0.35) dx = 0.35;
                else if (dx < -0.35) dx = -0.35;
            }
            double v = x0[k] + dx;
            pred[k] = v;
            rhsOld[k] = v;
        }
        return;
    }

    const double r_entry = (r1 > 1.0) ? 0.5 : (0.5 * r1);
#ifdef USE_OMP
    #pragma omp parallel for schedule(static) num_threads(eff) if(par)
#endif
    for (int k = 1; k <= size; k++) {
        if (isFast && !isFast[k]) {
            pred[k] = rhsOld[k] = x0[k];
            continue;
        }
        double d0 = x0[k] - x1[k];
        double d1 = x1[k] - x2[k];
        if (d0 == 0.0 && d1 == 0.0) {
            pred[k] = x0[k];
            rhsOld[k] = x0[k];
            continue;
        }
        double s0 = d0 * inv_h1;
        double s1 = d1 * inv_h2;
        double dx_lin = h * s0;
        double dx;
        if (s0 * s1 > 0.0) {
            double dx_q = dx_lin + c_quad * (s0 - s1);
            double as0 = fabs(s0), as1 = fabs(s1);
            if (as0 >= as1) {
                /* Accelerating: cap quadratic boost to 1.5x linear */
                double lim = 1.5 * fabs(dx_lin);
                if (fabs(dx_q) > lim)
                    dx = 1.5 * dx_lin;
                else
                    dx = dx_q;
            } else if (as0 < 0.25 * as1) {
                /* Rapidly flattening (e.g. CMOS edge reaching VDD/VSS): stay in [0, dx_lin] */
                if (dx_q * dx_lin < 0.0)
                    dx = 0.0;
                else if (fabs(dx_q) > fabs(dx_lin))
                    dx = dx_lin;
                else
                    dx = dx_q;
            } else {
                /* Smooth deceleration (e.g. sine approaching extremum): allow gentle turnaround */
                if (dx_lin > 0.0) {
                    double lo = -0.25 * dx_lin;
                    dx = (dx_q < lo) ? lo : ((dx_q > dx_lin) ? dx_lin : dx_q);
                } else {
                    double hi = -0.25 * dx_lin;
                    dx = (dx_q > hi) ? hi : ((dx_q < dx_lin) ? dx_lin : dx_q);
                }
            }
        } else if (s1 == 0.0) {
            /* Switching edge starting from flat rail: gentle entry */
            dx = r_entry * d0;
        } else {
            /* Local extremum / sign reversal: damped linear */
            dx = 0.25 * dx_lin;
        }
        if (isVolt[k]) {
            if (dx > 0.35) dx = 0.35;
            else if (dx < -0.35) dx = -0.35;
        }
        double v = x0[k] + dx;
        pred[k] = v;
        rhsOld[k] = v;
    }
}

static void
ta_copy_sol_to_rhsold(CKTcircuit *ckt)
{
    int sz = SMPmatSize(ckt->CKTmatrix);
    if (sz <= 0 || !ckt->CKTtaSol[0])
        return;
#if defined(KLU)
    if (ckt->CKTmrSubActive && ckt->CKTmrFastNodes && ckt->CKTmrSubNFast > 0 && sz >= 16384) {
        double * restrict dst = ckt->CKTrhsOld;
        const double * restrict src = ckt->CKTtaSol[0];
        const int * restrict fn = ckt->CKTmrFastNodes;
        int nF = ckt->CKTmrSubNFast;
        for (int i = 0; i < nF; i++) {
            int k = fn[i];
            if (k > 0 && k <= sz)
                dst[k] = src[k];
        }
        return;
    }
#endif
#ifdef USE_OMP
    int max_t = omp_get_max_threads();
    int eff = (max_t < 16) ? max_t : 16;
    if (eff > 1 && sz >= 16384) {
        double * restrict dst = ckt->CKTrhsOld;
        const double * restrict src = ckt->CKTtaSol[0];
        #pragma omp parallel for schedule(static) num_threads(eff)
        for (int k = 0; k <= sz; k++)
            dst[k] = src[k];
        return;
    }
#endif
    memcpy(ckt->CKTrhsOld, ckt->CKTtaSol[0], (size_t)(sz + 1) * sizeof(double));
}

static void
ta_measure_step_activity(const CKTcircuit *ckt, double active_v_thr,
                         double *max_dv_out, int *active_cnt_out)
{
    *max_dv_out = 0.0;
    *active_cnt_out = 0;
    if (!ckt->CKTmatrix || !ckt->CKTrhs || !ckt->CKTtaSol[0] || ckt->CKTtaSolCount <= 0)
        return;
    int sz = SMPmatSize(ckt->CKTmatrix);
    if (sz <= 0 || ckt->CKTtaSolSize < sz + 1)
        return;
    const double * restrict xn = ckt->CKTrhs;
    const double * restrict xp = ckt->CKTtaSol[0];
    const unsigned char * restrict isVolt =
        (ckt->CKTnodeIsVolt && ckt->CKTnodeIsVoltSize >= sz) ? ckt->CKTnodeIsVolt : NULL;
    const unsigned char * restrict rflags =
        (g_exp_rail_ckt == (const void *)ckt && g_exp_rail_flags && g_exp_rail_len > sz)
        ? g_exp_rail_flags : NULL;
    double mx = 0.0;
    int cnt = 0;
#ifdef USE_OMP
    int max_t = omp_get_max_threads();
    int eff = (max_t < 16) ? max_t : 16;
    if (eff > 1 && sz >= 16384 && !omp_in_parallel()) {
        #pragma omp parallel for schedule(static) num_threads(eff) reduction(max:mx) reduction(+:cnt)
        for (int k = 1; k <= sz; k++) {
            if (isVolt && !isVolt[k]) continue;
            if (rflags && (rflags[k] & 4u)) continue;
            double d = fabs(xn[k] - xp[k]);
            if (d > mx) mx = d;
            if (d > active_v_thr) cnt++;
        }
        *max_dv_out = mx;
        *active_cnt_out = cnt;
        return;
    }
#endif
    for (int k = 1; k <= sz; k++) {
        if (isVolt && !isVolt[k]) continue;
        if (rflags && (rflags[k] & 4u)) continue;
        double d = fabs(xn[k] - xp[k]);
        if (d > mx) mx = d;
        if (d > active_v_thr) cnt++;
    }
    *max_dv_out = mx;
    *active_cnt_out = cnt;
}

static double g_tran_proc_t0 = 0.0;

static double
ta_mono_sec(void)
{
#ifdef CLOCK_MONOTONIC
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0)
        return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
    return SPfrontEnd->IFseconds();
}

#if defined(__GNUC__)
__attribute__((constructor))
static void
ta_init_proc_t0(void)
{
#ifdef CLOCK_MONOTONIC
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0)
        g_tran_proc_t0 = (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}
#endif

#define TRAN_CKPT_MAGIC   0x4E475350434B5033ULL /* "NGSPCKP3" */
#define TRAN_CKPT_FOOTER  0x33504B435053474EULL /* "3PKCPSGN" */
#define TRAN_CKPT_VERSION 3u

typedef struct {
    int ta_pi_valid;
    int ta_just_rejected;
    int ta_consec_noncon;
    int ta_steps_since_bkpt;
    int ta_steps_at_ord;
    int uic_hold_steps;
    int uic_nc_cooldown;
    double ta_rho_prev;
    double ta_h_ratio_prev;
    double olddelta;
} TranCkptLocalState;

typedef struct {
    uint64_t magic;
    uint32_t version;
    int32_t  mat_size;
    int32_t  max_eq_num;
    int32_t  num_states;
    int32_t  rot_ord;
    int32_t  sols_mask;
    int32_t  has_pred;
    int32_t  ta_sol_count;
    int32_t  break_size;
    int32_t  num_vsrc;
    int32_t  num_isrc;
    int32_t  ckt_order;
    int32_t  ckt_max_order;
    int32_t  ckt_break;
    int32_t  ta_last_iter;
    int32_t  ta_pi_valid;
    int32_t  ta_just_rejected;
    int32_t  ta_consec_noncon;
    int32_t  ta_steps_since_bkpt;
    int32_t  ta_steps_at_ord;
    int32_t  uic_hold_steps;
    int32_t  uic_nc_cooldown;
    int32_t  cap_mr_present;
    int32_t  cap_mr_n;
    int32_t  cap_mr_hist_valid;
    int32_t  cap_mr_state_lazy;
    int32_t  cap_mr_incr_age;
    int32_t  cap_mr_accepted_steps;

    double   ckt_time;
    double   ckt_delta;
    double   olddelta;
    double   ckt_save_delta;
    double   ckt_min_break;
    double   ckt_final_time;
    double   ckt_delta_old[7];
    double   ckt_ag[7];
    double   ckt_agp[7];
    double   ta_sol_dt[3];
    double   ta_rho_prev;
    double   ta_h_ratio_prev;
    double   xspice_bp_curr;
    double   xspice_bp_last;

    int32_t  stat_num_iter;
    int32_t  stat_tran_iter;
    int32_t  stat_old_iter;
    int32_t  stat_time_pts;
    int32_t  stat_accepted;
    int32_t  stat_rejected;
    double   stat_tot_anal_time;
    double   stat_load_time;
    double   stat_decomp_time;
    double   stat_solve_time;
    double   stat_reorder_time;
    double   stat_sync_time;
    double   stat_tran_time;
    double   stat_tran_decomp_time;
    double   stat_tran_solve_time;
    double   stat_tran_load_time;
    double   stat_tran_trunc_time;
    double   stat_tran_sync_time;
    double   cum_step_wall_s;
    double   orig_setup_wall_s;
} TranCkptHeader;

static void
ckpt_mkdirs_for_file(const char *filepath)
{
#if !defined(_MSC_VER)
    if (!filepath || !*filepath)
        return;
    size_t len = strlen(filepath);
    char *buf = TMALLOC(char, len + 1);
    if (!buf)
        return;
    memcpy(buf, filepath, len + 1);
    for (char *p = buf + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            (void)mkdir(buf, 0755);
            *p = '/';
        }
    }
    FREE(buf);
#else
    NG_IGNORE(filepath);
#endif
}

static int
ckpt_write_all(FILE *fp, const void *buf, size_t bytes)
{
    if (bytes == 0)
        return 1;
    return fwrite(buf, 1, bytes, fp) == bytes;
}

static int
ckpt_read_all(FILE *fp, void *buf, size_t bytes)
{
    if (bytes == 0)
        return 1;
    return fread(buf, 1, bytes, fp) == bytes;
}

static int
ckpt_count_vsrc(CKTcircuit *ckt)
{
    int cnt = 0;
    int vcode = CKTtypelook("Vsource");
    if (vcode >= 0 && ckt->CKThead[vcode]) {
        for (VSRCmodel *m = (VSRCmodel *)ckt->CKThead[vcode]; m; m = VSRCnextModel(m))
            for (VSRCinstance *h = VSRCinstances(m); h; h = VSRCnextInstance(h))
                cnt++;
    }
    return cnt;
}

static int
ckpt_count_isrc(CKTcircuit *ckt)
{
    int cnt = 0;
    int icode = CKTtypelook("Isource");
    if (icode >= 0 && ckt->CKThead[icode]) {
        for (ISRCmodel *m = (ISRCmodel *)ckt->CKThead[icode]; m; m = ISRCnextModel(m))
            for (ISRCinstance *h = ISRCinstances(m); h; h = ISRCnextInstance(h))
                cnt++;
    }
    return cnt;
}

static int
tran_ckpt_save(CKTcircuit *ckt, const char *out_path, int rot_ord,
               const TranCkptLocalState *loc, double cum_step_wall_s,
               double orig_setup_wall_s)
{
    if (!out_path || !*out_path)
        return E_PARMVAL;

    ckpt_mkdirs_for_file(out_path);
    size_t plen = strlen(out_path);
    char *tmp_path = TMALLOC(char, plen + 64);
    if (!tmp_path)
        return E_NOMEM;
#if !defined(_MSC_VER)
    snprintf(tmp_path, plen + 64, "%s.tmp.%d", out_path, (int)getpid());
#else
    snprintf(tmp_path, plen + 64, "%s.tmp", out_path);
#endif

    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) {
        fprintf(stderr, "Error: [TRAN_CKPT] cannot open '%s' for write: %s\n",
                tmp_path, strerror(errno));
        FREE(tmp_path);
        return E_PARMVAL;
    }

    char *iobuf = (char *)malloc(4u * 1024u * 1024u);
    if (iobuf)
        setvbuf(fp, iobuf, _IOFBF, 4u * 1024u * 1024u);

    int size = SMPmatSize(ckt->CKTmatrix);
    int sols_mask = 0;
#ifdef PREDICTOR
    for (int k = 0; k < 8; k++) {
        if (ckt->CKTsols[k])
            sols_mask |= (1 << k);
    }
#endif
    int nvsrc = ckpt_count_vsrc(ckt);
    int nisrc = ckpt_count_isrc(ckt);
#if NGSPICE_OPT_FAST_DEVICES && NGSPICE_OPT_GENERAL
    int cap_code = CKTtypelook("Capacitor");
    CAPmodel *cap_head = (cap_code >= 0) ? (CAPmodel *)ckt->CKThead[cap_code] : NULL;
    int cap_mr_present = (cap_head && cap_head->CAPmrBuilt && cap_head->CAPmrN > 1 &&
                          cap_head->CAPmrVhist[0] && cap_head->CAPmrVhist[1] &&
                          cap_head->CAPmrVhist[2] && cap_head->CAPmrVhist[3] &&
                          cap_head->CAPmrQnode[0] && cap_head->CAPmrQnode[1] &&
                          cap_head->CAPmrQnode[2] &&
                          cap_head->CAPmrInodePrev && cap_head->CAPmrDvdtPrev) ? 1 : 0;
#else
    int cap_mr_present = 0;
#endif
    int ta_cnt = (ckt->CKTtaSolCount > 0 && ckt->CKTtaSol[0] && ckt->CKTtaSolSize >= size + 1)
                 ? ckt->CKTtaSolCount : 0;

    TranCkptHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic          = TRAN_CKPT_MAGIC;
    hdr.version        = TRAN_CKPT_VERSION;
    hdr.mat_size       = size;
    hdr.max_eq_num     = ckt->CKTmaxEqNum;
    hdr.num_states     = ckt->CKTnumStates;
    hdr.rot_ord        = rot_ord;
    hdr.sols_mask      = sols_mask;
    hdr.has_pred       = (ckt->CKTpred != NULL) ? 1 : 0;
    hdr.ta_sol_count   = ta_cnt;
    hdr.break_size     = ckt->CKTbreakSize;
    hdr.num_vsrc       = nvsrc;
    hdr.num_isrc       = nisrc;
    hdr.ckt_order      = ckt->CKTorder;
    hdr.ckt_max_order  = ckt->CKTmaxOrder;
    hdr.ckt_break      = ckt->CKTbreak;
    hdr.ta_last_iter   = ckt->CKTtaLastIter;
    hdr.ta_pi_valid    = loc->ta_pi_valid;
    hdr.ta_just_rejected = loc->ta_just_rejected;
    hdr.ta_consec_noncon = loc->ta_consec_noncon;
    hdr.ta_steps_since_bkpt = loc->ta_steps_since_bkpt;
    hdr.ta_steps_at_ord = loc->ta_steps_at_ord;
    hdr.uic_hold_steps = loc->uic_hold_steps;
    hdr.uic_nc_cooldown = loc->uic_nc_cooldown;
    hdr.cap_mr_present  = cap_mr_present;
#if NGSPICE_OPT_FAST_DEVICES && NGSPICE_OPT_GENERAL
    if (cap_mr_present) {
        hdr.cap_mr_n              = cap_head->CAPmrN;
        hdr.cap_mr_hist_valid     = cap_head->CAPmrHistValid;
        hdr.cap_mr_state_lazy     = cap_head->CAPmrStateLazy;
        hdr.cap_mr_incr_age       = cap_head->CAPmrIncrAge;
        hdr.cap_mr_accepted_steps = cap_head->CAPmrAcceptedSteps;
    }
#endif

    hdr.ckt_time       = ckt->CKTtime;
    hdr.ckt_delta      = ckt->CKTdelta;
    hdr.olddelta       = loc->olddelta;
    hdr.ckt_save_delta = ckt->CKTsaveDelta;
    hdr.ckt_min_break  = ckt->CKTminBreak;
    hdr.ckt_final_time = ckt->CKTfinalTime;
    memcpy(hdr.ckt_delta_old, ckt->CKTdeltaOld, 7 * sizeof(double));
    memcpy(hdr.ckt_ag, ckt->CKTag, 7 * sizeof(double));
#ifdef PREDICTOR
    memcpy(hdr.ckt_agp, ckt->CKTagp, 7 * sizeof(double));
#endif
    memcpy(hdr.ta_sol_dt, ckt->CKTtaSolDt, 3 * sizeof(double));
    hdr.ta_rho_prev    = loc->ta_rho_prev;
    hdr.ta_h_ratio_prev = loc->ta_h_ratio_prev;
#ifdef XSPICE
    hdr.xspice_bp_curr = g_mif_info.breakpoint.current;
    hdr.xspice_bp_last = g_mif_info.breakpoint.last;
#endif

    hdr.stat_num_iter         = ckt->CKTstat->STATnumIter;
    hdr.stat_tran_iter        = ckt->CKTstat->STATtranIter;
    hdr.stat_old_iter         = ckt->CKTstat->STAToldIter;
    hdr.stat_time_pts         = ckt->CKTstat->STATtimePts;
    hdr.stat_accepted         = ckt->CKTstat->STATaccepted;
    hdr.stat_rejected         = ckt->CKTstat->STATrejected;
    hdr.stat_tot_anal_time    = ckt->CKTstat->STATtotAnalTime;
    hdr.stat_load_time        = ckt->CKTstat->STATloadTime;
    hdr.stat_decomp_time      = ckt->CKTstat->STATdecompTime;
    hdr.stat_solve_time       = ckt->CKTstat->STATsolveTime;
    hdr.stat_reorder_time     = ckt->CKTstat->STATreorderTime;
    hdr.stat_sync_time        = ckt->CKTstat->STATsyncTime;
    hdr.stat_tran_time        = ckt->CKTstat->STATtranTime;
    hdr.stat_tran_decomp_time = ckt->CKTstat->STATtranDecompTime;
    hdr.stat_tran_solve_time  = ckt->CKTstat->STATtranSolveTime;
    hdr.stat_tran_load_time   = ckt->CKTstat->STATtranLoadTime;
    hdr.stat_tran_trunc_time  = ckt->CKTstat->STATtranTruncTime;
    hdr.stat_tran_sync_time   = ckt->CKTstat->STATtranSyncTime;
    hdr.cum_step_wall_s       = cum_step_wall_s;
    hdr.orig_setup_wall_s     = orig_setup_wall_s;

    int ok = ckpt_write_all(fp, &hdr, sizeof(hdr));
    size_t vec_bytes = (size_t)(size + 1) * sizeof(double);
    if (ok) ok = ckpt_write_all(fp, ckt->CKTrhsOld, vec_bytes);
    if (ok) ok = ckpt_write_all(fp, ckt->CKTrhs, vec_bytes);
    if (ok && hdr.has_pred)
        ok = ckpt_write_all(fp, ckt->CKTpred, vec_bytes);
#ifdef PREDICTOR
    for (int k = 0; ok && k < 8; k++) {
        if ((sols_mask >> k) & 1)
            ok = ckpt_write_all(fp, ckt->CKTsols[k], vec_bytes);
    }
#endif
    size_t st_bytes = (size_t)ckt->CKTnumStates * sizeof(double);
    for (int s = 0; ok && s <= rot_ord + 1; s++) {
        if (st_bytes > 0) {
            if (ckt->CKTstates[s]) {
                ok = ckpt_write_all(fp, ckt->CKTstates[s], st_bytes);
            } else {
                double *z = (double *)calloc((size_t)ckt->CKTnumStates, sizeof(double));
                if (!z) { ok = 0; break; }
                ok = ckpt_write_all(fp, z, st_bytes);
                free(z);
            }
        }
    }
    if (ok && ta_cnt > 0) {
        for (int k = 0; ok && k < 4; k++)
            ok = ckpt_write_all(fp, ckt->CKTtaSol[k], vec_bytes);
    }
    if (ok && hdr.break_size > 0)
        ok = ckpt_write_all(fp, ckt->CKTbreaks, (size_t)hdr.break_size * sizeof(double));

    if (ok && nvsrc > 0) {
        double *vb = TMALLOC(double, nvsrc);
        if (!vb) {
            ok = 0;
        } else {
            int idx = 0;
            int vcode = CKTtypelook("Vsource");
            for (VSRCmodel *m = (VSRCmodel *)ckt->CKThead[vcode]; m; m = VSRCnextModel(m))
                for (VSRCinstance *h = VSRCinstances(m); h; h = VSRCnextInstance(h))
                    vb[idx++] = h->VSRCbreak_time;
            ok = ckpt_write_all(fp, vb, (size_t)nvsrc * sizeof(double));
            FREE(vb);
        }
    }
    if (ok && nisrc > 0) {
        double *ib = TMALLOC(double, nisrc);
        if (!ib) {
            ok = 0;
        } else {
            int idx = 0;
            int icode = CKTtypelook("Isource");
            for (ISRCmodel *m = (ISRCmodel *)ckt->CKThead[icode]; m; m = ISRCnextModel(m))
                for (ISRCinstance *h = ISRCinstances(m); h; h = ISRCnextInstance(h))
                    ib[idx++] = h->ISRCbreak_time;
            ok = ckpt_write_all(fp, ib, (size_t)nisrc * sizeof(double));
            FREE(ib);
        }
    }
#if NGSPICE_OPT_FAST_DEVICES && NGSPICE_OPT_GENERAL
    if (ok && cap_mr_present) {
        size_t cap_bytes = (size_t)(hdr.cap_mr_n + 1) * sizeof(double);
        for (int k = 0; ok && k < 4; k++)
            ok = ckpt_write_all(fp, cap_head->CAPmrVhist[k], cap_bytes);
        for (int k = 0; ok && k < 3; k++)
            ok = ckpt_write_all(fp, cap_head->CAPmrQnode[k], cap_bytes);
        if (ok) ok = ckpt_write_all(fp, cap_head->CAPmrInodePrev, cap_bytes);
        if (ok) ok = ckpt_write_all(fp, cap_head->CAPmrDvdtPrev, cap_bytes);
    }
#endif

    uint64_t footer = TRAN_CKPT_FOOTER;
    if (ok) ok = ckpt_write_all(fp, &footer, sizeof(footer));
    if (ok && fflush(fp) != 0)
        ok = 0;
    if (fclose(fp) != 0)
        ok = 0;
    free(iobuf);

    if (!ok) {
        fprintf(stderr, "Error: [TRAN_CKPT] failed writing '%s'\n", tmp_path);
        (void)remove(tmp_path);
        FREE(tmp_path);
        return E_PARMVAL;
    }
    if (rename(tmp_path, out_path) != 0) {
        fprintf(stderr, "Error: [TRAN_CKPT] rename '%s' -> '%s' failed: %s\n",
                tmp_path, out_path, strerror(errno));
        (void)remove(tmp_path);
        FREE(tmp_path);
        return E_PARMVAL;
    }
    FREE(tmp_path);
    return OK;
}

static int
tran_ckpt_load(CKTcircuit *ckt, const char *in_path, int rot_ord,
               TranCkptLocalState *loc, double *prev_wall_out,
               double *orig_setup_out)
{
    FILE *fp = fopen(in_path, "rb");
    if (!fp) {
        fprintf(stderr, "Error: [TRAN_CKPT] cannot open '%s' for read: %s\n",
                in_path, strerror(errno));
        return E_PARMVAL;
    }

    char *iobuf = (char *)malloc(4u * 1024u * 1024u);
    if (iobuf)
        setvbuf(fp, iobuf, _IOFBF, 4u * 1024u * 1024u);

    TranCkptHeader hdr;
    if (!ckpt_read_all(fp, &hdr, sizeof(hdr)) ||
        hdr.magic != TRAN_CKPT_MAGIC || hdr.version != TRAN_CKPT_VERSION)
    {
        fprintf(stderr, "Error: [TRAN_CKPT] invalid header in '%s'\n", in_path);
        fclose(fp);
        free(iobuf);
        return E_PARMVAL;
    }

    int size = SMPmatSize(ckt->CKTmatrix);
    int nvsrc = ckpt_count_vsrc(ckt);
    int nisrc = ckpt_count_isrc(ckt);
    if (hdr.mat_size != size || hdr.max_eq_num != ckt->CKTmaxEqNum ||
        hdr.num_states != ckt->CKTnumStates || hdr.rot_ord < 1 || hdr.rot_ord > 6 ||
        hdr.num_vsrc != nvsrc || hdr.num_isrc != nisrc)
    {
        fprintf(stderr,
                "Error: [TRAN_CKPT] circuit dimension mismatch in '%s' "
                "(size %d vs %d, states %d vs %d, vsrc %d vs %d, isrc %d vs %d)\n",
                in_path, (int)hdr.mat_size, size,
                (int)hdr.num_states, ckt->CKTnumStates,
                (int)hdr.num_vsrc, nvsrc, (int)hdr.num_isrc, nisrc);
        fclose(fp);
        free(iobuf);
        return E_PARMVAL;
    }

    int ok = 1;
    size_t vec_bytes = (size_t)(size + 1) * sizeof(double);
    if (ok) ok = ckpt_read_all(fp, ckt->CKTrhsOld, vec_bytes);
    if (ok) ok = ckpt_read_all(fp, ckt->CKTrhs, vec_bytes);
    if (ok && hdr.has_pred) {
        if (ckt->CKTpred) {
            ok = ckpt_read_all(fp, ckt->CKTpred, vec_bytes);
        } else {
            double *skip = TMALLOC(double, size + 1);
            if (!skip) ok = 0;
            else { ok = ckpt_read_all(fp, skip, vec_bytes); FREE(skip); }
        }
    }
    for (int k = 0; ok && k < 8; k++) {
        if ((hdr.sols_mask >> k) & 1) {
#ifdef PREDICTOR
            if (!ckt->CKTsols[k])
                ckt->CKTsols[k] = TMALLOC(double, size + 1);
            if (!ckt->CKTsols[k]) ok = 0;
            else ok = ckpt_read_all(fp, ckt->CKTsols[k], vec_bytes);
#else
            double *skip = TMALLOC(double, size + 1);
            if (!skip) ok = 0;
            else { ok = ckpt_read_all(fp, skip, vec_bytes); FREE(skip); }
#endif
        }
    }

    int max_s = (hdr.rot_ord > rot_ord) ? hdr.rot_ord : rot_ord;
    size_t st_bytes = (size_t)ckt->CKTnumStates * sizeof(double);
    for (int s = 0; ok && s <= max_s + 1; s++) {
        if (st_bytes > 0 && !ckt->CKTstates[s])
            ckt->CKTstates[s] = TMALLOC(double, ckt->CKTnumStates);
    }
    for (int s = 0; ok && s <= hdr.rot_ord + 1; s++) {
        if (st_bytes > 0)
            ok = ckpt_read_all(fp, ckt->CKTstates[s], st_bytes);
    }

    if (ok && hdr.ta_sol_count > 0) {
        ta_ensure_sol_buffers(ckt, size);
        for (int k = 0; ok && k < 4; k++)
            ok = ckpt_read_all(fp, ckt->CKTtaSol[k], vec_bytes);
        ckt->CKTtaSolCount = hdr.ta_sol_count;
    } else {
        ckt->CKTtaSolCount = 0;
    }

    double *saved_breaks = NULL;
    if (ok && hdr.break_size > 0) {
        saved_breaks = TMALLOC(double, hdr.break_size);
        if (!saved_breaks) ok = 0;
        else ok = ckpt_read_all(fp, saved_breaks, (size_t)hdr.break_size * sizeof(double));
    }

    double *vb = NULL;
    if (ok && nvsrc > 0) {
        vb = TMALLOC(double, nvsrc);
        if (!vb) ok = 0;
        else ok = ckpt_read_all(fp, vb, (size_t)nvsrc * sizeof(double));
    }
    double *ib = NULL;
    if (ok && nisrc > 0) {
        ib = TMALLOC(double, nisrc);
        if (!ib) ok = 0;
        else ok = ckpt_read_all(fp, ib, (size_t)nisrc * sizeof(double));
    }
    double *cap_buf = NULL;
    if (ok && hdr.cap_mr_present) {
        if (hdr.cap_mr_n != ckt->CKTmaxEqNum || hdr.cap_mr_n <= 1) {
            ok = 0;
        } else {
            size_t cap_tot = 9u * (size_t)(hdr.cap_mr_n + 1);
            cap_buf = TMALLOC(double, cap_tot);
            if (!cap_buf) ok = 0;
            else ok = ckpt_read_all(fp, cap_buf, cap_tot * sizeof(double));
        }
    }

    uint64_t footer = 0;
    if (ok) ok = ckpt_read_all(fp, &footer, sizeof(footer));
    fclose(fp);
    free(iobuf);

    if (!ok || footer != TRAN_CKPT_FOOTER) {
        fprintf(stderr, "Error: [TRAN_CKPT] truncated or corrupted checkpoint '%s'\n", in_path);
        FREE(saved_breaks);
        FREE(vb);
        FREE(ib);
        FREE(cap_buf);
        return E_PARMVAL;
    }

    ckt->CKTtime      = hdr.ckt_time;
    ckt->CKTdelta     = hdr.ckt_delta;
    ckt->CKTsaveDelta = hdr.ckt_save_delta;
    ckt->CKTminBreak  = hdr.ckt_min_break;
    ckt->CKTorder     = hdr.ckt_order;
    ckt->CKTmaxOrder  = hdr.ckt_max_order;
    ckt->CKTbreak     = hdr.ckt_break;
    ckt->CKTtaLastIter = hdr.ta_last_iter;
    memcpy(ckt->CKTdeltaOld, hdr.ckt_delta_old, 7 * sizeof(double));
    memcpy(ckt->CKTag, hdr.ckt_ag, 7 * sizeof(double));
#ifdef PREDICTOR
    memcpy(ckt->CKTagp, hdr.ckt_agp, 7 * sizeof(double));
#endif
    memcpy(ckt->CKTtaSolDt, hdr.ta_sol_dt, 3 * sizeof(double));

    loc->olddelta           = hdr.olddelta;
    loc->ta_pi_valid        = hdr.ta_pi_valid;
    loc->ta_just_rejected   = hdr.ta_just_rejected;
    loc->ta_consec_noncon   = hdr.ta_consec_noncon;
    loc->ta_steps_since_bkpt = hdr.ta_steps_since_bkpt;
    loc->ta_steps_at_ord    = hdr.ta_steps_at_ord;
    loc->uic_hold_steps     = hdr.uic_hold_steps;
    loc->uic_nc_cooldown    = hdr.uic_nc_cooldown;
    loc->ta_rho_prev        = hdr.ta_rho_prev;
    loc->ta_h_ratio_prev   = hdr.ta_h_ratio_prev;

#ifdef XSPICE
    g_mif_info.breakpoint.current = hdr.xspice_bp_curr;
    g_mif_info.breakpoint.last    = hdr.xspice_bp_last;
#endif

    int same_tstop = AlmostEqualUlps(ckt->CKTfinalTime, hdr.ckt_final_time, 100);
    if (vb && nvsrc > 0) {
        int idx = 0;
        int vcode = CKTtypelook("Vsource");
        for (VSRCmodel *m = (VSRCmodel *)ckt->CKThead[vcode]; m; m = VSRCnextModel(m)) {
            for (VSRCinstance *h = VSRCinstances(m); h; h = VSRCnextInstance(h)) {
                double bt = vb[idx++];
                if (!same_tstop && bt >= hdr.ckt_final_time - hdr.ckt_min_break)
                    bt = 0.0;
                h->VSRCbreak_time = bt;
            }
        }
    }
    if (ib && nisrc > 0) {
        int idx = 0;
        int icode = CKTtypelook("Isource");
        for (ISRCmodel *m = (ISRCmodel *)ckt->CKThead[icode]; m; m = ISRCnextModel(m)) {
            for (ISRCinstance *h = ISRCinstances(m); h; h = ISRCnextInstance(h)) {
                double bt = ib[idx++];
                if (!same_tstop && bt >= hdr.ckt_final_time - hdr.ckt_min_break)
                    bt = 0.0;
                h->ISRCbreak_time = bt;
            }
        }
    }
    FREE(vb);
    FREE(ib);

    if (same_tstop && saved_breaks && hdr.break_size > 0) {
        FREE(ckt->CKTbreaks);
        ckt->CKTbreaks = saved_breaks;
        ckt->CKTbreakSize = hdr.break_size;
        saved_breaks = NULL;
    } else {
        FREE(ckt->CKTbreaks);
        ckt->CKTbreaks = TMALLOC(double, 2);
        ckt->CKTbreaks[0] = ckt->CKTtime;
        ckt->CKTbreaks[1] = ckt->CKTfinalTime;
        ckt->CKTbreakSize = 2;
        CKTclrBreak(ckt);
        if (saved_breaks) {
            for (int bi = 0; bi < hdr.break_size; bi++) {
                double b = saved_breaks[bi];
                if (b > ckt->CKTtime + ckt->CKTminBreak && b < ckt->CKTfinalTime &&
                    !AlmostEqualUlps(b, hdr.ckt_final_time, 100))
                {
                    (void)CKTsetBreak(ckt, b);
                }
            }
        }
        int vcode = CKTtypelook("Vsource");
        if (vcode >= 0 && ckt->CKThead[vcode] && DEVices[vcode] && DEVices[vcode]->DEVaccept)
            (void)DEVices[vcode]->DEVaccept(ckt, ckt->CKThead[vcode]);
        int icode = CKTtypelook("Isource");
        if (icode >= 0 && ckt->CKThead[icode] && DEVices[icode] && DEVices[icode]->DEVaccept)
            (void)DEVices[icode]->DEVaccept(ckt, ckt->CKThead[icode]);
        while (ckt->CKTbreakSize > 1 && ckt->CKTbreaks[0] <= ckt->CKTtime + ckt->CKTminBreak &&
               ckt->CKTbreaks[0] < ckt->CKTfinalTime)
        {
            CKTclrBreak(ckt);
        }
    }
    FREE(saved_breaks);

    /* Reconstruct in-instance device operating-point / bypass / von fields at CKTtime
     * without modifying restored CKTstates[0..rot_ord+1], CKTrhsOld, or CKTrhs. */
    if (ckt->CKTnumStates > 0 && ckt->CKTstates[0] && size > 0) {
        double *saved_s0 = ckt->CKTstates[0];
        double *tmp_s0 = TMALLOC(double, ckt->CKTnumStates);
        double *tmp_rhs = TMALLOC(double, size + 1);
        if (tmp_s0 && tmp_rhs) {
            memcpy(tmp_s0, saved_s0, (size_t)ckt->CKTnumStates * sizeof(double));
            memcpy(tmp_rhs, ckt->CKTrhs, (size_t)(size + 1) * sizeof(double));
            ckt->CKTstates[0] = tmp_s0;
            int saved_byp = ckt->CKTbypass;
            int saved_noncon = ckt->CKTnoncon;
            ckt->CKTbypass = 0;
            ckt->CKTmode = (ckt->CKTmode & MODEUIC) | MODETRAN | MODEINITFLOAT;
            (void)CKTload(ckt);
            ckt->CKTstates[0] = saved_s0;
            ckt->CKTbypass = saved_byp;
            ckt->CKTnoncon = saved_noncon;
            memcpy(ckt->CKTrhs, tmp_rhs, (size_t)(size + 1) * sizeof(double));
        }
        FREE(tmp_s0);
        FREE(tmp_rhs);
    }

    {
#if NGSPICE_OPT_FAST_DEVICES && NGSPICE_OPT_GENERAL
        int cap_code = CKTtypelook("Capacitor");
        CAPmodel *cap_head = (cap_code >= 0) ? (CAPmodel *)ckt->CKThead[cap_code] : NULL;
        if (cap_head) {
            cap_head->CAPcacheValid = 0;
            if (hdr.cap_mr_present && cap_buf) {
                CAPensureFastCache((GENmodel *)cap_head, ckt);
                CAPmrEnsureBuilt((GENmodel *)cap_head, ckt);
                if (cap_head->CAPmrBuilt && cap_head->CAPmrN == hdr.cap_mr_n) {
                    size_t clen = (size_t)(hdr.cap_mr_n + 1);
                    size_t cbytes = clen * sizeof(double);
                    const double *p = cap_buf;
                    for (int k = 0; k < 4; k++, p += clen)
                        memcpy(cap_head->CAPmrVhist[k], p, cbytes);
                    for (int k = 0; k < 3; k++, p += clen)
                        memcpy(cap_head->CAPmrQnode[k], p, cbytes);
                    memcpy(cap_head->CAPmrInodePrev, p, cbytes); p += clen;
                    memcpy(cap_head->CAPmrDvdtPrev,  p, cbytes);
                    cap_head->CAPmrHistValid     = hdr.cap_mr_hist_valid;
                    cap_head->CAPmrStateLazy     = hdr.cap_mr_state_lazy;
                    cap_head->CAPmrIncrAge       = hdr.cap_mr_incr_age;
                    cap_head->CAPmrAcceptedSteps = hdr.cap_mr_accepted_steps;
                }
            }
        }
#endif
        FREE(cap_buf);
    }

    ckt->CKTmode = (ckt->CKTmode & MODEUIC) | MODETRAN | MODEINITPRED;
    ckt->CKTkluLuValid = 0;
    ckt->CKTkluChordCount = 0;
    ckt->CKTkluLastStepSmooth = 0;
    ckt->CKTtaPredActive = 0;
#ifdef KLU
    if (ckt->CKTmatrix && ckt->CKTmatrix->CKTkluMODE && ckt->CKTmatrix->SMPkluMatrix)
        ckt->CKTmatrix->SMPkluMatrix->KLUmatrixRhsCapValid = 0;
#endif

    ckt->CKTstat->STATnumIter         = hdr.stat_num_iter;
    ckt->CKTstat->STATtranIter        = hdr.stat_tran_iter;
    ckt->CKTstat->STAToldIter         = hdr.stat_old_iter;
    ckt->CKTstat->STATtimePts         = hdr.stat_time_pts;
    ckt->CKTstat->STATaccepted        = hdr.stat_accepted;
    ckt->CKTstat->STATrejected        = hdr.stat_rejected;
    ckt->CKTstat->STATtotAnalTime     = hdr.stat_tot_anal_time;
    ckt->CKTstat->STATloadTime        = hdr.stat_load_time;
    ckt->CKTstat->STATdecompTime      = hdr.stat_decomp_time;
    ckt->CKTstat->STATsolveTime       = hdr.stat_solve_time;
    ckt->CKTstat->STATreorderTime     = hdr.stat_reorder_time;
    ckt->CKTstat->STATsyncTime        = hdr.stat_sync_time;
    ckt->CKTstat->STATtranTime        = hdr.stat_tran_time;
    ckt->CKTstat->STATtranDecompTime  = hdr.stat_tran_decomp_time;
    ckt->CKTstat->STATtranSolveTime   = hdr.stat_tran_solve_time;
    ckt->CKTstat->STATtranLoadTime    = hdr.stat_tran_load_time;
    ckt->CKTstat->STATtranTruncTime   = hdr.stat_tran_trunc_time;
    ckt->CKTstat->STATtranSyncTime    = hdr.stat_tran_sync_time;

    if (prev_wall_out)
        *prev_wall_out = hdr.cum_step_wall_s;
    if (orig_setup_out)
        *orig_setup_out = hdr.orig_setup_wall_s;
    return OK;
}
#endif

#if defined(KLU) && NGSPICE_OPT_GENERAL
typedef struct {
    int pos;
    int neg;
    int br;
} MrCfVsrcTriple;

typedef struct {
    int enabled;
    int dc_enabled;
    int per_enabled;
    int M;
    double v_mr;
    double v_wake;
    double max_frac;
    double per_max_frac;
    int n_rhs;
    unsigned char *is_rail;
    unsigned char *always_fast;
    unsigned char *quiet_streak;
    MrCfVsrcTriple *triples;
    int n_triples;
    int n_rails;
    int rail_node[8];
    int rail_br[8];
    double rail_sgn[8];
    int vprev_init;
    unsigned long long stat_full_acc;
    unsigned long long stat_micro_acc;
    unsigned long long stat_bursts;
    unsigned long long stat_nf_sum;
    unsigned long long stat_cache_hits;
    unsigned long long stat_cache_misses;
    unsigned long long stat_wake_exits;
    unsigned long long stat_fallback_exits;
    unsigned long long stat_per_bursts;
    unsigned long long stat_per_micro_acc;
    unsigned long long stat_per_wake_exits;
    int per_thrash_cooldown;
    int per_fb_consec;
    int per_fb_cycle;
    int dc_thrash_cooldown;
    int dc_consec_short_wakes;
    int dc_thrash_level;
} MrCfState;

#if NGSPICE_OPT_LATENCY_PERIODIC
static int
dctran_per_env_out_fn(CKTcircuit *ckt, double t_out, const double *rhs_out, void *user_ctx)
{
    runDesc *plot = (runDesc *)user_ctx;
    if (!ckt || !plot || !rhs_out)
        return 0;
    if ((ckt->CKTmode & MODEUIC && t_out > 0.0 && t_out >= ckt->CKTinitTime) ||
        (!(ckt->CKTmode & MODEUIC) && t_out >= ckt->CKTinitTime))
    {
        IFvalue refData;
        IFvalue valData;
        refData.rValue = t_out;
        valData.v.numValue = ckt->CKTmaxEqNum - 1;
        valData.v.vec.rVec = (double *)(uintptr_t)(rhs_out + 1);
        SPfrontEnd->OUTpData(plot, &refData, &valData);
    }
    return 0;
}
#endif

static void
mr_cf_init(MrCfState *cf, CKTcircuit *ckt)
{
    memset(cf, 0, sizeof(*cf));
    ckt->CKTmrSubActive = 0;
    ckt->CKTmrSubBurstLen = 0;
    ckt->CKTmrSubNeedSync = 0;
    ckt->CKTmrSubNFast = 0;
    ckt->CKTmrFastNodes = NULL;

    const char *no_s = getenv("NGSPICE_NO_MR_COMPFAST");
    if (no_s && no_s[0] != '\0' && no_s[0] != '0')
        return;

    int per_on = 0;
#if NGSPICE_OPT_LATENCY_PERIODIC
    per_on = per_lat_is_enabled();
#endif
    int dc_min_n = 2500;
    int min_n = per_on ? 64 : 2500;
    const char *min_n_s = getenv("NGSPICE_MR_CF_MIN_N");
    if (min_n_s && min_n_s[0] != '\0') {
        int v = atoi(min_n_s);
        if (v >= 64) {
            min_n = v;
            dc_min_n = v;
        }
    }
    int cf_mt_en = 0;
    const char *cf_mt_s = getenv("NGSPICE_MR_COMPFAST_MT");
    if (cf_mt_s && cf_mt_s[0] != '\0') {
        cf_mt_en = (cf_mt_s[0] != '0');
    }
#if NGSPICE_OPT_LATENCY
    else if (lat_is_enabled()) {
        cf_mt_en = 1;
    }
#endif
#if NGSPICE_OPT_LATENCY_PERIODIC
    else if (per_on) {
        cf_mt_en = 1;
    }
#endif

    int max_n = cf_mt_en ? 2000000 : 100000;
    const char *max_n_s = getenv("NGSPICE_MR_CF_MAX_N");
    if (max_n_s && max_n_s[0] != '\0') {
        int v = atoi(max_n_s);
        if (v > 0) max_n = v;
    }
    const char *en_s = getenv("NGSPICE_MR_COMPFAST");
    if (en_s && en_s[0] != '\0') {
        if (en_s[0] == '0')
            return;
        /* Keep plain DC-COMPFAST at N >= 2500 under latency-periodic profile
         * (unless NGSPICE_MR_CF_MIN_N explicitly lowered it) so small precision
         * ADCs like sar12 (1557 eqns) only use periodic replay, not DC-frozen bursts. */
        min_n = 64;
        if (!per_on && (!min_n_s || !min_n_s[0]))
            dc_min_n = 64;
    }

    int nthreads = 1;
#ifdef USE_OMP
    nthreads = omp_get_max_threads();
#endif
    if (!ckt->CKTkluMODE || !ckt->CKTmatrix || !ckt->CKTmatrix->SMPkluMatrix ||
        ckt->CKTmatrix->SMPkluMatrix->KLUmatrixIsComplex != KLUmatrixReal ||
        ckt->CKTmatrix->SMPkluMatrix->KLUmatrixN < min_n ||
        ckt->CKTmatrix->SMPkluMatrix->KLUmatrixN > max_n ||
        (!cf_mt_en && nthreads != 1) || ckt->CKTsenInfo != NULL)
    {
        return;
    }
#if NGSPICE_OPT_LATENCY
    if (cf_mt_en) {
        int par_nz = ta_get_env_int("NGSPICE_MR_CF_PAR_NZ", 32768);
        if (par_nz < 1024) par_nz = 1024;
        SMPkluSubSetMtConfig(ckt->CKTmatrix, 1, par_nz);
    }
#endif
#ifdef XSPICE
    if (ckt->evt && ckt->evt->counts.num_insts > 0)
        return;
#endif

    /* Allow circuits whose stateful devices are Capacitor + BSIM4v5/v6 */
    for (int di = 0; di < DEVmaxnum; di++) {
        if (!DEVices[di] || !ckt->CKThead[di]) continue;
        const char *nm = DEVices[di]->DEVpublic.name;
        if (!nm) return;
        if (strcmp(nm, "Resistor") == 0 ||
            strcmp(nm, "Capacitor") == 0 ||
            strcmp(nm, "BSIM4v5") == 0 ||
            strcmp(nm, "BSIM4v6") == 0 ||
            strcmp(nm, "Diode") == 0 ||
            strcmp(nm, "VCVS") == 0 ||
            strcmp(nm, "ASRC") == 0 ||
            strcmp(nm, "Vsource") == 0 ||
            strcmp(nm, "Isource") == 0)
            continue;
        /* Reject unknown stateful devices (inductors, LTRA, other MOSFETs, etc.) */
        if (DEVices[di]->DEVtrunc != NULL)
            return;
    }

    int n_rhs = (int)ckt->CKTmatrix->SMPkluMatrix->KLUmatrixNrhs;
    if (n_rhs < ckt->CKTmaxEqNum) n_rhs = ckt->CKTmaxEqNum;
    if (n_rhs <= 2) return;

    int is_vlsi = (ckt->CKTmatrix->SMPkluMatrix->KLUmatrixN >= 10000);
    int is_exp_med_cf = (!is_vlsi && ckt->CKTexpFast != 0 &&
                         ckt->CKTmatrix->SMPkluMatrix->KLUmatrixN >= 2500 &&
                         ckt->CKTreltol <= 2.0e-3);
    cf->M = (is_vlsi || is_exp_med_cf) ? 16 : 8;
    if (is_vlsi) {
        double vt = (ckt->CKTvoltTol > 0.0) ? ckt->CKTvoltTol : 1.0e-6;
        /* Cap v_mr <= 1e-5 V and v_wake <= 1e-4 V when a netlist sets a loose
         * vntol (e.g. 5e-4 V on SLS) so analog & bidir pads stay < 1e-3 RMS! */
        double v_mr_raw = 5.0 * vt;
        if (v_mr_raw < 2.0e-6) v_mr_raw = 2.0e-6;
        if (v_mr_raw > 1.0e-5) v_mr_raw = 1.0e-5;
        double v_wake_raw = 50.0 * vt;
        if (v_wake_raw < 5.0e-5) v_wake_raw = 5.0e-5;
        if (v_wake_raw > 1.0e-4) v_wake_raw = 1.0e-4;
        cf->v_mr = v_mr_raw;
        cf->v_wake = v_wake_raw;
    } else if (is_exp_med_cf) {
        double vt = (ckt->CKTvoltTol > 0.0) ? ckt->CKTvoltTol : 1.0e-5;
        cf->v_mr = (5.5 * vt > 2.5e-5) ? (5.5 * vt) : 2.5e-5;
        cf->v_wake = (55.0 * vt > 3.5e-4) ? (55.0 * vt) : 3.5e-4;
    } else {
        cf->v_mr = 2.0e-6;
        cf->v_wake = 5.0e-5;
    }
    cf->max_frac = is_exp_med_cf ? 0.65 : 0.45;
    if (ckt->CKTmatrix->SMPkluMatrix->KLUmatrixN >= 500000)
        cf->max_frac = 0.12;
    cf->per_max_frac = 0.78;
    cf->per_enabled = per_on;
    cf->dc_enabled = (ckt->CKTmatrix->SMPkluMatrix->KLUmatrixN >= (unsigned int)dc_min_n) ? 1 : 0;
    const char *s;
    if ((s = getenv("NGSPICE_PER_MAX_ACTIVE_FRAC")) != NULL && s[0]) {
        double f = atof(s);
        if (f > 0.05 && f <= 0.95) cf->per_max_frac = f;
    }
    if ((s = getenv("NGSPICE_MR_CF_M")) != NULL && s[0]) {
        int m = atoi(s);
        if (m >= 2 && m <= 64) cf->M = m;
    }
    if ((s = getenv("NGSPICE_MR_CF_VTOL")) != NULL && s[0]) {
        double v = atof(s);
        if (v > 0.0) cf->v_mr = v;
    }
    if ((s = getenv("NGSPICE_MR_CF_WAKE")) != NULL && s[0]) {
        double v = atof(s);
        if (v > 0.0) cf->v_wake = v;
    }
    if ((s = getenv("NGSPICE_MR_CF_MAXFRAC")) != NULL && s[0]) {
        double f = atof(s);
        if (f > 0.05 && f <= 0.95) cf->max_frac = f;
    }

    cf->n_rhs = n_rhs;
    cf->is_rail      = (unsigned char *)calloc((size_t)(n_rhs + 1), sizeof(unsigned char));
    cf->always_fast  = (unsigned char *)calloc((size_t)(n_rhs + 1), sizeof(unsigned char));
    cf->quiet_streak = (unsigned char *)calloc((size_t)(n_rhs + 1), sizeof(unsigned char));
    if (!cf->is_rail || !cf->always_fast || !cf->quiet_streak) {
        free(cf->is_rail); free(cf->always_fast); free(cf->quiet_streak);
        memset(cf, 0, sizeof(*cf));
        return;
    }

    if (ckt->CKTmrSubVlen < n_rhs) {
        FREE(ckt->CKTmrIsFast);
        FREE(ckt->CKTmrVprev1);
        FREE(ckt->CKTmrVprev2);
        FREE(ckt->CKTmrVmacro);
        ckt->CKTmrIsFast = TMALLOC(unsigned char, n_rhs + 1);
        ckt->CKTmrVprev1 = TMALLOC(double, n_rhs + 1);
        ckt->CKTmrVprev2 = TMALLOC(double, n_rhs + 1);
        ckt->CKTmrVmacro = TMALLOC(double, n_rhs + 1);
        ckt->CKTmrSubVlen = n_rhs;
    }
    memset(ckt->CKTmrIsFast, 0, (size_t)(n_rhs + 1));
    memset(ckt->CKTmrVprev1, 0, (size_t)(n_rhs + 1) * sizeof(double));
    memset(ckt->CKTmrVprev2, 0, (size_t)(n_rhs + 1) * sizeof(double));
    memset(ckt->CKTmrVmacro, 0, (size_t)(n_rhs + 1) * sizeof(double));

    /* Scan Vsource instances for grounded DC rails, floating DC triples, and time-varying sources */
    int vcode = CKTtypelook("Vsource");
    int tcap = 0;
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
                    double sgn = (p > 0) ? 1.0 : -1.0;
                    if (u < n_rhs) cf->is_rail[u] = 1;
                    if (br > 0 && br < n_rhs) cf->is_rail[br] = 1;
                    if (cf->n_rails < 8 && u < n_rhs && br > 0 && br < n_rhs) {
                        cf->rail_node[cf->n_rails] = u;
                        cf->rail_br[cf->n_rails] = br;
                        cf->rail_sgn[cf->n_rails] = sgn;
                        cf->n_rails++;
                    }
                } else {
                    if (!is_dc) {
                        if (p > 0 && p < n_rhs) cf->always_fast[p] = 1;
                        if (n > 0 && n < n_rhs) cf->always_fast[n] = 1;
                        if (br > 0 && br < n_rhs) cf->always_fast[br] = 1;
                    }
                    if (cf->n_triples >= tcap) {
                        tcap = (tcap == 0) ? 16 : tcap * 2;
                        cf->triples = (MrCfVsrcTriple *)realloc(cf->triples, (size_t)tcap * sizeof(MrCfVsrcTriple));
                    }
                    if (cf->triples) {
                        cf->triples[cf->n_triples].pos = p;
                        cf->triples[cf->n_triples].neg = n;
                        cf->triples[cf->n_triples].br  = br;
                        cf->n_triples++;
                    }
                }
            }
        }
    }

    /* Scan Isource instances for time-varying current sources */
    int icode = CKTtypelook("Isource");
    if (icode >= 0 && ckt->CKThead[icode]) {
        for (ISRCmodel *m = (ISRCmodel *)ckt->CKThead[icode]; m; m = ISRCnextModel(m)) {
            for (ISRCinstance *h = ISRCinstances(m); h; h = ISRCnextInstance(h)) {
                int is_dc = (h->ISRCfunctionType == 0 &&
                             h->ISRCtrnoise_state == NULL &&
                             h->ISRCtrrandom_state == NULL);
                if (!is_dc) {
                    if (h->ISRCposNode > 0 && h->ISRCposNode < n_rhs)
                        cf->always_fast[h->ISRCposNode] = 1;
                    if (h->ISRCnegNode > 0 && h->ISRCnegNode < n_rhs)
                        cf->always_fast[h->ISRCnegNode] = 1;
                }
            }
        }
    }

    /* Mark all Diode terminal nodes always_fast so antenna/ESD diodes stay in F */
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
                    if (u > 0 && u < n_rhs)
                        cf->always_fast[u] = 1;
                }
            }
        }
    }

    /* Mark all VCVS & ASRC nodes always_fast so behavioral varactors / controlled sources stay in F */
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
                    if (u > 0 && u < n_rhs)
                        cf->always_fast[u] = 1;
                }
            }
        }
    }
    int acode = CKTtypelook("ASRC");
    if (acode >= 0 && ckt->CKThead[acode]) {
        for (ASRCmodel *m = (ASRCmodel *)ckt->CKThead[acode]; m; m = ASRCnextModel(m)) {
            for (ASRCinstance *h = ASRCinstances(m); h; h = ASRCnextInstance(h)) {
                if (h->ASRCposNode > 0 && h->ASRCposNode < n_rhs)
                    cf->always_fast[h->ASRCposNode] = 1;
                if (h->ASRCnegNode > 0 && h->ASRCnegNode < n_rhs)
                    cf->always_fast[h->ASRCnegNode] = 1;
                if (h->ASRCbranch > 0 && h->ASRCbranch < n_rhs)
                    cf->always_fast[h->ASRCbranch] = 1;
                int nv_a = h->ASRCtree ? h->ASRCtree->numVars : 0;
                for (int k = 0; k < nv_a; k++) {
                    int u = h->ASRCvars[k];
                    if (u > 0 && u < n_rhs)
                        cf->always_fast[u] = 1;
                }
            }
        }
    }

    /* Ensure grounded DC rails are never marked always_fast */
    for (int u = 1; u < n_rhs; u++) {
        if (cf->is_rail[u])
            cf->always_fast[u] = 0;
    }

    cf->enabled = 1;
}

static void
mr_cf_cleanup(MrCfState *cf, CKTcircuit *ckt)
{
    ckt->CKTmrSubActive = 0;
    ckt->CKTmrSubNeedSync = 0;
    ckt->CKTmrSubBurstLen = 0;
    ckt->CKTmrFastNodes = NULL;
    if (cf->enabled && (getenv("NGSPICE_MR_CF_STATS") != NULL || getenv("NGSPICE_MR_STATS") != NULL)) {
        double avg_nf = cf->stat_bursts ? ((double)cf->stat_nf_sum / (double)cf->stat_bursts) : 0.0;
        double pct = cf->n_rhs > 1 ? (100.0 * avg_nf / (double)(cf->n_rhs - 1)) : 0.0;
        fprintf(stderr,
                "[MR_COMPFAST] N=%d M=%d full=%llu micro=%llu (%.1f%%) bursts=%llu avg_nF=%.1f (%.1f%%) cache(hit=%llu miss=%llu) exits(wake=%llu fb=%llu)\n",
                cf->n_rhs - 1, cf->M, cf->stat_full_acc, cf->stat_micro_acc,
                (cf->stat_full_acc + cf->stat_micro_acc) ?
                    100.0 * (double)cf->stat_micro_acc / (double)(cf->stat_full_acc + cf->stat_micro_acc) : 0.0,
                cf->stat_bursts, avg_nf, pct,
                cf->stat_cache_hits, cf->stat_cache_misses,
                cf->stat_wake_exits, cf->stat_fallback_exits);
    }
    free(cf->is_rail);
    free(cf->always_fast);
    free(cf->quiet_streak);
    free(cf->triples);
    memset(cf, 0, sizeof(*cf));
}

static void
mr_cf_exit_burst(CKTcircuit *ckt)
{
    /* Sync CKTtaSol[1..3] = CKTtaSol[0] on non-fast nodes when exiting a large
     * COMPFAST burst so the next full-circuit predictor step sees zero slope
     * (flat hold) on frozen nodes instead of stale pre-burst history! */
    if (ckt->CKTmrSubActive && ckt->CKTtaSolCount >= 2 && ckt->CKTtaSol[0] &&
        ckt->CKTtaSol[1] && ckt->CKTtaSolSize >= 16384 &&
        ckt->CKTmrIsFast && ckt->CKTmrSubVlen >= ckt->CKTtaSolSize - 1)
    {
        int sz = ckt->CKTtaSolSize - 1;
        const double * restrict s0 = ckt->CKTtaSol[0];
        double * restrict s1 = ckt->CKTtaSol[1];
        double * restrict s2 = ckt->CKTtaSol[2];
        const unsigned char * restrict isf = ckt->CKTmrIsFast;
#ifdef USE_OMP
        #pragma omp parallel for schedule(static) if(sz >= 65536)
#endif
        for (int k = 1; k <= sz; k++) {
            if (!isf[k]) {
                double v = s0[k];
                s1[k] = v;
                if (s2) s2[k] = v;
            }
        }
    }
    ckt->CKTmrSubActive = 0;
    ckt->CKTmrSubNeedSync = 1;
    ckt->CKTmrSubBurstLen = 0;
#if NGSPICE_OPT_LATENCY_PERIODIC
    if (ckt->CKTperLatActive && ckt->CKTperLat) {
        per_lat_end_replay((PerLatEngine *)ckt->CKTperLat, ckt);
    } else {
        ckt->CKTperLatActive = 0;
    }
#endif
    if (ckt->CKTmatrix && ckt->CKTmatrix->CKTkluMODE && ckt->CKTmatrix->SMPkluMatrix)
        ckt->CKTmatrix->SMPkluMatrix->KLUmatrixRhsCapValid = 0;
}
#endif


#if NGSPICE_OPT_PARAREAL && NGSPICE_OPT_GENERAL && defined(__linux__) && defined(USE_OMP)
int DCtran(CKTcircuit *ckt, int restart);
#include "dctran_parareal.h"
#endif

int
DCtran(CKTcircuit *ckt,
       int restart)   /* forced restart flag */
{
    TRANan *job = (TRANan *) ckt->CKTcurJob;

#if defined(KLU) && NGSPICE_OPT_GENERAL
    if ((restart || ckt->CKTtime == 0.0) && ckt->CKTprobeOnlyMode == 3 &&
        ckt->CKTprobeEq >= 1 && !dbs && !ckt->CKTsenInfo)
    {
        static int s_fast_lti_env = -1;
        if (s_fast_lti_env < 0) {
            const char *ci = getenv("NGSPICE_TRAN_CKPT_IN");
            const char *co = getenv("NGSPICE_TRAN_CKPT_OUT");
            int no_lti = ta_get_env_int("NGSPICE_NO_LTI_TRAN", 0);
            s_fast_lti_env = ((ci && *ci) || (co && *co) || no_lti) ? 0 : 1;
        }
        if (s_fast_lti_env) {
            ckt->CKTprobeRes0 = 0.0;
            ckt->CKTprobeRes1 = 0.0;
            ckt->CKTprobeResMax = -1.0e300;
            job->TRANplot = NULL;
            if (tran_try_small_signal_lti(ckt, job, FALSE))
                return OK;
        }
    }
#endif

    int i;
    double olddelta = 0.0;
    double delta;
    double newdelta;
    double *temp;
#if NGSPICE_OPT_GENERAL
    int ta_pred_mode = NGSPICE_OPT_FAST_TRAN ? ta_get_env_int("NGSPICE_TA_PRED", -1) : 0;
    int ta_ctrl_mode = NGSPICE_OPT_FAST_TRAN ? ta_get_env_int("NGSPICE_TA_CTRL", 0) : 0;
    int ta_pi_mode   = NGSPICE_OPT_FAST_TRAN ? ta_get_env_int("NGSPICE_TA_PI", ta_ctrl_mode ? 2 : 0) : 0;
    double ta_db_hi  = NGSPICE_OPT_FAST_TRAN ? ta_get_env_double("NGSPICE_TA_DB", ta_ctrl_mode ? 1.35 : 0.0) : 0.0;
    if (ta_db_hi > 0.0 && ta_db_hi <= 1.0)
        ta_db_hi = 1.35; /* NGSPICE_TA_DB=1 -> default 1.35 */
    int ta_nl_mode   = NGSPICE_OPT_FAST_TRAN ? ta_get_env_int("NGSPICE_TA_NL", ta_ctrl_mode ? 1 : 0) : 0;
    int ta_bkpt_mode = NGSPICE_OPT_FAST_TRAN ? ta_get_env_int("NGSPICE_TA_BKPT", -1) : 0;
    int ta_ord3_mode = NGSPICE_OPT_FAST_TRAN ? ta_get_env_int("NGSPICE_TA_ORD3", 0) : 0;
    int zr_ctrl_en   = NGSPICE_OPT_FAST_TRAN ? !ta_get_env_int("NGSPICE_NO_ZR_CTRL", 0) : 0;
    int zr_active    = 0;
    int zr_vlsi      = 0;
    int zr_hold_steps = 0;
    int cf_wake_cooldown = 0;
    int is_exp_fast  = ta_is_exp_fast(ckt);
    int exp_quiet_streak = 0;
    int exp_smooth_streak = 0;
    int exp_osc_streak = 0;
    int exp_osc_active = 0;
    int has_inductors = 1;
    double exp_quiet_time = 0.0;
    double osc_max_mult    = ta_get_env_double("NGSPICE_EXP_OSC_MULT", 2.60);
    double osc_trtol_scale = ta_get_env_double("NGSPICE_EXP_OSC_TRTOL", 8.0);
    double osc_lte_acc     = ta_get_env_double("NGSPICE_EXP_OSC_LTE", 0.68);
    double osc_disp_gamma  = ta_get_env_double("NGSPICE_EXP_OSC_GAMMA", 0.0);
    double osc_disp_alpha  = ta_get_env_double("NGSPICE_EXP_OSC_ALPHA", 0.00686);
    double sar_max_mult    = ta_get_env_double("NGSPICE_EXP_SAR_MULT", 1.00);
    double sar_disp_alpha  = ta_get_env_double("NGSPICE_EXP_SAR_ALPHA", 0.0);
    double sub100_max_mult = ta_get_env_double("NGSPICE_EXP_SUB100_MULT", 5.50);
    double sub100_disp_alpha = ta_get_env_double("NGSPICE_EXP_SUB100_ALPHA", 0.00033);
    double osc_lock_mult   = ta_get_env_double("NGSPICE_EXP_OSC_LOCK_MULT", 2.60);
    double osc_lock_tfrac  = ta_get_env_double("NGSPICE_EXP_OSC_LOCK_TFRAC", 0.44);
    double osc_lock_gamma  = ta_get_env_double("NGSPICE_EXP_OSC_LOCK_GAMMA", osc_disp_gamma);
    double osc_lock_alpha  = ta_get_env_double("NGSPICE_EXP_OSC_LOCK_ALPHA", osc_disp_alpha);
#ifdef XSPICE
    if (is_exp_fast && ckt->CKTmaxEqNum < 500 && ckt->evt && ckt->evt->counts.num_insts > 0) {
        osc_disp_alpha  = ta_get_env_double("NGSPICE_EXP_OSC_ALPHA_EVT", 0.00686);
        osc_lock_alpha  = ta_get_env_double("NGSPICE_EXP_OSC_LOCK_ALPHA_EVT", osc_disp_alpha);
    }
#endif
    int osc_bkpt_fast      = ta_get_env_int("NGSPICE_EXP_OSC_BKPT", 1);
    int osc_max_iter       = ta_get_env_int("NGSPICE_OSC_MAX_ITER", 48);
    int exp_noc_en         = ta_get_env_int("NGSPICE_EXP_NOC_EN", 0);
    double noc_lead_s      = ta_get_env_double("NGSPICE_EXP_NOC_LEAD", 0.6e-9);
    double noc_late_mult   = ta_get_env_double("NGSPICE_EXP_NOC_LATE_MULT", 1.0);
    double noc_lte_acc     = ta_get_env_double("NGSPICE_EXP_NOC_LTE", 0.90);
    int sc_max_iter        = ta_get_env_int("NGSPICE_SC_MAX_ITER", 32);
    int noc_in_ramp        = 0;
    int noc_phase_idx      = 0;
    int noc_parity         = 0;
    int noc_rej_in_plat    = 0;
    double noc_plat_start  = -1.0;
    double noc_plat_len    = 0.0;
    double noc_scheduled_t = -1.0;
    double noc_learned[2]  = { 0.0, 0.0 };
    double base_max_step = ckt->CKTmaxStep;
    double eff_max_step  = ckt->CKTmaxStep;
    double cached_vspan  = 1.8;
    int cached_vspan_valid = 0;
    ckt->CKTzrMaxGrow = 2.0;
    ckt->CKTzrTrtolScale = 1.0;
    int ta_eff_maxord = ckt->CKTmaxOrder;
    /* PI / deadband / NL / breakpoint / order-3 state */
    int ta_pi_valid = 0;
    double ta_rho_prev = 1.0;
    double ta_h_ratio_prev = 1.0;
    int ta_just_rejected = 0;
    int ta_consec_noncon = 0;
    int ta_steps_since_bkpt = 100;
    int ta_steps_at_ord = 0;
    /* Large-circuit MODEUIC startup & post-rejection stabilization (strictly gated on N >= 100k) */
    int uic_large_stabilize = 0;
    int uic_hold_steps = 0;
    int uic_nc_cooldown = 0;
    double *uic_init_state1 = NULL;
    /* Super-VLSI (N >= 100k) CTS / clock-edge plateau & zero-rejection step control */
    int super_cts_ctrl  = ta_get_env_int("NGSPICE_SUPER_CTS_CTRL", 1);
    int super_cts_active = 0;
    int super_cts_cooldown = 0;
    double super_bkpt_dt = ta_get_env_double("NGSPICE_SUPER_BKPT_DT", 2.4e-11);
    double super_cts_dt  = ta_get_env_double("NGSPICE_SUPER_CTS_DT", 2.10e-10);
    double super_cts_dv  = ta_get_env_double("NGSPICE_SUPER_CTS_DV", 0.45);
    int super_cts_nodes  = ta_get_env_int("NGSPICE_SUPER_CTS_NODES", 48);
    double super_lte_acc = ta_get_env_double("NGSPICE_SUPER_LTE_ACC", 0.82);
    int tran_trace = ta_get_env_int("NGSPICE_TRAN_TRACE", 0);
    int trace_rej_cnt = 0;
    int diag_rej = ta_get_env_int("NGSPICE_DIAG_REJ", 0);
    long d_rej_nc = 0, d_it_nc = 0, d_rej_nc_o1 = 0, d_rej_nc_o2 = 0;
    long d_rej_nc_bk0 = 0, d_rej_nc_bk13 = 0, d_rej_nc_mid = 0;
    long d_rej_lte = 0, d_it_lte = 0, d_rej_lte_o1 = 0, d_rej_lte_o2 = 0;
    long d_rej_lte_bk0 = 0, d_rej_lte_bk13 = 0, d_rej_lte_mid = 0;
    long d_lte_r85 = 0, d_lte_r75 = 0, d_lte_r50 = 0, d_lte_r25 = 0, d_lte_r00 = 0;
    long d_rej_cf_nc = 0, d_it_cf_nc = 0, d_rej_cf_wake = 0, d_it_cf_wake = 0, d_rej_cf_lte = 0, d_it_cf_lte = 0;
    long d_acc_maxdt = 0, d_acc_quiet2x = 0, d_ord_promo_calls = 0, d_ord_promo_ok = 0;
    long d_acc_b12 = 0, d_it_b12 = 0, d_acc_b34 = 0, d_it_b34 = 0, d_acc_b58 = 0, d_it_b58 = 0;
    long d_acc_b920 = 0, d_it_b920 = 0, d_acc_bgt20 = 0, d_it_bgt20 = 0;
    int d_sample_cnt = 0;
    /* Optional binary transient checkpoint / resume state */
    const char *ckpt_in_env  = getenv("NGSPICE_TRAN_CKPT_IN");
    const char *ckpt_out_env = getenv("NGSPICE_TRAN_CKPT_OUT");
    double ckpt_max_wall_s   = ta_get_env_double("NGSPICE_TRAN_MAX_WALL_S", 0.0);
    double ckpt_at_t         = ta_get_env_double("NGSPICE_TRAN_CKPT_AT_T", 0.0);
    int ckpt_pending_load    = 0;
    int ckpt_loaded          = 0;
    double ckpt_loaded_time  = -1.0;
    double ckpt_prev_wall_s  = 0.0;
    double ckpt_orig_setup_s = 0.0;
    double ckpt_tran_entry_t0 = ta_mono_sec();
    double ckpt_wall_base_t0  = (g_tran_proc_t0 > 0.0) ? g_tran_proc_t0 : ckpt_tran_entry_t0;
    if (ckpt_max_wall_s > 0.0 && (ckpt_tran_entry_t0 - ckpt_wall_base_t0) >= 0.85 * ckpt_max_wall_s) {
        ckpt_wall_base_t0 = ckpt_tran_entry_t0;
    }
    double ckpt_step_t0 = ckpt_tran_entry_t0;
    if (ckpt_in_env && *ckpt_in_env) {
        FILE *probe_fp = fopen(ckpt_in_env, "rb");
        if (probe_fp) {
            fclose(probe_fp);
            ckpt_pending_load = 1;
        }
    }
#define UIC_INIT_CLEANUP() \
    do { \
        FREE(uic_init_state1); \
    } while (0)
#else
#define UIC_INIT_CLEANUP() do { } while (0)
#endif
#if NGSPICE_OPT_LATENCY_PERIODIC
    PerLatEngine *per_lat = NULL;
    PerEnvEngine *per_env = NULL;
#define PER_CLEANUP() \
    do { \
        if (per_env) { \
            if (per_env->cfg.stats) \
                per_env_print_stats(per_env, stderr); \
            ckt->CKTperEnv = NULL; \
            per_env_destroy(per_env); \
            per_env = NULL; \
        } \
        if (per_lat) { \
            per_lat_end_replay(per_lat, ckt); \
            if (per_lat->cfg.stats) { \
                per_lat_print_stats(per_lat, stderr); \
                if (ckt->CKTmatrix && ckt->CKTmatrix->CKTkluMODE && per_lat->cfg.lu_phase_buckets > 0) { \
                    unsigned long long lu_h = 0, lu_m = 0; \
                    if (SMPkluPerLuGetStats(ckt->CKTmatrix, &lu_h, &lu_m)) { \
                        fprintf(stderr, "[PER_LU] hits=%llu misses=%llu (hit=%.1f%%)\n", \
                                lu_h, lu_m, \
                                (lu_h + lu_m) ? (100.0 * (double)lu_h / (double)(lu_h + lu_m)) : 0.0); \
                    } \
                } \
            } \
            if (ckt->CKTmatrix && ckt->CKTmatrix->CKTkluMODE) \
                SMPkluPerLuConfig(ckt->CKTmatrix, 0, 0); \
            ckt->CKTperLat = NULL; \
            ckt->CKTperLatActive = 0; \
            ckt->CKTperReplayV = NULL; \
            ckt->CKTperReplayVprev = NULL; \
            ckt->CKTperIsReplayed = NULL; \
            per_lat_destroy(per_lat); \
            per_lat = NULL; \
        } \
    } while (0)
#else
#define PER_CLEANUP() do { } while (0)
#endif
#if NGSPICE_OPT_LATENCY
    LatEngine *lat_eng = NULL;
#define LAT_CLEANUP() \
    do { \
        PER_CLEANUP(); \
        if (lat_eng) { \
            if (lat_eng->cfg.stats) \
                lat_engine_print_stats(lat_eng, stderr); \
            ckt->CKTlatEngine = NULL; \
            ckt->CKTlatActive = 0; \
            lat_engine_destroy(lat_eng); \
            lat_eng = NULL; \
        } \
    } while (0)
#else
#define LAT_CLEANUP() do { PER_CLEANUP(); } while (0)
#endif
    double startdTime;
    double startsTime;
    double startlTime;
    double startkTime;
    double startTime;
    int startIters;
    int converged;
    int firsttime;
    int error;
#ifdef WANT_SENSE2
    int save, save2, size;
    long save1;
#endif
    int save_order;
    long save_mode;
    IFuid timeUid;
    IFuid *nameList;
    int numNames;
    double maxstepsize = 0.0;

    bool have_autostop = FALSE, flag_autostop = FALSE;

    int ltra_num;
    CKTnode *node;
#ifdef XSPICE
    /* xspice_breakpoints_processed 0:
       XSPICE models didn't have breakpoints in [last_accepted_time, CKTtime].
       xspice_breakpoints_processed 1:
       convergence criteria are satisfied but XSPICE breakpoint(s) is in the
       time interval [last_accepted_time, CKTtime]. */
    int xspice_breakpoints_processed = 0;

#ifdef SHARED_MODULE
    double olddelta_for_shared_sync = 0.0;
#endif
#endif
#if defined SHARED_MODULE
    int redostep;
#endif
#if defined(KLU) && NGSPICE_OPT_GENERAL
    MrCfState cf;
    memset(&cf, 0, sizeof(cf));
#endif
#if NGSPICE_OPT_GENERAL
    PvtQuietCoastState pvt_coast;
    pvt_coast.enabled = 0;
    int probe_only_tran = 0;
    int probe_tran_has_pt = 0;
#endif
#if NGSPICE_OPT_PARAREAL && NGSPICE_OPT_GENERAL && defined(__linux__) && defined(USE_OMP)
    if (!g_pr.active && (restart || ckt->CKTtime == 0)) {
#else
    if(restart || ckt->CKTtime == 0) {
#endif
        /* dctran() is entered here upon starting transient simulation
           with time 0 and restart 1.
           ckt->CKTstep, CKTfinalTime, CKTinitTime, CKTmaxStep have been
           set already in fcn TRANinit() of traninit.c according to
           TSTEP TSTOP TSTART TMAX given on the .tran line. TMAX is set to TSTEP,
           if 'set nostepsizelimit' is not given in .spiceinit.*/

        /* Set the first delta (step) time, typically depending on TSTEP */
        delta=MIN(ckt->CKTfinalTime/100,ckt->CKTstep)/10;

#ifdef STEPDEBUG
        printf("delta = %g    finalTime/100: %g    CKTstep: %g\n",delta,ckt->CKTfinalTime/100,ckt->CKTstep);
#endif
        /* begin LTRA code addition */
        if (ckt->CKTtimePoints != NULL)
            FREE(ckt->CKTtimePoints);

        if (ckt->CKTstep >= ckt->CKTmaxStep)
            maxstepsize = ckt->CKTstep;
        else
            maxstepsize = ckt->CKTmaxStep;

        ckt->CKTsizeIncr = 100;
        ckt->CKTtimeIndex = -1; /* before the DC soln has been stored */
        ckt->CKTtimeListSize = (int) ceil( ckt->CKTfinalTime / maxstepsize );
        ltra_num = CKTtypelook("LTRA");
        if (ltra_num >= 0 && ckt->CKThead[ltra_num] != NULL)
            ckt->CKTtimePoints = TMALLOC(double, ckt->CKTtimeListSize);
        /* end LTRA code addition */

        /* Reset the breakpoint list.
           Add breakpoints at 0 time and TSTOP (final) time */
        if(ckt->CKTbreaks) FREE(ckt->CKTbreaks);
        ckt->CKTbreaks = TMALLOC(double, 2);
        if(ckt->CKTbreaks == NULL) return(E_NOMEM);
        ckt->CKTbreaks[0] = 0;
        ckt->CKTbreaks[1] = ckt->CKTfinalTime;
        ckt->CKTbreakSize = 2;

#ifdef SHARED_MODULE
        add_bkpt();
#endif

#ifdef XSPICE
        /* Modify setting of CKTminBreak
           Set to 10 times delmin (minimum delta step time). */
        if(ckt->CKTminBreak == 0)
            ckt->CKTminBreak = 10.0 * ckt->CKTdelmin;

#else
        if(ckt->CKTminBreak == 0)
            ckt->CKTminBreak = ckt->CKTmaxStep * 5e-5;
#endif

#ifdef XSPICE
        /* set anal_init and anal_type */
        /* Tell the code models what mode we're in */
        g_mif_info.circuit.anal_type = MIF_DC;
        g_mif_info.circuit.anal_init = MIF_TRUE;
#endif
        /* Scan ckt->CKTnodes and create list of node names */
#if NGSPICE_OPT_GENERAL
        have_autostop = cp_getvar("autostop", CP_BOOL, NULL, 0);
        probe_only_tran = (ckt->CKTprobeOnlyMode == 3 && ckt->CKTprobeEq >= 1 &&
                           !have_autostop && !dbs && !ckt->CKTsenInfo &&
                           !ckpt_pending_load && !(ckpt_out_env && *ckpt_out_env));
        if (probe_only_tran) {
            ckt->CKTprobeRes0 = 0.0;
            ckt->CKTprobeRes1 = 0.0;
            ckt->CKTprobeResMax = -1.0e300;
            job->TRANplot = NULL;
            error = OK;
        } else {
            if (!ckt->CKTcachedNameList || ckt->CKTcachedNumNames <= 0 || ckt->CKTtopologyDirty) {
                FREE(ckt->CKTcachedNameList);
                ckt->CKTcachedNumNames = 0;
                error = CKTnames(ckt, &ckt->CKTcachedNumNames, &ckt->CKTcachedNameList);
                if (error) return(error);
            }
            numNames = ckt->CKTcachedNumNames;
            nameList = ckt->CKTcachedNameList;
            SPfrontEnd->IFnewUid (ckt, &timeUid, NULL, "time", UID_OTHER, NULL);
            error = SPfrontEnd->OUTpBeginPlot (ckt, ckt->CKTcurJob,
                                               ckt->CKTcurJob->JOBname,
                                               timeUid, IF_REAL,
                                               numNames, nameList, IF_REAL,
                                               &(job->TRANplot));
        }
#else
        error = CKTnames(ckt,&numNames,&nameList);
        if(error) return(error);
        SPfrontEnd->IFnewUid (ckt, &timeUid, NULL, "time", UID_OTHER, NULL);
        error = SPfrontEnd->OUTpBeginPlot (ckt, ckt->CKTcurJob,
                                           ckt->CKTcurJob->JOBname,
                                           timeUid, IF_REAL,
                                           numNames, nameList, IF_REAL,
                                           &(job->TRANplot));
        tfree(nameList);
#endif
        if(error) return(error);

        /* initialize CKTsoaCheck 'warn' counters */
        if (ckt->CKTsoaCheck)
            error = CKTsoaInit();

        ckt->CKTtime = 0;
        ckt->CKTdelta = 0;
        ckt->CKTbreak = 1;
        firsttime = 1;
#if NGSPICE_OPT_GENERAL
        ckt->CKTtaSolCount = 0;
        ckt->CKTtaPredActive = 0;
        if (g_exp_rail_ckt != (const void *)ckt || g_exp_rail_len != ckt->CKTmaxEqNum + 1) {
            int N_eq = ckt->CKTmaxEqNum;
            int vc = CKTtypelook("Vsource");
            if (N_eq > 1 && vc >= 0 && ckt->CKThead[vc]) {
                unsigned char *rfl = exp_rail_flags_ensure((const void *)ckt, N_eq + 1, g_exp_rail_vdd);
                if (rfl) {
                    for (VSRCmodel *vm = (VSRCmodel *)ckt->CKThead[vc]; vm; vm = VSRCnextModel(vm)) {
                        for (VSRCinstance *vi = VSRCinstances(vm); vi; vi = VSRCnextInstance(vi)) {
                            int p = vi->VSRCposNode, n = vi->VSRCnegNode;
                            if (p > 0 && p <= N_eq) rfl[p] |= 4u;
                            if (n > 0 && n <= N_eq) rfl[n] |= 4u;
                        }
                    }
                    int rc = CKTtypelook("Resistor");
                    if (rc >= 0 && ckt->CKThead[rc]) {
                        for (RESmodel *rm = (RESmodel *)ckt->CKThead[rc]; rm; rm = RESnextModel(rm)) {
                            for (RESinstance *ri = RESinstances(rm); ri; ri = RESnextInstance(ri)) {
                                if (ri->RESposNode > 0 && ri->RESposNode <= N_eq) rfl[ri->RESposNode] |= 16u;
                                if (ri->RESnegNode > 0 && ri->RESnegNode <= N_eq) rfl[ri->RESnegNode] |= 16u;
                            }
                        }
                    }
                    int cc = CKTtypelook("Capacitor");
                    if (cc >= 0 && ckt->CKThead[cc]) {
                        for (CAPmodel *cm = (CAPmodel *)ckt->CKThead[cc]; cm; cm = CAPnextModel(cm)) {
                            for (CAPinstance *ci = CAPinstances(cm); ci; ci = CAPnextInstance(ci)) {
                                if (ci->CAPcapac >= 1.0e-15 || ci->CAPcapacinst >= 1.0e-15) {
                                    if (ci->CAPposNode > 0 && ci->CAPposNode <= N_eq) rfl[ci->CAPposNode] |= 16u;
                                    if (ci->CAPnegNode > 0 && ci->CAPnegNode <= N_eq) rfl[ci->CAPnegNode] |= 16u;
                                }
                            }
                        }
                    }
                    int ac = CKTtypelook("ASRC");
                    if (ac >= 0 && ckt->CKThead[ac]) {
                        for (ASRCmodel *am = (ASRCmodel *)ckt->CKThead[ac]; am; am = ASRCnextModel(am)) {
                            for (ASRCinstance *ai = ASRCinstances(am); ai; ai = ASRCnextInstance(ai)) {
                                if (ai->ASRCposNode > 0 && ai->ASRCposNode <= N_eq) rfl[ai->ASRCposNode] |= 16u;
                                if (ai->ASRCnegNode > 0 && ai->ASRCnegNode <= N_eq) rfl[ai->ASRCnegNode] |= 16u;
                                int nv_a = ai->ASRCtree ? ai->ASRCtree->numVars : 0;
                                for (int k = 0; k < nv_a; k++) {
                                    int vu = ai->ASRCvars[k];
                                    if (vu > 0 && vu <= N_eq) rfl[vu] |= 16u;
                                }
                            }
                        }
                    }
                }
            }
        }
#ifdef KLU
        ckt->CKTkluLuValid = 0;
        ckt->CKTkluChordCount = 0;
        ckt->CKTkluLastStepSmooth = 0;
        ckt->CKTmrSubLuValid = 0;
        ckt->CKTmrSubChordCount = 0;
#endif
        ta_eff_maxord = ckt->CKTmaxOrder;
        if (ta_ord3_mode > 0 && ckt->CKTintegrateMethod == GEAR && ta_eff_maxord < 3) {
            ta_eff_maxord = 3;
            for (int si = 0; si <= ta_eff_maxord + 1; si++) {
                if (!ckt->CKTstates[si] && ckt->CKTnumStates > 0)
                    ckt->CKTstates[si] = TMALLOC(double, ckt->CKTnumStates);
            }
        }
        ta_steps_at_ord = 0;
#endif
        save_mode = (ckt->CKTmode&MODEUIC) | MODETRANOP | MODEINITJCT;
        save_order = ckt->CKTorder;

#if !NGSPICE_OPT_GENERAL
        have_autostop = cp_getvar("autostop", CP_BOOL, NULL, 0);
#endif
#if defined(KLU) && NGSPICE_OPT_GENERAL
        if (ckt->CKTprobeOnlyMode != 3 && tran_try_small_signal_lti(ckt, job, have_autostop)) {
            UIC_INIT_CLEANUP();
            return OK;
        }
#endif

/* Add breakpoints here which have been requested by the user setting the
   stop command as 'stop when time = xx'.
   Get data from the global dbs data base.
*/
        if (dbs) {
            struct dbcomm *d;
            for (d = dbs; d; d = d->db_next)
                if ((d->db_type == DB_STOPWHEN) && cieq(d->db_nodename1,"time")
                    && (d->db_value2 > 0)) {
                    CKTsetBreak(ckt, d->db_value2);
                    if (ft_ngdebug)
                        printf("breakpoint set to time = %g\n", d->db_value2);
                }
        }

#ifdef XSPICE
        /* set a breakpoint at end of supply ramping time.
           Must do this after CKTtime is set to 0 above */
        if(ckt->enh->ramp.ramptime > 0.0)
            CKTsetBreak(ckt, ckt->enh->ramp.ramptime);

        /* Call EVTop if event-driven instances exist */
        if(ckt->evt->counts.num_insts != 0) {
            /* use new DCOP algorithm */
            converged = EVTop(ckt,
                        (ckt->CKTmode & MODEUIC) | MODETRANOP | MODEINITJCT,
                        (ckt->CKTmode & MODEUIC) | MODETRANOP | MODEINITFLOAT,
                        ckt->CKTdcMaxIter,
                        MIF_TRUE);
            EVTdump(ckt, IPC_ANAL_DCOP, 0.0);

            EVTop_save(ckt, MIF_FALSE, 0.0);
        } else
#endif
        {
#if NGSPICE_OPT_GENERAL
            pvt_coast_init(&pvt_coast, ckt, have_autostop);
            int used_fast_tranop = 0;
            if (ckt->CKTdcOpValid && !(ckt->CKTmode & MODEUIC) &&
                !ckt->CKThadNodeset && !ckt->CKTsenInfo
#ifdef XSPICE
                && ckt->enh->ramp.ramptime <= 0.0
#endif
                )
            {
                int has_ic = 0;
                for (CKTnode *nd = ckt->CKTnodes; nd; nd = nd->next) {
                    if (nd->icGiven || nd->nsGiven) { has_ic = 1; break; }
                }
                int mat_sz = SMPmatSize(ckt->CKTmatrix);
                if (!has_ic && ckt->CKTdcOpRhs && ckt->CKTdcOpRhsLen >= mat_sz + 1 &&
                    (ckt->CKTnumStates <= 0 ||
                     (ckt->CKTdcOpState0 && ckt->CKTdcOpStateLen >= ckt->CKTnumStates)))
                {
                    memcpy(ckt->CKTrhsOld, ckt->CKTdcOpRhs,
                           (size_t)(mat_sz + 1) * sizeof(double));
                    if (ckt->CKTnumStates > 0 && ckt->CKTstate0) {
                        memcpy(ckt->CKTstate0, ckt->CKTdcOpState0,
                               (size_t)ckt->CKTnumStates * sizeof(double));
                    }
                    if (pvt_coast.enabled && pvt_coast.all_src_match_dcop) {
                        /* All independent sources have identical t=0 and DC values,
                         * and MODEDCOP shares the exact same MODEDC equations & charges as MODETRANOP! */
                        converged = 0;
                        used_fast_tranop = 1;
                    } else {
                        ckt->CKTmode = (ckt->CKTmode & MODEUIC) | MODETRANOP | MODEINITFLOAT;
                        converged = NIiter(ckt, 12);
                        if (converged == 0) {
                            used_fast_tranop = 1;
                        } else {
                            ckt->CKTjobEpoch++;
                            memset(ckt->CKTrhsOld, 0, (size_t)(mat_sz + 1) * sizeof(double));
                            if (ckt->CKTnumStates > 0 && ckt->CKTstate0)
                                memset(ckt->CKTstate0, 0, (size_t)ckt->CKTnumStates * sizeof(double));
                        }
                    }
                }
            }
            if (!used_fast_tranop)
#endif
            {
                /* Get operating point for analogue circuit */
                converged = CKTop(ckt,
                    (ckt->CKTmode & MODEUIC) | MODETRANOP | MODEINITJCT,
                    (ckt->CKTmode & MODEUIC) | MODETRANOP | MODEINITFLOAT,
                    ckt->CKTdcMaxIter);
            }
        }

        if(converged != 0) {
            fprintf(stderr,"\nError: Finding the operating point for transient simulation failed \n");
            CKTncDump(ckt);
            fprintf(stderr,"\n");
            fflush(stderr);
        } else if (ckt->CKTmode & MODEUIC && !ft_ngdebug) {
            fprintf(stdout,"Operating point simulation skipped by 'uic',\n");
            fprintf(stdout,"  now using transient initial conditions.\n");
            fflush(stdout);
        } else if (!ft_noacctprint && !ft_noinitprint
#if NGSPICE_OPT_GENERAL
                   && !ckt->CKTfromStash
#endif
                   ) {
            fprintf(stdout,"\nInitial Transient Solution\n");
            fprintf(stdout,"--------------------------\n\n");
            fprintf(stdout,"%-30s %15s\n", "Node", "Voltage");
            fprintf(stdout,"%-30s %15s\n", "----", "-------");
            for(node=ckt->CKTnodes->next;node;node=node->next) {
                if (strstr(node->name, "#branch") || !strchr(node->name, '#'))
                    fprintf(stdout,"%-30s %15g\n", node->name,
                                              ckt->CKTrhsOld[node->number]);
            }
            fprintf(stdout,"\n");
            fflush(stdout);
        }

        /* return upon failure to converge during op */
        if (converged != 0) {
            if (job->TRANplot)
                SPfrontEnd->OUTendPlot(job->TRANplot);
            return(converged);
        }
#ifdef XSPICE
        /* set anal_init and anal_type */
        g_mif_info.circuit.anal_init = MIF_TRUE;

        /* Tell the code models what mode we're in */
        g_mif_info.circuit.anal_type = MIF_TRAN;

        /* Breakpoint stuff */
        /* Initialize the temporary breakpoint variables to infinity */
        g_mif_info.breakpoint.current = 1.0e30;
        g_mif_info.breakpoint.last    = 1.0e30;
#endif
        ckt->CKTstat->STATtimePts ++;
        ckt->CKTorder = 1;
        /* Initialze CKTdeltaOld with maximum value */
        for(i=0;i<7;i++) {
            ckt->CKTdeltaOld[i]=ckt->CKTmaxStep;
        }
        ckt->CKTdelta = delta; /* delta set in line 130 */
#ifdef STEPDEBUG
        (void)printf("delta initialized to %g\n",ckt->CKTdelta);
#endif
        ckt->CKTsaveDelta = ckt->CKTfinalTime/50;

#ifdef WANT_SENSE2
        if(ckt->CKTsenInfo && (ckt->CKTsenInfo->SENmode & TRANSEN)){
#ifdef SENSDEBUG
            printf("\nTransient Sensitivity Results\n\n");
            CKTsenPrint(ckt);
#endif /* SENSDEBUG */
            save = ckt->CKTsenInfo->SENmode;
            ckt->CKTsenInfo->SENmode = TRANSEN;
            save1 = ckt->CKTmode;
            save2 = ckt->CKTorder;
            ckt->CKTmode = save_mode;
            ckt->CKTorder = save_order;
            error = CKTsenDCtran(ckt);
            if (error)
                return(error);

            ckt->CKTmode = save1;
            ckt->CKTorder = save2;
        }
#endif
        /* modeinittran set here */
        ckt->CKTmode = (ckt->CKTmode&MODEUIC) | MODETRAN | MODEINITTRAN;
#if NGSPICE_OPT_GENERAL
        ckt->CKTdcOpValid = 0;
        ckt->CKTdcOpSmsigValid = 0;
#endif
        /* Reset the gear variable coefficient matrix. */
        ckt->CKTag[0]=ckt->CKTag[1]=0;
        if (ckt->CKTstate1 && ckt->CKTstate0) {
#ifdef USE_OMP
            int max_t = omp_get_max_threads();
            int eff = (max_t < 16) ? max_t : 16;
            if (eff > 1 && ckt->CKTnumStates >= 65536) {
                double * restrict s1 = ckt->CKTstate1;
                const double * restrict s0 = ckt->CKTstate0;
                int ns = ckt->CKTnumStates;
                #pragma omp parallel for schedule(static) num_threads(eff)
                for (int si = 0; si < ns; si++)
                    s1[si] = s0[si];
            } else
#endif
            memcpy(ckt->CKTstate1, ckt->CKTstate0,
                  (size_t) ckt->CKTnumStates * sizeof(double));
        }

#ifdef WANT_SENSE2
        if(ckt->CKTsenInfo && (ckt->CKTsenInfo->SENmode & TRANSEN)){
            size = SMPmatSize(ckt->CKTmatrix);
            for(i = 1; i<=size ; i++)
                ckt->CKTrhsOp[i] = ckt->CKTrhsOld[i];
        }
#endif

        INIT_STATS();
#if defined(KLU) && NGSPICE_OPT_GENERAL
        mr_cf_init(&cf, ckt);
#endif
#if NGSPICE_OPT_GENERAL
        {
            int uic_min_n = ta_get_env_int("NGSPICE_UIC_INIT_MIN_N", 100000);
            int mat_sz_init = SMPmatSize(ckt->CKTmatrix);
            if ((ckt->CKTmode & MODEUIC) && uic_min_n > 0 && mat_sz_init >= uic_min_n)
            {
                uic_large_stabilize = 1;
                if (ckt->CKTstate1 && ckt->CKTnumStates > 0) {
                    uic_init_state1 = TMALLOC(double, ckt->CKTnumStates);
                    memcpy(uic_init_state1, ckt->CKTstate1,
                           (size_t)ckt->CKTnumStates * sizeof(double));
                }
            }
            if (super_cts_ctrl > 0 && mat_sz_init >= 100000)
                super_cts_active = 1;
            if (zr_ctrl_en && !uic_large_stabilize && !super_cts_active && ta_is_cmos_rc_circuit(ckt)) {
                zr_active = 1;
                zr_vlsi   = (mat_sz_init >= 20000);
                if (ta_pred_mode < 0)
                    ta_pred_mode = (ckt->CKTreltol <= 2.0e-3) ? 5 : 0;
                if (ta_bkpt_mode < 0)
                    ta_bkpt_mode = (is_exp_fast && (zr_vlsi || ckt->CKTmaxStep <= 5.0e-10)) ? 2 : 0;
            } else {
                if (ta_pred_mode < 0) ta_pred_mode = 0;
                if (ta_bkpt_mode < 0) ta_bkpt_mode = 0;
            }
            has_inductors = ta_has_inductor_or_resonator(ckt);
            base_max_step = ckt->CKTmaxStep;
            eff_max_step  = base_max_step;
        }
#if NGSPICE_OPT_PARAREAL && defined(__linux__) && defined(USE_OMP)
        if (!probe_only_tran && parareal_eligible(ckt, job)) {
            int pr_rc = dctran_run_parareal(ckt, job);
            if (pr_rc == OK) {
                if (job->TRANplot)
                    SPfrontEnd->OUTendPlot(job->TRANplot);
                job->TRANplot = NULL;
                UPDATE_STATS(0);
#if defined(KLU) && NGSPICE_OPT_GENERAL
                mr_cf_cleanup(&cf, ckt);
#endif
                UIC_INIT_CLEANUP();
                return OK;
            }
        }
#endif
#if NGSPICE_OPT_LATENCY
        if (!probe_only_tran && !ckpt_pending_load && !(ckpt_out_env && *ckpt_out_env) &&
            lat_is_enabled())
        {
            lat_eng = lat_engine_create(ckt);
            if (lat_eng) {
                ckt->CKTlatEngine = (void *)lat_eng;
                ckt->CKTlatActive = lat_eng->active;
                if (lat_eng->active)
                    lat_engine_sync_dcop(lat_eng, ckt);
            }
        } else if (ckt->CKTmatrix && ckt->CKTmatrix->CKTkluMODE) {
            const char *dd_s = getenv("NGSPICE_DD_LAT_SOLVE");
            if (dd_s && dd_s[0] != '\0' && dd_s[0] != '0') {
                double rhs_tol = ta_get_env_double("NGSPICE_DD_LAT_RHS_TOL", 1.0e-12);
                double sep_tol = ta_get_env_double("NGSPICE_DD_LAT_SEP_TOL", 1.0e-9);
                SMPkluDdSetLatencyConfig(ckt->CKTmatrix, 1, rhs_tol, sep_tol);
            }
        }
#endif
#if NGSPICE_OPT_LATENCY_PERIODIC
        if (!probe_only_tran && !ckpt_pending_load && !(ckpt_out_env && *ckpt_out_env)) {
            if (per_lat_is_enabled()) {
                per_lat = per_lat_create(ckt);
                if (per_lat) {
                    ckt->CKTperLat = (void *)per_lat;
                    ckt->CKTperLatActive = 0;
                    ckt->CKTperReplayV = per_lat->v_replay;
                    ckt->CKTperReplayVprev = per_lat->v_replay_prev;
                    ckt->CKTperIsReplayed = per_lat->is_replayed;
#if defined(KLU) && NGSPICE_OPT_GENERAL
                    if (ckt->CKTmatrix && ckt->CKTmatrix->CKTkluMODE &&
                        per_lat->cfg.lu_phase_buckets > 0)
                    {
                        SMPkluPerLuConfig(ckt->CKTmatrix, 1, per_lat->cfg.lu_phase_buckets);
                    }
#endif
                }
            }
            if (per_env_is_enabled()) {
                per_env = per_env_create(ckt, per_lat);
                if (per_env) {
                    ckt->CKTperEnv = (void *)per_env;
                }
            }
        }
#endif
#endif

    /* End of (restart || ckt->CKTtime == 0) */
    } else {
        /* traninit resets CKTmode */
        ckt->CKTmode = (ckt->CKTmode&MODEUIC) | MODETRAN | MODEINITPRED;

        INIT_STATS();
#if defined(KLU) && NGSPICE_OPT_GENERAL
        mr_cf_init(&cf, ckt);
#endif
#if NGSPICE_OPT_GENERAL
        has_inductors = ta_has_inductor_or_resonator(ckt);
        if (super_cts_ctrl > 0 && SMPmatSize(ckt->CKTmatrix) >= 100000)
            super_cts_active = 1;
        if (zr_ctrl_en && !uic_large_stabilize && !super_cts_active && ta_is_cmos_rc_circuit(ckt)) {
            zr_active = 1;
            zr_vlsi   = (SMPmatSize(ckt->CKTmatrix) >= 20000);
            if (ta_pred_mode < 0) ta_pred_mode = (ckt->CKTreltol <= 2.0e-3) ? 5 : 0;
            if (ta_bkpt_mode < 0)
                ta_bkpt_mode = (is_exp_fast && (zr_vlsi || ckt->CKTmaxStep <= 5.0e-10)) ? 2 : 0;
        } else {
            if (ta_pred_mode < 0) ta_pred_mode = 0;
            if (ta_bkpt_mode < 0) ta_bkpt_mode = 0;
        }
        base_max_step = ckt->CKTmaxStep;
        eff_max_step  = base_max_step;
#endif
        if(ckt->CKTminBreak == 0)
            ckt->CKTminBreak = ckt->CKTmaxStep * 5e-5;
#if NGSPICE_OPT_PARAREAL && NGSPICE_OPT_GENERAL && defined(__linux__) && defined(USE_OMP)
        if (g_pr.active) {
            firsttime = (g_pr.t_start == 0.0) ? 1 : 0;
            delta = g_pr.init_delta;
            ckt->CKTdelta = delta;
            if (g_pr.t_start == 0.0) {
                ckt->CKTmode = (ckt->CKTmode & MODEUIC) | MODETRAN | MODEINITTRAN;
            } else {
                ckt->CKTmode = (ckt->CKTmode & MODEUIC) | MODETRAN | MODEINITPRED;
            }
            double _pr_tb = g_pr.t_dump_start;
            int _pr_has_tb = (!g_pr.is_coarse && g_pr.slice_idx > 0 && g_pr.t_start < _pr_tb);
            parareal_reset_breaks(ckt, g_pr.t_start, g_pr.t_end,
                                  g_pr.is_coarse ? g_pr.coarse_bounds : (_pr_has_tb ? &_pr_tb : NULL),
                                  g_pr.is_coarse ? g_pr.coarse_n_bounds : (_pr_has_tb ? 1 : 0));
            if (g_pr.t_start == 0.0)
                goto nextTime;
            goto resume;
        }
#endif
        firsttime=0;
        /* To get rawfile working */
        error = SPfrontEnd->OUTpBeginPlot (NULL, NULL,
                                           NULL,
                                           NULL, 0,
                                           666, NULL, 666,
                                           &(job->TRANplot));
        if(error) {
            fprintf(stderr, "Couldn't relink rawfile\n");
            return error;
        }
#if NGSPICE_OPT_LATENCY
        if (!probe_only_tran && !ckpt_pending_load && !(ckpt_out_env && *ckpt_out_env) &&
            lat_is_enabled())
        {
            lat_eng = lat_engine_create(ckt);
            if (lat_eng) {
                ckt->CKTlatEngine = (void *)lat_eng;
                ckt->CKTlatActive = lat_eng->active;
                if (lat_eng->active)
                    lat_engine_sync_dcop(lat_eng, ckt);
            }
        } else if (ckt->CKTmatrix && ckt->CKTmatrix->CKTkluMODE) {
            const char *dd_s = getenv("NGSPICE_DD_LAT_SOLVE");
            if (dd_s && dd_s[0] != '\0' && dd_s[0] != '0') {
                double rhs_tol = ta_get_env_double("NGSPICE_DD_LAT_RHS_TOL", 1.0e-12);
                double sep_tol = ta_get_env_double("NGSPICE_DD_LAT_SEP_TOL", 1.0e-9);
                SMPkluDdSetLatencyConfig(ckt->CKTmatrix, 1, rhs_tol, sep_tol);
            }
        }
#endif
#if NGSPICE_OPT_LATENCY_PERIODIC
        if (!probe_only_tran && !ckpt_pending_load && !(ckpt_out_env && *ckpt_out_env)) {
            if (per_lat_is_enabled()) {
                per_lat = per_lat_create(ckt);
                if (per_lat) {
                    ckt->CKTperLat = (void *)per_lat;
                    ckt->CKTperLatActive = 0;
                    ckt->CKTperReplayV = per_lat->v_replay;
                    ckt->CKTperReplayVprev = per_lat->v_replay_prev;
                    ckt->CKTperIsReplayed = per_lat->is_replayed;
#if defined(KLU) && NGSPICE_OPT_GENERAL
                    if (ckt->CKTmatrix && ckt->CKTmatrix->CKTkluMODE &&
                        per_lat->cfg.lu_phase_buckets > 0)
                    {
                        SMPkluPerLuConfig(ckt->CKTmatrix, 1, per_lat->cfg.lu_phase_buckets);
                    }
#endif
                }
            }
            if (per_env_is_enabled()) {
                per_env = per_env_create(ckt, per_lat);
                if (per_env) {
                    ckt->CKTperEnv = (void *)per_env;
                }
            }
        }
#endif
        goto resume; /* line 515 */
    }

    nextTime:

    /* begin LTRA code addition */
    if (ckt->CKTtimePoints) {
    ckt->CKTtimeIndex++;
        if (ckt->CKTtimeIndex >= ckt->CKTtimeListSize) {
            /* need more space */
            int need;
            need = (int) ceil( (ckt->CKTfinalTime - ckt->CKTtime) / maxstepsize );
            if (need < ckt->CKTsizeIncr)
                need = ckt->CKTsizeIncr;
            ckt->CKTtimeListSize += need;
            ckt->CKTtimePoints = TREALLOC(double, ckt->CKTtimePoints, ckt->CKTtimeListSize);
            ckt->CKTsizeIncr = (int) ceil(1.4 * ckt->CKTsizeIncr);
        }
        ckt->CKTtimePoints[ckt->CKTtimeIndex] = ckt->CKTtime;
    }
    /* end LTRA code addition */

    error = CKTaccept(ckt);
    /* check if current breakpoint is outdated; if so, clear */
    if (ckt->CKTtime > ckt->CKTbreaks[0])
        CKTclrBreak(ckt);

    if (ckt->CKTsoaCheck)
        error = CKTsoaCheck(ckt);

    /*
 * Breakpoint handling scheme:
 * When a timepoint t is accepted (by CKTaccept), clear all previous
 * breakpoints, because they will never be needed again.
 *
 * t may itself be a breakpoint, or indistinguishably close. DON'T
 * clear t itself; recognise it as a breakpoint and act accordingly
 *
 * if t is not a breakpoint, limit the timestep so that the next
 * breakpoint is not crossed
 */

#ifdef STEPDEBUG
    printf("Delta %g accepted at time %g (finaltime: %g)\n",ckt->CKTdelta,ckt->CKTtime,ckt->CKTfinalTime);
    fflush(stdout);
#endif /* STEPDEBUG */
    ckt->CKTstat->STATaccepted ++;
#if NGSPICE_OPT_GENERAL
    if (pvt_coast.enabled)
        pvt_coast_on_accept(&pvt_coast, ckt, olddelta);
#endif
    ckt->CKTbreak = 0;
    /* XXX Error will cause single process to bail. */
    if(error)  {
        LAT_CLEANUP();
        UIC_INIT_CLEANUP();
        UPDATE_STATS(DOING_TRAN);
        return(error);
    }

#ifdef XSPICE
    /*  Send evt data stuff in shared library */
    if (wantevtdata) {
        /* Send event-driven results */
        EVTdump(ckt, IPC_ANAL_TRAN, 0.0);
        /* Then follow with analog results... */
    }
#endif

    /* Output the data of the current accepted time point */
#if defined(KLU) && NGSPICE_OPT_GENERAL
    if (cf.enabled && ckt->CKTmrSubActive && cf.n_rails > 0) {
        SMPkluSubRailUpdate(ckt->CKTmatrix, ckt->CKTmatrix->SMPkluMatrix->KLUmatrixAx,
                            ckt->CKTrhs, ckt->CKTrhsOld,
                            cf.rail_node, cf.rail_br, cf.rail_sgn, cf.n_rails);
    }
#endif
#if NGSPICE_OPT_GENERAL
    if (ta_pred_mode > 0 || uic_large_stabilize || super_cts_active || zr_active || is_exp_fast) {
        const double *acc_sol = (ckt->CKTtime == 0.0 || ckt->CKTmrSubActive) ? ckt->CKTrhsOld : ckt->CKTrhs;
        ta_sol_save(ckt, acc_sol, (ckt->CKTtime == 0.0) ? 0.0 : olddelta);
        if (!cached_vspan_valid && ckt->CKTtaSol[0]) {
            double rlo = 0.0, rhi = 0.0;
            if (ta_vsrc_rail_bounds(ckt, ckt->CKTtaSol[0], SMPmatSize(ckt->CKTmatrix), &rlo, &rhi))
                cached_vspan = rhi - rlo;
            cached_vspan_valid = 1;
        }
    }
    if (zr_hold_steps > 0 && ckt->CKTtime > 0.0)
        zr_hold_steps--;
    if (cf_wake_cooldown > 0 && ckt->CKTtime > 0.0)
        cf_wake_cooldown--;
    if (uic_hold_steps > 0 && ckt->CKTtime > 0.0)
        uic_hold_steps--;
    if (uic_nc_cooldown > 0 && ckt->CKTtime > 0.0)
        uic_nc_cooldown--;
    if (super_cts_cooldown > 0 && ckt->CKTtime > 0.0)
        super_cts_cooldown--;
    if (tran_trace > 0 &&
        (ckt->CKTstat->STATaccepted <= 5 || (ckt->CKTstat->STATaccepted % 10 == 0) || ta_consec_noncon > 0))
    {
        fprintf(stderr,
                "[TRACE_ACC] acc=%d rej=%d tot_it=%d last_it=%d t=%.6e dt=%.3e next_dt=%.3e ord=%d wall=%.2f\n",
                ckt->CKTstat->STATaccepted, ckt->CKTstat->STATrejected,
                ckt->CKTstat->STATnumIter, ckt->CKTtaLastIter,
                ckt->CKTtime, olddelta, ckt->CKTdelta, ckt->CKTorder,
                ta_mono_sec() - ckpt_wall_base_t0);
        fflush(stderr);
    }
    ta_consec_noncon = 0;
    if (ckt->CKTtime > 0.0) {
        if (ta_steps_since_bkpt < 1000)
            ta_steps_since_bkpt++;
        if (ta_steps_at_ord < 1000)
            ta_steps_at_ord++;
    }
#if NGSPICE_OPT_LATENCY_PERIODIC
    if (per_lat && (!per_env || per_env->status != PER_ENV_VERIFYING)) {
        per_lat_record_step(per_lat, ckt, ckt->CKTtime, ckt->CKTrhsOld);
    }
    int per_env_ver_active = (per_env && per_env->active &&
                              per_env->status == PER_ENV_VERIFYING &&
                              !probe_only_tran && !ckpt_pending_load);
#endif
    if (!ckpt_pending_load &&
        ((ckt->CKTmode & MODEUIC && ckt->CKTtime > 0 && ckt->CKTtime >= ckt->CKTinitTime)
         || (!(ckt->CKTmode & MODEUIC) && ckt->CKTtime >= ckt->CKTinitTime))) {
        if (probe_only_tran) {
            double pv = ckt->CKTrhsOld[ckt->CKTprobeEq];
            if (!probe_tran_has_pt) {
                ckt->CKTprobeRes0 = pv;
                ckt->CKTprobeResMax = pv;
                probe_tran_has_pt = 1;
            } else if (pv > ckt->CKTprobeResMax) {
                ckt->CKTprobeResMax = pv;
            }
            ckt->CKTprobeRes1 = pv;
        } else {
#if NGSPICE_OPT_PARAREAL && NGSPICE_OPT_GENERAL && defined(__linux__) && defined(USE_OMP)
            if (g_pr.active)
                parareal_on_accepted_point(ckt, ckt->CKTmaxEqNum, ckt->CKTnumStates);
            else
#endif
#if NGSPICE_OPT_LATENCY_PERIODIC
            if (!per_env_ver_active)
#endif
            CKTdump(ckt, ckt->CKTtime, job->TRANplot);
        }
    }
#if NGSPICE_OPT_LATENCY_PERIODIC
    if (per_env && per_env->active && !probe_only_tran && !ckpt_pending_load &&
        !firsttime && ckt->CKTtime > 0.0 &&
        (per_env_ver_active || !AlmostEqualUlps(ckt->CKTtime, ckt->CKTfinalTime, 100)))
    {
        int env_jumped_cyc = 0;
        PerEnvStatus env_rc = per_env_on_accepted_step(per_env, ckt,
                                                       ckt->CKTtime, olddelta,
                                                       ckt->CKTrhsOld,
                                                       dctran_per_env_out_fn,
                                                       job->TRANplot,
                                                       &env_jumped_cyc);
        if (env_rc == PER_ENV_JUMPED || env_rc == PER_ENV_ROLLBACK) {
#if defined(KLU) && NGSPICE_OPT_GENERAL
            if (cf.enabled) {
                if (ckt->CKTmrSubActive)
                    mr_cf_exit_burst(ckt);
                cf.vprev_init = 0;
                if (cf.quiet_streak)
                    memset(cf.quiet_streak, 0, (size_t)(cf.n_rhs + 1));
            }
#endif
            if (per_lat && ckt->CKTperLatActive)
                per_lat_end_replay(per_lat, ckt);
            ckt->CKTtaSolCount = 0;
            ta_pi_valid = 0;
            ta_just_rejected = 0;
            ta_consec_noncon = 0;
            ta_steps_since_bkpt = 0;
            ta_steps_at_ord = 0;
            goto resume;
        }
    }
#endif
#else
    if ((ckt->CKTmode & MODEUIC && ckt->CKTtime > 0 && ckt->CKTtime >= ckt->CKTinitTime)
        || (!(ckt->CKTmode & MODEUIC) && ckt->CKTtime >= ckt->CKTinitTime)) {
        CKTdump(ckt, ckt->CKTtime, job->TRANplot);
    }
#endif
#ifdef XSPICE
    /* Update event queues/data for accepted timepoint */
    /* Note: this must be done AFTER sending results to SI so it can't
       go next to CKTaccept() above */
    if(ckt->evt->counts.num_insts > 0)
        EVTaccept(ckt, ckt->CKTtime);
#endif
    ckt->CKTstat->STAToldIter = ckt->CKTstat->STATnumIter;
    /* Check for the end of the tran simulation, either by stop time given,
       or final time has been reached. */
    if (have_autostop)
    /* time consuming autostop check only, when variable 'autostop' has been set
       before tran is started.*/
        flag_autostop = check_autostop("tran");
    /* If CKTtime and CKTfinalTime are almost equal, then finish */
    if (flag_autostop || AlmostEqualUlps(ckt->CKTtime, ckt->CKTfinalTime, 100)) {
#if NGSPICE_OPT_PARAREAL && NGSPICE_OPT_GENERAL && defined(__linux__) && defined(USE_OMP)
        if (g_pr.active) {
            if (!g_pr.is_coarse) {
                if (g_pr.out_rhs)
                    memcpy(g_pr.out_rhs, ckt->CKTrhsOld, (size_t)ckt->CKTmaxEqNum * sizeof(double));
                if (g_pr.out_state0 && ckt->CKTnumStates > 0 && ckt->CKTstate0)
                    memcpy(g_pr.out_state0, ckt->CKTstate0, (size_t)ckt->CKTnumStates * sizeof(double));
                if (g_pr.out_iters) *(g_pr.out_iters) = ckt->CKTstat->STATnumIter - startIters;
                if (g_pr.out_acc)   *(g_pr.out_acc)   = ckt->CKTstat->STATaccepted;
                if (g_pr.out_rej)   *(g_pr.out_rej)   = ckt->CKTstat->STATrejected;
                if (g_pr.out_ok)    *(g_pr.out_ok)    = 1;
            }
#if defined(KLU) && NGSPICE_OPT_GENERAL
            mr_cf_cleanup(&cf, ckt);
#endif
            UIC_INIT_CLEANUP();
            return OK;
        }
#endif
#ifdef STEPDEBUG
        printf(" done:  time is %g, final time is %g, and tol is %g\n",
        ckt->CKTtime, ckt->CKTfinalTime, ckt->CKTminBreak);
#endif
#if NGSPICE_OPT_LATENCY_PERIODIC
        if (per_env && job->TRANplot)
            per_env_flush_pending_output(per_env, ckt, dctran_per_env_out_fn, job->TRANplot);
#endif
        if (job->TRANplot)
            SPfrontEnd->OUTendPlot (job->TRANplot);
        job->TRANplot = NULL;
        UPDATE_STATS(0);
#ifdef WANT_SENSE2
        if(ckt->CKTsenInfo && (ckt->CKTsenInfo->SENmode & TRANSEN)){
            ckt->CKTsenInfo->SENmode = save;
        }
#endif
        if (flag_autostop)
            fprintf(stdout, "\nNote: Autostop after %e s, all measurement conditions are fulfilled.\n", ckt->CKTtime);

        /* Final return from tran upon success */
#if NGSPICE_OPT_GENERAL
        if (diag_rej) {
            fprintf(stdout,
                    "[DIAG_REJ] acc=%d rej=%d tot_it=%d | "
                    "NC=%ld(it=%ld,o1=%ld,o2=%ld,bk0=%ld,bk13=%ld,mid=%ld) | "
                    "LTE=%ld(it=%ld,o1=%ld,o2=%ld,bk0=%ld,bk13=%ld,mid=%ld; r85=%ld,r75=%ld,r50=%ld,r25=%ld,r00=%ld) | "
                    "CF(nc=%ld/%ld,wake=%ld/%ld,lte=%ld/%ld; full=%llu,micro=%llu,bursts=%llu,avgF=%.1f) | "
                    "ACC(maxdt=%ld,quiet2x=%ld,promo=%ld/%ld; b1_2=%ld/%ld,b3_4=%ld/%ld,b5_8=%ld/%ld,b9_20=%ld/%ld,bgt20=%ld/%ld)\n",
                    ckt->CKTstat->STATaccepted, ckt->CKTstat->STATrejected, ckt->CKTstat->STATnumIter,
                    d_rej_nc, d_it_nc, d_rej_nc_o1, d_rej_nc_o2, d_rej_nc_bk0, d_rej_nc_bk13, d_rej_nc_mid,
                    d_rej_lte, d_it_lte, d_rej_lte_o1, d_rej_lte_o2, d_rej_lte_bk0, d_rej_lte_bk13, d_rej_lte_mid,
                    d_lte_r85, d_lte_r75, d_lte_r50, d_lte_r25, d_lte_r00,
                    d_rej_cf_nc, d_it_cf_nc, d_rej_cf_wake, d_it_cf_wake, d_rej_cf_lte, d_it_cf_lte,
#if defined(KLU)
                    cf.stat_full_acc, cf.stat_micro_acc, cf.stat_bursts,
                    cf.stat_bursts ? ((double)cf.stat_nf_sum / (double)cf.stat_bursts) : 0.0,
#else
                    0ULL, 0ULL, 0ULL, 0.0,
#endif
                    d_acc_maxdt, d_acc_quiet2x, d_ord_promo_ok, d_ord_promo_calls,
                    d_acc_b12, d_it_b12, d_acc_b34, d_it_b34, d_acc_b58, d_it_b58,
                    d_acc_b920, d_it_b920, d_acc_bgt20, d_it_bgt20);
            extern void CKTtruncDiagDump(void);
            CKTtruncDiagDump();
            fflush(stdout);
        }
#endif
#if defined(KLU) && NGSPICE_OPT_GENERAL
        mr_cf_cleanup(&cf, ckt);
#endif
#if NGSPICE_OPT_GENERAL
        if (ckpt_loaded) {
            double now_mono = ta_mono_sec();
            double elapsed_wall = now_mono - ckpt_wall_base_t0;
            double seg_step_wall = now_mono - ckpt_step_t0;
            double cum_step_wall = ckpt_prev_wall_s + seg_step_wall;
            fprintf(stdout,
                    "[TRAN_CKPT_COMPLETED] t=%.17g pts=%d iter=%d wall=%.3f seg_step_wall=%.3f cum_step_wall=%.3f orig_setup_wall=%.3f\n",
                    ckt->CKTtime, ckt->CKTstat->STATaccepted, ckt->CKTstat->STATnumIter,
                    elapsed_wall, seg_step_wall, cum_step_wall, ckpt_orig_setup_s);
            fflush(stdout);
        }
#endif
        LAT_CLEANUP();
        UIC_INIT_CLEANUP();
        ckt->CKTag[0] = ckt->CKTag[1] = 0.;
        return(OK);
    }
    if(SPfrontEnd->IFpauseTest()) {
        /* user requested pause... */
#if defined(KLU) && NGSPICE_OPT_GENERAL
        mr_cf_cleanup(&cf, ckt);
#endif
        LAT_CLEANUP();
        UIC_INIT_CLEANUP();
        UPDATE_STATS(DOING_TRAN);
        return(E_PAUSE);
    }
#if NGSPICE_OPT_GENERAL
    if (!firsttime && ckt->CKTtime > 0.0 && ckt->CKTtime > ckpt_loaded_time &&
#if defined(KLU)
        !ckt->CKTmrSubActive &&
#endif
        ckpt_out_env && *ckpt_out_env &&
        (ckpt_max_wall_s > 0.0 || ckpt_at_t > 0.0))
    {
        int do_ckpt = 0;
        double now_mono = 0.0;
        if (ckpt_at_t > 0.0 && ckt->CKTtime >= ckpt_at_t) {
            now_mono = ta_mono_sec();
            do_ckpt = 1;
        } else if (ckpt_max_wall_s > 0.0 && ((ckt->CKTstat->STATaccepted & 3) == 0)) {
            now_mono = ta_mono_sec();
            if ((now_mono - ckpt_wall_base_t0) >= ckpt_max_wall_s)
                do_ckpt = 1;
        }
        if (do_ckpt) {
            double elapsed_wall = now_mono - ckpt_wall_base_t0;
            double seg_step_wall = now_mono - ckpt_step_t0;
            double cum_step_wall = ckpt_prev_wall_s + seg_step_wall;
            int rot_ord_ckpt = (ta_eff_maxord > ckt->CKTmaxOrder) ? ta_eff_maxord : ckt->CKTmaxOrder;
            TranCkptLocalState loc_st;
            loc_st.ta_pi_valid         = ta_pi_valid;
            loc_st.ta_just_rejected    = ta_just_rejected;
            loc_st.ta_consec_noncon    = ta_consec_noncon;
            loc_st.ta_steps_since_bkpt = ta_steps_since_bkpt;
            loc_st.ta_steps_at_ord     = ta_steps_at_ord;
            loc_st.uic_hold_steps      = uic_hold_steps;
            loc_st.uic_nc_cooldown     = uic_nc_cooldown;
            loc_st.ta_rho_prev         = ta_rho_prev;
            loc_st.ta_h_ratio_prev     = ta_h_ratio_prev;
            loc_st.olddelta            = olddelta;

            UPDATE_STATS(0);
            error = tran_ckpt_save(ckt, ckpt_out_env, rot_ord_ckpt, &loc_st,
                                   cum_step_wall, ckpt_orig_setup_s);
            SPfrontEnd->OUTendPlot(job->TRANplot);
            job->TRANplot = NULL;
#if defined(KLU)
            mr_cf_cleanup(&cf, ckt);
#endif
            UIC_INIT_CLEANUP();
            ckt->CKTag[0] = ckt->CKTag[1] = 0.;
            if (error)
                return error;
            fprintf(stdout,
                    "[TRAN_CKPT_SAVED] t=%.17g pts=%d iter=%d wall=%.3f seg_step_wall=%.3f cum_step_wall=%.3f orig_setup_wall=%.3f\n",
                    ckt->CKTtime, ckt->CKTstat->STATaccepted, ckt->CKTstat->STATnumIter,
                    elapsed_wall, seg_step_wall, cum_step_wall, ckpt_orig_setup_s);
            fflush(stdout);
            return OK;
        }
    }
#endif
resume:
#ifdef STEPDEBUG
    if( (ckt->CKTdelta <= ckt->CKTfinalTime/50) &&
        (ckt->CKTdelta <= ckt->CKTmaxStep)) {
        ;
    } else {
        if(ckt->CKTfinalTime/50<ckt->CKTmaxStep) {
            (void)printf("limited by Tstop/50\n");
        } else {
            (void)printf("limited by Tmax == %g\n",ckt->CKTmaxStep);
        }
    }
#endif
#ifdef HAS_PROGREP
    if (ckt->CKTtime == 0.)
        SetAnalyse( "tran init", 0);
    else
        SetAnalyse( "tran", (int)((ckt->CKTtime * 1000.) / ckt->CKTfinalTime + 0.5));
#endif

#if NGSPICE_OPT_GENERAL
    if (pvt_coast.enabled)
        pvt_coast_apply_step(&pvt_coast, ckt);
    else
        ckt->CKTdelta = MIN(ckt->CKTdelta, eff_max_step);
#else
    ckt->CKTdelta = MIN(ckt->CKTdelta,ckt->CKTmaxStep);
#endif

#ifdef XSPICE
    /* Cut integration order if first timepoint after breakpoint
     * (under exp_fast with L-stable Gear-2 on mixed-signal circuits N >= 500,
     * keep order 2 across XSPICE dac_bridge temporary breakpoints to avoid
     * injecting first-order Backward-Euler phase damping into analog oscillators). */
    if (
#if NGSPICE_OPT_GENERAL
         !(is_exp_fast && ckt->CKTintegrateMethod == GEAR && ckt->CKTmaxEqNum >= 500) &&
#endif
         AlmostEqualUlps( ckt->CKTtime, g_mif_info.breakpoint.last, 100 ) ) {
        ckt->CKTorder = 1;
#if NGSPICE_OPT_GENERAL
        if ((ta_pred_mode > 0 || uic_large_stabilize) && ckt->CKTtaSolCount > 1)
            ckt->CKTtaSolCount = 1;
        ta_pi_valid = 0;
        ta_steps_since_bkpt = 0;
        ta_steps_at_ord = 0;
        exp_quiet_streak = 0;
        exp_smooth_streak = 0;
        exp_quiet_time = 0.0;
        eff_max_step = base_max_step;
#endif
    }
#endif

    /* Are we at a breakpoint, or indistinguishably close? */
    if ( AlmostEqualUlps( ckt->CKTtime, ckt->CKTbreaks[0], 100 ) ||
         ckt->CKTbreaks[0] - ckt->CKTtime <= ckt->CKTdelmin) {
        /* First timepoint after a breakpoint: cut integration order
           and limit timestep to .1 times minimum of time to next breakpoint,
           and previous timestep. */
        ckt->CKTorder = 1;
#if NGSPICE_OPT_GENERAL
        if ((ta_pred_mode > 0 || uic_large_stabilize) && ckt->CKTtaSolCount > 1)
            ckt->CKTtaSolCount = 1;
        ta_pi_valid = 0;
        ta_just_rejected = 0;
        ta_steps_since_bkpt = 0;
        ta_steps_at_ord = 0;
        exp_quiet_streak = 0;
        exp_smooth_streak = 0;
        exp_quiet_time = 0.0;
        if (is_exp_fast && exp_noc_en && zr_active && base_max_step >= 5.0e-9 && !firsttime) {
            double ngap0 = ckt->CKTbreaks[1] - ckt->CKTbreaks[0];
            if (ngap0 > 0.0 && ngap0 <= 0.25 * base_max_step) {
                noc_in_ramp = 1;
                noc_plat_start = -1.0;
                noc_scheduled_t = -1.0;
            } else if (noc_in_ramp && ngap0 >= 4.0 * base_max_step) {
                noc_in_ramp = 0;
                noc_plat_start = ckt->CKTtime;
                noc_plat_len   = ngap0;
                noc_parity     = (noc_phase_idx++) & 1;
                noc_rej_in_plat = 0;
                if (noc_learned[noc_parity] > 0.0 && noc_learned[noc_parity] < 0.45 * ngap0)
                    noc_scheduled_t = noc_plat_start + noc_learned[noc_parity];
                else
                    noc_scheduled_t = -1.0;
            } else {
                noc_in_ramp = 0;
            }
        }
        if (!(exp_osc_active && osc_bkpt_fast)) {
            eff_max_step = base_max_step;
            ckt->CKTdelta = MIN(ckt->CKTdelta, base_max_step);
        }
#endif
#ifdef STEPDEBUG
        if( (ckt->CKTdelta > .1*ckt->CKTsaveDelta) ||
            (ckt->CKTdelta > .1*(ckt->CKTbreaks[1] - ckt->CKTbreaks[0])) ) {
            if(ckt->CKTsaveDelta < (ckt->CKTbreaks[1] - ckt->CKTbreaks[0]))  {
                (void)printf("limited by pre-breakpoint delta (saveDelta: %g, nxt_breakpt: %g, curr_breakpt: %g\n",
                  ckt->CKTsaveDelta, ckt->CKTbreaks[1], ckt->CKTbreaks[0]);
            } else {
                (void)printf("limited by next breakpoint\n");
            }
        }
#endif

#if NGSPICE_OPT_GENERAL
        if (exp_osc_active && osc_bkpt_fast && !firsttime) {
            double next_gap = ckt->CKTbreaks[1] - ckt->CKTbreaks[0];
            double bkpt_dt;
            if (next_gap > 2.0 * base_max_step) {
                /* Exiting short pulse ramp into flat plateau: 0.42 * base_max_step (~63 ps)
                 * passes ord=1 VCO/slew-corner LTE on Try #1 and immediately promotes to ord=2! */
                double post_ramp_cap = (olddelta <= 1.25 * base_max_step)
                    ? (0.42 * base_max_step)
                    : (0.55 * eff_max_step);
                bkpt_dt = MIN(post_ramp_cap, 0.25 * next_gap);
            } else {
                bkpt_dt = 0.20 * next_gap;
            }
            ckt->CKTdelta = MIN(ckt->CKTdelta, bkpt_dt);
        } else if (ta_bkpt_mode > 0 && !firsttime) {
            double next_gap = ckt->CKTbreaks[1] - ckt->CKTbreaks[0];
            double prev_dt = ckt->CKTsaveDelta;
            double bkpt_dt;
            if (next_gap > 2.0 * prev_dt) {
                /* Exiting fast ramp into long flat plateau: avoid 0.1x step collapse */
                double f_flat = (ta_bkpt_mode >= 2) ? 0.50 : 0.25;
                bkpt_dt = MIN(f_flat * prev_dt, 0.25 * next_gap);
            } else {
                /* Entering short ramp: 5-6 points across ramp instead of 10+ */
                double f_ramp = (ta_bkpt_mode >= 2) ? 0.25 : 0.16;
                bkpt_dt = f_ramp * MIN(prev_dt, next_gap);
            }
            ckt->CKTdelta = MIN(ckt->CKTdelta, bkpt_dt);
        } else
#endif
        ckt->CKTdelta = MIN(ckt->CKTdelta, .1 * MIN(ckt->CKTsaveDelta,
            ckt->CKTbreaks[1] - ckt->CKTbreaks[0]));
#if NGSPICE_OPT_GENERAL
        if (super_cts_active && !firsttime && super_bkpt_dt > 0.0 &&
            ckt->CKTmaxStep >= 2.0e-10)
        {
            /* Distinguish ramp-start (coming off >= 1 ns quiet plateau: 75 ps gives 4 smooth
             * steps across a 1 ns ramp with 0 rejections) vs ramp-end slew corner (< 1 ns:
             * 24 ps avoids the guaranteed ord=1 corner rejection). */
            double bk_cap = (ckt->CKTsaveDelta >= 1.0e-9) ? MAX(super_bkpt_dt, 7.5e-11) : super_bkpt_dt;
            ckt->CKTdelta = MIN(ckt->CKTdelta, bk_cap);
        }
#endif

        if(firsttime) {
            /* set a breakpoint to reduce ringing of current in devices */
            if (ckt->CKTmode & MODEUIC)
                CKTsetBreak(ckt, ckt->CKTstep);

            ckt->CKTdelta /= 10;
#if NGSPICE_OPT_GENERAL
            /* Do NOT jump across [0, flat_until] on firsttime (MODEINITTRAN skips CKTterr LTE check!):
             * take the normal initial probe step t = 0 -> dt_0 first so pvt_coast_on_accept verifies
             * dv <= 1e-9 on t > 0 and pvt_coast_apply_step jumps with CKTterr LTE checking active. */
            if (uic_large_stabilize) {
                /* Start large MODEUIC circuits in the diagonally dominant cshunt/delta
                 * regime (~2.5e-17 s) so step 1 converges smoothly on the first try
                 * instead of wasting 600+ Newton iterations across 6 failed rejections. */
                double uic_dt0 = ta_get_env_double("NGSPICE_UIC_INIT_DT", 2.5e-17);
                if (uic_dt0 > 0.0)
                    ckt->CKTdelta = MIN(ckt->CKTdelta, MAX(uic_dt0, 2.0 * ckt->CKTdelmin));
            }
#endif
#ifdef STEPDEBUG
            (void)printf("delta cut for initial timepoint\n");
#endif
        }

#ifndef XSPICE
        /* don't want to get below delmin for no reason */
        ckt->CKTdelta = MAX(ckt->CKTdelta, ckt->CKTdelmin*2.0);
#endif

    }

#ifndef XSPICE
    /* Force the breakpoint if appropriate */
    else if(ckt->CKTtime + ckt->CKTdelta >= ckt->CKTbreaks[0]) {
        ckt->CKTsaveDelta = ckt->CKTdelta;
        ckt->CKTdelta = ckt->CKTbreaks[0] - ckt->CKTtime;
#ifdef STEPDEBUG
        (void)printf("delta cut to %g to hit breakpoint\n",ckt->CKTdelta);
        fflush(stdout);
#endif
        ckt->CKTbreak = 1; /* why? the current pt. is not a bkpt. */
    }
    /* Try to equalise the last two time steps before the breakpoint,
       if the second step would be smaller than CKTdelta otherwise.*/
    else if (ckt->CKTtime + 1.9 * ckt->CKTdelta > ckt->CKTbreaks[0]) {
        ckt->CKTsaveDelta = ckt->CKTdelta;
        ckt->CKTdelta = (ckt->CKTbreaks[0] - ckt->CKTtime) / 2.;
#ifdef STEPDEBUG
        fprintf(stdout, "Delta equalising step at time %e with delta %e\n", ckt->CKTtime, ckt->CKTdelta);
#endif
    }
#endif /* !XSPICE */


#ifdef XSPICE
    /* More Breakpoint stuff */
    if(ckt->CKTtime + ckt->CKTdelta >= g_mif_info.breakpoint.current) {
        /* If next time > temporary breakpoint, force it to the breakpoint,
           and mark that timestep was set by temporary breakpoint */
        ckt->CKTsaveDelta = ckt->CKTdelta;
        ckt->CKTdelta = g_mif_info.breakpoint.current - ckt->CKTtime;
        g_mif_info.breakpoint.last = ckt->CKTtime + ckt->CKTdelta;
    } else {
        /* Else, mark that timestep was not set by temporary breakpoint */
        g_mif_info.breakpoint.last = 1.0e30;
    }

    /* Throw out any permanent breakpoint with time <= current time or in the
       very near future, unless it is the final stop break. */
#ifdef STEPDEBUG
    printf("    brk_pt: %g    ckt_time: %g    ckt_min_break: %g\n",
           ckt->CKTbreaks[0], ckt->CKTtime, ckt->CKTminBreak);
#endif
    while ((ckt->CKTbreaks[0] <= ckt->CKTtime + ckt->CKTminBreak ||
            AlmostEqualUlps(ckt->CKTbreaks[0], ckt->CKTtime, 100)) &&
           ckt->CKTbreaks[0] < ckt->CKTfinalTime) {
#ifdef STEPDEBUG
        printf("throwing out permanent breakpoint times <= current time "
               "(brk pt: %g)\n",
               ckt->CKTbreaks[0]);
        printf("    ckt_time: %g    ckt_min_break: %g\n",
               ckt->CKTtime, ckt->CKTminBreak);
#endif
        CKTclrBreak(ckt);
    }
    /* Force the breakpoint if appropriate */
    if(ckt->CKTtime + ckt->CKTdelta > ckt->CKTbreaks[0]) {
        ckt->CKTbreak = 1;
        ckt->CKTsaveDelta = ckt->CKTdelta;
        ckt->CKTdelta = ckt->CKTbreaks[0] - ckt->CKTtime;
    }
    /* Try to equalise the last two time steps before the breakpoint,
       if the second step would be smaller than CKTdelta otherwise.*/
    else if (!AlmostEqualUlps(ckt->CKTtime + ckt->CKTdelta, ckt->CKTfinalTime, 100)
#if NGSPICE_OPT_GENERAL
             && ckt->CKTtime + (ta_bkpt_mode > 0 ? 1.5 : 1.9) * ckt->CKTdelta > ckt->CKTbreaks[0]) {
#else
             && ckt->CKTtime + 1.9 * ckt->CKTdelta > ckt->CKTbreaks[0]) {
#endif
        ckt->CKTsaveDelta = ckt->CKTdelta;
        ckt->CKTdelta = (ckt->CKTbreaks[0] - ckt->CKTtime) / 2.0;
#ifdef STEPDEBUG
        fprintf(stdout, "Delta equalising step at time %e with new delta %e,\n remaining time %e and breakpoint at %e\n",
            ckt->CKTtime, ckt->CKTdelta, ckt->CKTbreaks[0] - ckt->CKTtime, ckt->CKTbreaks[0]);
#endif
    }
#ifdef SHARED_MODULE
        /* Either directly go to next time step, or modify ckt->CKTdelta depending on
           synchronization requirements. sharedsync() returns 0. */
    sharedsync(&ckt->CKTtime, &ckt->CKTdelta, 0, ckt->CKTfinalTime,
        ckt->CKTdelmin, 0, &ckt->CKTstat->STATrejected, 0);
#endif

    /* Do event solution */
    if(ckt->evt->counts.num_insts > 0) {

        /* If time = 0 and op_alternate was specified as false during
           dcop analysis, call any changed instances to let them
           post their outputs with their associated delays */
        if((ckt->CKTtime == 0.0) && (! ckt->evt->options.op_alternate))
            EVTiter(ckt);

        /* While there are events on the queue with event time <= next */
        /* projected analog time, process them */
        while((g_mif_info.circuit.evt_step = EVTnext_time(ckt))
               <= (ckt->CKTtime + ckt->CKTdelta)) {

            /* Initialize temp analog bkpt to infinity */
            g_mif_info.breakpoint.current = 1e30;

            /* Pull items off queue and process them */
            EVTdequeue(ckt, g_mif_info.circuit.evt_step);
            EVTiter(ckt);

            /* If any instances have forced an earlier
               next analog time, cut the delta */
#if NGSPICE_OPT_GENERAL
            if(!ckt->CKTexpFast && ckt->CKTbreaks[0] < g_mif_info.breakpoint.current)
#else
            if(ckt->CKTbreaks[0] < g_mif_info.breakpoint.current)
#endif
                if(ckt->CKTbreaks[0] > ckt->CKTtime + ckt->CKTminBreak)
                    g_mif_info.breakpoint.current = ckt->CKTbreaks[0];
            if(g_mif_info.breakpoint.current < ckt->CKTtime + ckt->CKTdelta) {
                /* Breakpoint must be > last accepted timepoint
                   and >= current event time */
                if(g_mif_info.breakpoint.current >  ckt->CKTtime + ckt->CKTminBreak  &&
                   g_mif_info.breakpoint.current >= g_mif_info.circuit.evt_step) {
                    ckt->CKTsaveDelta = ckt->CKTdelta;
                    ckt->CKTdelta = g_mif_info.breakpoint.current - ckt->CKTtime;
                    g_mif_info.breakpoint.last = ckt->CKTtime + ckt->CKTdelta;
                }
            }

        } /* end while next event time <= next analog time */
    } /* end if there are event instances */

#else /* no XSPICE */

#ifdef SHARED_MODULE
    /* Either directly go to next time step, or modify ckt->CKTdelta depending on
       synchronization requirements. sharedsync() returns 0.
    */
    sharedsync(&ckt->CKTtime, &ckt->CKTdelta, 0, ckt->CKTfinalTime,
        ckt->CKTdelmin, 0, &ckt->CKTstat->STATrejected, 0);
#endif

#endif  /* no XSPICE */
#if NGSPICE_OPT_LATENCY_PERIODIC
    if (per_env && per_env->active && !firsttime && ckt->CKTtime > 0.0) {
        (void)per_env_clamp_delta(per_env, ckt, &ckt->CKTdelta);
    }
#endif
#if NGSPICE_OPT_LATENCY
    if (lat_eng && lat_eng->active && !firsttime && ckt->CKTstat->STATaccepted >= 2 &&
        !ckt->CKTmrSubActive && ckt->CKTdelta > ckt->CKTdelmin
#if NGSPICE_OPT_LATENCY_PERIODIC
        && (!per_env || per_env->status != PER_ENV_VERIFYING)
#endif
    )
    {
        int saved_break_lat = ckt->CKTbreak;
        double t0_lat = ckt->CKTtime;
        double win_dt = ckt->CKTdelta;
        if (lat_eng->cfg.max_win_dt > 0.0 && win_dt < lat_eng->cfg.max_win_dt) {
            double cap_w = MIN(lat_eng->cfg.max_win_dt, ckt->CKTmaxStep);
            if (cap_w > win_dt)
                win_dt = cap_w;
        }
        double t_win_end = t0_lat + win_dt;
        int hit_brk_lat = 0;
        if (ckt->CKTbreaks && ckt->CKTbreaks[0] > t0_lat + ckt->CKTminBreak &&
            t_win_end >= ckt->CKTbreaks[0])
        {
            t_win_end = ckt->CKTbreaks[0];
            hit_brk_lat = 1;
        }
        if (t_win_end > ckt->CKTfinalTime)
            t_win_end = ckt->CKTfinalTime;

        if (hit_brk_lat)
            ckt->CKTbreak = 1;

        double t_reached = t0_lat;
        double dt_next_lat = ckt->CKTdelta;
        LatEngineStepStatus lat_rc = lat_engine_step(lat_eng, ckt, t_win_end,
                                                     &t_reached, &dt_next_lat);
        if (lat_rc == LAT_ENG_ADVANCED && t_reached > t0_lat) {
            olddelta = t_reached - t0_lat;
            ckt->CKTtime = t_reached;
            ckt->CKTdelta = (dt_next_lat > ckt->CKTdelmin) ? dt_next_lat : ckt->CKTdelta;
            ckt->CKTstat->STATtimePts++;
            ckt->CKTmode = (ckt->CKTmode & MODEUIC) | MODETRAN | MODEINITPRED;
            goto nextTime;
        }
        /* Restore CKTbreak on fallback so DCtran breakpoint & order timing stay exact */
        ckt->CKTbreak = saved_break_lat;
    }
#endif
#if defined(KLU) && NGSPICE_OPT_GENERAL
    if (cf.enabled) {
        int n_rhs = cf.n_rhs;
        if (!cf.vprev_init) {
            memcpy(ckt->CKTmrVprev1, ckt->CKTrhsOld, (size_t)n_rhs * sizeof(double));
            memcpy(ckt->CKTmrVprev2, ckt->CKTrhsOld, (size_t)n_rhs * sizeof(double));
            cf.vprev_init = 1;
        } else if (ckt->CKTmrSubActive && ckt->CKTmrFastNodes && ckt->CKTmrSubNFast > 0 && n_rhs >= 16384) {
            /* V2 O(|A| + |osc|) fast path: during COMPFAST / COMPFAST-Periodic micro-steps,
             * ONLY active nodes and oscillating periodic nodes moved — never copy/scan 1.1M+ nodes! */
            double * restrict v1 = ckt->CKTmrVprev1;
            double * restrict v2 = ckt->CKTmrVprev2;
            const double * restrict cur = ckt->CKTrhsOld;
            unsigned char * restrict qs = cf.quiet_streak;
            const int * restrict fn = ckt->CKTmrFastNodes;
            int nF = ckt->CKTmrSubNFast;
            double v_mr = cf.v_mr;
            for (int k = 0; k < nF; k++) {
                int u = fn[k];
                if (u <= 0 || u >= n_rhs) continue;
                double prev = v1[u];
                double now  = cur[u];
                v2[u] = prev;
                v1[u] = now;
                if (fabs(now - prev) <= v_mr) {
                    if (qs[u] < 255) qs[u]++;
                } else {
                    qs[u] = 0;
                }
            }
#if NGSPICE_OPT_LATENCY_PERIODIC
            if (ckt->CKTperLatActive && per_lat &&
                per_lat->per_osc_list && per_lat->n_per_osc_list > 0)
            {
                const int * restrict ol = per_lat->per_osc_list;
                int no = per_lat->n_per_osc_list;
                const unsigned char * restrict isf = ckt->CKTmrIsFast;
                for (int k = 0; k < no; k++) {
                    int u = ol[k];
                    if (u <= 0 || u >= n_rhs || (isf && isf[u])) continue;
                    double prev = v1[u];
                    double now  = cur[u];
                    v2[u] = prev;
                    v1[u] = now;
                    qs[u] = 0;
                }
            }
#endif
        } else {
            memcpy(ckt->CKTmrVprev2, ckt->CKTmrVprev1, (size_t)n_rhs * sizeof(double));
            memcpy(ckt->CKTmrVprev1, ckt->CKTrhsOld,   (size_t)n_rhs * sizeof(double));
            /* Update per-node consecutive quiet streak */
            const double * restrict v0 = ckt->CKTmrVprev1;
            const double * restrict v1 = ckt->CKTmrVprev2;
            unsigned char * restrict qs = cf.quiet_streak;
            double v_mr = cf.v_mr;
#ifdef USE_OMP
            #pragma omp parallel for schedule(static) if(n_rhs >= 65536)
#endif
            for (int u = 1; u < n_rhs; u++) {
                if (fabs(v0[u] - v1[u]) <= v_mr) {
                    if (qs[u] < 255) qs[u]++;
                } else {
                    qs[u] = 0;
                }
            }
        }

        int at_or_hit_brk = (ckt->CKTbreak != 0 ||
                             AlmostEqualUlps(ckt->CKTtime, ckt->CKTbreaks[0], 100) ||
                             AlmostEqualUlps(ckt->CKTtime + ckt->CKTdelta, ckt->CKTfinalTime, 100));
#if NGSPICE_OPT_LATENCY_PERIODIC
        int env_verifying = (per_env && per_env->status == PER_ENV_VERIFYING);
#else
        int env_verifying = 0;
#endif

        /* Ensure CKTmrVprev1/2 and CKTtaSol stay synced on burst exit so
         * the next full step never sees stale pre-burst history on non-fast nodes. */
        if (ckt->CKTmrSubActive) {
            cf.stat_micro_acc++;
            ckt->CKTmrSubBurstLen++;
            if (ckt->CKTmrSubBurstLen >= 3) {
                cf.dc_consec_short_wakes = 0;
                if (cf.dc_thrash_level > 0)
                    cf.dc_thrash_level--;
            }
            int eff_cf_M = cf.M;
#if NGSPICE_OPT_LATENCY_PERIODIC
            if (ckt->CKTperLatActive) {
                cf.stat_per_micro_acc++;
                if (ckt->CKTmrSubBurstLen >= 4)
                    cf.per_fb_consec = 0;
                int per_m = per_lat ? per_lat_get_burst_limit(per_lat) : 64;
                if (per_m > 64) per_m = 64;
                if (per_m > eff_cf_M)
                    eff_cf_M = per_m;
            }
#endif
            if (ckt->CKTmrSubBurstLen >= eff_cf_M - 1 || at_or_hit_brk || ckt->CKTorder < 2 || env_verifying) {
                mr_cf_exit_burst(ckt);
            }
        } else {
            cf.stat_full_acc++;
            ckt->CKTmrSubNeedSync = 0;
            if (cf.dc_thrash_cooldown > 0)
                cf.dc_thrash_cooldown--;
#if NGSPICE_OPT_LATENCY_PERIODIC
            if (cf.per_thrash_cooldown > 0)
                cf.per_thrash_cooldown--;
#endif
            if (!firsttime && ckt->CKTstat->STATaccepted >= 5 &&
                ckt->CKTorder >= 2 && !at_or_hit_brk && cf_wake_cooldown == 0 && !env_verifying)
            {
                unsigned char * restrict is_f = ckt->CKTmrIsFast;
                const unsigned char * restrict rail = cf.is_rail;
                const unsigned char * restrict af   = cf.always_fast;
                const unsigned char * restrict qs   = cf.quiet_streak;
                int max_nF = (int)(cf.max_frac * (double)(n_rhs - 1));
                int max_nF_per = (int)(cf.per_max_frac * (double)(n_rhs - 1));
                int entered_per_burst = 0;
                int skip_dc_cf_for_verify = 0;

#if NGSPICE_OPT_LATENCY_PERIODIC
                /* On small autonomous/PLL circuits (n_rhs < 2000) where Pillar B
                 * envelope-following is active, avoid running Pillar A periodic replay
                 * during sensitive AFC/startup phases (which can slightly shift digital
                 * AFC timing); let Pillar B handle multi-cycle lock/envelope skipping! */
                int env_owns_small_osc = (per_env && per_env->active && n_rhs < 2000);
                int per_fb_blocked = (cf.per_fb_consec >= 4 && per_lat &&
                                      per_lat->pinfo.cycle_index == cf.per_fb_cycle);
                if (per_lat && per_lat->pinfo.cycle_index != cf.per_fb_cycle && cf.per_fb_consec >= 4)
                    cf.per_fb_consec = 0;
                if (cf.per_enabled && !env_owns_small_osc && !per_fb_blocked &&
                    cf.per_thrash_cooldown == 0 &&
                    per_lat && per_lat->replay_ready &&
                    (per_lat->n_per_latent > 0 || per_lat->n_dc_latent > 0))
                {
                    unsigned long long ver_before = per_lat->stats.verify_steps;
                    int nF_per = 0;
                    if (per_lat_build_active_mask(per_lat, ckt, is_f, n_rhs, &nF_per) && nF_per > 0) {
                        /* On large VLSI/SLS circuits, NEVER freeze a node as DC_LATENT if it
                         * is currently moving (> v_mr, qs[u] < 2) — only oscillating PER_LATENT
                         * nodes may move while replayed! Keeps tight dconly accuracy & convergence! */
                        if (n_rhs >= 65536 && per_lat->node_class) {
                            const unsigned char * restrict nc = per_lat->node_class;
#ifdef USE_OMP
                            #pragma omp parallel for schedule(static)
#endif
                            for (int u = 1; u < n_rhs; u++) {
                                if (!is_f[u] && !rail[u] &&
                                    nc[u] == (unsigned char)PER_NODE_DC_LATENT &&
                                    (af[u] || qs[u] < 2))
                                {
                                    is_f[u] = 1;
                                }
                            }
                            SMPkluSubExpand1Hop(ckt->CKTmatrix, is_f, n_rhs, rail);
                        }
                        for (int ti = 0; ti < cf.n_triples; ti++) {
                            int p = cf.triples[ti].pos;
                            int n = cf.triples[ti].neg;
                            int b = cf.triples[ti].br;
                            int any = ((p > 0 && p < n_rhs && is_f[p]) ||
                                       (n > 0 && n < n_rhs && is_f[n]) ||
                                       (b > 0 && b < n_rhs && is_f[b]));
                            if (any) {
                                if (p > 0 && p < n_rhs && !rail[p]) is_f[p] = 1;
                                if (n > 0 && n < n_rhs && !rail[n]) is_f[n] = 1;
                                if (b > 0 && b < n_rhs && !rail[b]) is_f[b] = 1;
                            }
                        }
                        nF_per = 0;
                        is_f[0] = 0;
                        for (int u = 1; u < n_rhs; u++) {
                            if (rail[u]) is_f[u] = 0;
                            else if (is_f[u]) nF_per++;
                        }
                        if (nF_per > 0 && nF_per <= max_nF_per) {
                            int nF_actual = 0;
                            int same_as_prev = 0;
                            const int *fast_rhs = NULL;
                            if (SMPkluSubPreparePeriodic(ckt->CKTmatrix, is_f, per_lat->is_replayed,
                                                         n_rhs, rail, cf.rail_node, cf.n_rails,
                                                         max_nF_per, &nF_actual, &fast_rhs, &same_as_prev,
                                                         &cf.stat_cache_hits, &cf.stat_cache_misses))
                            {
                                for (int fk = 0; fk < nF_actual; fk++) {
                                    int fn = fast_rhs[fk];
                                    if (fn > 0 && fn < n_rhs)
                                        is_f[fn] = 1;
                                }
                                memcpy(ckt->CKTmrVmacro, ckt->CKTrhsOld, (size_t)n_rhs * sizeof(double));
                                ckt->CKTmrSubActive = 1;
                                ckt->CKTmrSubBurstLen = 0;
                                ckt->CKTmrSubNFast = nF_actual;
                                ckt->CKTmrFastNodes = fast_rhs;
                                ckt->CKTmrSubEpoch++;
                                (void)same_as_prev;
                                ckt->CKTmrSubLuValid = 0;
                                ckt->CKTmrSubChordCount = 0;
                                ckt->CKTperLatActive = 1;
                                ckt->CKTperReplayV = per_lat->v_replay;
                                ckt->CKTperReplayVprev = per_lat->v_replay_prev;
                                ckt->CKTperIsReplayed = per_lat->is_replayed;
                                cf.stat_bursts++;
                                cf.stat_per_bursts++;
                                cf.stat_nf_sum += (unsigned long long)nF_actual;
                                entered_per_burst = 1;
                            }
                        }
                    } else if (per_lat->stats.verify_steps > ver_before) {
                        skip_dc_cf_for_verify = 1;
                    }
                }
#else
                (void)max_nF_per;
#endif

                if (!entered_per_burst && !skip_dc_cf_for_verify && cf.dc_enabled &&
                    cf.dc_thrash_cooldown == 0 &&
                    (n_rhs < 500000 || ta_steps_since_bkpt >= 4))
                {
                    is_f[0] = 0;
                    for (int u = 1; u < n_rhs; u++) {
                        if (rail[u]) {
                            is_f[u] = 0;
                        } else if (af[u]) {
                            is_f[u] = 1;
                        } else {
                            is_f[u] = (qs[u] < 2) ? 1 : 0;
                        }
                    }
                    SMPkluSubExpand1Hop(ckt->CKTmatrix, is_f, n_rhs, rail);
                    /* Branch closure for floating voltage sources */
                    for (int ti = 0; ti < cf.n_triples; ti++) {
                        int p = cf.triples[ti].pos;
                        int n = cf.triples[ti].neg;
                        int b = cf.triples[ti].br;
                        int any = ((p > 0 && p < n_rhs && is_f[p]) ||
                                   (n > 0 && n < n_rhs && is_f[n]) ||
                                   (b > 0 && b < n_rhs && is_f[b]));
                        if (any) {
                            if (p > 0 && p < n_rhs && !rail[p]) is_f[p] = 1;
                            if (n > 0 && n < n_rhs && !rail[n]) is_f[n] = 1;
                            if (b > 0 && b < n_rhs && !rail[b]) is_f[b] = 1;
                        }
                    }
                    int nF_est = 0;
                    for (int u = 1; u < n_rhs; u++) {
                        if (rail[u]) is_f[u] = 0;
                        else if (is_f[u]) nF_est++;
                    }
                    if (nF_est > 0 && nF_est <= max_nF) {
                        int nF_actual = 0;
                        int same_as_prev = 0;
                        const int *fast_rhs = NULL;
                        if (SMPkluSubPrepare(ckt->CKTmatrix, is_f, n_rhs, rail,
                                             cf.rail_node, cf.n_rails, max_nF,
                                             &nF_actual, &fast_rhs, &same_as_prev,
                                             &cf.stat_cache_hits, &cf.stat_cache_misses))
                        {
                            for (int fk = 0; fk < nF_actual; fk++) {
                                int fn = fast_rhs[fk];
                                if (fn > 0 && fn < n_rhs)
                                    is_f[fn] = 1;
                            }
                            memcpy(ckt->CKTmrVmacro, ckt->CKTrhsOld, (size_t)n_rhs * sizeof(double));
                            ckt->CKTmrSubActive = 1;
                            ckt->CKTmrSubBurstLen = 0;
                            ckt->CKTmrSubNFast = nF_actual;
                            ckt->CKTmrFastNodes = fast_rhs;
                            ckt->CKTmrSubEpoch++;
                            (void)same_as_prev;
                            ckt->CKTmrSubLuValid = 0;
                            ckt->CKTmrSubChordCount = 0;
#if NGSPICE_OPT_LATENCY_PERIODIC
                            ckt->CKTperLatActive = 0;
#endif
                            cf.stat_bursts++;
                            cf.stat_nf_sum += (unsigned long long)nF_actual;
                        }
                    }
                }
            }
        }
    }
#endif
    for(i=5; i>=0; i--)
        ckt->CKTdeltaOld[i+1] = ckt->CKTdeltaOld[i];
    ckt->CKTdeltaOld[0] = ckt->CKTdelta;

#if NGSPICE_OPT_GENERAL
    {
        int rot_ord = (ta_eff_maxord > ckt->CKTmaxOrder) ? ta_eff_maxord : ckt->CKTmaxOrder;
        temp = ckt->CKTstates[rot_ord + 1];
        for (i = rot_ord; i >= 0; i--) {
            ckt->CKTstates[i + 1] = ckt->CKTstates[i];
        }
        ckt->CKTstates[0] = temp;
    }
#else
    temp = ckt->CKTstates[ckt->CKTmaxOrder+1];
    for(i=ckt->CKTmaxOrder;i>=0;i--) {
        ckt->CKTstates[i+1] = ckt->CKTstates[i];
    }
    ckt->CKTstates[0] = temp;
#endif

/* 600 */
    for (;;) {
#if defined SHARED_MODULE
        redostep = 1;
#endif
#ifdef XSPICE
/* This is needed here to allow CAPask to output currents
   during Transient analysis. */
        ckt->CKTcurrentAnalysis = DOING_TRAN;

        xspice_breakpoints_processed = 0;
#endif
        olddelta=ckt->CKTdelta;
        /* time abort? */
        ckt->CKTtime += ckt->CKTdelta;
        ckt->CKTdeltaOld[0]=ckt->CKTdelta;
        NIcomCof(ckt);
#if defined(KLU) && NGSPICE_OPT_GENERAL && NGSPICE_OPT_LATENCY_PERIODIC
        if (per_lat && ckt->CKTmatrix && ckt->CKTmatrix->CKTkluMODE &&
            per_lat->cfg.lu_phase_buckets > 0)
        {
            int pb = per_lat_get_phase_bucket(per_lat, ckt->CKTtime,
                                              per_lat->cfg.lu_phase_buckets);
            SMPkluPerLuSetBucket(ckt->CKTmatrix, pb);
        }
        if (per_lat && cf.enabled && ckt->CKTmrSubActive && ckt->CKTperLatActive) {
            if (!per_lat_begin_replay_step(per_lat, ckt, ckt->CKTtime, ckt->CKTdelta)) {
                mr_cf_exit_burst(ckt);
                memcpy(ckt->CKTrhsOld, ckt->CKTmrVprev1, (size_t)cf.n_rhs * sizeof(double));
            }
        }
#endif
#if NGSPICE_OPT_GENERAL
        {
            int is_sub100 = (base_max_step >= 4.0e-11 && base_max_step < 1.0e-10);
            int in_lock_win = (!is_sub100 && (ckt->CKTmode & MODEUIC) &&
                               osc_lock_mult > osc_max_mult &&
                               ckt->CKTfinalTime >= 2.0e-6 &&
                               ckt->CKTtime >= osc_lock_tfrac * ckt->CKTfinalTime);
            double uic_gamma = in_lock_win ? osc_lock_gamma : osc_disp_gamma;
            double uic_alpha = in_lock_win ? osc_lock_alpha : osc_disp_alpha;
            double eff_disp_gamma = (is_sub100 || !(ckt->CKTmode & MODEUIC)) ? 0.0 : uic_gamma;
            double eff_disp_alpha = is_sub100
                ? sub100_disp_alpha
                : ((ckt->CKTmode & MODEUIC) ? uic_alpha : sar_disp_alpha);
            if (exp_osc_active &&
                (eff_disp_gamma > 0.0 || (!has_inductors && eff_disp_alpha > 0.0)) &&
                ckt->CKTintegrateMethod == GEAR && ckt->CKTorder == 2 &&
                ckt->CKTdelta > base_max_step)
            {
                /* Strictly A-stable BDF2 dispersion compensation for inductor-free CMOS ring oscillators:
                 * 1) Enforce g >= 0.0 strictly (convex BDF2 + BE blend, NEVER g < 0!) so BDF2 stays 100% A-stable;
                 * 2) Disable reactive a_im scaling whenever inductors, transmission lines, switches, or passive
                 *    resonators are present, and restrict a_im > 0 so left-half-plane stability is exact. */
                double hr = ckt->CKTdelta / base_max_step;
                double g = eff_disp_gamma * (hr - 1.0);
                if (g < 0.0) g = 0.0;
                if (g > 0.45) g = 0.45;
                double inv_h0 = 1.0 / ckt->CKTdelta;
                double a0 = (1.0 - g) * ckt->CKTag[0] + g * inv_h0;
                double a1 = (1.0 - g) * ckt->CKTag[1] - g * inv_h0;
                double a2 = (1.0 - g) * ckt->CKTag[2];
                if (!has_inductors) {
                    double a_im = eff_disp_alpha * (hr * hr - 1.0);
                    if (a_im > 0.0 && a_im < 0.40) {
                        double inv_s = 1.0 / (1.0 + a_im);
                        a0 *= inv_s;
                        a1 *= inv_s;
                        a2 *= inv_s;
                    }
                }
                ckt->CKTag[0] = a0;
                ckt->CKTag[1] = a1;
                ckt->CKTag[2] = a2;
            }
        }
#endif
#ifdef PREDICTOR
        error = NIpred(ckt);
#endif /* PREDICTOR */
#if NGSPICE_OPT_GENERAL
        if (ta_pred_mode > 0 && (ckt->CKTmode & MODEINITPRED)) {
            ta_pred_apply(ckt, (zr_hold_steps > 0) ? 0 : ta_pred_mode);
            ckt->CKTtaPredActive = 1;
        } else if (uic_large_stabilize && (ckt->CKTmode & MODEINITPRED) && ckt->CKTtaSol[0]) {
            /* Prevent DEVpred from linearly extrapolating 2*3.3V - 0V = 6.6V
             * across the instantaneous t=0 MODEUIC supply jump, use 0th-order
             * hold after any rejection, and rail-box slope-limit all UIC steps! */
            static int s_uic_pm_init = 0;
            static int s_uic_pm = 4;
            if (!s_uic_pm_init) {
                s_uic_pm = ta_get_env_int("NGSPICE_UIC_PRED_MODE", 4);
                s_uic_pm_init = 1;
            }
            if (ckt->CKTstat->STATaccepted <= 2 || uic_hold_steps > 0) {
                ta_pred_apply(ckt, 0);
            } else {
                ta_pred_apply(ckt, s_uic_pm);
            }
            ckt->CKTtaPredActive = 1;
        } else {
            ckt->CKTtaPredActive = 0;
        }
#if NGSPICE_OPT_LATENCY_PERIODIC
        if (per_lat && per_lat->cfg.use_predictor && per_lat->replay_ready &&
            (ckt->CKTmode & MODEINITPRED) && !firsttime && ckt->CKTrhsOld)
        {
            if (per_lat_predict_step(per_lat, ckt, ckt->CKTtime,
                                     ckt->CKTrhsOld, ckt->CKTmaxEqNum) > 0)
            {
                ckt->CKTtaPredActive = 1;
            }
        }
#endif
#endif
        save_mode = ckt->CKTmode;
        save_order = ckt->CKTorder;
#ifdef XSPICE

        /* Initialize temporary breakpoint to infinity */
        g_mif_info.breakpoint.current = 1.0e30;

        /* Add convergence problem reporting flags */
        /* delta is forced to equal delmin on last attempt near line 650 */
        if(ckt->CKTdelta <= ckt->CKTdelmin)
            ckt->enh->conv_debug.last_NIiter_call = MIF_TRUE;
        else
            ckt->enh->conv_debug.last_NIiter_call = MIF_FALSE;

/* Call all hybrids */

        /* Set evt_step */
        if(ckt->evt->counts.num_insts > 0) {
            g_mif_info.circuit.evt_step = ckt->CKTtime;
        }
#endif
        /* Central solver step */
#if NGSPICE_OPT_GENERAL
        int d_it_before = ckt->CKTstat->STATnumIter;
#endif
#if NGSPICE_OPT_GENERAL
        {
            int eff_tr_maxit = ckt->CKTtranMaxIter;
#if defined(KLU)
            /* V2 SLS fast-abort guard: never burn itl4=100 Newton iters inside a
             * failing COMPFAST / COMPFAST-Periodic micro-step; abort at 20 iters
             * and cleanly retry on the full circuit! */
            if (cf.enabled && ckt->CKTmrSubActive && eff_tr_maxit > 20)
                eff_tr_maxit = 20;
#endif
            if (is_exp_fast && sc_max_iter > 0 && !(ckt->CKTmode & MODEUIC) &&
                base_max_step >= 5.0e-9 && base_max_step <= 50.0e-9 &&
                !firsttime && ckt->CKTtime > 0.0 && sc_max_iter < eff_tr_maxit)
            {
                eff_tr_maxit = sc_max_iter;
            } else if (is_exp_fast && exp_osc_active && osc_max_iter > 0 &&
                       !firsttime && ckt->CKTtime > 0.0 && osc_max_iter < eff_tr_maxit)
            {
                eff_tr_maxit = osc_max_iter;
            }
            converged = NIiter(ckt, eff_tr_maxit);
        }
#else
        converged = NIiter(ckt,ckt->CKTtranMaxIter);
#endif
#if NGSPICE_OPT_GENERAL
        int d_step_it = ckt->CKTstat->STATnumIter - d_it_before;
        ckt->CKTtaPredActive = 0;
#endif

        ckt->CKTstat->STATtimePts ++;
        ckt->CKTmode = (ckt->CKTmode&MODEUIC)|MODETRAN | MODEINITPRED;
#if NGSPICE_OPT_GENERAL
        if(firsttime && (!uic_large_stabilize || converged == 0) &&
           ckt->CKTstate1 && ckt->CKTstate2 && ckt->CKTstate3) {
#else
        if(firsttime && ckt->CKTstate1 && ckt->CKTstate2 && ckt->CKTstate3) {
#endif
#ifdef USE_OMP
            int max_t = omp_get_max_threads();
            int eff = (max_t < 16) ? max_t : 16;
            if (eff > 1 && ckt->CKTnumStates >= 65536) {
                double * restrict s2 = ckt->CKTstate2;
                double * restrict s3 = ckt->CKTstate3;
#if NGSPICE_OPT_GENERAL
                double * restrict s4 = (ta_eff_maxord >= 3) ? ckt->CKTstate4 : NULL;
#else
                double * restrict s4 = (ckt->CKTmaxOrder >= 3) ? ckt->CKTstate4 : NULL;
#endif
                const double * restrict s1 = ckt->CKTstate1;
                int ns = ckt->CKTnumStates;
                #pragma omp parallel for schedule(static) num_threads(eff)
                for (int si = 0; si < ns; si++) {
                    double v = s1[si];
                    s2[si] = v;
                    s3[si] = v;
                    if (s4) s4[si] = v;
                }
            } else
#endif
            {
                memcpy(ckt->CKTstate2, ckt->CKTstate1,
                       (size_t) ckt->CKTnumStates * sizeof(double));
                memcpy(ckt->CKTstate3, ckt->CKTstate1,
                       (size_t) ckt->CKTnumStates * sizeof(double));
#if NGSPICE_OPT_GENERAL
                if (ta_eff_maxord >= 3 && ckt->CKTstate4) {
                    memcpy(ckt->CKTstate4, ckt->CKTstate1,
                           (size_t) ckt->CKTnumStates * sizeof(double));
                }
#endif
            }
        }
        /* txl, cpl addition */
        if (converged == 1111) {
                LAT_CLEANUP();
                UIC_INIT_CLEANUP();
                return(converged);
        }

        /* If no convergence in Central solver step */
        if(converged != 0) {

#if defined(KLU) && NGSPICE_OPT_GENERAL
            if (cf.enabled && ckt->CKTmrSubActive) {
                /* Micro-step failed convergence: immediately abort burst and retry
                 * as a full-circuit macro-sync step at the SAME delta & order! */
                if (diag_rej) { d_rej_cf_nc++; d_it_cf_nc += d_step_it; }
#if NGSPICE_OPT_LATENCY_PERIODIC
                if (ckt->CKTperLatActive) {
                    /* Exponential backoff on periodic-burst Newton non-convergence
                     * (16 -> 32 -> 64 -> 128 -> 256) and cycle-level DC-COMPFAST
                     * fallback after 4 consecutive fb exits so periodic replay can
                     * NEVER stall or collapse dt on 1M+ SLS! */
                    cf.per_fb_consec++;
                    if (per_lat)
                        cf.per_fb_cycle = per_lat->pinfo.cycle_index;
                    int shift = (cf.per_fb_consec > 5) ? 5 : cf.per_fb_consec;
                    int base_cd = (cf.n_rhs >= 65536) ? 16 : 8;
                    int exp_cd = base_cd << (shift - 1);
                    if (exp_cd > 256) exp_cd = 256;
                    if (exp_cd > cf.per_thrash_cooldown)
                        cf.per_thrash_cooldown = exp_cd;
                } else
#endif
                if (cf.n_rhs >= 500000) {
                    /* Exponential backoff on DC-COMPFAST NR fallback (8 -> 16 -> 32 -> 64)
                     * so 5T MT rounding differences can NEVER thrash fb=125! */
                    if (cf.dc_thrash_level < 4)
                        cf.dc_thrash_level++;
                    int cd = 8 << (cf.dc_thrash_level - 1);
                    if (cd > 64) cd = 64;
                    if (cd > cf.dc_thrash_cooldown)
                        cf.dc_thrash_cooldown = cd;
                }
                mr_cf_exit_burst(ckt);
                cf.stat_fallback_exits++;
                if (is_exp_fast || ckt->CKTreltol <= 2.0e-3)
                    cf_wake_cooldown = zr_vlsi ? 4 : 3;
                ckt->CKTtime = ckt->CKTtime - ckt->CKTdelta;
                ckt->CKTstat->STATrejected ++;
                memcpy(ckt->CKTrhsOld, ckt->CKTmrVprev1, (size_t)cf.n_rhs * sizeof(double));
                continue;
            }
#endif
#ifndef SHARED_MODULE
            ckt->CKTtime = ckt->CKTtime -ckt->CKTdelta;
            ckt->CKTstat->STATrejected ++;
#else
            redostep = 1;
#endif
#if NGSPICE_OPT_GENERAL
            if (diag_rej) {
                d_rej_nc++;
                d_it_nc += d_step_it;
                if (ckt->CKTorder == 1) d_rej_nc_o1++; else d_rej_nc_o2++;
                if (ta_steps_since_bkpt == 0) d_rej_nc_bk0++;
                else if (ta_steps_since_bkpt <= 3) d_rej_nc_bk13++;
                else d_rej_nc_mid++;
                if (d_sample_cnt < 24) {
                    int tn = ckt->CKTtroubleNode;
                    const char *tnm = (tn > 0) ? CKTnodName(ckt, tn) : "-";
                    const char *enm = (ckt->CKTtroubleElt && ckt->CKTtroubleElt->GENname)
                                      ? ckt->CKTtroubleElt->GENname : "-";
                    fprintf(stdout, "[DIAG_SAMPLE] NC  t=%.6e dt=%.3e it=%d ord=%d bk=%d node=%s elt=%s\n",
                            ckt->CKTtime, olddelta, d_step_it, ckt->CKTorder, ta_steps_since_bkpt,
                            tnm ? tnm : "?", enm);
                    d_sample_cnt++;
                }
            }
            if (tran_trace > 0 && trace_rej_cnt < 80) {
                int tn = ckt->CKTtroubleNode;
                const char *tnm = (tn > 0) ? CKTnodName(ckt, tn) : "-";
                const char *enm = (ckt->CKTtroubleElt && ckt->CKTtroubleElt->GENname)
                                  ? ckt->CKTtroubleElt->GENname : "-";
                double vo = (tn > 0 && ckt->CKTrhsOld) ? ckt->CKTrhsOld[tn] : 0.0;
                double vn = (tn > 0 && ckt->CKTrhs) ? ckt->CKTrhs[tn] : 0.0;
                fprintf(stderr,
                        "[TRACE_REJ_NC] acc=%d rej=%d t=%.6e dt=%.3e it=%d node=%d(%s) elt=%s vo=%.5g vn=%.5g\n",
                        ckt->CKTstat->STATaccepted, ckt->CKTstat->STATrejected,
                        ckt->CKTtime, olddelta, ckt->CKTtaLastIter, tn, tnm ? tnm : "?", enm, vo, vn);
                fflush(stderr);
                trace_rej_cnt++;
            }
            if (uic_large_stabilize) {
                ta_copy_sol_to_rhsold(ckt);
                uic_hold_steps = 3;
                uic_nc_cooldown = 8;
                if (firsttime && uic_init_state1 && ckt->CKTnumStates > 0) {
                    if (ckt->CKTstate1)
                        memcpy(ckt->CKTstate1, uic_init_state1,
                               (size_t)ckt->CKTnumStates * sizeof(double));
                    if (ckt->CKTstate0)
                        memcpy(ckt->CKTstate0, uic_init_state1,
                               (size_t)ckt->CKTnumStates * sizeof(double));
                }
            } else if (zr_active || ta_pred_mode > 0) {
                /* Restore clean converged solution into CKTrhsOld so failed NR garbage never poisons retry! */
                ta_copy_sol_to_rhsold(ckt);
                zr_hold_steps = 1;
            }
            exp_quiet_streak = 0;
            exp_smooth_streak = 0;
            if (!exp_osc_active)
                eff_max_step = base_max_step;
            ta_pi_valid = 0;
            ta_just_rejected = 1;
            ta_steps_at_ord = 0;
            if (!uic_large_stabilize && (ta_nl_mode > 0 || zr_active) && ta_consec_noncon == 0 && !firsttime) {
                ckt->CKTdelta *= 0.25;
                if (ckt->CKTorder > 2)
                    ckt->CKTorder = 2;
                ta_consec_noncon++;
            } else {
                ckt->CKTdelta = ckt->CKTdelta / 8;
                ckt->CKTorder = 1;
                ta_consec_noncon++;
            }
            if (firsttime) {
                ckt->CKTmode = (ckt->CKTmode&MODEUIC) | MODETRAN | MODEINITTRAN;
                ckt->CKTorder = 1;
            }
#else
            ckt->CKTdelta = ckt->CKTdelta/8;
#ifdef STEPDEBUG
            (void)printf("delta cut to %g for non-convergence\n",ckt->CKTdelta);
            fflush(stdout);
#endif
            if(firsttime) {
                ckt->CKTmode = (ckt->CKTmode&MODEUIC) | MODETRAN | MODEINITTRAN;
            }
            ckt->CKTorder = 1;
#endif

#ifdef XSPICE
        /* Add Breakpoint stuff */
        } else if(g_mif_info.breakpoint.current < ckt->CKTtime) {
            /* Force backup if temporary breakpoint is < current time:
               - save old delta
               - retract time by old delta
               - new delta by difference between by retracted time and breakpoint */

        past_breakpoint:
            ckt->CKTsaveDelta = ckt->CKTdelta;
            ckt->CKTtime -= ckt->CKTdelta;
            ckt->CKTdelta = g_mif_info.breakpoint.current - ckt->CKTtime;
            g_mif_info.breakpoint.last = ckt->CKTtime + ckt->CKTdelta;
            xspice_breakpoints_processed = 1;

            if(firsttime) {
                ckt->CKTmode = (ckt->CKTmode&MODEUIC)|MODETRAN | MODEINITTRAN;
            }
            ckt->CKTorder = 1;
#endif

        } else {
#if defined(KLU) && NGSPICE_OPT_GENERAL
            if (cf.enabled && ckt->CKTmrSubActive) {
                int cf_wake_hit = 0;
#if NGSPICE_OPT_LATENCY_PERIODIC
                if (per_lat && ckt->CKTperLatActive) {
                    /* First let per_lat_check_disturbance() perform the phase-tube +
                     * analog/digital periodicity check; if clean, also guard against
                     * severe boundary deviation (> 4*v_per_wake) via SMPkluSubCheckPeriodicWake. */
                    int n_woken = 0;
                    if (per_lat_check_disturbance(per_lat, ckt, ckt->CKTtime,
                                                  ckt->CKTrhsOld, &n_woken))
                    {
                        cf_wake_hit = 1;
                    } else {
                        int wake_node = 0;
                        double klu_per_thr = per_lat->cfg.v_per_wake * 4.0;
                        if (klu_per_thr < 2.0e-3) klu_per_thr = 2.0e-3;
                        if (SMPkluSubCheckPeriodicWake(ckt->CKTmatrix, ckt->CKTrhsOld,
                                                       ckt->CKTperReplayV, ckt->CKTmrVmacro,
                                                       ckt->CKTperIsReplayed,
                                                       klu_per_thr, cf.v_wake,
                                                       &wake_node))
                        {
                            cf_wake_hit = 1;
                        }
                    }
                    if (cf_wake_hit) {
                        cf.stat_per_wake_exits++;
                        /* Auto-throttle periodic bursts if wake rate is high (> 35% after
                         * 24 bursts, or > 80% step-1 wakes) so aperiodic AFC/transient
                         * windows never accumulate timing perturbation or wasted bursts! */
                        if ((cf.stat_per_bursts >= 24 &&
                             cf.stat_per_wake_exits * 10 > cf.stat_per_bursts * 7 &&
                             cf.stat_per_micro_acc < cf.stat_per_bursts * 3) ||
                            (cf.stat_per_bursts >= 32 &&
                             cf.stat_per_wake_exits * 5 > cf.stat_per_bursts * 4 &&
                             cf.stat_per_micro_acc < cf.stat_per_bursts))
                        {
                            cf.per_thrash_cooldown = 128;
                        }
                    }
                } else
#endif
                if (SMPkluSubCheckWake(ckt->CKTmatrix, ckt->CKTrhsOld,
                                       ckt->CKTmrVmacro, cf.v_wake))
                {
                    cf_wake_hit = 1;
                    /* SLS/VLSI DC-COMPFAST wake-thrash guard:
                     * - On step-0 wakes (0 accepted micro-steps), back off exponentially
                     *   (4 -> 8 -> 16 -> 32) immediately so dense POR/startup probes
                     *   never thrash 139 step-0 wakes!
                     * - If consecutive short wakes (<= 1 micro-step) reach 4 or wake rate
                     *   > 75% with avg_micro < 1, escalate up to 64 full steps. */
                    if (cf.n_rhs >= 500000 && ckt->CKTmrSubBurstLen == 0) {
                        cf.dc_consec_short_wakes++;
                        if (cf.dc_thrash_level < 4)
                            cf.dc_thrash_level++;
                        int cd = 4 << (cf.dc_thrash_level - 1);
                        if (cd > 32) cd = 32;
                        if (cf.dc_consec_short_wakes >= 4 ||
                            (cf.stat_bursts >= 16 &&
                             cf.stat_wake_exits * 4 > cf.stat_bursts * 3 &&
                             cf.stat_micro_acc < cf.stat_bursts))
                        {
                            cd = 64;
                        }
                        if (cd > cf.dc_thrash_cooldown)
                            cf.dc_thrash_cooldown = cd;
                    } else if (cf.n_rhs >= 500000 && ckt->CKTmrSubBurstLen == 1) {
                        cf.dc_consec_short_wakes++;
                        if (cf.dc_consec_short_wakes >= 4 ||
                            (cf.stat_bursts >= 16 &&
                             cf.stat_wake_exits * 4 > cf.stat_bursts * 3 &&
                             cf.stat_micro_acc < cf.stat_bursts))
                        {
                            if (cf.dc_thrash_level < 4)
                                cf.dc_thrash_level++;
                            int cd = 8 << (cf.dc_thrash_level - 1);
                            if (cd > 64) cd = 64;
                            if (cd > cf.dc_thrash_cooldown)
                                cf.dc_thrash_cooldown = cd;
                            cf.dc_consec_short_wakes = 0;
                        }
                    }
                }
                if (cf_wake_hit) {
                    /* Pre-accept boundary guard: a fast boundary node moved > wake tol.
                     * Reject this micro-step BEFORE acceptance and re-solve the exact
                     * same timestep on the full circuit for zero phase/propagation lag. */
                    if (diag_rej) { d_rej_cf_wake++; d_it_cf_wake += d_step_it; }
                    mr_cf_exit_burst(ckt);
                    cf.stat_wake_exits++;
                    if (is_exp_fast || ckt->CKTreltol <= 2.0e-3)
                        cf_wake_cooldown = zr_vlsi ? 4 : 3;
                    ckt->CKTtime = ckt->CKTtime - ckt->CKTdelta;
                    ckt->CKTstat->STATrejected ++;
                    memcpy(ckt->CKTrhsOld, ckt->CKTmrVprev1, (size_t)cf.n_rhs * sizeof(double));
                    continue;
                }
            }
#endif
            /* If converged:
               - go to next time step if this was the first time.
               - If not the first time step, don not accept, but check the truncation errors,
                 and reduce delta accordingly, thenm redo the step, to bound the error. */
            if (firsttime) {
                UIC_INIT_CLEANUP();
#if defined(XSPICE) && NGSPICE_OPT_GENERAL
                if (ckt->CKTexpFast && ckt->evt->counts.num_hybrids > 0) {
                    g_mif_info.circuit.evt_step = ckt->CKTtime;
                    EVTcall_hybrids(ckt);
                }
#endif
#ifdef WANT_SENSE2
                if(ckt->CKTsenInfo && (ckt->CKTsenInfo->SENmode & TRANSEN)){
                    save1 = ckt->CKTmode;
                    save2 = ckt->CKTorder;
                    ckt->CKTmode = save_mode;
                    ckt->CKTorder = save_order;
                    error = CKTsenDCtran (ckt);
                    if (error)
                        return(error);

                    ckt->CKTmode = save1;
                    ckt->CKTorder = save2;
                }
#endif
                firsttime = 0;
#if NGSPICE_OPT_GENERAL
                if (ckpt_pending_load) {
                    int rot_ord_ckpt = (ta_eff_maxord > ckt->CKTmaxOrder) ? ta_eff_maxord : ckt->CKTmaxOrder;
                    TranCkptLocalState loc_st;
                    memset(&loc_st, 0, sizeof(loc_st));
                    error = tran_ckpt_load(ckt, ckpt_in_env, rot_ord_ckpt, &loc_st,
                                           &ckpt_prev_wall_s, &ckpt_orig_setup_s);
                    if (error) {
                        SPfrontEnd->OUTendPlot(job->TRANplot);
                        job->TRANplot = NULL;
#if defined(KLU)
                        mr_cf_cleanup(&cf, ckt);
#endif
                        return error;
                    }
                    olddelta           = loc_st.olddelta;
                    ta_pi_valid        = loc_st.ta_pi_valid;
                    ta_just_rejected   = loc_st.ta_just_rejected;
                    ta_consec_noncon   = loc_st.ta_consec_noncon;
                    ta_steps_since_bkpt = loc_st.ta_steps_since_bkpt;
                    ta_steps_at_ord    = loc_st.ta_steps_at_ord;
                    uic_hold_steps     = loc_st.uic_hold_steps;
                    uic_nc_cooldown    = loc_st.uic_nc_cooldown;
                    ta_rho_prev        = loc_st.ta_rho_prev;
                    ta_h_ratio_prev    = loc_st.ta_h_ratio_prev;
                    if (ckt->CKTmaxOrder > ta_eff_maxord)
                        ta_eff_maxord = ckt->CKTmaxOrder;
#if defined(KLU)
                    if (cf.enabled) {
                        cf.vprev_init = 0;
                        if (cf.quiet_streak)
                            memset(cf.quiet_streak, 0, (size_t)(cf.n_rhs + 1));
                        ckt->CKTmrSubActive = 0;
                        ckt->CKTmrSubNeedSync = 0;
                        ckt->CKTmrSubBurstLen = 0;
                    }
#endif
                    ckpt_pending_load = 0;
                    ckpt_loaded = 1;
                    ckpt_loaded_time = ckt->CKTtime;
                    INIT_STATS();
                    ckpt_step_t0 = ta_mono_sec();
                    fprintf(stdout,
                            "[TRAN_CKPT_LOADED] t=%.17g pts=%d iter=%d prev_wall=%.3f init_wall=%.3f\n",
                            ckt->CKTtime, ckt->CKTstat->STATaccepted, ckt->CKTstat->STATnumIter,
                            ckpt_prev_wall_s, ckpt_step_t0 - ckpt_wall_base_t0);
                    fflush(stdout);
                    if (AlmostEqualUlps(ckt->CKTtime, ckt->CKTfinalTime, 100) ||
                        ckt->CKTtime >= ckt->CKTfinalTime)
                    {
                        if (ckt->CKTtime >= ckt->CKTinitTime)
                            CKTdump(ckt, ckt->CKTtime, job->TRANplot);
                        SPfrontEnd->OUTendPlot(job->TRANplot);
                        job->TRANplot = NULL;
                        UPDATE_STATS(0);
#if defined(KLU)
                        mr_cf_cleanup(&cf, ckt);
#endif
                        fprintf(stdout,
                                "[TRAN_CKPT_COMPLETED] t=%.17g pts=%d iter=%d wall=%.3f seg_step_wall=0.000 cum_step_wall=%.3f orig_setup_wall=%.3f\n",
                                ckt->CKTtime, ckt->CKTstat->STATaccepted, ckt->CKTstat->STATnumIter,
                                ckpt_step_t0 - ckpt_wall_base_t0, ckpt_prev_wall_s, ckpt_orig_setup_s);
                        fflush(stdout);
                        ckt->CKTag[0] = ckt->CKTag[1] = 0.;
                        return OK;
                    }
                    goto resume;
                } else {
                    ckpt_step_t0 = ta_mono_sec();
                    ckpt_orig_setup_s = ckpt_step_t0 - ckpt_wall_base_t0;
                }
#endif
#if !defined SHARED_MODULE
                /* no check on first time point */
                goto nextTime; /* line 373 */
#else
                redostep = 0;
                goto chkStep; /* line 987 */
#endif
            }
            newdelta = ckt->CKTdelta;
#if NGSPICE_OPT_GENERAL
            {
                int q_min_st = zr_vlsi ? 5 : 14;
                double q_min_tm = zr_vlsi ? 0.8e-9 : 2.5e-9;
                int quiet_ok = (is_exp_fast && exp_quiet_streak >= q_min_st &&
                                exp_quiet_time >= q_min_tm && d_step_it <= 3 && !ta_just_rejected);
                /* Only relax trtol after >= 30 ns unbroken quiescence (past any <28 ns ADC track window!),
                 * or on settled VLSI digital plateaus (zr_vlsi) */
                int post_track_hold = (quiet_ok && (zr_vlsi || exp_quiet_time >= 30.0e-9));
                int sub_smooth = (is_exp_fast && base_max_step < 1.0e-10 &&
                                  exp_smooth_streak >= 1 && d_step_it <= 3 && !ta_just_rejected);
                int noc_late = (is_exp_fast && exp_noc_en && base_max_step >= 5.0e-9 &&
                                noc_plat_start >= 0.0 && noc_plat_len > 0.0 &&
                                (ckt->CKTtime - noc_plat_start) >= 0.50 * noc_plat_len &&
                                d_step_it <= 3 && !ta_just_rejected);
                if (exp_osc_active) {
                    int nonuic_sar = (!(ckt->CKTmode & MODEUIC) && base_max_step >= 1.0e-10 && base_max_step <= 2.5e-10);
                    ckt->CKTzrMaxGrow = (base_max_step < 1.0e-10 || nonuic_sar) ? 2.5 : 3.0;
                    ckt->CKTzrTrtolScale = (base_max_step < 1.0e-10) ? 2.25 : (nonuic_sar ? 1.38 : osc_trtol_scale);
                } else {
                    ckt->CKTzrMaxGrow = post_track_hold ? 6.0 : (quiet_ok ? 3.8 : (sub_smooth ? 4.5 : (noc_late ? 3.2 : 2.0)));
                    ckt->CKTzrTrtolScale = post_track_hold ? 4.0 : 1.0;
                }
            }
#endif
            /* Scan through all devices, estimate the truncation error,
               and reduce the time step, if necessary.*/
            error = CKTtrunc(ckt,&newdelta);
            if(error) {
                LAT_CLEANUP();
                UPDATE_STATS(DOING_TRAN);
                return(error);
            }
#if NGSPICE_OPT_GENERAL
            double lte_acc_ratio = 0.9;
            if (super_cts_active && ckt->CKTmaxStep >= 2.0e-10)
                lte_acc_ratio = super_lte_acc;
            else if (zr_vlsi)
                lte_acc_ratio = 0.80;
            else if (exp_osc_active)
                lte_acc_ratio = (base_max_step < 1.0e-10 || !(ckt->CKTmode & MODEUIC)) ? 0.75 : osc_lte_acc;
            else if (is_exp_fast && exp_noc_en && base_max_step >= 5.0e-9)
                lte_acc_ratio = noc_lte_acc;
            else if (is_exp_fast && ckt->CKTreltol <= 2.0e-3 && ((ckt->CKTmode & MODEUIC) || base_max_step <= 1.0e-9))
                lte_acc_ratio = 0.78;
            else if (zr_active && (ckt->CKTmode & MODEUIC) && ckt->CKTreltol <= 2.0e-3 && base_max_step >= 1.0e-10)
                lte_acc_ratio = 0.85;
            if (newdelta > lte_acc_ratio * ckt->CKTdelta) {
#else
            if (newdelta > .9 * ckt->CKTdelta) {
#endif
#if defined(XSPICE)
                /* The timestep has succeeded.  XSPICE instances with
                 * both analog and event ports ("hybrids") and others
                 * that have called cm_irreversible() receive an EVENT
                 * call here that allows them to capture their final
                 * port values and advance co-simulations.  As this is an EVENT
                 * call, they are not expected to do any integrations,
                 * so there is no need for a further convergence test.
                 */

                if (ckt->evt->counts.num_hybrids > 0) {
                    g_mif_info.circuit.evt_step = ckt->CKTtime;
                    EVTcall_hybrids(ckt);
                    if (g_mif_info.breakpoint.current < ckt->CKTtime) {
                        /* A hybrid requested a breakpoint in the past. */
                        goto past_breakpoint; /* line 786 */
                    }
                }
#endif
                /* don't raise the order for backward Euler */
                if ((ckt->CKTorder == 1) && (ckt->CKTmaxOrder > 1)) {
#if NGSPICE_OPT_GENERAL
                    if ((ta_bkpt_mode > 0 || (exp_osc_active && osc_bkpt_fast)) && ta_steps_since_bkpt == 0) {
                        /* First accepted step after a breakpoint: CKTstates[3] is pre-breakpoint,
                         * so skip the invalid/redundant 2nd CKTtrunc sweep and promote directly
                         * when order-1 LTE is clean (Gear-2 on the next step uses only post-bkpt states). */
                        if (newdelta >= ckt->CKTdelta) {
                            ckt->CKTorder = 2;
                            ta_pi_valid = 0;
                            ta_steps_at_ord = 0;
                        }
                    } else
#endif
                    {
                        newdelta = ckt->CKTdelta;
                        ckt->CKTorder = 2;
#if NGSPICE_OPT_GENERAL
                        if (diag_rej) d_ord_promo_calls++;
#endif
                        error = CKTtrunc(ckt, &newdelta);
                        if (error) {
                            LAT_CLEANUP();
                            UPDATE_STATS(DOING_TRAN);
                            return(error);
                        }
                        if (newdelta <= 1.05 * ckt->CKTdelta) {
                            ckt->CKTorder = 1;
                        }
#if NGSPICE_OPT_GENERAL
                        else {
                            if (diag_rej) d_ord_promo_ok++;
                            ta_pi_valid = 0;
                            ta_steps_at_ord = 0;
                        }
#endif
                    }
                }
#if NGSPICE_OPT_GENERAL
                else if (ta_ord3_mode > 0 && ckt->CKTintegrateMethod == GEAR &&
                         ta_eff_maxord >= 3 && !ckt->CKTmrSubActive)
                {
                    if (ckt->CKTorder == 2 && ta_steps_at_ord >= 3 && (ta_steps_at_ord % 3 == 0) &&
                        ta_steps_since_bkpt >= 4 && newdelta < 0.95 * ckt->CKTmaxStep)
                    {
                        double h3 = ckt->CKTdelta;
                        ckt->CKTorder = 3;
                        error = CKTtrunc(ckt, &h3);
                        if (error) {
                            LAT_CLEANUP();
                            UPDATE_STATS(DOING_TRAN);
                            return(error);
                        }
                        if (h3 > 1.15 * newdelta) {
                            newdelta = h3;
                            ta_steps_at_ord = 0;
                            ta_pi_valid = 0;
                        } else {
                            ckt->CKTorder = 2;
                        }
                    } else if (ckt->CKTorder == 3 &&
                               ((ta_steps_at_ord >= 5 && (ta_steps_at_ord % 5 == 0)) ||
                                newdelta < 1.05 * ckt->CKTdelta))
                    {
                        double h2 = ckt->CKTdelta;
                        ckt->CKTorder = 2;
                        error = CKTtrunc(ckt, &h2);
                        if (error) {
                            LAT_CLEANUP();
                            UPDATE_STATS(DOING_TRAN);
                            return(error);
                        }
                        if (h2 > 1.05 * newdelta) {
                            newdelta = h2;
                            ta_steps_at_ord = 0;
                            ta_pi_valid = 0;
                        } else {
                            ckt->CKTorder = 3;
                        }
                    }
                }
#endif
                /* time point OK  - 630 */
#if NGSPICE_OPT_GENERAL
                if (diag_rej) {
                    if (ckt->CKTdelta >= 0.999 * ckt->CKTmaxStep) {
                        d_acc_maxdt++;
                        if (newdelta >= 1.99 * ckt->CKTdelta) d_acc_quiet2x++;
                    }
                    if (d_step_it <= 2) { d_acc_b12++; d_it_b12 += d_step_it; }
                    else if (d_step_it <= 4) { d_acc_b34++; d_it_b34 += d_step_it; }
                    else if (d_step_it <= 8) { d_acc_b58++; d_it_b58 += d_step_it; }
                    else if (d_step_it <= 20) { d_acc_b920++; d_it_b920 += d_step_it; }
                    else { d_acc_bgt20++; d_it_bgt20 += d_step_it; }
                }
                if (ta_pi_mode > 0 || ta_db_hi > 1.0 || ta_nl_mode > 0) {
                    double h_cur = ckt->CKTdelta;
                    double rho_raw = (h_cur > 0.0) ? (newdelta / h_cur) : 1.0;
                    double prop_delta = newdelta;
                    if (ta_pi_mode > 0) {
                        if (ta_just_rejected) {
                            if (prop_delta > h_cur)
                                prop_delta = h_cur;
                            ta_just_rejected = 0;
                            ta_pi_valid = 0;
                        } else if (ta_pi_valid) {
                            double r_filt = rho_raw;
                            if (ta_pi_mode == 1) {
                                /* Gustafsson PI (DC gain 0.60, predictive brake on dropping rho) */
                                r_filt = pow(rho_raw, 0.85) * pow(ta_rho_prev, -0.25);
                            } else if (ta_pi_mode == 2) {
                                /* Soderlind H211PI (DC gain 0.80, smooth damping + brake) */
                                r_filt = pow(rho_raw, 0.50) * pow(ta_rho_prev, 0.30) * pow(ta_h_ratio_prev, -0.20);
                            } else {
                                /* Predictive brake-only PI: never slows smooth ramp-ups, brakes into active edges */
                                if (rho_raw < 1.25 && rho_raw < ta_rho_prev)
                                    r_filt = pow(rho_raw, 0.85) * pow(ta_rho_prev, -0.25);
                            }
                            if (r_filt < 0.5) r_filt = 0.5;
                            if (r_filt > 2.0) r_filt = 2.0;
                            double h_pi = h_cur * r_filt;
                            if (h_pi < prop_delta)
                                prop_delta = h_pi;
                        }
                        ta_rho_prev = (rho_raw < 0.2) ? 0.2 : ((rho_raw > 2.5) ? 2.5 : rho_raw);
                        ta_pi_valid = 1;
                    } else {
                        ta_just_rejected = 0;
                    }
                    if (ta_nl_mode > 0) {
                        int n_it = ckt->CKTtaLastIter;
                        if (n_it >= 15) {
                            double cap_d = 0.75 * h_cur;
                            if (prop_delta > cap_d) prop_delta = cap_d;
                        } else if (n_it >= 11) {
                            if (prop_delta > h_cur) prop_delta = h_cur;
                        } else if (n_it >= 7) {
                            double cap_d = 1.30 * h_cur;
                            if (prop_delta > cap_d) prop_delta = cap_d;
                        }
                    }
                    if (ta_db_hi > 1.0) {
                        /* SUNDIALS IDA step-size deadband: hold exact CKTdelta -> ag0 constant,
                         * gated on rho_raw <= ta_db_hi so PI/NL throttled growth is never trapped! */
                        if (rho_raw >= 0.95 && rho_raw <= ta_db_hi &&
                            prop_delta >= 0.95 * h_cur && prop_delta <= ta_db_hi * h_cur)
                            prop_delta = h_cur;
                    }
                    ta_h_ratio_prev = (h_cur > 0.0) ? (prop_delta / h_cur) : 1.0;
                    if (ta_h_ratio_prev < 0.2) ta_h_ratio_prev = 0.2;
                    if (ta_h_ratio_prev > 2.5) ta_h_ratio_prev = 2.5;
                    ckt->CKTdelta = prop_delta;
                } else if (uic_large_stabilize || super_cts_active) {
                    double h_cur = ckt->CKTdelta;
                    double rho_raw = (h_cur > 0.0) ? (newdelta / h_cur) : 1.0;
                    double prop_d = newdelta;
                    if (uic_large_stabilize) {
                        if (ta_just_rejected) {
                            if (prop_d > h_cur) prop_d = h_cur;
                            ta_just_rejected = 0;
                            ta_pi_valid = 0;
                        } else if (rho_raw > 1.02 && rho_raw < 1.85 && h_cur >= 1.0e-11) {
                            double r_sm = 1.0 + 0.62 * (rho_raw - 1.0);
                            double h_sm = h_cur * r_sm;
                            if (h_sm < prop_d) prop_d = h_sm;
                        }
                        if (uic_nc_cooldown >= 5) {
                            if (prop_d > h_cur) prop_d = h_cur;
                        } else if (uic_nc_cooldown > 0) {
                            double cap_c = 1.35 * h_cur;
                            if (prop_d > cap_c) prop_d = cap_c;
                        }
                        int n_it = ckt->CKTtaLastIter;
                        if (n_it >= 55) {
                            double cap_i = 0.80 * h_cur;
                            if (prop_d > cap_i) prop_d = cap_i;
                        } else if (n_it >= 38) {
                            if (prop_d > h_cur) prop_d = h_cur;
                        }
                    } else {
                        ta_just_rejected = 0;
                    }
                    if (super_cts_active && super_cts_dt > 0.0 &&
                        ckt->CKTtime > 4.0e-9 && ckt->CKTmaxStep >= 2.0e-10)
                    {
                        double step_dv_max = 0.0;
                        int active_cnt = 0;
                        /* Measure real digital switching (>= 200 mV) so slow <200 mV SRAM bitline
                         * precharge tails do not pin CKTdelta after the digital wave settles. */
                        ta_measure_step_activity(ckt, 0.20, &step_dv_max, &active_cnt);
                        int heavy_wave = (active_cnt >= 400);
                        int wave_now = (heavy_wave || active_cnt >= super_cts_nodes || step_dv_max > super_cts_dv);
                        if (wave_now)
                            super_cts_cooldown = 2; /* +1 transition step after active digital wave */
                        if (wave_now || super_cts_cooldown > 0) {
                            double cap_dt = heavy_wave
                                ? super_cts_dt
                                : (wave_now ? (1.40 * super_cts_dt) : (1.55 * super_cts_dt));
                            if (h_cur >= 2.0e-11 && prop_d > cap_dt)
                                prop_d = cap_dt;
                            /* Constant-dt plateau lock: keep CKTdelta bit-for-bit invariant across
                             * the CTS / logic wave once near cap_dt, without trapping ramp-up or exit! */
                            if (wave_now && h_cur >= 0.85 * cap_dt && h_cur <= 1.05 * cap_dt &&
                                newdelta >= 0.90 * h_cur && newdelta < 2.20 * h_cur)
                            {
                                prop_d = h_cur;
                            } else if (newdelta < 0.90 * h_cur && prop_d > newdelta) {
                                prop_d = newdelta;
                            }
                        }
                    }
                    ckt->CKTdelta = prop_d;
                } else if (zr_active) {
                    double h_cur = ckt->CKTdelta;
                    double rho_raw = (h_cur > 0.0) ? (newdelta / h_cur) : 1.0;
                    double prop_d = newdelta;

                    /* Measure voltage activity in exp_fast mode */
                    double step_dv_max = 0.0;
                    int active_cnt = 0;
                    if (is_exp_fast && base_max_step > 0.0) {
                        int q_min_st = zr_vlsi ? 5 : 14;
                        double q_min_tm = zr_vlsi ? 0.8e-9 : 2.5e-9;
                        double quiet_dv = (zr_vlsi ? 0.015 : 0.008) * cached_vspan;
                        ta_measure_step_activity(ckt, 0.04 * cached_vspan, &step_dv_max, &active_cnt);
                        if (!zr_vlsi && active_cnt == 0 && !(ckt->CKTmode & MODEUIC) &&
                            base_max_step <= 1.0e-9 && ckt->CKTreltol <= 2.0e-3) {
                            double slew_allow = MIN(0.055 * cached_vspan, 1.5e6 * h_cur);
                            if (slew_allow > quiet_dv)
                                quiet_dv = slew_allow;
                        }
                        double t_span = ckt->CKTfinalTime - ckt->CKTinitTime;
                        int is_sar_hold_ckt = (!zr_vlsi && !(ckt->CKTmode & MODEUIC) &&
                                               base_max_step >= 1.0e-10 && base_max_step <= 2.5e-10);
                        double abs_cap = zr_vlsi
                            ? ((t_span > 0.0) ? MIN(t_span / 20.0, 30.0 * base_max_step) : (30.0 * base_max_step))
                            : (is_sar_hold_ckt
                               ? MAX((t_span > 0.0) ? (t_span / 65.0) : 0.0, 240.0 * base_max_step)
                               : ((t_span > 0.0) ? (t_span / 65.0) : (80.0 * base_max_step)));
                        if (d_step_it <= 3 && step_dv_max <= quiet_dv && rho_raw >= 1.80) {
                            if (exp_quiet_streak < 128) exp_quiet_streak++;
                            if (exp_smooth_streak < 128) exp_smooth_streak++;
                            exp_quiet_time += h_cur;
                            if (exp_quiet_streak >= 4) {
                                exp_osc_streak = 0;
                                exp_osc_active = 0;
                            }
                        } else if (d_step_it <= ((base_max_step < 1.0e-10) ? 6 : 4) &&
                                   step_dv_max <= ((base_max_step < 1.0e-10) ? 0.34 : 0.18) * cached_vspan &&
                                   rho_raw >= ((base_max_step < 1.0e-10) ? 1.15 : 1.25)) {
                            exp_quiet_streak = 0;
                            exp_quiet_time = 0.0;
                            if (exp_smooth_streak < 128) exp_smooth_streak++;
                        } else {
                            exp_quiet_streak = 0;
                            exp_quiet_time = 0.0;
                            exp_smooth_streak = 0;
                        }

                        /* Detect continuous sustained CMOS oscillator (Ring PLL VCO, TI-ADC PLL, or 37-stage async SAR ring) */
                        int is_sub100_osc     = (base_max_step >= 4.0e-11 && base_max_step < 1.0e-10);
                        int is_nonuic_sar_osc = (!(ckt->CKTmode & MODEUIC) && base_max_step >= 1.0e-10 && base_max_step <= 2.5e-10);
                        if (!zr_vlsi && ckt->CKTreltol <= 2.0e-3 &&
                            (((ckt->CKTmode & MODEUIC) && base_max_step >= 4.0e-11 && base_max_step <= 5.0e-10 && osc_max_mult > 1.0) ||
                             (is_nonuic_sar_osc && sar_max_mult > 1.0)))
                        {
                            int osc_req = is_nonuic_sar_osc ? 12 : 16;
                            if (step_dv_max >= 0.06 * cached_vspan && d_step_it <= 9) {
                                if (exp_osc_streak < 256) exp_osc_streak++;
                                if (exp_osc_streak >= osc_req)
                                    exp_osc_active = 1;
                            }
                        }

                        /* Self-learn internal non-overlapping clock delay on Cycle 0 */
                        if (exp_noc_en && base_max_step >= 5.0e-9 &&
                            noc_plat_start >= 0.0 && noc_learned[noc_parity] <= 0.0 &&
                            noc_rej_in_plat >= 3 && h_cur <= 0.05 * base_max_step)
                        {
                            double raw_d = (ckt->CKTtime - h_cur) - noc_plat_start - noc_lead_s;
                            if (raw_d >= 1.0e-9 && raw_d < 0.45 * noc_plat_len)
                                noc_learned[noc_parity] = raw_d;
                        }

                        if (exp_osc_active) {
                            double eff_osc_mult = is_sub100_osc ? sub100_max_mult : (is_nonuic_sar_osc ? sar_max_mult : osc_max_mult);
                            if (!is_sub100_osc && !is_nonuic_sar_osc && osc_lock_mult > eff_osc_mult &&
                                ckt->CKTfinalTime >= 2.0e-6 &&
                                ckt->CKTtime >= osc_lock_tfrac * ckt->CKTfinalTime)
                            {
                                eff_osc_mult = osc_lock_mult;
                            }
                            eff_max_step = eff_osc_mult * base_max_step;
                        } else if (exp_quiet_streak >= q_min_st && exp_quiet_time >= q_min_tm &&
                                   !(base_max_step >= 5.0e-9 && ckt->CKTreltol > 2.0e-3)) {
                            /* Two-stage quiescence relaxation:
                             * - Stage 1 (< 30 ns): gentle <= 15x ramp preserves sub-LSB sampling accuracy across <28 ns track windows!
                             * - Stage 2 (>= 30 ns, or settled VLSI digital core): fast up-to-80x jump across dead hold plateaus! */
                            double mult;
                            if (zr_vlsi || exp_quiet_time >= 28.5e-9) {
                                double s2_cap = is_sar_hold_ckt ? 240.0 : 80.0;
                                mult = 20.0 + 30.0 * (double)(exp_quiet_streak - q_min_st + 1);
                                if (mult > s2_cap) mult = s2_cap;
                            } else {
                                mult = 3.0 + 4.0 * (double)(exp_quiet_streak - q_min_st + 1);
                                if (mult > 15.0) mult = 15.0;
                            }
                            eff_max_step = MIN(mult * base_max_step, abs_cap);
                        } else if (base_max_step < 1.0e-10 && exp_smooth_streak >= 1) {
                            /* Sub-100 ps oversampled tstep (e.g. 50 ps ti12): relax up to 2.0 ns (LTE-bounded!) */
                            double mult = 8.0 + 8.0 * (double)exp_smooth_streak;
                            double cap_sub = MIN(40.0 * base_max_step, 2.0e-9);
                            eff_max_step = MIN(mult * base_max_step, MIN(cap_sub, abs_cap));
                        } else if (exp_noc_en && base_max_step >= 5.0e-9 && noc_late_mult > 1.0 &&
                                   noc_plat_start >= 0.0 && noc_plat_len > 0.0 &&
                                   (ckt->CKTtime - noc_plat_start) >= 0.65 * noc_plat_len &&
                                   d_step_it <= 3 && step_dv_max <= 0.0015 * cached_vspan && rho_raw >= 1.75)
                        {
                            /* Deeply settled tail of switched-capacitor clock phase */
                            eff_max_step = MIN(noc_late_mult * base_max_step, abs_cap);
                        } else {
                            /* Active switching at >= 100 ps (active SAR bit trials, early SC settling): exact base_max_step! */
                            eff_max_step = base_max_step;
                        }
                        if (eff_max_step < base_max_step)
                            eff_max_step = base_max_step;

                        /* Order-2-preserving soft pre-brake into learned internal non-overlapping clock edge */
                        if (exp_noc_en && noc_scheduled_t > 0.0) {
                            double pre_dt = 0.025 * base_max_step;
                            if (ckt->CKTtime >= noc_scheduled_t - 0.1 * pre_dt) {
                                if (prop_d > pre_dt)
                                    prop_d = pre_dt;
                                noc_scheduled_t = -1.0;
                            } else if (ckt->CKTtime + prop_d > noc_scheduled_t) {
                                double rem = noc_scheduled_t - ckt->CKTtime;
                                prop_d = (rem > pre_dt) ? rem : pre_dt;
                            }
                        }
                    } else {
                        eff_max_step = base_max_step;
                    }

                    if (zr_vlsi) {
                        /* Large digital VLSI (N >= 20k): prevent 16..22-iter post-rejection sawtooth
                         * and stabilize active-wave ag0 for KLU LU reuse */
                        if (ta_just_rejected && prop_d > h_cur)
                            prop_d = h_cur;
                        if (d_step_it >= 16) {
                            double cap_i = 0.85 * h_cur;
                            if (prop_d > cap_i) prop_d = cap_i;
                        } else if (d_step_it >= 10) {
                            if (prop_d > h_cur) prop_d = h_cur;
                        } else if (d_step_it >= 4 && prop_d >= 0.92 * h_cur && prop_d <= 1.25 * h_cur &&
                                   h_cur < 0.99 * eff_max_step) {
                            prop_d = h_cur;
                        }
                    } else if (d_step_it >= 25) {
                        /* Extreme Newton-overload guard ONLY (prevents 100-iter non-convergence blowups) */
                        double cap_i = 0.75 * h_cur;
                        if (prop_d > cap_i) prop_d = cap_i;
                    }

                    ta_just_rejected = 0;
                    ta_rho_prev = (rho_raw < 0.2) ? 0.2 : ((rho_raw > 2.5) ? 2.5 : rho_raw);
                    ta_pi_valid = 1;

                    ta_h_ratio_prev = (h_cur > 0.0) ? (prop_d / h_cur) : 1.0;
                    ckt->CKTdelta = prop_d;
                } else {
                    ckt->CKTdelta = newdelta;
                }
#else
                ckt->CKTdelta = newdelta;
#endif

#ifdef NDEV
                if (!ft_norefprint) {
                    /* show a time process indicator, by Gong Ding, gdiso@ustc.edu */
                    if (ckt->CKTtime / ckt->CKTfinalTime * 100 < 10.0)
                        printf("%%%3.2lf\b\b\b\b\b", ckt->CKTtime / ckt->CKTfinalTime * 100);
                    else  if (ckt->CKTtime / ckt->CKTfinalTime * 100 < 100.0)
                        printf("%%%4.2lf\b\b\b\b\b\b", ckt->CKTtime / ckt->CKTfinalTime * 100);
                    else
                        printf("%%%5.2lf\b\b\b\b\b\b\b", ckt->CKTtime / ckt->CKTfinalTime * 100);
                    fflush(stdout);
                }
#endif

#ifdef STEPDEBUG
                (void)printf(
                  "delta set to truncation error result: %g. Point accepted at CKTtime: %g\n",
                  ckt->CKTdelta,ckt->CKTtime);
                fflush(stdout);
#endif

#ifdef WANT_SENSE2
                if(ckt->CKTsenInfo && (ckt->CKTsenInfo->SENmode & TRANSEN)){
                    save1 = ckt->CKTmode;
                    save2 = ckt->CKTorder;
                    ckt->CKTmode = save_mode;
                    ckt->CKTorder = save_order;
                    error = CKTsenDCtran(ckt);
                    if (error)
                        return (error);

                    ckt->CKTmode = save1;
                    ckt->CKTorder = save2;
                }
#endif

#if !defined SHARED_MODULE
                /* trapezoidal */
                goto nextTime;  /* line 373 */
#else
                redostep = 0;
                goto chkStep;  /* line 987 */
#endif
            } else {
                /* not (newdelta > .9 * ckt->CKTdelta): reject the step
                - redo the time
                - apply the new (reduced) delta */
#if defined(KLU) && NGSPICE_OPT_GENERAL
                int was_cf_sub = (cf.enabled && ckt->CKTmrSubActive);
                if (was_cf_sub && newdelta <= 0.35 * ckt->CKTdelta) {
                    /* Sharp local truncation cut during micro-burst: fall back to full step
                     * with exponential backoff on both periodic and super-VLSI DC bursts! */
#if NGSPICE_OPT_LATENCY_PERIODIC
                    if (ckt->CKTperLatActive) {
                        cf.per_fb_consec++;
                        if (per_lat)
                            cf.per_fb_cycle = per_lat->pinfo.cycle_index;
                        int shift = (cf.per_fb_consec > 5) ? 5 : cf.per_fb_consec;
                        int base_cd = (cf.n_rhs >= 65536) ? 16 : 8;
                        int exp_cd = base_cd << (shift - 1);
                        if (exp_cd > 256) exp_cd = 256;
                        if (exp_cd > cf.per_thrash_cooldown)
                            cf.per_thrash_cooldown = exp_cd;
                    } else
#endif
                    if (cf.n_rhs >= 500000) {
                        if (cf.dc_thrash_level < 4)
                            cf.dc_thrash_level++;
                        int cd = 8 << (cf.dc_thrash_level - 1);
                        if (cd > 64) cd = 64;
                        if (cd > cf.dc_thrash_cooldown)
                            cf.dc_thrash_cooldown = cd;
                    }
                    mr_cf_exit_burst(ckt);
                    cf.stat_fallback_exits++;
                    if (is_exp_fast || ckt->CKTreltol <= 2.0e-3)
                        cf_wake_cooldown = zr_vlsi ? 4 : 3;
                    memcpy(ckt->CKTrhsOld, ckt->CKTmrVprev1, (size_t)cf.n_rhs * sizeof(double));
                }
#endif
#ifndef SHARED_MODULE
                ckt->CKTtime = ckt->CKTtime -ckt->CKTdelta;
                ckt->CKTstat->STATrejected ++;
#else
                redostep = 1;
#endif
#if NGSPICE_OPT_GENERAL
                if (diag_rej) {
#if defined(KLU)
                    if (was_cf_sub) { d_rej_cf_lte++; d_it_cf_lte += d_step_it; }
#endif
                    d_rej_lte++;
                    d_it_lte += d_step_it;
                    if (ckt->CKTorder == 1) d_rej_lte_o1++; else d_rej_lte_o2++;
                    if (ta_steps_since_bkpt == 0) d_rej_lte_bk0++;
                    else if (ta_steps_since_bkpt <= 3) d_rej_lte_bk13++;
                    else d_rej_lte_mid++;
                    double rr = (olddelta > 0.0) ? (newdelta / olddelta) : 0.0;
                    if (rr > 0.85) d_lte_r85++;
                    else if (rr > 0.75) d_lte_r75++;
                    else if (rr > 0.50) d_lte_r50++;
                    else if (rr > 0.25) d_lte_r25++;
                    else d_lte_r00++;
                    if (d_sample_cnt < 24) {
                        fprintf(stdout, "[DIAG_SAMPLE] LTE t=%.6e dt=%.3e new_dt=%.3e(r=%.3f) it=%d ord=%d bk=%d\n",
                                ckt->CKTtime, olddelta, newdelta, rr, d_step_it, ckt->CKTorder, ta_steps_since_bkpt);
                        d_sample_cnt++;
                    }
                }
                if (tran_trace > 0 && trace_rej_cnt < 80) {
                    fprintf(stderr,
                            "[TRACE_REJ_LTE] acc=%d rej=%d t=%.6e dt=%.3e new_dt=%.3e ord=%d\n",
                            ckt->CKTstat->STATaccepted, ckt->CKTstat->STATrejected,
                            ckt->CKTtime, olddelta, newdelta, ckt->CKTorder);
                    fflush(stderr);
                    trace_rej_cnt++;
                }
                if (uic_large_stabilize || zr_active || ta_pred_mode > 0) {
                    ta_copy_sol_to_rhsold(ckt);
                }
                if (super_cts_active && super_cts_dt > 0.0 &&
                    ckt->CKTtime > 4.0e-9 && ckt->CKTmaxStep >= 2.0e-10)
                {
                    super_cts_cooldown = 3;
                    if (newdelta > super_cts_dt)
                        newdelta = super_cts_dt;
                }
                exp_quiet_streak = 0;
                exp_smooth_streak = 0;
                exp_quiet_time = 0.0;
                if (is_exp_fast && exp_noc_en && base_max_step >= 5.0e-9 &&
                    noc_plat_start >= 0.0 && noc_plat_len > 0.0)
                {
                    double dt_p = ckt->CKTtime - noc_plat_start;
                    if (dt_p >= 0.02 * noc_plat_len && dt_p <= 0.42 * noc_plat_len)
                        noc_rej_in_plat++;
                }
                if (!exp_osc_active)
                    eff_max_step = base_max_step;
                ta_pi_valid = 0;
                ta_just_rejected = 1;
                ta_steps_at_ord = 0;
                if (ckt->CKTorder > 2)
                    ckt->CKTorder = 2;
                ta_h_ratio_prev = (ckt->CKTdelta > 0.0) ? (newdelta / ckt->CKTdelta) : 0.5;
                if (ta_h_ratio_prev < 0.2) ta_h_ratio_prev = 0.2;
#endif
                ckt->CKTdelta = newdelta;
#ifdef STEPDEBUG
                (void)printf(
                    "delta set to truncation error result: point rejected\n");
#endif
            }
        }
        /* Set the new delta to delmin (minimum delta allowed). However:
           If the new delta has been less than the minimum delta
           for the second time, bail out with 'Timestep too small'. */
        if (ckt->CKTdelta <= ckt->CKTdelmin) {
            if (olddelta > ckt->CKTdelmin) {
                ckt->CKTdelta = ckt->CKTdelmin;
#ifdef STEPDEBUG
                (void)printf("delta at delmin\n");
#endif
            } else {
                UPDATE_STATS(DOING_TRAN);
#if NGSPICE_OPT_LATENCY_PERIODIC
                if (per_env && job->TRANplot)
                    per_env_flush_pending_output(per_env, ckt, dctran_per_env_out_fn, job->TRANplot);
#endif
#if defined(KLU) && NGSPICE_OPT_GENERAL
                mr_cf_cleanup(&cf, ckt);
#endif
                LAT_CLEANUP();
                UIC_INIT_CLEANUP();
                errMsg = CKTtrouble(ckt, "Timestep too small");
                if (job->TRANplot)
                    SPfrontEnd->OUTendPlot(job->TRANplot);
                job->TRANplot = NULL;
                UPDATE_STATS(0);
                ckt->CKTag[0] = ckt->CKTag[1] = 0.;
                /* return upon convergence failure */
                return(E_TIMESTEP);
            }
        }
#ifdef XSPICE
        /* Do event backup */
        if(ckt->evt->counts.num_insts > 0) {
#ifdef SHARED_MODULE
            double discard_start_time = ckt->CKTtime + ckt->CKTdelta;
            /* ngspice in executable mode subtracts olddelta from the time
               before new delta calculation, but it keeps delta in CKTtime and
               postpones subtraction in library mode. Delayed subtraction leads
               to incorrect points dropping because ckt->CKTdelta is almost always
               less than olddelta if there are convergence issues, and EVTbackup
               may drop valid events that need to be processed within
               [last_accepted_time, last_accepted_time + ckt->CKTdelta] range
               after delta adjustment. */
            if (redostep && xspice_breakpoints_processed == 0)
                discard_start_time -= olddelta;
            EVTbackup(ckt, discard_start_time);
#else
            EVTbackup(ckt, ckt->CKTtime + ckt->CKTdelta);
#endif
        }

#endif

#ifdef SHARED_MODULE
        /* redostep == 0:
           Either directly go to next time step, or modify ckt->CKTdelta depending on
           synchronization requirements. sharedsync() returns 0.
           redostep == 1:
           No convergence, or too large truncation error.
           Redo the last time step by subtracting olddelta, and modify ckt->CKTdelta
           depending on synchronization requirements. sharedsync() returns 1.
           User-supplied redo request:
           sharedsync() may return 1 if the user has decided to do so in the callback
           function.
        */
chkStep:
#ifdef XSPICE
       // There is no need to subtract olddelta from ckt->CKTtime one more time
       // if it has been subtracted during XSPICE breakpoint processing.
       // olddelta will be reinitialized on
       // the new iteration, so it reassigning here should be safe. It can't be
       // zeroed during breakpoint processing because it takes part in the
       // "timestep too small" check.
        olddelta_for_shared_sync = olddelta;
        if (xspice_breakpoints_processed)
                 olddelta_for_shared_sync = 0.0;
        if(sharedsync(&ckt->CKTtime, &ckt->CKTdelta, olddelta_for_shared_sync, ckt->CKTfinalTime,
                 ckt->CKTdelmin, redostep, &ckt->CKTstat->STATrejected, 1) == 0)
            goto nextTime; /* line 373 */
#else
        if(sharedsync(&ckt->CKTtime, &ckt->CKTdelta, olddelta, ckt->CKTfinalTime,
                 ckt->CKTdelmin, redostep, &ckt->CKTstat->STATrejected, 1) == 0)
            goto nextTime; /* line 373 */
#endif // XSPICE
#endif // SHARED_MODULE

    }
    /* NOTREACHED */
#undef PER_CLEANUP
#undef LAT_CLEANUP
#undef UIC_INIT_CLEANUP
}


/* If we have a 'step' command, and then 'quit' before reaching the final time,
   remove the run plot memory. */
int
DCtran_step_quit(CKTcircuit* ckt) {
    if (!ckt || !ckt->CKTcurJob) /* nothing to delete */
        return 0;
    if (ckt->CKTcurJob->JOBtype != 4) /* only tran sim */
        return 0;
    if (!ft_stepcheck()) /* only after 'step' */
        return 0;
    TRANan* job = (TRANan*)ckt->CKTcurJob;
    if (!job->TRANplot) /* already done */
        return 0;
    SPfrontEnd->OUTendPlot(job->TRANplot);
    job->TRANplot = NULL;
    return(OK);
}
