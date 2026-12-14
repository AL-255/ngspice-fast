/**** BSIM4.6.2 Released by Wenwei Yang 07/31/2008 ****/

/**********
 * Copyright 2006 Regents of the University of California. All rights reserved.
 * File: b4trunc.c of BSIM4.6.2.
 * Author: 2000 Weidong Liu
 * Authors: 2001- Xuemei Xi, Mohan Dunga, Ali Niknejad, Chenming Hu.
 * Authors: 2006- Mohan Dunga, Ali Niknejad, Chenming Hu
 * Authors: 2007- Mohan Dunga, Wenwei Yang, Ali Niknejad, Chenming Hu
 * Project Director: Prof. Chenming Hu.
 **********/

#include "ngspice/ngspice.h"
#include "ngspice/cktdefs.h"
#include "bsim4v6def.h"
#include "ngspice/sperror.h"
#include "ngspice/suffix.h"
#ifdef USE_OMP
#include <omp.h>
extern int ngspice_get_circuit_omp_threads(const void *ckt, int local_work, int min_par_work);
#endif


static inline void
b4v6_terr_charge(int qcap, const double * restrict s0, const double * restrict s1,
                 const double * restrict s2, const double * restrict s3, const double * restrict s4,
                 double w0, double w1, double w2, double w3, double w4,
                 double reltol, double abstol, double relInvD, double chgtol,
                 double trtol, double tfac, int ord, double *timeStep)
{
    if (qcap <= 0) return;
    int ccap = qcap + 1;
    double q0 = s0[qcap], q1 = s1[qcap];
    double c0 = fabs(s0[ccap]), c1 = fabs(s1[ccap]);
    double aq0 = fabs(q0), aq1 = fabs(q1);
    double qmax = (aq0 > aq1) ? aq0 : aq1;

    double volttol = abstol + reltol * ((c0 > c1) ? c0 : c1);
    double chargetol = relInvD * ((qmax > chgtol) ? qmax : chgtol);
    double tol = (volttol > chargetol) ? volttol : chargetol;

    if (ord == 2) {
        double d0 = w0 * q0 + w1 * q1 + w2 * s2[qcap] + w3 * s3[qcap];
        double tf = tfac * fabs(d0);
        double den = (abstol > tf) ? abstol : tf;
        double num = trtol * tol;
        double cur = *timeStep;
        if (cur >= 1e150 || num < (cur * cur) * den) {
            double del = sqrt(num / den);
            if (del < cur)
                *timeStep = del;
        }
    } else if (ord == 1) {
        double d0 = w0 * q0 + w1 * q1 + w2 * s2[qcap];
        double tf = tfac * fabs(d0);
        double den = (abstol > tf) ? abstol : tf;
        double num = trtol * tol;
        double cur = *timeStep;
        if (cur >= 1e150 || num < cur * den) {
            double del = num / den;
            if (del < cur)
                *timeStep = del;
        }
    } else if (ord == 3) {
        double d0 = w0 * q0 + w1 * q1 + w2 * s2[qcap] + w3 * s3[qcap] + w4 * s4[qcap];
        double tf = tfac * fabs(d0);
        double den = (abstol > tf) ? abstol : tf;
        double num = trtol * tol;
        double cur = *timeStep;
        if (cur >= 1e150 || num < (cur * cur * cur) * den) {
            double del = cbrt(num / den);
            if (del < cur)
                *timeStep = del;
        }
    }
}

static inline void
b4v6_trunc_inst_fast(BSIM4v6instance *inst, const double * restrict s0, const double * restrict s1,
                     const double * restrict s2, const double * restrict s3, const double * restrict s4,
                     double w0, double w1, double w2, double w3, double w4,
                     double reltol, double abstol, double relInvD, double chgtol,
                     double trtol, double tfac, int ord, double *timeStep)
{
    b4v6_terr_charge(inst->BSIM4v6qb, s0, s1, s2, s3, s4, w0, w1, w2, w3, w4,
                     reltol, abstol, relInvD, chgtol, trtol, tfac, ord, timeStep);
    b4v6_terr_charge(inst->BSIM4v6qg, s0, s1, s2, s3, s4, w0, w1, w2, w3, w4,
                     reltol, abstol, relInvD, chgtol, trtol, tfac, ord, timeStep);
    b4v6_terr_charge(inst->BSIM4v6qd, s0, s1, s2, s3, s4, w0, w1, w2, w3, w4,
                     reltol, abstol, relInvD, chgtol, trtol, tfac, ord, timeStep);
    if (inst->BSIM4v6trnqsMod)
        b4v6_terr_charge(inst->BSIM4v6qcdump, s0, s1, s2, s3, s4, w0, w1, w2, w3, w4,
                         reltol, abstol, relInvD, chgtol, trtol, tfac, ord, timeStep);
    if (inst->BSIM4v6rbodyMod) {
        b4v6_terr_charge(inst->BSIM4v6qbs, s0, s1, s2, s3, s4, w0, w1, w2, w3, w4,
                         reltol, abstol, relInvD, chgtol, trtol, tfac, ord, timeStep);
        b4v6_terr_charge(inst->BSIM4v6qbd, s0, s1, s2, s3, s4, w0, w1, w2, w3, w4,
                         reltol, abstol, relInvD, chgtol, trtol, tfac, ord, timeStep);
    }
    if (inst->BSIM4v6rgateMod == 3)
        b4v6_terr_charge(inst->BSIM4v6qgmid, s0, s1, s2, s3, s4, w0, w1, w2, w3, w4,
                         reltol, abstol, relInvD, chgtol, trtol, tfac, ord, timeStep);
}

static inline void
b4v6_trunc_inst_fallback(BSIM4v6instance *inst, CKTcircuit *ckt, double *timeStep)
{
    CKTterr(inst->BSIM4v6qb, ckt, timeStep);
    CKTterr(inst->BSIM4v6qg, ckt, timeStep);
    CKTterr(inst->BSIM4v6qd, ckt, timeStep);
    if (inst->BSIM4v6trnqsMod)
        CKTterr(inst->BSIM4v6qcdump, ckt, timeStep);
    if (inst->BSIM4v6rbodyMod) {
        CKTterr(inst->BSIM4v6qbs, ckt, timeStep);
        CKTterr(inst->BSIM4v6qbd, ckt, timeStep);
    }
    if (inst->BSIM4v6rgateMod == 3)
        CKTterr(inst->BSIM4v6qgmid, ckt, timeStep);
}

int
BSIM4v6trunc(
GENmodel *inModel,
CKTcircuit *ckt,
double *timeStep)
{
BSIM4v6model *model = (BSIM4v6model*)inModel;
BSIM4v6instance *here;
#ifdef USE_OMP
    int InstCount = model->BSIM4v6InstCount;
    int max_t = omp_get_max_threads();
#endif

#if NGSPICE_OPT_BSIM4_SIMD && !defined(STEPDEBUG)
    {
        int avx_tr = BSIM4v6truncAvx(inModel, ckt, timeStep);
        if (avx_tr == 0)
            return(OK);
    }
#endif

#ifdef USE_OMP
    BSIM4v6instance **InstArray = model->BSIM4v6InstanceArray;
    if (InstCount > 0 && InstArray != NULL) {
        double minStep = *timeStep;
        int cap = (InstCount < 65536) ? 8 : ((InstCount < 262144) ? 16 : 32);
        int eff = (max_t < cap) ? max_t : cap;
#if defined(__aarch64__) && defined(__linux__)
        {
            extern int ngspice_arm64_clamp_load_threads(int nt, int n_eqns);
            eff = ngspice_arm64_clamp_load_threads(eff, ckt->CKTmaxEqNum);
        }
#endif
        int idx;
        if (ckt->CKTterrCacheValid && (ckt->CKTorder >= 1 && ckt->CKTorder <= 3)) {
            const double * restrict s0 = ckt->CKTstate0;
            const double * restrict s1 = ckt->CKTstate1;
            const double * restrict s2 = ckt->CKTstates[2];
            const double * restrict s3 = (ckt->CKTorder >= 2) ? ckt->CKTstates[3] : NULL;
            const double * restrict s4 = (ckt->CKTorder >= 3) ? ckt->CKTstates[4] : NULL;
            const double * restrict w = ckt->CKTterrWeights;
            const double w0 = w[0], w1 = w[1], w2 = w[2];
            const double w3 = (ckt->CKTorder >= 2) ? w[3] : 0.0;
            const double w4 = (ckt->CKTorder >= 3) ? w[4] : 0.0;
            const double reltol = ckt->CKTreltol;
            const double abstol = ckt->CKTabstol;
            const double relInvD = ckt->CKTterrReltolInvDelta;
            const double chgtol = ckt->CKTchgtol;
            const double trtol = ckt->CKTtrtol;
            const double tfac = ckt->CKTterrFactor;
            const int ord = ckt->CKTorder;

            if (eff > 1 && InstCount >= 4096) {
#if defined(__aarch64__) && defined(__linux__)
#pragma omp parallel for schedule(guided, 256) num_threads(eff) reduction(min:minStep)
#else
#pragma omp parallel for schedule(static, 256) num_threads(eff) reduction(min:minStep)
#endif
                for (idx = 0; idx < InstCount; idx++) {
                    b4v6_trunc_inst_fast(InstArray[idx], s0, s1, s2, s3, s4,
                                         w0, w1, w2, w3, w4, reltol, abstol,
                                         relInvD, chgtol, trtol, tfac, ord, &minStep);
                }
            } else {
                for (idx = 0; idx < InstCount; idx++) {
                    b4v6_trunc_inst_fast(InstArray[idx], s0, s1, s2, s3, s4,
                                         w0, w1, w2, w3, w4, reltol, abstol,
                                         relInvD, chgtol, trtol, tfac, ord, &minStep);
                }
            }
        } else {
            if (eff > 1 && InstCount >= 4096) {
#if defined(__aarch64__) && defined(__linux__)
#pragma omp parallel for schedule(guided, 256) num_threads(eff) reduction(min:minStep)
#else
#pragma omp parallel for schedule(static, 256) num_threads(eff) reduction(min:minStep)
#endif
                for (idx = 0; idx < InstCount; idx++) {
                    b4v6_trunc_inst_fallback(InstArray[idx], ckt, &minStep);
                }
            } else {
                for (idx = 0; idx < InstCount; idx++) {
                    b4v6_trunc_inst_fallback(InstArray[idx], ckt, &minStep);
                }
            }
        }
        *timeStep = minStep;
        return(OK);
    }
#endif

#ifdef STEPDEBUG
    double debugtemp;
#endif /* STEPDEBUG */

    for (; model != NULL; model = BSIM4v6nextModel(model))
    {    for (here = BSIM4v6instances(model); here != NULL;
	      here = BSIM4v6nextInstance(here))
	 {

#ifdef STEPDEBUG
            debugtemp = *timeStep;
#endif /* STEPDEBUG */
            CKTterr(here->BSIM4v6qb,ckt,timeStep);
            CKTterr(here->BSIM4v6qg,ckt,timeStep);
            CKTterr(here->BSIM4v6qd,ckt,timeStep);
            if (here->BSIM4v6trnqsMod)
                CKTterr(here->BSIM4v6qcdump,ckt,timeStep);
            if (here->BSIM4v6rbodyMod)
            {   CKTterr(here->BSIM4v6qbs,ckt,timeStep);
                CKTterr(here->BSIM4v6qbd,ckt,timeStep);
	    }
	    if (here->BSIM4v6rgateMod == 3)
		CKTterr(here->BSIM4v6qgmid,ckt,timeStep);
#ifdef STEPDEBUG
            if(debugtemp != *timeStep)
	    {  printf("device %s reduces step from %g to %g\n",
                       here->BSIM4v6name,debugtemp,*timeStep);
            }
#endif /* STEPDEBUG */
        }
    }
    return(OK);
}
