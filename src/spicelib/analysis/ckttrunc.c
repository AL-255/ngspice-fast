/**********
Copyright 1990 Regents of the University of California.  All rights reserved.
Author: 1985 Thomas L. Quarles
**********/

    /* CKTtrunc(ckt)
     * this is a driver program to iterate through all the various
     * truncation error functions provided for the circuit elements in the
     * given circuit 
     */

#include "ngspice/ngspice.h"
#include "ngspice/cktdefs.h"
#include "ngspice/smpdefs.h"
#include "ngspice/devdefs.h"
#include "ngspice/sperror.h"

//#define STEPDEBUG
#if NGSPICE_OPT_GENERAL
static long s_trunc_calls = 0;
static long s_trunc_mos_cut = 0;
static long s_trunc_cap_cut = 0;
static double s_trunc_mos_s = 0.0;
static double s_trunc_cap_s = 0.0;
void CKTtruncDiagDump(void) {
    fprintf(stdout, "[DIAG_TRUNC] calls=%ld mos_cut=%ld cap_cut=%ld mos_s=%.4f cap_s=%.4f\n",
            s_trunc_calls, s_trunc_mos_cut, s_trunc_cap_cut, s_trunc_mos_s, s_trunc_cap_s);
}
#endif
int
CKTtrunc(CKTcircuit *ckt, double *timeStep)
{
    if (ckt->CKTnewtrunc == 0) {
        int i;
        double timetemp;
#ifdef STEPDEBUG
        double debugtemp;
#endif /* STEPDEBUG */
        double startTime;
        int error = OK;
#if NGSPICE_OPT_GENERAL
        const int skip_tr_time = (ckt->CKTfromStash || ckt->CKTprobeOnlyMode);
        startTime = skip_tr_time ? 0.0 : SPfrontEnd->IFseconds();
#else
        startTime = SPfrontEnd->IFseconds();
#endif

#if NGSPICE_OPT_FAST_TRAN && NGSPICE_OPT_GENERAL
        /* Precompute divided-difference linear weights once per timepoint for CKTterr */
        {
            static const double gearCoeff[] = {
                .5, .2222222222, .1363636364, .096, .07299270073, .05830903790
            };
            static const double trapCoeff[] = { .5, .08333333333 };
            int ord = ckt->CKTorder;
            int k, m, j;
            double deltmp[8];
            double diff[8];
            if (ord >= 1 && ord <= 6 &&
                (ckt->CKTintegrateMethod == GEAR || ckt->CKTintegrateMethod == TRAPEZOIDAL))
            {
                for (k = 0; k <= ord + 1; k++) {
                    for (m = 0; m <= ord + 1; m++)
                        diff[m] = (m == k) ? 1.0 : 0.0;
                    for (m = 0; m <= ord; m++)
                        deltmp[m] = ckt->CKTdeltaOld[m];
                    j = ord;
                    for (;;) {
                        for (m = 0; m <= j; m++)
                            diff[m] = (diff[m] - diff[m + 1]) / deltmp[m];
                        if (--j < 0) break;
                        for (m = 0; m <= j; m++)
                            deltmp[m] = deltmp[m + 1] + ckt->CKTdeltaOld[m];
                    }
                    ckt->CKTterrWeights[k] = diff[0];
                }
                ckt->CKTterrFactor = (ckt->CKTintegrateMethod == GEAR)
                    ? gearCoeff[ord - 1] : trapCoeff[ord - 1];
                ckt->CKTterrInvDelta = 1.0 / ckt->CKTdelta;
                ckt->CKTterrReltolInvDelta = ckt->CKTreltol * ckt->CKTterrInvDelta;
                ckt->CKTterrCacheValid = 1;
            } else {
                ckt->CKTterrCacheValid = 0;
            }
        }
#else
        ckt->CKTterrCacheValid = 0;
#endif

#if NGSPICE_OPT_FAST_TRAN && NGSPICE_OPT_GENERAL
        {
            static int mr_trunc_init = 0, mr_trunc_en = 1, cap_dev_idx = -2, diag_rej_tr = 0;
            if (!mr_trunc_init) {
                mr_trunc_en = 1;
                if (getenv("NGSPICE_NO_MR_TRUNC") != NULL) {
                    mr_trunc_en = 0;
                } else {
                    const char *v = getenv("NGSPICE_MR_TRUNC");
                    if (v != NULL && v[0] != '\0')
                        mr_trunc_en = (v[0] != '0');
                }
                const char *dr = getenv("NGSPICE_DIAG_REJ");
                diag_rej_tr = (dr && dr[0] && dr[0] != '0');
                mr_trunc_init = 1;
            }
            if (mr_trunc_en) {
                if (cap_dev_idx == -2)
                    cap_dev_idx = CKTtypelook("Capacitor");
                double max_grow = (ckt->CKTzrMaxGrow >= 2.0) ? ckt->CKTzrMaxGrow : 2.0;
                double saved_trtol = ckt->CKTtrtol;
                if (ckt->CKTzrTrtolScale > 1.0)
                    ckt->CKTtrtol = saved_trtol * ckt->CKTzrTrtolScale;
                /* CKTtrunc returns MIN(max_grow * *timeStep, timetemp), so seeding timetemp
                 * with max_grow * *timeStep is bit-exact and gives trunc kernels a tight upper bound.
                 * Run CAPtrunc last so nonlinear devices tighten timetemp first. */
                double seed_tt = max_grow * (*timeStep);
                timetemp = seed_tt;
                double t_m0 = diag_rej_tr ? SPfrontEnd->IFseconds() : 0.0;
                for (i = 0; i < DEVmaxnum; i++) {
                    if (i == cap_dev_idx) continue;
                    if (DEVices[i] && DEVices[i]->DEVtrunc && ckt->CKThead[i]) {
                        error = DEVices[i]->DEVtrunc(ckt->CKThead[i], ckt, &timetemp);
                        if (error) {
                            ckt->CKTtrtol = saved_trtol;
                            ckt->CKTterrCacheValid = 0;
                            if (!skip_tr_time)
                                ckt->CKTstat->STATtranTruncTime += SPfrontEnd->IFseconds() - startTime;
                            return(error);
                        }
                    }
                }
                double tt_after_mos = timetemp;
                double t_c0 = 0.0;
                if (diag_rej_tr) {
                    t_c0 = SPfrontEnd->IFseconds();
                    s_trunc_calls++;
                    s_trunc_mos_s += (t_c0 - t_m0);
                    if (tt_after_mos < seed_tt) s_trunc_mos_cut++;
                }
                if (cap_dev_idx >= 0 && DEVices[cap_dev_idx] &&
                    DEVices[cap_dev_idx]->DEVtrunc && ckt->CKThead[cap_dev_idx])
                {
                    error = DEVices[cap_dev_idx]->DEVtrunc(ckt->CKThead[cap_dev_idx], ckt, &timetemp);
                    if (error) {
                        ckt->CKTtrtol = saved_trtol;
                        ckt->CKTterrCacheValid = 0;
                        if (!skip_tr_time)
                            ckt->CKTstat->STATtranTruncTime += SPfrontEnd->IFseconds() - startTime;
                        return(error);
                    }
                }
                if (diag_rej_tr) {
                    s_trunc_cap_s += (SPfrontEnd->IFseconds() - t_c0);
                    if (timetemp < tt_after_mos) s_trunc_cap_cut++;
                }
                ckt->CKTtrtol = saved_trtol;
                ckt->CKTterrCacheValid = 0;
                *timeStep = MIN(seed_tt, timetemp);
                if (!skip_tr_time)
                    ckt->CKTstat->STATtranTruncTime += SPfrontEnd->IFseconds() - startTime;
                return(OK);
            }
        }
#endif

        timetemp = HUGE;
        for (i = 0; i < DEVmaxnum; i++) {
            if (DEVices[i] && DEVices[i]->DEVtrunc && ckt->CKThead[i]) {
#ifdef STEPDEBUG
                debugtemp = timetemp;
#endif /* STEPDEBUG */
                error = DEVices[i]->DEVtrunc(ckt->CKThead[i], ckt, &timetemp);
                if (error) {
                    ckt->CKTterrCacheValid = 0;
#if NGSPICE_OPT_GENERAL
                    if (!skip_tr_time)
#endif
                        ckt->CKTstat->STATtranTruncTime += SPfrontEnd->IFseconds()
                            - startTime;
                    return(error);
                }
#ifdef STEPDEBUG
                if (debugtemp != timetemp) {
                    printf("timestep cut by device type %s from %g to %g\n",
                        DEVices[i]->DEVpublic.name, debugtemp, timetemp);
                }
#endif /* STEPDEBUG */
            }
        }
        ckt->CKTterrCacheValid = 0;
        *timeStep = MIN(2 * *timeStep, timetemp);

#if NGSPICE_OPT_GENERAL
        if (!skip_tr_time)
#endif
            ckt->CKTstat->STATtranTruncTime += SPfrontEnd->IFseconds() - startTime;
        return(OK);
    }
    else {
        int i;
        CKTnode* node;
        double timetemp;
        double tmp;
        double diff;
        double tol;
        double startTime;
        int size;

        startTime = SPfrontEnd->IFseconds();

        timetemp = HUGE;
        size = SMPmatSize(ckt->CKTmatrix);
#ifdef STEPDEBUG
        printf("\nNEWTRUNC at time %g, delta %g\n", ckt->CKTtime, ckt->CKTdeltaOld[0]);
#endif
        node = ckt->CKTnodes;
        switch (ckt->CKTintegrateMethod) {

        case TRAPEZOIDAL:
#ifdef STEPDEBUG
            printf("TRAP, Order is %d\n", ckt->CKTorder);
#endif
            switch (ckt->CKTorder) {
            case 1:
                for (i = 1; i < size; i++) {
                    tol = MAX(fabs(ckt->CKTrhs[i]), fabs(ckt->CKTpred[i])) *
                        ckt->CKTlteReltol + ckt->CKTlteAbstol;
                    node = node->next;
                    if (node->type != SP_VOLTAGE) continue;
                    diff = ckt->CKTrhs[i] - ckt->CKTpred[i];
#ifdef STEPDEBUG
                    printf("%s: cor=%g, pred=%g ", node->name,
                        ckt->CKTrhs[i], ckt->CKTpred[i]);
#endif
                    if (diff != 0) {
                        //                if (!AlmostEqualUlps(diff, 0, 10)) {
                        tmp = ckt->CKTlteTrtol * tol * 2 / diff;
                        tmp = ckt->CKTdeltaOld[0] * fabs(tmp);
                        timetemp = MIN(timetemp, tmp);
#ifdef STEPDEBUG
                        printf("tol = %g, diff = %g, h->%g\n", tol, diff, tmp);
#endif
                    }
                    else {
#ifdef STEPDEBUG
                        printf("diff is 0\n");
#endif
                    }
                }
                break;
            case 2:
                for (i = 1; i < size; i++) {
                    tol = MAX(fabs(ckt->CKTrhs[i]), fabs(ckt->CKTpred[i])) *
                        ckt->CKTlteReltol + ckt->CKTlteAbstol;
                    node = node->next;
                    if (node->type != SP_VOLTAGE) continue;
                    diff = ckt->CKTrhs[i] - ckt->CKTpred[i];
#ifdef STEPDEBUG
                    printf("%s: cor=%g, pred=%g ", node->name,
                        ckt->CKTrhs[i], ckt->CKTpred[i]);
#endif
                    if (diff != 0) {
                        //                if (!AlmostEqualUlps(diff, 0, 10)) {
                        tmp = ckt->CKTlteTrtol * tol * 2 / diff;
                        tmp = ckt->CKTdeltaOld[0] * sqrt(fabs(tmp));
                        timetemp = MIN(timetemp, tmp);
#ifdef STEPDEBUG
                        printf("tol = %g, diff = %g, h->%g\n", tol, diff, tmp);
#endif
                    }
                    else {
#ifdef STEPDEBUG
                        printf("diff is 0\n");
#endif
                    }
                }
                break;
                /*        case 2:
                            for(i=1;i<size;i++) {
                                tol = MAX( fabs(ckt->CKTrhs[i]),fabs(ckt->CKTpred[i]))*
                                        ckt->CKTlteReltol+ckt->CKTlteAbstol;
                                node = node->next;
                                if(node->type!= SP_VOLTAGE) continue;
                                diff = ckt->CKTrhs[i]-ckt->CKTpred[i];
                #ifdef STEPDEBUG
                                printf("%s: cor=%g, pred=%g ",node->name,ckt->CKTrhs[i],
                                        ckt->CKTpred[i]);
                #endif
                                if(diff != 0) {
                //                if(!AlmostEqualUlps(diff, 0, 10)) {
                                    tmp = tol * ckt->CKTlteTrtol * (ckt->CKTdeltaOld[0] + ckt->CKTdeltaOld[1])
                                        / (diff * ckt->CKTdelta);
                                    tmp = fabs(tmp);
                                    tmp = exp(log(tmp) / 3);
                                    tmp *= ckt->CKTdelta;
                                    timetemp = MIN(timetemp,tmp);
                #ifdef STEPDEBUG
                                    printf("tol = %g, diff = %g, h->%g\n",tol,diff,tmp);
                #endif
                                } else {
                #ifdef STEPDEBUG
                                    printf("diff is 0\n");
                #endif
                                }
                            }
                            break; */
            default:
                return(E_ORDER);
                break;

            }
            break;

        case GEAR: {
#ifdef STEPDEBUG
            printf("GEAR, Order is %d\n", ckt->CKTorder);
#endif
            double delsum = 0;
            for (i = 0; i <= ckt->CKTorder; i++) {
                delsum += ckt->CKTdeltaOld[i];
            }
            for (i = 1; i < size; i++) {
                node = node->next;
                if (node->type != SP_VOLTAGE) continue;
                tol = MAX(fabs(ckt->CKTrhs[i]), fabs(ckt->CKTpred[i])) *
                    ckt->CKTlteReltol + ckt->CKTlteAbstol;
                diff = (ckt->CKTrhs[i] - ckt->CKTpred[i]);
#ifdef STEPDEBUG
                printf("%s: cor=%g, pred=%g ", node->name, ckt->CKTrhs[i],
                    ckt->CKTpred[i]);
#endif
                if (diff != 0) {
                    tmp = tol * ckt->CKTlteTrtol * delsum / (diff * ckt->CKTdelta);
                    tmp = fabs(tmp);
                    switch (ckt->CKTorder) {
                    case 0:
                        break;
                    case 1:
                        tmp = sqrt(tmp);
                        break;
                    default:
                        tmp = exp(log(tmp) / (ckt->CKTorder + 1));
                        break;
                    }
                    tmp *= ckt->CKTdelta;
                    timetemp = MIN(timetemp, tmp);
#ifdef STEPDEBUG
                    printf("tol = %g, diff = %g, h->%g\n", tol, diff, tmp);
#endif
                }
                else {
#ifdef STEPDEBUG
                    printf("diff is 0\n");
#endif
                }
            }
        }
                 break;

        default:
            return(E_METHOD);

        }
        *timeStep = MIN(2 * *timeStep, timetemp);
        ckt->CKTstat->STATtranTruncTime += SPfrontEnd->IFseconds() - startTime;
        return(OK);
    }
}
