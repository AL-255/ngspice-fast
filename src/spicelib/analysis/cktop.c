/**********
Copyright 1990 Regents of the University of California.  All rights reserved.
Author: 1985 Thomas L. Quarles
Modified: 2000  AlansFixes
Modified: 2005 Paolo Nenzi - Restructured
**********/

#include "ngspice/ngspice.h"
#include "ngspice/smpdefs.h"
#include "ngspice/cktdefs.h"
#include "ngspice/devdefs.h"
#include "ngspice/sperror.h"
#if NGSPICE_OPT_GENERAL
#include "vsrc/vsrcdefs.h"
#endif
#include "ngspice/cpextern.h"
#include "ngspice/fteext.h"

#ifdef XSPICE
#include "ngspice/enh.h"
#endif

static int dynamic_gmin(CKTcircuit *, long int, long int, int);
static int spice3_gmin(CKTcircuit *, long int, long int, int);
static int new_gmin(CKTcircuit*, long int, long int, int);
static int gillespie_src(CKTcircuit *, long int, long int, int);
static int spice3_src(CKTcircuit *, long int, long int, int);


int
CKTop (CKTcircuit *ckt, long int firstmode, long int continuemode,
       int iterlim)
{
    int converged;

#ifdef HAS_PROGREP
    /* If this is called from dc simulation, don't set "op" */
    if (ckt->CKTcurJob->JOBtype != 2 && (!ckt->CKTnoOpIter || ckt->CKTnumGminSteps >= 1 || ckt->CKTnumSrcSteps >= 1))
        SetAnalyse("op", 0);
#endif

#if NGSPICE_OPT_PVT_VM && NGSPICE_OPT_GENERAL
    if (ckt->CKThasWarmDcOp && !ckt->CKTnoOpIter &&
        (firstmode & MODEDCOP) && !(firstmode & MODEUIC) &&
        !ckt->CKThadNodeset && !ckt->CKTsenInfo && ckt->CKTmatrix)
    {
        int mat_sz = SMPmatSize(ckt->CKTmatrix);
        int has_ic = 0;
        if (ckt->CKThasNodeIcNs == 0) {
            for (CKTnode *nd = ckt->CKTnodes; nd; nd = nd->next) {
                if (nd->icGiven || nd->nsGiven) {
                    has_ic = 1;
                    break;
                }
            }
            ckt->CKThasNodeIcNs = has_ic ? 2 : 1;
        } else {
            has_ic = (ckt->CKThasNodeIcNs == 2) ? 1 : 0;
        }
        if (!has_ic && ckt->CKTwarmDcOpRhs && ckt->CKTwarmDcOpRhsLen >= mat_sz + 1 &&
            (ckt->CKTnumStates <= 0 ||
             (ckt->CKTwarmDcOpState0 && ckt->CKTwarmDcOpStateLen >= ckt->CKTnumStates)))
        {
            memcpy(ckt->CKTrhsOld, ckt->CKTwarmDcOpRhs, (size_t)(mat_sz + 1) * sizeof(double));
            if (ckt->CKTnumStates > 0 && ckt->CKTstate0) {
                memcpy(ckt->CKTstate0, ckt->CKTwarmDcOpState0,
                       (size_t)ckt->CKTnumStates * sizeof(double));
            }
            if (ckt->CKTwarmVdd > 0.4) {
                static int s_v_code = -2;
                if (s_v_code == -2)
                    s_v_code = CKTtypelook("Vsource");
                double cur_vdd = 0.0;
                if (s_v_code >= 0 && ckt->CKThead[s_v_code]) {
                    for (VSRCmodel *vm = (VSRCmodel *)ckt->CKThead[s_v_code]; vm; vm = VSRCnextModel(vm)) {
                        for (VSRCinstance *vi = VSRCinstances(vm); vi; vi = VSRCnextInstance(vi)) {
                            if (vi->VSRCdcGiven && vi->VSRCnegNode == 0 && vi->VSRCposNode > 0 &&
                                vi->VSRCdcValue > cur_vdd)
                                cur_vdd = vi->VSRCdcValue;
                        }
                    }
                }
                if (cur_vdd > 0.4 && fabs(cur_vdd - ckt->CKTwarmVdd) > 1.0e-3 * ckt->CKTwarmVdd) {
                    double vscale = cur_vdd / ckt->CKTwarmVdd;
                    if (vscale >= 0.70 && vscale <= 1.45) {
                        if (ckt->CKTltiIsVolt && ckt->CKTltiMetaN == mat_sz) {
                            const unsigned char *iv = ckt->CKTltiIsVolt;
                            for (int k = 1; k <= mat_sz; k++) {
                                if (iv[k - 1])
                                    ckt->CKTrhsOld[k] *= vscale;
                            }
                        } else {
                            for (CKTnode *nd = ckt->CKTnodes; nd; nd = nd->next) {
                                if (nd->type == SP_VOLTAGE && nd->number >= 1 && nd->number <= mat_sz)
                                    ckt->CKTrhsOld[nd->number] *= vscale;
                            }
                        }
                        ckt->CKTjobEpoch++;
                        if (ckt->CKTjobEpoch == 0)
                            ckt->CKTjobEpoch = 1;
                    }
                }
            }
            double saved_reltol = ckt->CKTreltol;
            double saved_vntol  = ckt->CKTvoltTol;
            double saved_abstol = ckt->CKTabstol;
            double wmult = ckt->CKTexpFast ? 1.60 : 0.55;
            ckt->CKTreltol  = saved_reltol * wmult;
            ckt->CKTvoltTol = saved_vntol  * wmult;
            ckt->CKTabstol  = saved_abstol * wmult;
            ckt->CKTmode = continuemode;
            converged = NIiter(ckt, 28);
            ckt->CKTreltol  = saved_reltol;
            ckt->CKTvoltTol = saved_vntol;
            ckt->CKTabstol  = saved_abstol;
            if (converged == 0)
                return 0;
            /* Fall back cleanly to cold MODEINITJCT */
            ckt->CKTjobEpoch++;
            if (ckt->CKTjobEpoch == 0)
                ckt->CKTjobEpoch = 1;
            memset(ckt->CKTrhsOld, 0, (size_t)(mat_sz + 1) * sizeof(double));
            if (ckt->CKTnumStates > 0 && ckt->CKTstate0)
                memset(ckt->CKTstate0, 0, (size_t)ckt->CKTnumStates * sizeof(double));
        }
    }
#endif

    ckt->CKTmode = firstmode;

    if (!ckt->CKTnoOpIter) {
#ifdef XSPICE
        /* gtri - wbk - add convergence problem reporting flags */
        ckt->enh->conv_debug.last_NIiter_call =
            (ckt->CKTnumGminSteps <= 0) && (ckt->CKTnumSrcSteps <= 0);
#endif
#if NGSPICE_OPT_PVT_VM && NGSPICE_OPT_GENERAL
        int cold_op_lim = iterlim;
        int cold_cap = (NGSPICE_OPT_EXP_FAST && ckt->CKTexpFast) ? 18 : 24;
        int use_exact_cap = 0;
        if ((ckt->CKTprobeOnlyMode || ckt->CKTfromStash || (NGSPICE_OPT_EXP_FAST && ckt->CKTexpFast)) &&
            (firstmode & MODEDCOP) && !(firstmode & MODEUIC) &&
            ckt->CKTnumGminSteps >= 1 && !ckt->CKTsenInfo &&
            ckt->CKTmaxEqNum > 1 && ckt->CKTmaxEqNum <= 950 && cold_op_lim > cold_cap)
        {
            cold_op_lim = cold_cap;
            use_exact_cap = 1;
        }
        converged = NIiter(ckt, use_exact_cap ? -cold_op_lim : cold_op_lim);
#else
        converged = NIiter (ckt, iterlim);
#endif
        if (converged == 0)
            return converged;   /* successfull */
    } else {
        converged = 1;          /* the 'go directly to gmin stepping' option */
    }


    /* no convergence on the first try, so we do something else */
    /* first, check if we should try gmin stepping */

    if (ckt->CKTnumGminSteps >= 1) {
        if (ckt->CKTnumGminSteps == 1) {
            /* only the old gmin */
            if (cp_getvar("dyngmin", CP_BOOL, NULL, 0)) {
                converged = dynamic_gmin(ckt, firstmode, continuemode, iterlim);
            }
            /* first the old gmin, then the new gmin */
            else {
                converged = dynamic_gmin(ckt, firstmode, continuemode, iterlim);
                if(converged != 0) {
                    converged = new_gmin(ckt, firstmode, continuemode, iterlim);
                }

            }
        }
        else {
            converged = spice3_gmin(ckt, firstmode, continuemode, iterlim);
        }
        if (converged == 0) /* If gmin-stepping worked... move out */
            return converged;
    }

    /* ... otherwise try stepping sources ...
     * now, we'll try source stepping - we scale the sources
     * to 0, converge, then start stepping them up until they
     * are at their normal values
     */

    if (ckt->CKTnumSrcSteps >= 1) {
        if (ckt->CKTnumSrcSteps == 1)
            converged = gillespie_src(ckt, firstmode, continuemode, iterlim);
        else
            converged = spice3_src(ckt, firstmode, continuemode, iterlim);
        if (converged == 0) /* If gmin-stepping worked... move out */
            return converged;
    }

    /* If command 'optran' is not given, the function
       returns immediately with the previous 'converged' */
    int prevconverged = converged;
    converged = OPtran(ckt, converged);
    if (converged == 106)
        fprintf(cp_err, "Error: Transient op failed, timestep too small\n\n");
    else if (converged != 0 && converged != prevconverged)
        fprintf(cp_err, "Error: Transient op failed, cause unrecorded\n\n");
    else if (converged == 0)
            return converged;

#ifdef XSPICE
    /* gtri - wbk - add convergence problem reporting flags */
    ckt->enh->conv_debug.last_NIiter_call = MIF_FALSE;
#endif

    fprintf(cp_err, "\nError: The operating point could not be simulated successfully.\n");
    if (ft_stricterror)
        controlled_exit(1);
    fprintf(cp_err, "    Any of the following steps may fail.!\n\n");

    return converged;
}


/* CKTconvTest(ckt)
 *    this is a driver program to iterate through all the various
 *    convTest functions provided for the circuit elements in the
 *    given circuit
 */

int
CKTconvTest (CKTcircuit *ckt)
{
    int i;

#if NGSPICE_OPT_GENERAL
    if (ckt->CKTactiveDevsValid) {
        int na = ckt->CKTnumActiveDevs;
        const short * restrict ad = ckt->CKTactiveDevs;
        for (int ai = 0; ai < na; ai++) {
            i = ad[ai];
            if (DEVices[i]->DEVconvTest) {
                int error = DEVices[i]->DEVconvTest(ckt->CKThead[i], ckt);
                if (error)
                    return error;
                if (ckt->CKTnoncon)
                    return OK;
            }
        }
        return OK;
    }
#endif
    for (i = 0; i < DEVmaxnum; i++) {

        if (DEVices[i] && DEVices[i]->DEVconvTest && ckt->CKThead[i]) {
            int error = DEVices[i]->DEVconvTest (ckt->CKThead[i], ckt);
            if (error)
                return error;
        }

        if (ckt->CKTnoncon) {
            /* printf("convTest: device %s failed\n",
             * DEVices[i]->DEVpublic.name); */
            return OK;
        }
    }

    return OK;
}


/* Dynamic gmin stepping
 * Algorithm by Alan Gillespie
 * Modified 2005 - Paolo Nenzi (extracted from CKTop.c code)
 *
 * return value:
 * 0 -> method converged
 * 1 -> method failed
 *
 * Note that no path out of this code allows ckt->CKTdiagGmin to be
 * anything but CKTgshunt.
 */

static int
dynamic_gmin (CKTcircuit *ckt, long int firstmode,
              long int continuemode, int iterlim)
{
    double OldGmin, gtarget, factor;
    int converged;

    int NumNodes, iters, i;
    double *OldRhsOld, *OldCKTstate0;
    CKTnode *n;

    ckt->CKTmode = firstmode;
    SPfrontEnd->IFerrorf (ERR_INFO, "Starting dynamic gmin stepping");

    NumNodes = 0;
    for (n = ckt->CKTnodes; n; n = n->next)
        NumNodes++;

    OldRhsOld = TMALLOC(double, NumNodes + 1);
    OldCKTstate0 = TMALLOC(double, ckt->CKTnumStates + 1);

    for (n = ckt->CKTnodes; n; n = n->next)
        ckt->CKTrhsOld [n->number] = 0;

    for (i = 0; i < ckt->CKTnumStates; i++)
        ckt->CKTstate0 [i] = 0;

    factor = ckt->CKTgminFactor;
#if NGSPICE_OPT_GENERAL
    int fast_tiny_cmos = ((ckt->CKTprobeOnlyMode || ckt->CKTfromStash || ckt->CKTexpFast) &&
                          ckt->CKTmaxEqNum > 1 && ckt->CKTmaxEqNum <= 950 && !ckt->CKTsenInfo);
    int on_first_gmin_step = 1;
    int exact_at_gshunt = 0;
    OldGmin = fast_tiny_cmos ? 1e-3 : 1e-2;
#else
    OldGmin = 1e-2;
#endif
    ckt->CKTdiagGmin = OldGmin / factor;
    gtarget = MAX (ckt->CKTgmin, ckt->CKTgshunt);

    for (;;) {
        if (ft_ngdebug)
            fprintf (stderr, "Trying gmin = %12.4E ", ckt->CKTdiagGmin);

        ckt->CKTnoncon = 1;
        iters = ckt->CKTstat->STATnumIter;
#if NGSPICE_OPT_GENERAL
        if (fast_tiny_cmos && ckt->CKTdiagGmin > 1.05 * gtarget)
        {
            double sr = ckt->CKTreltol, sv = ckt->CKTvoltTol, sa = ckt->CKTabstol;
            double rmult = ckt->CKTexpFast ? 14.0 : 10.0;
            double amult = ckt->CKTexpFast ? 35.0 : 25.0;
            ckt->CKTreltol  = sr * rmult;
            ckt->CKTvoltTol = sv * rmult;
            ckt->CKTabstol  = sa * amult;
            int max_sc = 28;
            int step_cap = (ckt->CKTdcTrcvMaxIter > max_sc && ckt->CKTmode == continuemode)
                           ? -max_sc : ckt->CKTdcTrcvMaxIter;
            converged = NIiter(ckt, step_cap);
            ckt->CKTreltol  = sr;
            ckt->CKTvoltTol = sv;
            ckt->CKTabstol  = sa;
        } else
#endif
        converged = NIiter (ckt, ckt->CKTdcTrcvMaxIter);
        iters = ckt->CKTstat->STATnumIter - iters;

        if (converged == 0) {
#if NGSPICE_OPT_GENERAL
            on_first_gmin_step = 0;
#endif
            ckt->CKTmode = continuemode;
            if (ft_ngdebug)
                SPfrontEnd->IFerrorf (ERR_INFO, "One successful gmin step");

            if (ckt->CKTdiagGmin <= gtarget) {
#if NGSPICE_OPT_GENERAL
                if (ckt->CKTdiagGmin == ckt->CKTgshunt)
                    exact_at_gshunt = 1;
#endif
                break;          /* successfull */
            }

            for (i = 0, n = ckt->CKTnodes; n; n = n->next)
                OldRhsOld[i++] = ckt->CKTrhsOld[n->number];

            memcpy(OldCKTstate0, ckt->CKTstate0,
                   (size_t) ckt->CKTnumStates * sizeof(double));

#if NGSPICE_OPT_GENERAL
            if (fast_tiny_cmos) {
                if (iters <= 8) {
                    factor *= factor;
                    if (factor > 100.0)
                        factor = 100.0;
                } else if (iters <= 12) {
                    factor *= sqrt(factor);
                    if (factor > ckt->CKTgminFactor)
                        factor = ckt->CKTgminFactor;
                }
            } else
#endif
            if (iters <= (ckt->CKTdcTrcvMaxIter / 4)) {
                factor *= sqrt (factor);
                if (factor > ckt->CKTgminFactor)
                    factor = ckt->CKTgminFactor;
            }

            if (iters > (3 * ckt->CKTdcTrcvMaxIter / 4))
                factor = MAX(sqrt (factor), 1.00005);

            OldGmin = ckt->CKTdiagGmin;

#if NGSPICE_OPT_GENERAL
            double snap_mult = fast_tiny_cmos ? 5.0 : 1.0;
            if (ckt->CKTdiagGmin < snap_mult * factor * gtarget) {
#else
            if (ckt->CKTdiagGmin < factor * gtarget) {
#endif
                factor = ckt->CKTdiagGmin / gtarget;
                ckt->CKTdiagGmin = gtarget;
            } else {
                ckt->CKTdiagGmin /= factor;
            }
        } else {
#if NGSPICE_OPT_GENERAL
            if (fast_tiny_cmos && on_first_gmin_step && OldGmin < 1e-2) {
                on_first_gmin_step = 0;
                OldGmin = 1e-2;
                factor = ckt->CKTgminFactor;
                ckt->CKTdiagGmin = OldGmin / factor;
                for (n = ckt->CKTnodes; n; n = n->next)
                    ckt->CKTrhsOld[n->number] = 0;
                memset(ckt->CKTstate0, 0, (size_t)ckt->CKTnumStates * sizeof(double));
                continue;
            }
#endif
            if (factor < 1.00005) {
                if (ft_ngdebug)
                    SPfrontEnd->IFerrorf (ERR_WARNING, "Last gmin step failed");
                break;          /* failed */
            }
            if (ft_ngdebug)
                SPfrontEnd->IFerrorf (ERR_WARNING, "Further gmin increment");
            factor = sqrt (sqrt (factor));
            ckt->CKTdiagGmin = OldGmin / factor;

            for (i = 0, n = ckt->CKTnodes; n; n = n->next)
                ckt->CKTrhsOld[n->number] = OldRhsOld[i++];

            memcpy(ckt->CKTstate0, OldCKTstate0,
                   (size_t) ckt->CKTnumStates * sizeof(double));
        }
    }

    ckt->CKTdiagGmin = ckt->CKTgshunt;
    FREE (OldRhsOld);
    FREE (OldCKTstate0);

#ifdef XSPICE
    /* gtri - wbk - add convergence problem reporting flags */
    ckt->enh->conv_debug.last_NIiter_call = (ckt->CKTnumSrcSteps <= 0);
#endif

#if NGSPICE_OPT_GENERAL
    if (exact_at_gshunt)
        converged = 0;
    else
#endif
    converged = NIiter (ckt, iterlim);

    if (converged != 0) {
        SPfrontEnd->IFerrorf (ERR_WARNING, "Dynamic gmin stepping failed");
    } else {
        SPfrontEnd->IFerrorf (ERR_INFO, "Dynamic gmin stepping completed");
#ifdef XSPICE
        /* gtri - wbk - add convergence problem reporting flags */
        ckt->enh->conv_debug.last_NIiter_call = MIF_FALSE;
#endif
    }

    return converged;
}


/* Spice3 gmin stepping
 * Modified 2000 - Alan Gillespie (added gshunt)
 * Modified 2005 - Paolo Nenzi (extracted from CKTop.c code)
 *
 * return value:
 * 0 -> method converged
 * 1 -> method failed
 *
 * Note that no path out of this code allows ckt->CKTdiagGmin to be
 * anything but CKTgshunt.
 */

static int
spice3_gmin (CKTcircuit *ckt, long int firstmode,
             long int continuemode, int iterlim)
{
    int converged, i;

    ckt->CKTmode = firstmode;
    SPfrontEnd->IFerrorf (ERR_INFO, "Starting spice3 gmin stepping");

    ckt->CKTdiagGmin =
        (ckt->CKTgshunt == 0) ? ckt->CKTgmin :  ckt->CKTgshunt;

    for (i = 0; i < ckt->CKTnumGminSteps; i++)
        ckt->CKTdiagGmin *= ckt->CKTgminFactor;

    for (i = 0; i <= ckt->CKTnumGminSteps; i++) {
        if (ft_ngdebug)
            fprintf (stderr, "Trying gmin = %12.4E ", ckt->CKTdiagGmin);

        ckt->CKTnoncon = 1;
        converged = NIiter (ckt, ckt->CKTdcTrcvMaxIter);

        if (converged != 0) {
            ckt->CKTdiagGmin = ckt->CKTgshunt;
            if (ft_ngdebug)
                SPfrontEnd->IFerrorf (ERR_WARNING, "gmin step failed");
            break;
        }

        ckt->CKTdiagGmin /= ckt->CKTgminFactor;
        ckt->CKTmode = continuemode;
        if (ft_ngdebug)
            SPfrontEnd->IFerrorf (ERR_INFO, "One successful gmin step");
    }

    ckt->CKTdiagGmin = ckt->CKTgshunt;

#ifdef XSPICE
    /* gtri - wbk - add convergence problem reporting flags */
    ckt->enh->conv_debug.last_NIiter_call = (ckt->CKTnumSrcSteps <= 0);
#endif

    converged = NIiter (ckt, iterlim);

    if (converged == 0) {
        SPfrontEnd->IFerrorf (ERR_INFO, "spice3 gmin stepping completed");

#ifdef XSPICE
        /* gtri - wbk - add convergence problem reporting flags */
        ckt->enh->conv_debug.last_NIiter_call = MIF_FALSE;
#endif

    } else {
        SPfrontEnd->IFerrorf (ERR_WARNING, "spice3 gmin stepping failed");
    }

    return converged;
}

/* just step the real gmin found in every device model */
static int
new_gmin(CKTcircuit* ckt, long int firstmode,
    long int continuemode, int iterlim)
{
    double OldGmin, gtarget, factor, startgmin;
    int converged;

    int NumNodes, iters, i;
    double* OldRhsOld, * OldCKTstate0;
    CKTnode* n;

    ckt->CKTmode = firstmode;
    SPfrontEnd->IFerrorf(ERR_INFO, "Starting true gmin stepping");

    NumNodes = 0;
    for (n = ckt->CKTnodes; n; n = n->next)
        NumNodes++;

    OldRhsOld = TMALLOC(double, NumNodes + 1);
    OldCKTstate0 = TMALLOC(double, ckt->CKTnumStates + 1);

    for (n = ckt->CKTnodes; n; n = n->next)
        ckt->CKTrhsOld[n->number] = 0;

    for (i = 0; i < ckt->CKTnumStates; i++)
        ckt->CKTstate0[i] = 0;

    startgmin = ckt->CKTgmin;
    factor = ckt->CKTgminFactor;
#if NGSPICE_OPT_GENERAL
    int fast_tiny_cmos = (ckt->CKTmaxEqNum > 1 && ckt->CKTmaxEqNum <= 256 && !ckt->CKTsenInfo);
    int tried_endgame = 0;
#endif
    OldGmin = 1e-2;
    /*ckt->CKTdiagGmin = */ckt->CKTgmin = OldGmin / factor;
    gtarget = MAX(startgmin, ckt->CKTgshunt);

    for (;;) {
        if (ft_ngdebug)
            fprintf(stderr, "Trying gmin = %12.4E ", ckt->CKTgmin);

        ckt->CKTnoncon = 1;
        iters = ckt->CKTstat->STATnumIter;
        converged = NIiter(ckt, ckt->CKTdcTrcvMaxIter);
        iters = ckt->CKTstat->STATnumIter - iters;

        if (converged == 0) {
            ckt->CKTmode = continuemode;
            if (ft_ngdebug)
                SPfrontEnd->IFerrorf(ERR_INFO, "One successful gmin step");

            if (ckt->CKTgmin <= gtarget)
                break;          /* successfull */

            for (i = 0, n = ckt->CKTnodes; n; n = n->next)
                OldRhsOld[i++] = ckt->CKTrhsOld[n->number];

            memcpy(OldCKTstate0, ckt->CKTstate0,
                (size_t)ckt->CKTnumStates * sizeof(double));

            if (iters <= (ckt->CKTdcTrcvMaxIter / 4)) {
                factor *= sqrt(factor);
                if (factor > ckt->CKTgminFactor)
                    factor = ckt->CKTgminFactor;
            }

            if (iters > (3 * ckt->CKTdcTrcvMaxIter / 4))
                factor = MAX(sqrt(factor), 3);

            OldGmin = ckt->CKTgmin;

            if (ckt->CKTgmin < factor * gtarget) {
                factor = ckt->CKTgmin / gtarget;
                /*ckt->CKTdiagGmin = */ckt->CKTgmin = gtarget;
            }
            else {
                /*ckt->CKTdiagGmin = */ckt->CKTgmin /= factor;
            }
        }
        else {
            if (factor < 1.00005) {
                if (ft_ngdebug)
                    SPfrontEnd->IFerrorf(ERR_WARNING, "Last gmin step failed");
                break;          /* failed */
            }
            if (ft_ngdebug)
                SPfrontEnd->IFerrorf(ERR_WARNING, "Further gmin increment");
            factor = sqrt(sqrt(factor));
            /*ckt->CKTdiagGmin = */ckt->CKTgmin = OldGmin / factor;

            for (i = 0, n = ckt->CKTnodes; n; n = n->next)
                ckt->CKTrhsOld[n->number] = OldRhsOld[i++];

            memcpy(ckt->CKTstate0, OldCKTstate0,
                (size_t)ckt->CKTnumStates * sizeof(double));
        }
    }

    /*ckt->CKTdiagGmin = */ckt->CKTgmin = MAX(startgmin, ckt->CKTgshunt);
    FREE(OldRhsOld);
    FREE(OldCKTstate0);

#ifdef XSPICE
    /* gtri - wbk - add convergence problem reporting flags */
    ckt->enh->conv_debug.last_NIiter_call = (ckt->CKTnumSrcSteps <= 0);
#endif

    converged = NIiter(ckt, iterlim);

    if (converged != 0) {
        SPfrontEnd->IFerrorf(ERR_WARNING, "True gmin stepping failed");
    }
    else {
        SPfrontEnd->IFerrorf(ERR_INFO, "True gmin stepping completed");
#ifdef XSPICE
        /* gtri - wbk - add convergence problem reporting flags */
        ckt->enh->conv_debug.last_NIiter_call = MIF_FALSE;
#endif
    }

    return converged;
}


/* Gillespie's Source stepping
 * Modified 2005 - Paolo Nenzi (extracted from CKTop.c code)
 *
 * return value:
 * 0 -> method converged
 * 1 -> method failed
 *
 * Note that no path out of this code allows ckt->CKTsrcFact to be
 * anything but 1.00000.
 */

static int
gillespie_src (CKTcircuit *ckt, long int firstmode,
               long int continuemode, int iterlim)
{
    int converged, i, iters;
    double ConvFact;
    CKTnode *n;
    double gminstart = ckt->CKTgmin;

    NG_IGNORE(iterlim);

    ckt->CKTmode = firstmode;
    SPfrontEnd->IFerrorf (ERR_INFO, "Starting source stepping");

    ckt->CKTsrcFact = 0;
    ConvFact = 0;

    for (n = ckt->CKTnodes; n; n = n->next)
        ckt->CKTrhsOld[n->number] = 0;

    for (i = 0; i < ckt->CKTnumStates; i++)
        ckt->CKTstate0[i] = 0;

    /*  First, try a straight solution with all sources at zero */
    if (ft_ngdebug)
        fprintf (stderr, "Supplies reduced to %8.4f%% ", ckt->CKTsrcFact * 100);
    converged = NIiter (ckt, ckt->CKTdcTrcvMaxIter);

    /*  If this doesn't work, try gmin stepping as well for the first solution */

    if (converged != 0) {
        if (ft_ngdebug)
            fprintf (stderr, "\n");

        ckt->CKTdiagGmin =
            (ckt->CKTgshunt <= 0) ? ckt->CKTgmin : ckt->CKTgshunt;

        for (i = 0; i < 10; i++)
            ckt->CKTdiagGmin *= 10;

        for (i = 0; i <= 10; i++) {
            if (ft_ngdebug)
                fprintf (stderr, "Trying gmin = %12.4E ", ckt->CKTdiagGmin);

#ifdef XSPICE
            /* gtri - wbk - add convergence problem reporting flags */
            ckt->enh->conv_debug.last_NIiter_call = MIF_TRUE;
#endif

            ckt->CKTnoncon = 1;
            converged = NIiter (ckt, ckt->CKTdcTrcvMaxIter);

            if (converged != 0) {
                ckt->CKTdiagGmin = ckt->CKTgshunt;
                if (ft_ngdebug)
                    SPfrontEnd->IFerrorf (ERR_WARNING, "gmin step failed");
#ifdef XSPICE
                /* gtri - wbk - add convergence problem reporting flags */
                ckt->enh->conv_debug.last_NIiter_call = MIF_FALSE;
#endif
                break;
            }

            ckt->CKTdiagGmin /= 10;
            ckt->CKTmode = continuemode;
            if (ft_ngdebug)
                SPfrontEnd->IFerrorf (ERR_INFO, "One successful gmin step");
        }
        ckt->CKTdiagGmin = ckt->CKTgshunt;
    }

    /*  If we've got convergence, then try stepping up the sources  */

    if (converged == 0) {

        double *OldRhsOld, *OldCKTstate0, raise = 0.001;

        int NumNodes = 0;
        for (n = ckt->CKTnodes; n; n = n->next)
            NumNodes++;

        OldRhsOld = TMALLOC(double, NumNodes + 1);
        OldCKTstate0 = TMALLOC(double, ckt->CKTnumStates + 1);

        for (i = 0, n = ckt->CKTnodes; n; n = n->next)
            OldRhsOld[i++] = ckt->CKTrhsOld[n->number];

        memcpy(OldCKTstate0, ckt->CKTstate0,
               (size_t) ckt->CKTnumStates * sizeof(double));

        if (ft_ngdebug)
            SPfrontEnd->IFerrorf (ERR_INFO, "One successful source step");
        ckt->CKTsrcFact = ConvFact + raise;

        do {
            if (ft_ngdebug)
                fprintf (stderr,
                         "Supplies reduced to %8.4f%% ", ckt->CKTsrcFact * 100);

#ifdef XSPICE
            /* gtri - wbk - add convergence problem reporting flags */
            ckt->enh->conv_debug.last_NIiter_call = MIF_TRUE;
#endif

            iters = ckt->CKTstat->STATnumIter;
            converged = NIiter (ckt, ckt->CKTdcTrcvMaxIter);
            iters = ckt->CKTstat->STATnumIter - iters;

            ckt->CKTmode = continuemode;

            if (converged == 0) {
                ConvFact = ckt->CKTsrcFact;

                for (i = 0, n = ckt->CKTnodes; n; n = n->next)
                    OldRhsOld[i++] = ckt->CKTrhsOld[n->number];

                memcpy(OldCKTstate0, ckt->CKTstate0,
                       (size_t) ckt->CKTnumStates * sizeof(double));
                if (ft_ngdebug)
                    SPfrontEnd->IFerrorf (ERR_INFO, "One successful source step");

                ckt->CKTsrcFact = ConvFact + raise;

                if (iters <= (ckt->CKTdcTrcvMaxIter / 4))
                    raise *= 1.5;

                if (iters > (3 * ckt->CKTdcTrcvMaxIter / 4))
                    raise *= 0.5;

                /* if (raise > 0.01)
                 *     raise = 0.01;
                 */

            }
/*            else if (ckt->CKTgmin < 1e-3){
                ckt->CKTdiagGmin = ckt->CKTgmin *= 10;
                fprintf(stderr,
                    "gmin raised to %8.4e\n", ckt->CKTgmin);
            }*/
            else {

                if (ckt->CKTsrcFact - ConvFact < 1e-8)
                    break;

                raise /= 10;

                if (raise > 0.01)
                    raise = 0.01;

                ckt->CKTsrcFact = ConvFact;

                for (i = 0, n = ckt->CKTnodes; n; n = n->next)
                    ckt->CKTrhsOld[n->number] = OldRhsOld[i++];

                memcpy(ckt->CKTstate0, OldCKTstate0,
                       (size_t) ckt->CKTnumStates * sizeof(double));
            }

            if (ckt->CKTsrcFact > 1)
                ckt->CKTsrcFact = 1;

        } while ((raise >= 1e-7) && (ConvFact < 1));

        ckt->CKTdiagGmin = ckt->CKTgmin = gminstart;
        FREE (OldRhsOld);
        FREE (OldCKTstate0);
    }

    ckt->CKTsrcFact = 1;

    if (ConvFact != 1) {
        ckt->CKTcurrentAnalysis = DOING_TRAN;
        SPfrontEnd->IFerrorf (ERR_WARNING, "source stepping failed");
        return E_ITERLIM;
    } else {
        SPfrontEnd->IFerrorf (ERR_INFO, "Source stepping completed");
        return 0;
    }
}


/* Spice3 Source stepping
 * Modified 2005 - Paolo Nenzi (extracted from CKTop.c code)
 *
 * return value:
 * 0 -> method converged
 * 1 -> method failed
 *
 * Note that no path out of this code allows ckt->CKTsrcFact to be
 * anything but 1.00000.
 */

static int
spice3_src (CKTcircuit *ckt, long int firstmode,
            long int continuemode, int iterlim)
{
    int converged, i;

    NG_IGNORE(iterlim);

    ckt->CKTmode = firstmode;
    SPfrontEnd->IFerrorf (ERR_INFO, "Starting source stepping");

    for (i = 0; i <= ckt->CKTnumSrcSteps; i++) {
        ckt->CKTsrcFact = ((double) i) / ((double) ckt->CKTnumSrcSteps);
#ifdef XSPICE
        /* gtri - wbk - add convergence problem reporting flags */
        ckt->enh->conv_debug.last_NIiter_call = MIF_TRUE;
#endif
        converged = NIiter (ckt, ckt->CKTdcTrcvMaxIter);
        ckt->CKTmode = continuemode;
        if (converged != 0) {
            ckt->CKTsrcFact = 1;
            ckt->CKTcurrentAnalysis = DOING_TRAN;
            SPfrontEnd->IFerrorf (ERR_WARNING, "source stepping failed");
#ifdef XSPICE
            /* gtri - wbk - add convergence problem reporting flags */
            ckt->enh->conv_debug.last_NIiter_call = MIF_FALSE;
#endif
            return converged;
        }
        if (ft_ngdebug)
            SPfrontEnd->IFerrorf (ERR_INFO, "One successful source step");
    }

    if (ft_ngdebug)
        SPfrontEnd->IFerrorf (ERR_INFO, "Source stepping completed");
    ckt->CKTsrcFact = 1;

#ifdef XSPICE
    /* gtri - wbk - add convergence problem reporting flags */
    ckt->enh->conv_debug.last_NIiter_call = MIF_FALSE;
#endif

    return 0;
}
