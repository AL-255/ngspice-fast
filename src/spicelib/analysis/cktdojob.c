/**********
Copyright 1990 Regents of the University of California.  All rights reserved.
Author: 1985 Thomas L. Quarles
Modified: 2000 AlansFixes
**********/

#include "ngspice/ngspice.h"
#include "ngspice/smpdefs.h"
#include "ngspice/cktdefs.h"
#include "ngspice/devdefs.h"
#include "ngspice/sperror.h"
#include "ngspice/trandefs.h"
#include "ngspice/cpextern.h"
#include "ngspice/fteext.h"
#include "ngspice/ftedefs.h"

#include "analysis.h"

#ifdef XSPICE
/* gtri - add - wbk - 11/26/90 - add include for MIF and EVT global data */
#include "ngspice/mif.h"
#include "ngspice/evt.h"
#include "ngspice/evtproto.h"
/* gtri - end - wbk - 11/26/90 */
/* gtri - add - 12/12/90 - wbk - include ipc stuff */
#include "ngspice/ipctiein.h"
/* gtri - end - 12/12/90 */
#endif

extern SPICEanalysis* analInfo[];

int
CKTdoJob(CKTcircuit* ckt, int reset, TSKtask* task)
{
    JOB* job;
    double	startTime;
    int		error, i, error2;

    int         ANALmaxnum = spice_num_analysis();

#ifdef WANT_SENSE2
    int		senflag;
    static int	sens_num = -1;

    /* Sensitivity is special */
    if (sens_num < 0) {
        for (i = 0; i < ANALmaxnum; i++)
            if (!strcmp("SENS2", analInfo[i]->if_analysis.name))
                break;
        sens_num = i;
    }
#endif

#if NGSPICE_OPT_GENERAL
    const int skip_job_time = (ckt->CKTfromStash || ckt->CKTprobeOnlyMode);
    startTime = skip_job_time ? 0.0 : SPfrontEnd->IFseconds();
#else
    startTime = SPfrontEnd->IFseconds();
#endif

    ckt->CKTtemp = task->TSKtemp;
    ckt->CKTnomTemp = task->TSKnomTemp;
    ckt->CKTmaxOrder = task->TSKmaxOrder;
    ckt->CKTintegrateMethod = task->TSKintegrateMethod;
    ckt->CKTindverbosity = task->TSKindverbosity;
    ckt->CKTxmu = task->TSKxmu;
    ckt->CKTbypass = task->TSKbypass;
    ckt->CKTdcMaxIter = task->TSKdcMaxIter;
    ckt->CKTdcTrcvMaxIter = task->TSKdcTrcvMaxIter;
    ckt->CKTtranMaxIter = task->TSKtranMaxIter;
    ckt->CKTnumSrcSteps = task->TSKnumSrcSteps;
    ckt->CKTnumGminSteps = task->TSKnumGminSteps;
    ckt->CKTgminFactor = task->TSKgminFactor;
    ckt->CKTminBreak = task->TSKminBreak;
    ckt->CKTabstol = task->TSKabstol;
    ckt->CKTpivotAbsTol = task->TSKpivotAbsTol;
    ckt->CKTpivotRelTol = task->TSKpivotRelTol;
    ckt->CKTreltol = task->TSKreltol;
    ckt->CKTchgtol = task->TSKchgtol;
    ckt->CKTvoltTol = task->TSKvoltTol;
    ckt->CKTgmin = task->TSKgmin;
    ckt->CKTgshunt = task->TSKgshunt;
    ckt->CKTcshunt = task->TSKcshunt;
    ckt->CKTdelmin = task->TSKdelmin;
    ckt->CKTtrtol = task->TSKtrtol;
#ifdef XSPICE
    /* Lower value of trtol to give smaller stepsize and more accuracy,
       but only if there are 'A' devices in the circuit,
       may be overridden by 'set xtrtol=newval' */
#if NGSPICE_OPT_GENERAL && NGSPICE_OPT_EXP_FAST
    if (ckt->CKTadevFlag && (ckt->CKTtrtol > 1) && !task->TSKexpFast) {
#else
    if (ckt->CKTadevFlag && (ckt->CKTtrtol > 1)) {
#endif
        int newtol;
        if (cp_getvar("xtrtol", CP_NUM, &newtol, 0)) {
            printf("Override trtol to %d for xspice 'A' devices\n", newtol);
            ckt->CKTtrtol = newtol;
        }
        else {
            printf("Reducing trtol to 1 for xspice 'A' devices\n");
            ckt->CKTtrtol = 1;
        }
    }
#endif
    ckt->CKTdefaultMosM = task->TSKdefaultMosM;
    ckt->CKTdefaultMosL = task->TSKdefaultMosL;
    ckt->CKTdefaultMosW = task->TSKdefaultMosW;
    ckt->CKTdefaultMosAD = task->TSKdefaultMosAD;
    ckt->CKTdefaultMosAS = task->TSKdefaultMosAS;
    ckt->CKTfixLimit = task->TSKfixLimit;
    ckt->CKTnoOpIter = task->TSKnoOpIter;
    ckt->CKTtryToCompact = task->TSKtryToCompact;
    ckt->CKTbadMos3 = task->TSKbadMos3;
    ckt->CKTkeepOpInfo = task->TSKkeepOpInfo;
    ckt->CKTcopyNodesets = task->TSKcopyNodesets;
    ckt->CKTnodeDamping = task->TSKnodeDamping;
    ckt->CKTabsDv = task->TSKabsDv;
    ckt->CKTrelDv = task->TSKrelDv;
    ckt->CKTtroubleNode = 0;
    ckt->CKTtroubleElt = NULL;
    ckt->CKTnoopac = task->TSKnoopac && ckt->CKTisLinear;
    ckt->CKTepsmin = task->TSKepsmin;

#ifdef KLU
    ckt->CKTkluMODE = task->TSKkluMODE;
    ckt->CKTkluMemGrowFactor = task->TSKkluMemGrowFactor ;
#endif

    ckt->CKTlteReltol = task->TSKlteReltol;
    ckt->CKTlteAbstol = task->TSKlteAbstol;
    ckt->CKTlteTrtol = task->TSKlteTrtol;
    ckt->CKTnewtrunc = task->TSKnewtrunc;
#if NGSPICE_OPT_GENERAL
    ckt->CKTexpFast = task->TSKexpFast;
#endif

#if NGSPICE_OPT_GENERAL
    if (!ckt->CKTfromStash)
#endif
    {
        fprintf(stdout, "Doing analysis at TEMP = %f and TNOM = %f\n\n",
            ckt->CKTtemp - CONSTCtoK, ckt->CKTnomTemp - CONSTCtoK);
    }

    if (ckt->CKTnewtrunc)
        fprintf(stdout, "Note: Voltage based truncation error correction selected\n");

#if NGSPICE_OPT_GENERAL
    int need_temp = (!ckt->CKTlastTempValid ||
                     ckt->CKTtemp != ckt->CKTlastTempDone ||
                     ckt->CKTnomTemp != ckt->CKTlastNomTempDone ||
                     ckt->CKTtempDirty);
    if (need_temp) {
        ckt->CKTdcOpValid = 0;
        ckt->CKTdcOpSmsigValid = 0;
        if (ft_curckt && (ft_curckt->devtlist || ft_curckt->modtlist))
            inp_evaluate_temper(ft_curckt);
    }
#else
    /* call altermod and alter on device and model parameters assembled in
       devtlist and modtlist (if using temper) because we have a new temperature */
    inp_evaluate_temper(ft_curckt);
#endif

    error = 0;

    if (reset) {
#if NGSPICE_OPT_GENERAL
        ckt->CKTjobEpoch++;
        if (ckt->CKTjobEpoch == 0)
            ckt->CKTjobEpoch = 1;
#endif

        ckt->CKTdelta = 0.0;
        ckt->CKTtime = 0.0;
        ckt->CKTcurrentAnalysis = 0;

#ifdef WANT_SENSE2
        senflag = 0;
        if (sens_num < ANALmaxnum)
            for (job = task->jobs; !error && job; job = job->JOBnextJob) {
                if (job->JOBtype == sens_num) {
                    senflag = 1;
                    ckt->CKTcurJob = job;
                    ckt->CKTsenInfo = (SENstruct*)job;
                    error = analInfo[sens_num]->an_func(ckt, reset);
                }
            }

        if (ckt->CKTsenInfo && (!senflag || error))
            FREE(ckt->CKTsenInfo);
#endif

        /* make sure this is either up do date or NULL */
        ckt->CKTcurJob = NULL;

#if NGSPICE_OPT_GENERAL
        int can_reuse_setup = 0;
        if (!error && ckt->CKTisSetup && !ckt->CKTtopologyDirty &&
            !ckt->CKTsenInfo && ckt->CKTmatrix != NULL &&
#ifdef KLU
            (int)ckt->CKTkluMODE == ckt->CKTsetupKluMode &&
#endif
#ifdef XSPICE
            (!ckt->evt || ckt->evt->counts.num_insts == 0) &&
#endif
            ckt->CKTmaxOrder == ckt->CKTsetupMaxOrder &&
            ckt->CKTgshunt == ckt->CKTsetupRshunt &&
            ckt->CKTcshunt == ckt->CKTsetupCshunt)
        {
            int has_ns_ic = 0;
            if (ckt->CKThasNodeIcNs == 0) {
                for (CKTnode *nd = ckt->CKTnodes; nd; nd = nd->next) {
                    if (nd->icGiven || nd->nsGiven) {
                        has_ns_ic = 1;
                        break;
                    }
                }
                ckt->CKThasNodeIcNs = has_ns_ic ? 2 : 1;
            } else {
                has_ns_ic = (ckt->CKThasNodeIcNs == 2) ? 1 : 0;
            }
            if (!has_ns_ic)
                can_reuse_setup = 1;
        }

        if (can_reuse_setup) {
#ifdef KLU
            if (ckt->CKTmatrix->CKTkluMODE && ckt->CKTmatrix->SMPkluMatrix) {
                KLUmatrix *km = ckt->CKTmatrix->SMPkluMatrix;
                if (km->KLUmatrixIsComplex != KLUmatrixReal) {
                    if (ckt->CKTactiveDevsValid) {
                        int na = ckt->CKTnumActiveDevs;
                        const short * restrict ad = ckt->CKTactiveDevs;
                        for (int ai = 0; ai < na; ai++) {
                            int di = ad[ai];
                            if (DEVices[di]->DEVbindCSCComplexToReal)
                                DEVices[di]->DEVbindCSCComplexToReal(ckt->CKThead[di], ckt);
                        }
                    } else {
                        for (int di = 0; di < DEVmaxnum; di++) {
                            if (DEVices[di] && DEVices[di]->DEVbindCSCComplexToReal && ckt->CKThead[di])
                                DEVices[di]->DEVbindCSCComplexToReal(ckt->CKThead[di], ckt);
                        }
                    }
                    km->KLUmatrixIsComplex = KLUmatrixReal;
                }
            }
#endif
            ckt->CKTkluLuValid = 0;
            ckt->CKTkluChordCount = 0;
            ckt->CKTkluLastStepSmooth = 0;
            ckt->CKTmrSubActive = 0;
            ckt->CKTmrSubLuValid = 0;
            ckt->CKTniState = NIDIDPREORDER | NIPZSHOULDREORDER;
#ifdef KLU
            if (!(ckt->CKTkluMODE && ckt->CKTmatrix->SMPkluMatrix &&
                  ckt->CKTmatrix->SMPkluMatrix->KLUmatrixNumeric != NULL))
                ckt->CKTniState |= NISHOULDREORDER;
            if (!(ckt->CKTkluMODE && ckt->CKTmatrix->SMPkluMatrix &&
                  ckt->CKTmatrix->SMPkluMatrix->KLUmatrixNumericComplex != NULL))
                ckt->CKTniState |= NIACSHOULDREORDER;
#else
            ckt->CKTniState |= NISHOULDREORDER | NIACSHOULDREORDER;
#endif
            if (need_temp) {
                error = CKTtemp(ckt);
            } else if (ckt->CKTvsrcTempDirty) {
                static int s_vi_init = 0, s_v_code = -1, s_i_code = -1;
                if (!s_vi_init) {
                    s_v_code = CKTtypelook("Vsource");
                    s_i_code = CKTtypelook("Isource");
                    s_vi_init = 1;
                }
                if (s_v_code >= 0 && DEVices[s_v_code] && DEVices[s_v_code]->DEVtemperature && ckt->CKThead[s_v_code])
                    error = DEVices[s_v_code]->DEVtemperature(ckt->CKThead[s_v_code], ckt);
                if (!error && s_i_code >= 0 && DEVices[s_i_code] && DEVices[s_i_code]->DEVtemperature && ckt->CKThead[s_i_code])
                    error = DEVices[s_i_code]->DEVtemperature(ckt->CKThead[s_i_code], ckt);
                ckt->CKTvsrcTempDirty = 0;
            }
        } else
#endif
        {
            /* normal reset */
            if (!error)
                error = CKTunsetup(ckt);

            if (!error)
                error = CKTsetup(ckt);

            if (!error)
                error = CKTtemp(ckt);
        }

        if (error) {
            return error;
        }
    }

    error2 = OK;

    /* Analysis order is important */
    for (i = 0; i < ANALmaxnum; i++) {

#ifdef WANT_SENSE2
        if (i == sens_num)
            continue;
#endif

        for (job = task->jobs; job; job = job->JOBnextJob) {
            if (job->JOBtype == i) {
                ckt->CKTcurJob = job;
                error = OK;
                if (analInfo[i]->an_init)
                    error = analInfo[i]->an_init(ckt, job);
                if (!error && analInfo[i]->do_ic)
                    error = CKTic(ckt);
                if (!error) {
#ifdef XSPICE
                    if (reset
#if NGSPICE_OPT_GENERAL
                        && ckt->evt && ckt->evt->counts.num_insts != 0
#endif
                       ) {
                        /* gtri - begin - 6/10/91 - wbk - Setup event-driven data */
                        error = EVTsetup(ckt);
                        if (error) {
#if NGSPICE_OPT_GENERAL
                            if (!skip_job_time)
#endif
                                ckt->CKTstat->STATtotAnalTime +=
                                    SPfrontEnd->IFseconds() - startTime;
                            return(error);
                        }
                        /* gtri - end - 6/10/91 - wbk - Setup event-driven data */
                    }
#endif
                    error = analInfo[i]->an_func(ckt, reset);
                    /* txl, cpl addition */
                    if (error == 1111) break;
                }
                if (error)
                    error2 = error;
            }
        }
    }

#if NGSPICE_OPT_GENERAL
    if (!skip_job_time)
#endif
        ckt->CKTstat->STATtotAnalTime += SPfrontEnd->IFseconds() - startTime;

#ifdef WANT_SENSE2
    if (ckt->CKTsenInfo)
        SENdestroy(ckt->CKTsenInfo);
#endif

    return(error2);
}

