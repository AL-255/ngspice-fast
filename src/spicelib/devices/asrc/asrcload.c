/**********
Copyright 1990 Regents of the University of California.  All rights reserved.
Author: 1987 Kanwar Jit Singh
**********/

#include "ngspice/ngspice.h"
#include "ngspice/cktdefs.h"
#include "asrcdefs.h"
#include "ngspice/sperror.h"
#include "ngspice/suffix.h"
#include <math.h>


int    asrc_nvals = 0;
double *asrc_vals = NULL;
double *asrc_derivs = NULL;


/* actually load the current voltage value into the
 * sparse matrix previously provided

 * Evaluate the B-source parse tree (example: exp function):
 * ASRCload asrcload.c
 * IFeval ifeval.c
 * PTeval ifeval.c
 * PTexp ptfuncs.c
*/

int
ASRCload(GENmodel *inModel, CKTcircuit *ckt)
{
    ASRCmodel *model = (ASRCmodel*) inModel;
    ASRCinstance *here;
    int i, j;
    double rhs;
    double difference;
    double factor;

    for (; model; model = ASRCnextModel(model)) {
        for (here = ASRCinstances(model); here; here=ASRCnextInstance(here)) {

            difference = (here->ASRCtemp + here->ASRCdtemp) - 300.15; /* FIXME: tnmom instead of 300.15 */
            factor = 1.0
                + here->ASRCtc1 * difference
                + here->ASRCtc2 * difference * difference;

            if (here->ASRCreciproctc == 1)
                factor = 1 / factor;

            if (here->ASRCreciprocm == 1)
                factor = factor / here->ASRCm;
            else
                factor = factor * here->ASRCm;

#ifdef XSPICE_EXP
            value *= ckt->CKTsrcFact;
            value *= cm_analog_ramp_factor();
#else
            if (ckt->CKTmode & MODETRANOP)
                factor *= ckt->CKTsrcFact;
#endif

            /*
             * Get the function and its derivatives evaluated
             */
            i = here->ASRCtree->numVars;
#if NGSPICE_OPT_FAST_DEVICES
            if (here->ASRCisAffine) {
                int nvars = i;
                if (!here->ASRCaffValid ||
                    (here->ASRCaffHasTemp && here->ASRCaffTemp != ckt->CKTtemp) ||
                    here->ASRCaffGmin != ckt->CKTgmin)
                {
                    if (asrc_nvals < nvars) {
                        asrc_nvals = nvars;
                        asrc_vals = TREALLOC(double, asrc_vals, nvars);
                        asrc_derivs = TREALLOC(double, asrc_derivs, nvars);
                    }
                    for (i = 0; i < nvars; i++)
                        asrc_vals[i] = 0.0;
                    if (here->ASRCtree->IFeval(here->ASRCtree, ckt->CKTgmin,
                                               &here->ASRCaffC0, asrc_vals,
                                               nvars > 0 ? here->ASRCaffDerivs : asrc_derivs) != OK)
                    {
                        fprintf(stderr, "    in line %s\n\n", here->gen.GENname);
                        return(E_BADPARM);
                    }
                    int all_fin = isfinite(here->ASRCaffC0);
                    for (i = 0; i < nvars && all_fin; i++)
                        if (!isfinite(here->ASRCaffDerivs[i]))
                            all_fin = 0;
                    if (all_fin) {
                        here->ASRCaffTemp = ckt->CKTtemp;
                        here->ASRCaffGmin = ckt->CKTgmin;
                        here->ASRCaffValid = 1;
                    } else {
                        here->ASRCisAffine = 0;
                    }
                }
                if (here->ASRCisAffine && here->ASRCaffValid) {
                    const double * restrict g = here->ASRCaffDerivs;
                    const int * restrict vars = here->ASRCvars;
                    const double * restrict rhsOld = ckt->CKTrhsOld;
                    double ** restrict ptrs = here->ASRCposPtr;
                    double c0 = here->ASRCaffC0;
                    double val = c0;
                    for (i = 0; i < nvars; i++)
                        val += rhsOld[vars[i]] * g[i];

                    here->ASRCprev_value = val;

                    if (ckt->CKTmode & MODEINITSMSIG) {
                        for (i = 0; i < nvars; i++)
                            here->ASRCacValues[i] = g[i];
                        here->ASRCacValues[nvars] = factor * c0;
                    }

                    j = 0;
                    if (here->ASRCtype == ASRC_VOLTAGE) {
                        *(ptrs[j++]) += 1.0;
                        *(ptrs[j++]) -= 1.0;
                        *(ptrs[j++]) -= 1.0;
                        *(ptrs[j++]) += 1.0;
                        for (i = 0; i < nvars; i++)
                            *(ptrs[j++]) -= g[i] * factor;
                        if (c0 != 0.0)
                            ckt->CKTrhs[here->ASRCbranch] += factor * c0;
                    } else {
                        for (i = 0; i < nvars; i++) {
                            double gf = g[i] * factor;
                            *(ptrs[j++]) += gf;
                            *(ptrs[j++]) -= gf;
                        }
                        if (c0 != 0.0) {
                            double fc0 = factor * c0;
                            ckt->CKTrhs[here->ASRCposNode] -= fc0;
                            ckt->CKTrhs[here->ASRCnegNode] += fc0;
                        }
                    }
                    continue;
                }
            }
#endif
            if (asrc_nvals < i) {
                asrc_nvals = i;
                asrc_vals = TREALLOC(double, asrc_vals, i);
                asrc_derivs = TREALLOC(double, asrc_derivs, i);
            }

            j = 0;

            /*
             * Fill the vector of values from the previous solution
             */
            int nvars_nl = here->ASRCtree->numVars;
            for (i = 0; i < nvars_nl; i++)
                asrc_vals[i] = ckt->CKTrhsOld[here->ASRCvars[i]];

#if NGSPICE_OPT_FAST_DEVICES
            int hit_eval_cache = 0;
            if (nvars_nl <= 8 && here->ASRCevalValid && !here->ASRCevalHasPriv &&
                !(ckt->CKTmode & MODEINITSMSIG) &&
                here->ASRCevalTemp == ckt->CKTtemp &&
                here->ASRCevalTime == ckt->CKTtime &&
                here->ASRCevalGmin == ckt->CKTgmin)
            {
                int ok_c = 1;
                for (i = 0; i < nvars_nl; i++) {
                    if (asrc_vals[i] != here->ASRCevalVals[i]) {
                        ok_c = 0;
                        break;
                    }
                }
                if (ok_c) {
                    for (i = 0; i < nvars_nl; i++)
                        asrc_derivs[i] = here->ASRCevalDerivs[i];
                    rhs = here->ASRCevalRhs;
                    hit_eval_cache = 1;
                }
            }
            if (!hit_eval_cache)
#endif
            {
                if (here->ASRCtree->IFeval(here->ASRCtree, ckt->CKTgmin, &rhs, asrc_vals, asrc_derivs) != OK) {
                    fprintf(stderr, "    in line %s\n\n", here->gen.GENname);
                    return(E_BADPARM);
                }
#if NGSPICE_OPT_FAST_DEVICES
                if (nvars_nl <= 8 && !here->ASRCevalHasPriv && isfinite(rhs)) {
                    int all_fin = 1;
                    for (i = 0; i < nvars_nl; i++) {
                        if (!isfinite(asrc_derivs[i])) { all_fin = 0; break; }
                    }
                    if (all_fin) {
                        for (i = 0; i < nvars_nl; i++) {
                            here->ASRCevalVals[i]   = asrc_vals[i];
                            here->ASRCevalDerivs[i] = asrc_derivs[i];
                        }
                        here->ASRCevalRhs   = rhs;
                        here->ASRCevalTemp  = ckt->CKTtemp;
                        here->ASRCevalTime  = ckt->CKTtime;
                        here->ASRCevalGmin  = ckt->CKTgmin;
                        here->ASRCevalValid = 1;
                    }
                }
#endif
            }

            /* The convergence test */
            here->ASRCprev_value = rhs;

            /* The ac load precomputation and storage */
            if (ckt->CKTmode & MODEINITSMSIG)
                for (i = 0; i < here->ASRCtree->numVars; i++)
                    here->ASRCacValues[i] = asrc_derivs[i];

            if (here->ASRCtype == ASRC_VOLTAGE) {

                *(here->ASRCposPtr[j++]) += 1.0;
                *(here->ASRCposPtr[j++]) -= 1.0;
                *(here->ASRCposPtr[j++]) -= 1.0;
                *(here->ASRCposPtr[j++]) += 1.0;

                for (i = 0; i < here->ASRCtree->numVars; i++) {
                    rhs -= (asrc_vals[i] * asrc_derivs[i]);

                    *(here->ASRCposPtr[j++]) -= asrc_derivs[i] * factor;
                }

                ckt->CKTrhs[here->ASRCbranch] += factor * rhs;

            } else {

                for (i = 0; i < here->ASRCtree->numVars; i++) {
                    rhs -= (asrc_vals[i] * asrc_derivs[i]);

                    *(here->ASRCposPtr[j++]) += asrc_derivs[i] * factor;
                    *(here->ASRCposPtr[j++]) -= asrc_derivs[i] * factor;
                }

                ckt->CKTrhs[here->ASRCposNode] -= factor * rhs;
                ckt->CKTrhs[here->ASRCnegNode] += factor * rhs;
            }

            /* Store the rhs for small signal analysis */
            if (ckt->CKTmode & MODEINITSMSIG)
                here->ASRCacValues[here->ASRCtree->numVars] = factor * rhs;
        }
    }

    return(OK);
}

#ifdef KLU
int
ASRCloadKluPar(GENmodel *inModel, CKTcircuit *ckt, double *my_ax, double *my_rhs)
{
    if (my_ax != NULL)
        return (-1);
    ASRCmodel *model = (ASRCmodel *)inModel;
    const double * restrict xold = ckt->CKTrhsOld;

    for (; model; model = ASRCnextModel(model)) {
        for (ASRCinstance *here = ASRCinstances(model); here; here = ASRCnextInstance(here)) {
            double difference = (here->ASRCtemp + here->ASRCdtemp) - 300.15;
            double factor = 1.0 + here->ASRCtc1 * difference
                                + here->ASRCtc2 * difference * difference;
            if (here->ASRCreciproctc == 1)
                factor = 1.0 / factor;
            if (here->ASRCreciprocm == 1)
                factor = factor / here->ASRCm;
            else
                factor = factor * here->ASRCm;
#ifndef XSPICE_EXP
            if (ckt->CKTmode & MODETRANOP)
                factor *= ckt->CKTsrcFact;
#endif
            int nvars = here->ASRCtree->numVars;
            double val = 0.0;
#if NGSPICE_OPT_FAST_DEVICES
            if (here->ASRCisAffine && here->ASRCaffValid &&
                (!here->ASRCaffHasTemp || here->ASRCaffTemp == ckt->CKTtemp) &&
                here->ASRCaffGmin == ckt->CKTgmin)
            {
                const double * restrict g = here->ASRCaffDerivs;
                const int * restrict vars = here->ASRCvars;
                val = here->ASRCaffC0;
                for (int i = 0; i < nvars; i++)
                    val += xold[vars[i]] * g[i];
            } else
#endif
            {
                if (asrc_nvals < nvars) {
                    asrc_nvals = nvars;
                    asrc_vals = TREALLOC(double, asrc_vals, nvars);
                    asrc_derivs = TREALLOC(double, asrc_derivs, nvars);
                }
                for (int i = 0; i < nvars; i++)
                    asrc_vals[i] = xold[here->ASRCvars[i]];
#if NGSPICE_OPT_FAST_DEVICES
                int hit_eval_cache = 0;
                if (nvars <= 8 && here->ASRCevalValid && !here->ASRCevalHasPriv &&
                    here->ASRCevalTemp == ckt->CKTtemp &&
                    here->ASRCevalTime == ckt->CKTtime &&
                    here->ASRCevalGmin == ckt->CKTgmin)
                {
                    int ok_c = 1;
                    for (int i = 0; i < nvars; i++) {
                        if (asrc_vals[i] != here->ASRCevalVals[i]) {
                            ok_c = 0;
                            break;
                        }
                    }
                    if (ok_c) {
                        val = here->ASRCevalRhs;
                        hit_eval_cache = 1;
                    }
                }
                if (!hit_eval_cache)
#endif
                {
                    if (here->ASRCtree->IFeval(here->ASRCtree, ckt->CKTgmin, &val,
                                               asrc_vals, asrc_derivs) != OK)
                    {
                        return (-1);
                    }
#if NGSPICE_OPT_FAST_DEVICES
                    if (nvars <= 8 && !here->ASRCevalHasPriv && isfinite(val)) {
                        int all_fin = 1;
                        for (int i = 0; i < nvars; i++) {
                            if (!isfinite(asrc_derivs[i])) { all_fin = 0; break; }
                        }
                        if (all_fin) {
                            for (int i = 0; i < nvars; i++) {
                                here->ASRCevalVals[i]   = asrc_vals[i];
                                here->ASRCevalDerivs[i] = asrc_derivs[i];
                            }
                            here->ASRCevalRhs   = val;
                            here->ASRCevalTemp  = ckt->CKTtemp;
                            here->ASRCevalTime  = ckt->CKTtime;
                            here->ASRCevalGmin  = ckt->CKTgmin;
                            here->ASRCevalValid = 1;
                        }
                    }
#endif
                }
            }
            here->ASRCprev_value = val;
            double fval = factor * val;
            if (here->ASRCtype == ASRC_VOLTAGE) {
                int pos = here->ASRCposNode;
                int neg = here->ASRCnegNode;
                int br = here->ASRCbranch;
                double ibr = xold[br];
                my_rhs[pos] -= ibr;
                my_rhs[neg] += ibr;
                my_rhs[br] += fval - (xold[pos] - xold[neg]);
            } else {
                my_rhs[here->ASRCposNode] -= fval;
                my_rhs[here->ASRCnegNode] += fval;
            }
        }
    }
    return (OK);
}

int
ASRCcollectAxIndices(GENmodel *inModel, const double *ax_base, int nz,
                     const double *trash_ptr, int *out_idx, int *inout_cnt, int max_cnt)
{
    ASRCmodel *model = (ASRCmodel *)inModel;
    uintptr_t base_u = (uintptr_t)ax_base;
    size_t max_b = (size_t)nz * sizeof(double);
    int cnt = *inout_cnt;

    for (; model != NULL; model = ASRCnextModel(model)) {
        for (ASRCinstance *here = ASRCinstances(model); here != NULL;
             here = ASRCnextInstance(here))
        {
            if (!here->ASRCtree || !here->ASRCposPtr)
                return 0;
            int nvars = here->ASRCtree->numVars;
            int np = (here->ASRCtype == ASRC_VOLTAGE) ? (4 + nvars) : (2 * nvars);
            for (int j = 0; j < np; j++) {
                const double *p = here->ASRCposPtr[j];
                if (!p || p == trash_ptr)
                    continue;
                uintptr_t off_b = (uintptr_t)p - base_u;
                if (off_b >= max_b || (off_b & (sizeof(double) - 1u)) != 0)
                    return 0;
                int idx = (int)(off_b / sizeof(double));
                int dup = 0;
                for (int k = 0; k < cnt; k++) {
                    if (out_idx[k] == idx) { dup = 1; break; }
                }
                if (!dup) {
                    if (cnt >= max_cnt)
                        return 0;
                    out_idx[cnt++] = idx;
                }
            }
        }
    }
    *inout_cnt = cnt;
    return 1;
}
#endif
