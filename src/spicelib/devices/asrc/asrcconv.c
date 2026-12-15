/**********
Copyright 1990 Regents of the University of California.  All rights reserved.
Author: 1988 Kanwar Jit Singh
**********/

#include "ngspice/ngspice.h"
#include "ngspice/cktdefs.h"
#include "asrcdefs.h"
#include "ngspice/sperror.h"
#include "ngspice/suffix.h"


int
ASRCconvTest(GENmodel *inModel, CKTcircuit *ckt)
{
    ASRCmodel *model = (ASRCmodel *) inModel;
    ASRCinstance *here;
    int i;
    double diff;
    double prev;
    double tol;
    double rhs;

    for (; model; model = ASRCnextModel(model)) {
        for (here = ASRCinstances(model); here; here = ASRCnextInstance(here)) {

#if NGSPICE_OPT_FAST_DEVICES
            if (here->ASRCisAffine && here->ASRCaffValid &&
                (!here->ASRCaffHasTemp || here->ASRCaffTemp == ckt->CKTtemp) &&
                here->ASRCaffGmin == ckt->CKTgmin)
            {
                int nvars = here->ASRCtree->numVars;
                const double * restrict g = here->ASRCaffDerivs;
                const int * restrict vars = here->ASRCvars;
                const double * restrict crhs = ckt->CKTrhs;
                rhs = here->ASRCaffC0;
                for (i = 0; i < nvars; i++)
                    rhs += crhs[vars[i]] * g[i];
            } else
#endif
            {
                int nvars = here->ASRCtree->numVars;
#if NGSPICE_OPT_FAST_DEVICES
                if (nvars <= 8 && here->ASRCevalValid && !here->ASRCevalHasPriv &&
                    here->ASRCevalTemp == ckt->CKTtemp &&
                    here->ASRCevalTime == ckt->CKTtime &&
                    here->ASRCevalGmin == ckt->CKTgmin)
                {
                    int exact = 1;
                    for (i = 0; i < nvars; i++) {
                        if (ckt->CKTrhs[here->ASRCvars[i]] != here->ASRCevalVals[i]) {
                            exact = 0;
                            break;
                        }
                    }
                    if (exact) {
                        rhs = here->ASRCevalRhs;
                        goto have_conv_rhs;
                    }
                }
#endif
                i = nvars;
                if (asrc_nvals < i) {
                    asrc_nvals = i;
                    asrc_vals = TREALLOC(double, asrc_vals, i);
                    asrc_derivs = TREALLOC(double, asrc_derivs, i);
                }

                for (i = 0; i < nvars; i++)
                    asrc_vals[i] = ckt->CKTrhs[here->ASRCvars[i]];

                if (here->ASRCtree->IFeval(here->ASRCtree, ckt->CKTgmin, &rhs,
                                           asrc_vals, asrc_derivs) != OK)
                    return(E_BADPARM);
#if NGSPICE_OPT_FAST_DEVICES
                if (nvars <= 8 && !here->ASRCevalHasPriv && isfinite(rhs)) {
                    int all_fin = 1;
                    for (i = 0; i < nvars; i++) {
                        if (!isfinite(asrc_derivs[i])) { all_fin = 0; break; }
                    }
                    if (all_fin) {
                        for (i = 0; i < nvars; i++) {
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
have_conv_rhs: ;
#endif
            }

            prev = here->ASRCprev_value;
            diff = fabs(prev - rhs);

            if (here->ASRCtype == ASRC_VOLTAGE)
                tol = ckt->CKTreltol * MAX(fabs(rhs), fabs(prev))
                    + ckt->CKTvoltTol;
            else
                tol = ckt->CKTreltol * MAX(fabs(rhs), fabs(prev))
                    + ckt->CKTabstol;

            if (diff > tol) {
                ckt->CKTnoncon++;
                ckt->CKTtroubleElt = (GENinstance *) here;
                return(OK);
            }
        }
    }

    return(OK);
}
