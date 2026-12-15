/**** BSIM4.6.2 Released by Wenwei Yang 07/31/2008 ****/

/**********
 * Copyright 2006 Regents of the University of California. All rights reserved.
 * File: b4mdel.c of BSIM4.6.2.
 * Author: 2000 Weidong Liu
 * Authors: 2001- Xuemei Xi, Mohan Dunga, Ali Niknejad, Chenming Hu.
 * Authors: 2006- Mohan Dunga, Ali Niknejad, Chenming Hu
 * Authors: 2007- Mohan Dunga, Wenwei Yang, Ali Niknejad, Chenming Hu
 * Project Director: Prof. Chenming Hu.
 **********/

#include "ngspice/ngspice.h"
#include "bsim4v6def.h"
#include "ngspice/sperror.h"
#include "ngspice/suffix.h"


int
BSIM4v6mDelete(GENmodel *gen_model)
{
    BSIM4v6model *model = (BSIM4v6model *) gen_model;

#ifdef USE_OMP
    BSIM4v6freeGather(model);
    FREE(model->BSIM4v6InstanceArray);
#endif
#ifdef KLU
    FREE(model->BSIM4v6KluOffArr);
#endif
#if defined(USE_OMP) && NGSPICE_OPT_SIMD && ARCH_HAS_NEON
    BSIM4v6freeApplePack(model);
    FREE(model->BSIM4v6AvxFallbackIdx);
    model->BSIM4v6AvxBuilt = 0;
    model->BSIM4v6AvxFallbackCount = 0;
#elif defined(USE_OMP) && NGSPICE_OPT_SIMD && ARCH_HAS_AVX512
    free(model->BSIM4v6AvxBlocks);
    model->BSIM4v6AvxBlocks = NULL;
    free(model->BSIM4v6AvxDyn);
    model->BSIM4v6AvxDyn = NULL;
    BSIM4v6freeAvxLatent(model->BSIM4v6AvxLatent);
    model->BSIM4v6AvxLatent = NULL;
    model->BSIM4v6AvxDynValid = 0;
    FREE(model->BSIM4v6AvxFallbackIdx);
    model->BSIM4v6AvxBuilt = 0;
#endif

    struct bsim4v6SizeDependParam *p = model->pSizeDependParamKnot;
    while (p) {
        struct bsim4v6SizeDependParam *next_p = p->pNext;
        FREE(p);
        p = next_p;
    }

    FREE(model->BSIM4v6version);

    return OK;
}
