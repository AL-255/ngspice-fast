/**********
Copyright 1990 Regents of the University of California.  All rights reserved.
Author: 1985 Thomas L. Quarles
**********/

#ifndef ASRC
#define ASRC

#include "ngspice/cktdefs.h"
#include "ngspice/ifsim.h"
#include "ngspice/complex.h"
#if NGSPICE_OPT_FAST_DEVICES
#include "ngspice/inpptree.h"
#endif


/*
 * structures to describe Arbitrary sources
 */

/* information to describe a single instance */

typedef struct sASRCinstance {

    struct GENinstance gen;

#define ASRCmodPtr(inst) ((struct sASRCmodel *)((inst)->gen.GENmodPtr))
#define ASRCnextInstance(inst) ((struct sASRCinstance *)((inst)->gen.GENnextInstance))
#define ASRCname gen.GENname
#define ASRCstates gen.GENstate

    const int ASRCposNode;     /* number of positive node of source */
    const int ASRCnegNode;     /* number of negative node of source */

    int ASRCtype;              /* Whether source is voltage or current */
    int ASRCbranch;            /* number of branch equation added for v source */
    IFparseTree *ASRCtree;     /* The parse tree */
    int *ASRCvars;             /* indices of the controlling nodes/branches */

    double ASRCtemp;           /* temperature at which this resistor operates */
    double ASRCdtemp;          /* delta-temperature of a particular instance  */
    double ASRCtc1;            /* first temperature coefficient of resistors */
    double ASRCtc2;            /* second temperature coefficient of resistors */
    double ASRCm;              /* Output multiplier */
    int ASRCreciproctc;        /* Flag to calculate reciprocal temperature behaviour */
    int ASRCreciprocm;         /* Flag to calculate reciprocal multiplier behaviour */
    double **ASRCposPtr;       /* pointer to pointers of the elements
                                * in the sparce matrix */
    double ASRCprev_value;     /* Previous value for the convergence test */
    double *ASRCacValues;      /* Store rhs and derivatives for ac anal */

    unsigned ASRCtempGiven : 1;       /* indicates temperature specified */
    unsigned ASRCdtempGiven : 1;      /* indicates delta-temp specified  */
    unsigned ASRCtc1Given : 1;        /* indicates tc1 parameter specified */
    unsigned ASRCtc2Given : 1;        /* indicates tc2 parameter specified */
    unsigned ASRCmGiven : 1;          /* indicates tc2 parameter specified */
    unsigned ASRCreciproctcGiven : 1; /* indicates reciproctc flag parameter specified */
    unsigned ASRCreciprocmGiven : 1;  /* indicates reciprocm flag parameter specified */

#ifdef KLU
    BindElement **ASRCposBinding ;
#endif

#if NGSPICE_OPT_FAST_DEVICES
    double *ASRCaffDerivs;     /* Cached affine derivatives d(f)/d(v_i) */
    double ASRCaffC0;          /* Cached affine offset f(0) */
    double ASRCaffTemp;        /* CKTtemp when affine cache was computed */
    double ASRCaffGmin;        /* CKTgmin when affine cache was computed */
    unsigned char ASRCisAffine;   /* 1 if parse tree is structurally affine in vars */
    unsigned char ASRCaffHasTemp; /* 1 if affine coefficients depend on temper */
    unsigned char ASRCaffValid;   /* 1 if ASRCaffC0/ASRCaffDerivs are populated */
    unsigned char ASRCevalValid;  /* 1 if ASRCeval* last-point cache is valid */
    unsigned char ASRCevalHasPriv;/* 1 if tree/derivs use stateful PTunary_with_private */
    double ASRCevalTemp;
    double ASRCevalTime;
    double ASRCevalGmin;
    double ASRCevalRhs;
    double ASRCevalVals[8];
    double ASRCevalDerivs[8];
#endif

} ASRCinstance;


#define ASRCvOld      ASRCstates
#define ASRCcontVOld  ASRCstates + 1

/* per model data */

typedef struct sASRCmodel {       /* model structure for a source */

    struct GENmodel gen;

#define ASRCmodType gen.GENmodType
#define ASRCnextModel(inst) ((struct sASRCmodel *)((inst)->gen.GENnextModel))
#define ASRCinstances(inst) ((ASRCinstance *)((inst)->gen.GENinstances))
#define ASRCmodName gen.GENmodName

} ASRCmodel;


/* device parameters */
enum {
    ASRC_VOLTAGE = 1,
    ASRC_CURRENT,
    ASRC_POS_NODE,
    ASRC_NEG_NODE,
    ASRC_PARSE_TREE,
    ASRC_OUTPUTVOLTAGE,
    ASRC_OUTPUTCURRENT,
    ASRC_TEMP,
    ASRC_DTEMP,
    ASRC_TC1,
    ASRC_TC2,
    ASRC_RTC,
    ASRC_M,
    ASRC_RM,
};

/* module-wide variables */

extern double *asrc_vals, *asrc_derivs;
extern int asrc_nvals;

#if NGSPICE_OPT_FAST_DEVICES
static inline int
asrc_node_uses_private(const INPparseNode *p)
{
    if (!p)
        return 0;
    if (p->data != NULL)
        return 1;
    if (p->type == PT_FUNCTION &&
        (p->funcnum == PTF_PWL || p->funcnum == PTF_PWL_DERIVATIVE || p->funcnum == PTF_DDT))
        return 1;
    if (p->type == PT_TERN && p->right) {
        return asrc_node_uses_private(p->left) ||
               asrc_node_uses_private(p->right->left) ||
               asrc_node_uses_private(p->right->right);
    }
    return asrc_node_uses_private(p->left) || asrc_node_uses_private(p->right);
}

static inline int
asrc_tree_uses_private(IFparseTree *if_tree)
{
    int i;
    INPparseTree *pt = (INPparseTree *)if_tree;
    if (!pt || !pt->tree || pt->p.IFeval != IFeval)
        return 1;
    if (asrc_node_uses_private(pt->tree))
        return 1;
    for (i = 0; i < pt->p.numVars; i++) {
        if (pt->derivs && asrc_node_uses_private(pt->derivs[i]))
            return 1;
    }
    return 0;
}
#endif

/* model parameters */

/* device questions */

/* model questions */

#include "asrcext.h"

#endif /*ASRC*/
