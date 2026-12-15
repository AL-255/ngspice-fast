/**********
Copyright 2004 Regents of the University of California.  All rights reserved.
Author: 2000 Weidong Liu
Author: 2001- Xuemei Xi
File: bsim4v6ext.h
**********/

extern int BSIM4v6acLoad(GENmodel *,CKTcircuit*);
extern int BSIM4v6ask(CKTcircuit *,GENinstance*,int,IFvalue*,IFvalue*);
extern int BSIM4v6convTest(GENmodel *,CKTcircuit*);
extern int BSIM4v6getic(GENmodel*,CKTcircuit*);
extern int BSIM4v6load(GENmodel*,CKTcircuit*);
extern int BSIM4v6mAsk(CKTcircuit*,GENmodel *,int, IFvalue*);
extern int BSIM4v6mDelete(GENmodel*);
extern int BSIM4v6mParam(int,IFvalue*,GENmodel*);
extern void BSIM4v6mosCap(CKTcircuit*, double, double, double, double,
        double, double, double, double, double, double, double,
        double, double, double, double, double, double, double*,
        double*, double*, double*, double*, double*, double*, double*,
        double*, double*, double*, double*, double*, double*, double*, 
        double*);
extern int BSIM4v6param(int,IFvalue*,GENinstance*,IFvalue*);
extern int BSIM4v6pzLoad(GENmodel*,CKTcircuit*,SPcomplex*);
extern int BSIM4v6setup(SMPmatrix*,GENmodel*,CKTcircuit*,int*);
extern int BSIM4v6temp(GENmodel*,CKTcircuit*);
extern int BSIM4v6trunc(GENmodel*,CKTcircuit*,double*);
extern int BSIM4v6noise(int,int,GENmodel*,CKTcircuit*,Ndata*,double*);
extern int BSIM4v6unsetup(GENmodel*,CKTcircuit*);
extern int BSIM4v6soaCheck(CKTcircuit *, GENmodel *);

#ifdef KLU
extern int BSIM4v6bindCSC (GENmodel*, CKTcircuit*) ;
extern int BSIM4v6bindCSCComplex (GENmodel*, CKTcircuit*) ;
extern int BSIM4v6bindCSCComplexToReal (GENmodel*, CKTcircuit*) ;
extern int BSIM4v6kluPrep (GENmodel*, CKTcircuit*) ;
extern int BSIM4v6loadKluPar (GENmodel*, CKTcircuit*, double*, double*) ;
#endif
#if defined(USE_OMP) && NGSPICE_OPT_BSIM4_SIMD
extern int BSIM4v6convTestAvx(GENmodel*, CKTcircuit*);
extern int BSIM4v6truncAvx(GENmodel*, CKTcircuit*, double*);
extern void BSIM4v6freeAvxLatent(void*);
extern int BSIM4v6canStep0Delta(GENmodel*, CKTcircuit*);
extern int BSIM4v6loadKluParStep0Delta(GENmodel*, CKTcircuit*, double*, double*, int*);
extern void BSIM4v6restampAvxStep0(GENmodel*, CKTcircuit*, double*, double*);
extern int BSIM4v6AvxNeedAosSync;
#if NGSPICE_OPT_SIMD && ARCH_HAS_NEON
struct sBSIM4v6model;
extern void BSIM4v6freeApplePack(struct sBSIM4v6model*);
#endif
#endif
