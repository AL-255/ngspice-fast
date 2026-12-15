/**********
Copyright 2004 Regents of the University of California.  All rights reserved.
Author: 2000 Weidong Liu
Author: 2001- Xuemei Xi
File: bsim4v5ext.h
**********/

extern int BSIM4v5acLoad(GENmodel *,CKTcircuit*);
extern int BSIM4v5ask(CKTcircuit *,GENinstance*,int,IFvalue*,IFvalue*);
extern int BSIM4v5convTest(GENmodel *,CKTcircuit*);
extern int BSIM4v5getic(GENmodel*,CKTcircuit*);
extern int BSIM4v5load(GENmodel*,CKTcircuit*);
extern int BSIM4v5mAsk(CKTcircuit*,GENmodel *,int, IFvalue*);
extern int BSIM4v5mDelete(GENmodel*);
extern int BSIM4v5mParam(int,IFvalue*,GENmodel*);
extern void BSIM4v5mosCap(CKTcircuit*, double, double, double, double,
        double, double, double, double, double, double, double,
        double, double, double, double, double, double, double*,
        double*, double*, double*, double*, double*, double*, double*,
        double*, double*, double*, double*, double*, double*, double*, 
        double*);
extern int BSIM4v5param(int,IFvalue*,GENinstance*,IFvalue*);
extern int BSIM4v5pzLoad(GENmodel*,CKTcircuit*,SPcomplex*);
extern int BSIM4v5setup(SMPmatrix*,GENmodel*,CKTcircuit*,int*);
extern int BSIM4v5temp(GENmodel*,CKTcircuit*);
extern int BSIM4v5trunc(GENmodel*,CKTcircuit*,double*);
extern int BSIM4v5noise(int,int,GENmodel*,CKTcircuit*,Ndata*,double*);
extern int BSIM4v5unsetup(GENmodel*,CKTcircuit*);
extern int BSIM4v5soaCheck(CKTcircuit *, GENmodel *);

#ifdef KLU
extern int BSIM4v5bindCSC (GENmodel*, CKTcircuit*) ;
extern int BSIM4v5bindCSCComplex (GENmodel*, CKTcircuit*) ;
extern int BSIM4v5bindCSCComplexToReal (GENmodel*, CKTcircuit*) ;
extern int BSIM4v5kluPrep (GENmodel*, CKTcircuit*) ;
extern int BSIM4v5loadKluPar (GENmodel*, CKTcircuit*, double*, double*) ;
#endif
#if defined(USE_OMP) && NGSPICE_OPT_BSIM4_SIMD
extern int BSIM4v5convTestAvx(GENmodel*, CKTcircuit*);
extern int BSIM4v5truncAvx(GENmodel*, CKTcircuit*, double*);
extern void BSIM4v5freeAvxLatent(void*);
extern int BSIM4v5canStep0Delta(GENmodel*, CKTcircuit*);
extern int BSIM4v5loadKluParStep0Delta(GENmodel*, CKTcircuit*, double*, double*, int*);
extern void BSIM4v5restampAvxStep0(GENmodel*, CKTcircuit*, double*, double*);
extern int BSIM4v5AvxNeedAosSync;
#if NGSPICE_OPT_SIMD && ARCH_HAS_NEON
struct sBSIM4v5model;
extern void BSIM4v5freeApplePack(struct sBSIM4v5model*);
#endif
#endif
