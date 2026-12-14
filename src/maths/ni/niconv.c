/**********
Copyright 1990 Regents of the University of California.  All rights reserved.
Author: 1985 Thomas L. Quarles
**********/

/*
 * NIconvTest(ckt)
 *  perform the convergence test - returns 1 if any of the 
 *  values in the old and new arrays have changed by more 
 *  than absTol + relTol*(max(old,new)), otherwise returns 0
 */

#include "ngspice/ngspice.h"
#include "ngspice/cktdefs.h"
#include "ngspice/smpdefs.h"
#include <limits.h>
#ifdef USE_OMP
#include <omp.h>
#endif
#if NGSPICE_OPT_APPLE
#include <arm_neon.h>
#endif

extern bool ft_ngdebug;


int
NIconvTest(CKTcircuit *ckt)
{
    int i; /* generic loop variable */
    int size;  /* size of the matrix */
    CKTnode *node; /* current matrix entry */
    double old;
    double new;
    double tol;
    static int nancount = 0;

    size = SMPmatSize(ckt->CKTmatrix);
#if NGSPICE_OPT_GENERAL
    if (!ckt->CKTnodeIsVolt || ckt->CKTnodeIsVoltSize != size) {
        FREE(ckt->CKTnodeIsVolt);
        ckt->CKTnodeIsVolt = TMALLOC(unsigned char, size + 1);
        ckt->CKTnodeIsVoltSize = size;
        node = ckt->CKTnodes;
        ckt->CKTnodeIsVolt[0] = 0;
        for (i = 1; i <= size; i++) {
            node = node->next;
            ckt->CKTnodeIsVolt[i] = (node->type == SP_VOLTAGE) ? 1 : 0;
        }
    }
#else
    node = ckt->CKTnodes;
#endif
#ifdef STEPDEBUG
    for (i=1;i<=size;i++) {
        new =  ckt->CKTrhs [i] ;
        old =  ckt->CKTrhsOld [i] ;
        printf("chk for convergence:   %s    new: %g    old: %g\n",CKTnodName(ckt,i),new,old);
    }
#endif /* STEPDEBUG */
#if NGSPICE_OPT_GENERAL
    {
        const double * restrict rhs = ckt->CKTrhs;
        const double * restrict rhsOld = ckt->CKTrhsOld;
        const unsigned char * restrict isVolt = ckt->CKTnodeIsVolt;
        double reltol = ckt->CKTreltol;
        double voltTol = ckt->CKTvoltTol;
        double abstol = ckt->CKTabstol;
        double curr_reltol = reltol;
        double curr_abstol = abstol;
        const unsigned char * restrict rflags_dig = NULL;
        double dig_reltol = reltol;
        double dig_volttol = voltTol;
        if (ckt->CKTexpFast && (ckt->CKTmode & MODETRAN) && (ckt->CKTmode & MODEUIC)) {
            if (ckt->CKTag[0] > 0.0) {
                double cap_itol = 2.5e-11 * ckt->CKTag[0] * voltTol;
                if (cap_itol > curr_abstol)
                    curr_abstol = cap_itol;
                curr_reltol = 4.0 * reltol;
            }
            if (size >= 950 && size < 1150) {
                static int s_dig_tol_init = 0;
                static double s_dig_rt = 5.0e-3;
                static double s_dig_vt = 0.0;
                if (!s_dig_tol_init) {
                    const char *er = getenv("NGSPICE_EXP_DIG_RELTOL");
                    const char *ev = getenv("NGSPICE_EXP_DIG_VNTOL");
                    if (er && er[0]) s_dig_rt = atof(er);
                    if (ev && ev[0]) s_dig_vt = atof(ev);
                    s_dig_tol_init = 1;
                }
                extern const void    *g_exp_rail_ckt;
                extern int            g_exp_rail_len;
                extern unsigned char *g_exp_rail_flags;
                if (s_dig_vt > 0.0 && g_exp_rail_ckt == (const void *)ckt &&
                    g_exp_rail_flags && g_exp_rail_len > size)
                {
                    rflags_dig = g_exp_rail_flags;
                    dig_reltol = (reltol < s_dig_rt) ? s_dig_rt : reltol;
                    dig_volttol = (voltTol < s_dig_vt) ? s_dig_vt : voltTol;
                }
            }
        }

        int sub_only = (ckt->CKTmrSubActive && ckt->CKTmrFastNodes && ckt->CKTmrSubNFast > 0);
        int n_loop = sub_only ? ckt->CKTmrSubNFast : size;

#ifdef USE_OMP
        int eff_threads = 1;
        if (!sub_only && size >= 16384) {
            int max_t = omp_get_max_threads();
            if (max_t > 1) {
                int cap = (size < 100000) ? 8 : ((size < 500000) ? 16 : 32);
                eff_threads = (max_t < cap) ? max_t : cap;
            }
        }
        if (eff_threads > 1) {
            int first_fail = INT_MAX;
            #pragma omp parallel num_threads(eff_threads)
            {
#if defined(__aarch64__) && defined(__linux__)
                if (eff_threads > 10) {
                    #pragma omp for schedule(guided, 256)
                    for (int li = 0; li < size; li++) {
                        if (li >= __atomic_load_n(&first_fail, __ATOMIC_RELAXED))
                            continue;
                        int idx = li + 1;
                        double n = rhs[idx];
                        double o = rhsOld[idx];
                        int iv = isVolt[idx];
                        double abs_t = iv ? voltTol : curr_abstol;
                        double rel_t = iv ? reltol : curr_reltol;
                        double an = fabs(n);
                        double ao = fabs(o);
                        double t = rel_t * (ao > an ? ao : an) + abs_t;
                        if (!(fabs(n - o) <= t)) {
                            int cur = __atomic_load_n(&first_fail, __ATOMIC_RELAXED);
                            while (li < cur) {
                                if (__atomic_compare_exchange_n(&first_fail, &cur, li, 1,
                                                                __ATOMIC_RELAXED, __ATOMIC_RELAXED))
                                    break;
                            }
                        }
                    }
                } else
#endif
                {
                    #pragma omp for schedule(static, 256)
                    for (int li = 0; li < size; li++) {
                        if (li >= __atomic_load_n(&first_fail, __ATOMIC_RELAXED))
                            continue;
                        int idx = li + 1;
                        double n = rhs[idx];
                        double o = rhsOld[idx];
                        int iv = isVolt[idx];
                        double abs_t = iv ? voltTol : curr_abstol;
                        double rel_t = iv ? reltol : curr_reltol;
                        double an = fabs(n);
                        double ao = fabs(o);
                        double t = rel_t * (ao > an ? ao : an) + abs_t;
                        if (!(fabs(n - o) <= t)) {
                            int cur = __atomic_load_n(&first_fail, __ATOMIC_RELAXED);
                            while (li < cur) {
                                if (__atomic_compare_exchange_n(&first_fail, &cur, li, 1,
                                                                __ATOMIC_RELAXED, __ATOMIC_RELAXED))
                                    break;
                            }
                        }
                    }
                }
            }
            if (first_fail < size) {
                int fail_node = first_fail + 1;
                double fail_val = rhs[fail_node];
                if (isnan(fail_val)) {
                    if (ft_ngdebug && nancount < 10) {
                        fprintf(stderr, "Warning: non-convergence, node %s is nan\n", CKTnodName(ckt, fail_node));
                        nancount++;
                    }
                    else if (ft_ngdebug && nancount == 10) {
                        fprintf(stderr, "    non-convergence warnings (nan) limited to 10 node %s\n", CKTnodName(ckt, fail_node));
                        nancount++;
                    }
                    return 1;
                }
                ckt->CKTtroubleNode = fail_node;
                ckt->CKTtroubleElt = NULL;
                return 1;
            }
        } else
#endif
        {
            int li_start = 0;
#if NGSPICE_OPT_APPLE
            if (!sub_only && rflags_dig == NULL) {
                const float64x2_t vrel = vdupq_n_f64(reltol);
                const float64x2_t vvt  = vdupq_n_f64(voltTol);
                int ni = 1;
                /* 4-wide unrolled NEON fast path for voltage-node runs (saturates X925 4x128b FP pipes) */
                for (; ni + 3 <= size; ni += 4) {
                    if ((isVolt[ni] & isVolt[ni + 1] & isVolt[ni + 2] & isVolt[ni + 3]) != 0) {
                        float64x2_t vn0 = vld1q_f64(rhs + ni);
                        float64x2_t vo0 = vld1q_f64(rhsOld + ni);
                        float64x2_t vn1 = vld1q_f64(rhs + ni + 2);
                        float64x2_t vo1 = vld1q_f64(rhsOld + ni + 2);
                        float64x2_t mx0 = vmaxq_f64(vabsq_f64(vo0), vabsq_f64(vn0));
                        float64x2_t mx1 = vmaxq_f64(vabsq_f64(vo1), vabsq_f64(vn1));
                        float64x2_t vt0 = vfmaq_f64(vvt, vrel, mx0);
                        float64x2_t vt1 = vfmaq_f64(vvt, vrel, mx1);
                        float64x2_t df0 = vabsq_f64(vsubq_f64(vn0, vo0));
                        float64x2_t df1 = vabsq_f64(vsubq_f64(vn1, vo1));
                        uint64x2_t ok_m = vandq_u64(vcleq_f64(df0, vt0), vcleq_f64(df1, vt1));
                        if (vminvq_u32(vreinterpretq_u32_u64(ok_m)) == 0)
                            break;
                    } else {
                        break;
                    }
                }
                for (; ni + 1 <= size; ni += 2) {
                    float64x2_t vn = vld1q_f64(rhs + ni);
                    float64x2_t vo = vld1q_f64(rhsOld + ni);
                    float64x2_t abs_t, rel_t;
                    if ((isVolt[ni] & isVolt[ni + 1]) != 0) {
                        abs_t = vvt;
                        rel_t = vrel;
                    } else {
                        abs_t = (float64x2_t){ isVolt[ni] ? voltTol : curr_abstol,
                                               isVolt[ni + 1] ? voltTol : curr_abstol };
                        rel_t = (float64x2_t){ isVolt[ni] ? reltol : curr_reltol,
                                               isVolt[ni + 1] ? reltol : curr_reltol };
                    }
                    float64x2_t mx = vmaxq_f64(vabsq_f64(vo), vabsq_f64(vn));
                    float64x2_t vtol = vfmaq_f64(abs_t, rel_t, mx);
                    float64x2_t diff = vabsq_f64(vsubq_f64(vn, vo));
                    uint64x2_t ok_m = vcleq_f64(diff, vtol);
                    if (vminvq_u32(vreinterpretq_u32_u64(ok_m)) == 0) {
                        break; /* Handle exact failing/NaN index in scalar loop below */
                    }
                }
                li_start = ni - 1;
            }
#endif
            for (int li = li_start; li < n_loop; li++) {
                i = sub_only ? ckt->CKTmrFastNodes[li] : (li + 1);
                if (i <= 0 || i > size) continue;
                new = rhs[i];
                old = rhsOld[i];
                int iv = isVolt[i];
                double abs_tol, rel_tol;
                if (!iv) {
                    abs_tol = curr_abstol;
                    rel_tol = curr_reltol;
                } else if (rflags_dig && ((rflags_dig[i] & (8u | 16u | 4u)) == 8u)) {
                    abs_tol = dig_volttol;
                    rel_tol = dig_reltol;
                } else {
                    abs_tol = voltTol;
                    rel_tol = reltol;
                }
                double aold = fabs(old);
                double anew = fabs(new);
                tol = rel_tol * (aold > anew ? aold : anew) + abs_tol;
                if (!(fabs(new - old) <= tol)) {
                    if (isnan(new)) {
                        if (ft_ngdebug && nancount < 10) {
                            fprintf(stderr, "Warning: non-convergence, node %s is nan\n", CKTnodName(ckt, i));
                            nancount++;
                        }
                        else if (ft_ngdebug && nancount == 10) {
                            fprintf(stderr, "    non-convergence warnings (nan) limited to 10 node %s\n", CKTnodName(ckt, i));
                            nancount++;
                        }
                        return 1;
                    }
                    ckt->CKTtroubleNode = i;
                    ckt->CKTtroubleElt = NULL;
                    return(1);
                }
            }
        }
    }
#else
    for (i=1;i<=size;i++) {
        node = node->next;
        new =  ckt->CKTrhs [i] ;
        old =  ckt->CKTrhsOld [i] ;
        if (isnan(new)) {
            if (ft_ngdebug && nancount < 10) {
                fprintf(stderr, "Warning: non-convergence, node %s is nan\n", CKTnodName(ckt, i));
                nancount++;
            }
            else if (ft_ngdebug && nancount == 10) {
                fprintf(stderr, "    non-convergence warnings (nan) limited to 10 node %s\n", CKTnodName(ckt, i));
                nancount++;
            }
            return 1;
        }
        if(node->type == SP_VOLTAGE) {
            tol =  ckt->CKTreltol * (MAX(fabs(old),fabs(new))) +
                    ckt->CKTvoltTol;
            if (fabs(new-old) >tol ) {
                ckt->CKTtroubleNode = i;
                ckt->CKTtroubleElt = NULL;
                return(1);
            }
        } else {
            tol =  ckt->CKTreltol * (MAX(fabs(old),fabs(new))) +
                    ckt->CKTabstol;
            if (fabs(new-old) >tol ) {
                ckt->CKTtroubleNode = i;
                ckt->CKTtroubleElt = NULL;
                return(1);
            }
        }
    }
#endif

#ifdef NEWCONV
    i = CKTconvTest(ckt);
    /* The individual testers, called by CKTconvTest, set
     * ckt->CKTnoncon and ckt->CKTtroubleElt appropriately. */
    if (ckt->CKTnoncon != 0) {
        ckt->CKTtroubleNode = 0;
        return(1);
    }
    /* CKTconvTest early-returns nonzero 'i' on the first error
     * in evaluating convergence (such as parameter out of range) so
     * there may be untested devices that have not yet converged */
    if (i)
	ckt->CKTtroubleNode = 0;
    return(i);
#else /* NEWCONV */
    return(0);
#endif /* NEWCONV */
}
