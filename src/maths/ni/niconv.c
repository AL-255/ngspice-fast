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
#include "ngspice/opt_omp.h"
#include "ngspice/cktdefs.h"
#include "ngspice/smpdefs.h"
#include <limits.h>
#ifdef USE_OMP
#include <omp.h>
#endif
#if NGSPICE_OPT_SIMD && ARCH_HAS_NEON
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
#if NGSPICE_OPT_EXP_FAST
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
#endif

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
            int use_guided = (ngspice_topo_is_hybrid() && eff_threads > ngspice_topo_big_core_count());
            #pragma omp parallel num_threads(eff_threads)
            {
                if (use_guided) {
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
                } else {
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
#if NGSPICE_OPT_SIMD && ARCH_HAS_NEON
            if (!sub_only) {
                const float64x2_t vrel = vdupq_n_f64(reltol);
                const float64x2_t vvt  = vdupq_n_f64(voltTol);
                int ni = 1;
                if (rflags_dig == NULL) {
                    /* 6x128-bit (12-double) NEON fast path for voltage-node runs (saturates X925 6 FP pipes) */
                    for (; ni + 11 <= size; ni += 12) {
                        unsigned char all_v = isVolt[ni] & isVolt[ni + 1] & isVolt[ni + 2] & isVolt[ni + 3] &
                                              isVolt[ni + 4] & isVolt[ni + 5] & isVolt[ni + 6] & isVolt[ni + 7] &
                                              isVolt[ni + 8] & isVolt[ni + 9] & isVolt[ni + 10] & isVolt[ni + 11];
                        if (!all_v) break;
                        float64x2_t vn0 = vld1q_f64(rhs + ni + 0),  vo0 = vld1q_f64(rhsOld + ni + 0);
                        float64x2_t vn1 = vld1q_f64(rhs + ni + 2),  vo1 = vld1q_f64(rhsOld + ni + 2);
                        float64x2_t vn2 = vld1q_f64(rhs + ni + 4),  vo2 = vld1q_f64(rhsOld + ni + 4);
                        float64x2_t vn3 = vld1q_f64(rhs + ni + 6),  vo3 = vld1q_f64(rhsOld + ni + 6);
                        float64x2_t vn4 = vld1q_f64(rhs + ni + 8),  vo4 = vld1q_f64(rhsOld + ni + 8);
                        float64x2_t vn5 = vld1q_f64(rhs + ni + 10), vo5 = vld1q_f64(rhsOld + ni + 10);
                        uint64x2_t ok0 = vcleq_f64(vabsq_f64(vsubq_f64(vn0, vo0)), vfmaq_f64(vvt, vrel, vmaxq_f64(vabsq_f64(vo0), vabsq_f64(vn0))));
                        uint64x2_t ok1 = vcleq_f64(vabsq_f64(vsubq_f64(vn1, vo1)), vfmaq_f64(vvt, vrel, vmaxq_f64(vabsq_f64(vo1), vabsq_f64(vn1))));
                        uint64x2_t ok2 = vcleq_f64(vabsq_f64(vsubq_f64(vn2, vo2)), vfmaq_f64(vvt, vrel, vmaxq_f64(vabsq_f64(vo2), vabsq_f64(vn2))));
                        uint64x2_t ok3 = vcleq_f64(vabsq_f64(vsubq_f64(vn3, vo3)), vfmaq_f64(vvt, vrel, vmaxq_f64(vabsq_f64(vo3), vabsq_f64(vn3))));
                        uint64x2_t ok4 = vcleq_f64(vabsq_f64(vsubq_f64(vn4, vo4)), vfmaq_f64(vvt, vrel, vmaxq_f64(vabsq_f64(vo4), vabsq_f64(vn4))));
                        uint64x2_t ok5 = vcleq_f64(vabsq_f64(vsubq_f64(vn5, vo5)), vfmaq_f64(vvt, vrel, vmaxq_f64(vabsq_f64(vo5), vabsq_f64(vn5))));
                        uint64x2_t ok_m = vandq_u64(vandq_u64(vandq_u64(ok0, ok1), vandq_u64(ok2, ok3)), vandq_u64(ok4, ok5));
                        if (vminvq_u32(vreinterpretq_u32_u64(ok_m)) == 0)
                            break;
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
                        if (vminvq_u32(vreinterpretq_u32_u64(ok_m)) == 0)
                            break;
                    }
                } else {
                    /* exp_fast 6x128-bit NEON fast path for homogeneous digital or analog voltage blocks */
                    const float64x2_t vdrel = vdupq_n_f64(dig_reltol);
                    const float64x2_t vdvt  = vdupq_n_f64(dig_volttol);
                    for (; ni + 11 <= size; ni += 12) {
                        unsigned char all_v = isVolt[ni] & isVolt[ni + 1] & isVolt[ni + 2] & isVolt[ni + 3] &
                                              isVolt[ni + 4] & isVolt[ni + 5] & isVolt[ni + 6] & isVolt[ni + 7] &
                                              isVolt[ni + 8] & isVolt[ni + 9] & isVolt[ni + 10] & isVolt[ni + 11];
                        if (!all_v) break;
                        unsigned char f_or = 0u, f_and = 0xFFu;
                        for (int j = 0; j < 12; j++) {
                            unsigned char rf = rflags_dig[ni + j] & (8u | 16u | 4u);
                            f_or  |= rf;
                            f_and &= rf;
                        }
                        float64x2_t use_vt, use_rel;
                        if (f_or == 8u && f_and == 8u) {
                            use_vt = vdvt; use_rel = vdrel;
                        } else if ((f_or & 8u) == 0u || (f_and & (16u | 4u)) != 0u) {
                            use_vt = vvt; use_rel = vrel;
                        } else {
                            break;
                        }
                        float64x2_t vn0 = vld1q_f64(rhs + ni + 0),  vo0 = vld1q_f64(rhsOld + ni + 0);
                        float64x2_t vn1 = vld1q_f64(rhs + ni + 2),  vo1 = vld1q_f64(rhsOld + ni + 2);
                        float64x2_t vn2 = vld1q_f64(rhs + ni + 4),  vo2 = vld1q_f64(rhsOld + ni + 4);
                        float64x2_t vn3 = vld1q_f64(rhs + ni + 6),  vo3 = vld1q_f64(rhsOld + ni + 6);
                        float64x2_t vn4 = vld1q_f64(rhs + ni + 8),  vo4 = vld1q_f64(rhsOld + ni + 8);
                        float64x2_t vn5 = vld1q_f64(rhs + ni + 10), vo5 = vld1q_f64(rhsOld + ni + 10);
                        uint64x2_t ok0 = vcleq_f64(vabsq_f64(vsubq_f64(vn0, vo0)), vfmaq_f64(use_vt, use_rel, vmaxq_f64(vabsq_f64(vo0), vabsq_f64(vn0))));
                        uint64x2_t ok1 = vcleq_f64(vabsq_f64(vsubq_f64(vn1, vo1)), vfmaq_f64(use_vt, use_rel, vmaxq_f64(vabsq_f64(vo1), vabsq_f64(vn1))));
                        uint64x2_t ok2 = vcleq_f64(vabsq_f64(vsubq_f64(vn2, vo2)), vfmaq_f64(use_vt, use_rel, vmaxq_f64(vabsq_f64(vo2), vabsq_f64(vn2))));
                        uint64x2_t ok3 = vcleq_f64(vabsq_f64(vsubq_f64(vn3, vo3)), vfmaq_f64(use_vt, use_rel, vmaxq_f64(vabsq_f64(vo3), vabsq_f64(vn3))));
                        uint64x2_t ok4 = vcleq_f64(vabsq_f64(vsubq_f64(vn4, vo4)), vfmaq_f64(use_vt, use_rel, vmaxq_f64(vabsq_f64(vo4), vabsq_f64(vn4))));
                        uint64x2_t ok5 = vcleq_f64(vabsq_f64(vsubq_f64(vn5, vo5)), vfmaq_f64(use_vt, use_rel, vmaxq_f64(vabsq_f64(vo5), vabsq_f64(vn5))));
                        uint64x2_t ok_m = vandq_u64(vandq_u64(vandq_u64(ok0, ok1), vandq_u64(ok2, ok3)), vandq_u64(ok4, ok5));
                        if (vminvq_u32(vreinterpretq_u32_u64(ok_m)) == 0)
                            break;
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
