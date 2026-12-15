/* ========================================================================== */
/* === KLU_refactor ========================================================= */
/* ========================================================================== */

/* Factor the matrix, after ordering and analyzing it with KLU_analyze, and
 * factoring it once with KLU_factor.  This routine cannot do any numerical
 * pivoting.  The pattern of the input matrix (Ap, Ai) must be identical to
 * the pattern given to KLU_factor.
 */

#include <string.h>
#include <stdint.h>
#include "klu_internal.h"
#include "ngspice/opt_omp.h"
#if NGSPICE_OPT_SIMD && ARCH_HAS_NEON
#include <arm_neon.h>
#endif
#if !defined(COMPLEX) && !defined(DLONG) && NGSPICE_OPT_KLU_PAR
#include <omp.h>
#define KLU_REFACTOR_SPIN_PAUSE(cnt) do { \
    ++(cnt) ; \
    ngspice_cpu_relax ((unsigned int)(cnt), 2047u) ; \
} while (0)
#if defined(__linux__)
#include <sys/mman.h>
#endif
#endif
#define KLU_REF_HEAL_AFFINITY() ngspice_heal_thread_affinity ()
#include "klu_sptrsv.h"
#include "klu_jit_x64.h"
#include "klu_dense_tail_host.h"

#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
static inline void klu_scatter_sub (double * restrict Xr, const Int * restrict Lir,
                                    const double * restrict Lxr, double ujk, Int llen)
{
    Int p = 0 ;
#if NGSPICE_OPT_SIMD && ARCH_HAS_NEON
    /* 12-way unrolled indirect scatter saturates Cortex-X925's 6 FP pipes + 4 load pipes */
    for ( ; p + 11 < llen ; p += 12)
    {
        Int i0 = Lir [p],     i1 = Lir [p + 1], i2 = Lir [p + 2],  i3 = Lir [p + 3] ;
        Int i4 = Lir [p + 4], i5 = Lir [p + 5], i6 = Lir [p + 6],  i7 = Lir [p + 7] ;
        Int i8 = Lir [p + 8], i9 = Lir [p + 9], i10 = Lir [p + 10], i11 = Lir [p + 11] ;
        double x0  = Xr [i0]  - Lxr [p]      * ujk ;
        double x1  = Xr [i1]  - Lxr [p + 1]  * ujk ;
        double x2  = Xr [i2]  - Lxr [p + 2]  * ujk ;
        double x3  = Xr [i3]  - Lxr [p + 3]  * ujk ;
        double x4  = Xr [i4]  - Lxr [p + 4]  * ujk ;
        double x5  = Xr [i5]  - Lxr [p + 5]  * ujk ;
        double x6  = Xr [i6]  - Lxr [p + 6]  * ujk ;
        double x7  = Xr [i7]  - Lxr [p + 7]  * ujk ;
        double x8  = Xr [i8]  - Lxr [p + 8]  * ujk ;
        double x9  = Xr [i9]  - Lxr [p + 9]  * ujk ;
        double x10 = Xr [i10] - Lxr [p + 10] * ujk ;
        double x11 = Xr [i11] - Lxr [p + 11] * ujk ;
        Xr [i0] = x0 ; Xr [i1] = x1 ; Xr [i2]  = x2 ;  Xr [i3]  = x3 ;
        Xr [i4] = x4 ; Xr [i5] = x5 ; Xr [i6]  = x6 ;  Xr [i7]  = x7 ;
        Xr [i8] = x8 ; Xr [i9] = x9 ; Xr [i10] = x10 ; Xr [i11] = x11 ;
    }
#else
    for ( ; p + 7 < llen ; p += 8)
    {
        Int i0 = Lir [p],     i1 = Lir [p + 1], i2 = Lir [p + 2], i3 = Lir [p + 3] ;
        Int i4 = Lir [p + 4], i5 = Lir [p + 5], i6 = Lir [p + 6], i7 = Lir [p + 7] ;
        double x0 = Xr [i0] - Lxr [p]     * ujk ;
        double x1 = Xr [i1] - Lxr [p + 1] * ujk ;
        double x2 = Xr [i2] - Lxr [p + 2] * ujk ;
        double x3 = Xr [i3] - Lxr [p + 3] * ujk ;
        double x4 = Xr [i4] - Lxr [p + 4] * ujk ;
        double x5 = Xr [i5] - Lxr [p + 5] * ujk ;
        double x6 = Xr [i6] - Lxr [p + 6] * ujk ;
        double x7 = Xr [i7] - Lxr [p + 7] * ujk ;
        Xr [i0] = x0 ; Xr [i1] = x1 ; Xr [i2] = x2 ; Xr [i3] = x3 ;
        Xr [i4] = x4 ; Xr [i5] = x5 ; Xr [i6] = x6 ; Xr [i7] = x7 ;
    }
#endif
    for ( ; p + 3 < llen ; p += 4)
    {
        Int i0 = Lir [p], i1 = Lir [p + 1], i2 = Lir [p + 2], i3 = Lir [p + 3] ;
        double x0 = Xr [i0] - Lxr [p]     * ujk ;
        double x1 = Xr [i1] - Lxr [p + 1] * ujk ;
        double x2 = Xr [i2] - Lxr [p + 2] * ujk ;
        double x3 = Xr [i3] - Lxr [p + 3] * ujk ;
        Xr [i0] = x0 ; Xr [i1] = x1 ; Xr [i2] = x2 ; Xr [i3] = x3 ;
    }
    for ( ; p < llen ; p++)
    {
        Xr [Lir [p]] -= Lxr [p] * ujk ;
    }
}
#endif

#if !defined(COMPLEX) && !defined(DLONG) && NGSPICE_OPT_KLU_PAR

static inline uint64_t klu_dbl_bits (double x)
{
    uint64_t u ;
    memcpy (&u, &x, sizeof (u)) ;
    return u ;
}

static double *klu_alloc_zeroed_huge (size_t n_doubles)
{
    size_t bytes = (n_doubles > 0 ? n_doubles : 1u) * sizeof (double) ;
#if defined(__linux__)
    if (bytes >= ((size_t) 2u << 20))
    {
        void *p = NULL ;
        if (posix_memalign (&p, (size_t) 2u << 20, bytes) == 0 && p != NULL)
        {
#ifdef MADV_HUGEPAGE
            (void) madvise (p, bytes, MADV_HUGEPAGE) ;
#endif
            memset (p, 0, bytes) ;
            return (double *) p ;
        }
    }
#endif
    return (double *) calloc (n_doubles > 0 ? n_doubles : 1u, sizeof (double)) ;
}

static inline void klu_scatter_sub_sorted (double * restrict Xr, const Int * restrict Lir,
                                           const double * restrict Lxr, double ujk, Int llen)
{
    Int p = 0 ;
#if NGSPICE_OPT_SIMD && ARCH_HAS_NEON
    if (llen >= 2)
    {
        const float64x2_t vu = vdupq_n_f64 (ujk) ;
        while (p + 11 < llen)
        {
            Int i0 = Lir [p] ;
            if (Lir [p + 11] - i0 == 11)
            {
                do
                {
                    double * restrict xp = Xr + i0 ;
                    const double * restrict lp = Lxr + p ;
                    float64x2_t x0 = vld1q_f64 (xp + 0),  l0 = vld1q_f64 (lp + 0) ;
                    float64x2_t x1 = vld1q_f64 (xp + 2),  l1 = vld1q_f64 (lp + 2) ;
                    float64x2_t x2 = vld1q_f64 (xp + 4),  l2 = vld1q_f64 (lp + 4) ;
                    float64x2_t x3 = vld1q_f64 (xp + 6),  l3 = vld1q_f64 (lp + 6) ;
                    float64x2_t x4 = vld1q_f64 (xp + 8),  l4 = vld1q_f64 (lp + 8) ;
                    float64x2_t x5 = vld1q_f64 (xp + 10), l5 = vld1q_f64 (lp + 10) ;
                    x0 = vfmsq_f64 (x0, l0, vu) ;
                    x1 = vfmsq_f64 (x1, l1, vu) ;
                    x2 = vfmsq_f64 (x2, l2, vu) ;
                    x3 = vfmsq_f64 (x3, l3, vu) ;
                    x4 = vfmsq_f64 (x4, l4, vu) ;
                    x5 = vfmsq_f64 (x5, l5, vu) ;
                    vst1q_f64 (xp + 0,  x0) ;
                    vst1q_f64 (xp + 2,  x1) ;
                    vst1q_f64 (xp + 4,  x2) ;
                    vst1q_f64 (xp + 6,  x3) ;
                    vst1q_f64 (xp + 8,  x4) ;
                    vst1q_f64 (xp + 10, x5) ;
                    p += 12 ;
                    if (p + 11 >= llen) break ;
                    i0 = Lir [p] ;
                } while (Lir [p + 11] - i0 == 11) ;
                continue ;
            }
            if (Lir [p + 7] - i0 == 7)
            {
                double * restrict xp = Xr + i0 ;
                const double * restrict lp = Lxr + p ;
                float64x2_t x0 = vfmsq_f64 (vld1q_f64 (xp + 0), vld1q_f64 (lp + 0), vu) ;
                float64x2_t x1 = vfmsq_f64 (vld1q_f64 (xp + 2), vld1q_f64 (lp + 2), vu) ;
                float64x2_t x2 = vfmsq_f64 (vld1q_f64 (xp + 4), vld1q_f64 (lp + 4), vu) ;
                float64x2_t x3 = vfmsq_f64 (vld1q_f64 (xp + 6), vld1q_f64 (lp + 6), vu) ;
                vst1q_f64 (xp + 0, x0) ;
                vst1q_f64 (xp + 2, x1) ;
                vst1q_f64 (xp + 4, x2) ;
                vst1q_f64 (xp + 6, x3) ;
                p += 8 ;
                continue ;
            }
            if (Lir [p + 3] - i0 == 3)
            {
                double * restrict xp = Xr + i0 ;
                const double * restrict lp = Lxr + p ;
                float64x2_t x0 = vfmsq_f64 (vld1q_f64 (xp + 0), vld1q_f64 (lp + 0), vu) ;
                float64x2_t x1 = vfmsq_f64 (vld1q_f64 (xp + 2), vld1q_f64 (lp + 2), vu) ;
                vst1q_f64 (xp + 0, x0) ;
                vst1q_f64 (xp + 2, x1) ;
                p += 4 ;
                continue ;
            }
            Int i1 = Lir [p + 1], i2 = Lir [p + 2], i3 = Lir [p + 3] ;
            Int i4 = Lir [p + 4], i5 = Lir [p + 5], i6 = Lir [p + 6],  i7 = Lir [p + 7] ;
            Int i8 = Lir [p + 8], i9 = Lir [p + 9], i10 = Lir [p + 10], i11 = Lir [p + 11] ;
            double x0  = Xr [i0]  - Lxr [p]      * ujk ;
            double x1  = Xr [i1]  - Lxr [p + 1]  * ujk ;
            double x2  = Xr [i2]  - Lxr [p + 2]  * ujk ;
            double x3  = Xr [i3]  - Lxr [p + 3]  * ujk ;
            double x4  = Xr [i4]  - Lxr [p + 4]  * ujk ;
            double x5  = Xr [i5]  - Lxr [p + 5]  * ujk ;
            double x6  = Xr [i6]  - Lxr [p + 6]  * ujk ;
            double x7  = Xr [i7]  - Lxr [p + 7]  * ujk ;
            double x8  = Xr [i8]  - Lxr [p + 8]  * ujk ;
            double x9  = Xr [i9]  - Lxr [p + 9]  * ujk ;
            double x10 = Xr [i10] - Lxr [p + 10] * ujk ;
            double x11 = Xr [i11] - Lxr [p + 11] * ujk ;
            Xr [i0] = x0 ; Xr [i1] = x1 ; Xr [i2]  = x2 ;  Xr [i3]  = x3 ;
            Xr [i4] = x4 ; Xr [i5] = x5 ; Xr [i6]  = x6 ;  Xr [i7]  = x7 ;
            Xr [i8] = x8 ; Xr [i9] = x9 ; Xr [i10] = x10 ; Xr [i11] = x11 ;
            p += 12 ;
        }
        while (p + 3 < llen)
        {
            Int i0 = Lir [p] ;
            if (Lir [p + 3] - i0 == 3)
            {
                double * restrict xp = Xr + i0 ;
                const double * restrict lp = Lxr + p ;
                vst1q_f64 (xp + 0, vfmsq_f64 (vld1q_f64 (xp + 0), vld1q_f64 (lp + 0), vu)) ;
                vst1q_f64 (xp + 2, vfmsq_f64 (vld1q_f64 (xp + 2), vld1q_f64 (lp + 2), vu)) ;
            }
            else
            {
                Int i1 = Lir [p + 1], i2 = Lir [p + 2], i3 = Lir [p + 3] ;
                double x0 = Xr [i0] - Lxr [p]     * ujk ;
                double x1 = Xr [i1] - Lxr [p + 1] * ujk ;
                double x2 = Xr [i2] - Lxr [p + 2] * ujk ;
                double x3 = Xr [i3] - Lxr [p + 3] * ujk ;
                Xr [i0] = x0 ; Xr [i1] = x1 ; Xr [i2] = x2 ; Xr [i3] = x3 ;
            }
            p += 4 ;
        }
        if (p + 1 < llen && Lir [p + 1] - Lir [p] == 1)
        {
            double * restrict xp = Xr + Lir [p] ;
            vst1q_f64 (xp, vfmsq_f64 (vld1q_f64 (xp), vld1q_f64 (Lxr + p), vu)) ;
            p += 2 ;
        }
    }
#else
    while (p + 7 < llen)
    {
        Int i0 = Lir [p] ;
        if (Lir [p + 7] - i0 == 7)
        {
            while (p + 31 < llen && Lir [p + 31] - Lir [p] == 31)
            {
                double * restrict xp = Xr + Lir [p] ;
                const double * restrict lp = Lxr + p ;
                for (Int m = 0 ; m < 32 ; m++)
                {
                    xp [m] -= lp [m] * ujk ;
                }
                p += 32 ;
            }
            while (p + 7 < llen && Lir [p + 7] - Lir [p] == 7)
            {
                double * restrict xp = Xr + Lir [p] ;
                const double * restrict lp = Lxr + p ;
                for (Int m = 0 ; m < 8 ; m++)
                {
                    xp [m] -= lp [m] * ujk ;
                }
                p += 8 ;
            }
            continue ;
        }
        Int i1 = Lir [p + 1], i2 = Lir [p + 2], i3 = Lir [p + 3] ;
        Int i4 = Lir [p + 4], i5 = Lir [p + 5], i6 = Lir [p + 6], i7 = Lir [p + 7] ;
        double x0 = Xr [i0] - Lxr [p]     * ujk ;
        double x1 = Xr [i1] - Lxr [p + 1] * ujk ;
        double x2 = Xr [i2] - Lxr [p + 2] * ujk ;
        double x3 = Xr [i3] - Lxr [p + 3] * ujk ;
        double x4 = Xr [i4] - Lxr [p + 4] * ujk ;
        double x5 = Xr [i5] - Lxr [p + 5] * ujk ;
        double x6 = Xr [i6] - Lxr [p + 6] * ujk ;
        double x7 = Xr [i7] - Lxr [p + 7] * ujk ;
        Xr [i0] = x0 ; Xr [i1] = x1 ; Xr [i2] = x2 ; Xr [i3] = x3 ;
        Xr [i4] = x4 ; Xr [i5] = x5 ; Xr [i6] = x6 ; Xr [i7] = x7 ;
        p += 8 ;
    }
    for ( ; p + 3 < llen ; p += 4)
    {
        Int i0 = Lir [p], i1 = Lir [p + 1], i2 = Lir [p + 2], i3 = Lir [p + 3] ;
        double x0 = Xr [i0] - Lxr [p]     * ujk ;
        double x1 = Xr [i1] - Lxr [p + 1] * ujk ;
        double x2 = Xr [i2] - Lxr [p + 2] * ujk ;
        double x3 = Xr [i3] - Lxr [p + 3] * ujk ;
        Xr [i0] = x0 ; Xr [i1] = x1 ; Xr [i2] = x2 ; Xr [i3] = x3 ;
    }
#endif
    for ( ; p < llen ; p++)
    {
        Xr [Lir [p]] -= Lxr [p] * ujk ;
    }
}

static inline void klu_scatter_delta_sorted
(
    double * restrict DX, const Int * restrict Lir,
    const double * restrict Lx_new, const double * restrict Lx_old,
    double u_new, double u_old, Int llen
)
{
    Int p = 0 ;
#if NGSPICE_OPT_SIMD && ARCH_HAS_NEON
    if (llen >= 2)
    {
        const float64x2_t vun = vdupq_n_f64 (u_new) ;
        const float64x2_t vuo = vdupq_n_f64 (u_old) ;
        while (p + 7 < llen)
        {
            Int i0 = Lir [p] ;
            if (Lir [p + 7] - i0 == 7)
            {
                do
                {
                    double * restrict xp = DX + i0 ;
                    const double * restrict ln = Lx_new + p ;
                    const double * restrict lo = Lx_old + p ;
                    float64x2_t d0 = vfmsq_f64 (vmulq_f64 (vld1q_f64 (ln + 0), vun), vld1q_f64 (lo + 0), vuo) ;
                    float64x2_t d1 = vfmsq_f64 (vmulq_f64 (vld1q_f64 (ln + 2), vun), vld1q_f64 (lo + 2), vuo) ;
                    float64x2_t d2 = vfmsq_f64 (vmulq_f64 (vld1q_f64 (ln + 4), vun), vld1q_f64 (lo + 4), vuo) ;
                    float64x2_t d3 = vfmsq_f64 (vmulq_f64 (vld1q_f64 (ln + 6), vun), vld1q_f64 (lo + 6), vuo) ;
                    vst1q_f64 (xp + 0, vsubq_f64 (vld1q_f64 (xp + 0), d0)) ;
                    vst1q_f64 (xp + 2, vsubq_f64 (vld1q_f64 (xp + 2), d1)) ;
                    vst1q_f64 (xp + 4, vsubq_f64 (vld1q_f64 (xp + 4), d2)) ;
                    vst1q_f64 (xp + 6, vsubq_f64 (vld1q_f64 (xp + 6), d3)) ;
                    p += 8 ;
                    if (p + 7 >= llen) break ;
                    i0 = Lir [p] ;
                } while (Lir [p + 7] - i0 == 7) ;
                continue ;
            }
            if (Lir [p + 3] - i0 == 3)
            {
                double * restrict xp = DX + i0 ;
                const double * restrict ln = Lx_new + p ;
                const double * restrict lo = Lx_old + p ;
                float64x2_t d0 = vfmsq_f64 (vmulq_f64 (vld1q_f64 (ln + 0), vun), vld1q_f64 (lo + 0), vuo) ;
                float64x2_t d1 = vfmsq_f64 (vmulq_f64 (vld1q_f64 (ln + 2), vun), vld1q_f64 (lo + 2), vuo) ;
                vst1q_f64 (xp + 0, vsubq_f64 (vld1q_f64 (xp + 0), d0)) ;
                vst1q_f64 (xp + 2, vsubq_f64 (vld1q_f64 (xp + 2), d1)) ;
                p += 4 ;
                continue ;
            }
            Int i1 = Lir [p + 1], i2 = Lir [p + 2], i3 = Lir [p + 3] ;
            Int i4 = Lir [p + 4], i5 = Lir [p + 5], i6 = Lir [p + 6], i7 = Lir [p + 7] ;
            double x0 = DX [i0] - (Lx_new [p]     * u_new - Lx_old [p]     * u_old) ;
            double x1 = DX [i1] - (Lx_new [p + 1] * u_new - Lx_old [p + 1] * u_old) ;
            double x2 = DX [i2] - (Lx_new [p + 2] * u_new - Lx_old [p + 2] * u_old) ;
            double x3 = DX [i3] - (Lx_new [p + 3] * u_new - Lx_old [p + 3] * u_old) ;
            double x4 = DX [i4] - (Lx_new [p + 4] * u_new - Lx_old [p + 4] * u_old) ;
            double x5 = DX [i5] - (Lx_new [p + 5] * u_new - Lx_old [p + 5] * u_old) ;
            double x6 = DX [i6] - (Lx_new [p + 6] * u_new - Lx_old [p + 6] * u_old) ;
            double x7 = DX [i7] - (Lx_new [p + 7] * u_new - Lx_old [p + 7] * u_old) ;
            DX [i0] = x0 ; DX [i1] = x1 ; DX [i2] = x2 ; DX [i3] = x3 ;
            DX [i4] = x4 ; DX [i5] = x5 ; DX [i6] = x6 ; DX [i7] = x7 ;
            p += 8 ;
        }
        if (p + 1 < llen && Lir [p + 1] - Lir [p] == 1)
        {
            double * restrict xp = DX + Lir [p] ;
            float64x2_t d0 = vfmsq_f64 (vmulq_f64 (vld1q_f64 (Lx_new + p), vun), vld1q_f64 (Lx_old + p), vuo) ;
            vst1q_f64 (xp, vsubq_f64 (vld1q_f64 (xp), d0)) ;
            p += 2 ;
        }
    }
#else
    while (p + 7 < llen)
    {
        Int i0 = Lir [p] ;
        if (Lir [p + 7] - i0 == 7)
        {
            while (p + 31 < llen && Lir [p + 31] - Lir [p] == 31)
            {
                double * restrict xp = DX + Lir [p] ;
                const double * restrict ln = Lx_new + p ;
                const double * restrict lo = Lx_old + p ;
                for (Int m = 0 ; m < 32 ; m++)
                {
                    xp [m] -= (ln [m] * u_new - lo [m] * u_old) ;
                }
                p += 32 ;
            }
            while (p + 7 < llen && Lir [p + 7] - Lir [p] == 7)
            {
                double * restrict xp = DX + Lir [p] ;
                const double * restrict ln = Lx_new + p ;
                const double * restrict lo = Lx_old + p ;
                for (Int m = 0 ; m < 8 ; m++)
                {
                    xp [m] -= (ln [m] * u_new - lo [m] * u_old) ;
                }
                p += 8 ;
            }
            continue ;
        }
        Int i1 = Lir [p + 1], i2 = Lir [p + 2], i3 = Lir [p + 3] ;
        Int i4 = Lir [p + 4], i5 = Lir [p + 5], i6 = Lir [p + 6], i7 = Lir [p + 7] ;
        double x0 = DX [i0] - (Lx_new [p]     * u_new - Lx_old [p]     * u_old) ;
        double x1 = DX [i1] - (Lx_new [p + 1] * u_new - Lx_old [p + 1] * u_old) ;
        double x2 = DX [i2] - (Lx_new [p + 2] * u_new - Lx_old [p + 2] * u_old) ;
        double x3 = DX [i3] - (Lx_new [p + 3] * u_new - Lx_old [p + 3] * u_old) ;
        double x4 = DX [i4] - (Lx_new [p + 4] * u_new - Lx_old [p + 4] * u_old) ;
        double x5 = DX [i5] - (Lx_new [p + 5] * u_new - Lx_old [p + 5] * u_old) ;
        double x6 = DX [i6] - (Lx_new [p + 6] * u_new - Lx_old [p + 6] * u_old) ;
        double x7 = DX [i7] - (Lx_new [p + 7] * u_new - Lx_old [p + 7] * u_old) ;
        DX [i0] = x0 ; DX [i1] = x1 ; DX [i2] = x2 ; DX [i3] = x3 ;
        DX [i4] = x4 ; DX [i5] = x5 ; DX [i6] = x6 ; DX [i7] = x7 ;
        p += 8 ;
    }
#endif
    for ( ; p < llen ; p++)
    {
        DX [Lir [p]] -= (Lx_new [p] * u_new - Lx_old [p] * u_old) ;
    }
}

/* ========================================================================== */
/* === Three-Tier Bit-Exact Multi-Core + Incremental KLU_refactor Engine ==== */
/* ========================================================================== */
/* Tier 0: Parallel row scaling / bitwise dirty scan, Offx+CSR, & singletons  */
/* Tier 1: LPT-scheduled independent BTF blocks & coalescence-tree subtrees   */
/* Tier 2: Dynamic pipelined wavefront + Theorem-4 r_cut separator skip       */

typedef struct
{
    Int col_start ;
    Int col_len ;
    Int sep_parent_slot_1b ;
} KLUParSubtree ;

typedef struct
{
    int kind ;          /* 0: whole block, 1: block range, 2: subtree batch */
    Int block ;         /* block index (or blk_start for kind==1) */
    Int k1 ;            /* R[block] (or blk_end for kind==1) */
    Int col_start ;     /* offset in task_cols (for kind==2) */
    Int col_len ;       /* nk (kind==0) or total col count (kind==2) */
    Int sub_start ;     /* offset in subtrees (for kind==2) */
    Int sub_cnt ;       /* subtree count (for kind==2) */
    Int sep_idx ;       /* index in ps->seps (for kind==2), or -1 */
    long long work ;
} KLUParTask ;

typedef struct
{
    Int block ;
    Int k1 ;
    Int nk ;
    Int n_sep ;
    Int *sep_cols ;             /* [n_sep] block-local column indices */
    Int *sep_up_start ;         /* [n_sep] first Ui index belonging to separator */
    Int *sep_slot_1b ;          /* [nk] 0 if subtree col, (s+1) if sep col s */
    Int *sep_parent_slot_1b ;   /* [n_sep] 1-based sep slot of tpar[sep_cols[s]], or 0 */
    uint8_t *sep_cand ;         /* [n_sep] transient tpar dirty candidate mark (maintained 0) */
    Int *active_seps ;          /* [n_sep] compact active separator indices */
    uint32_t *sep_done ;        /* [n_sep * 16] 64B cache-line isolated epochs */
    size_t *sep_ux_off ;        /* [n_sep + 1] offset of Ux(:, sep_cols[si]) in sep_Ux_prev */
    double *sep_Ux_prev ;       /* last-scattered Ux snapshot on separator columns */
    size_t *sep_a_off ;         /* [n_sep + 1] offset of A(:, sep_cols[si]) in sep_A_prev */
    double *sep_A_prev ;        /* last-scaled A snapshot on separator columns for delta-A */
    Int n_active_seps ;
    Int pad_cursor [15] ;
    Int next_sep_cursor ;       /* 64B-isolated dynamic wavefront cursor */
#ifdef KLU_HAVE_DENSE_TAIL_HOST
    KLUDenseTailHandle dense_tail ;
    Int n_active_pre ;
    int use_dense_tail ;
#endif
} KLUSepSched ;

typedef struct
{
    klu_numeric *owner ;
    Int owner_n ;
    Int owner_nblocks ;
    Int owner_lnz ;
    Int owner_unz ;
    void **owner_lubx ;
    int max_threads ;
    int li_sorted ;
    int can_fast_off ;
    size_t thr_stride ;
    double *thr_X ;             /* [max_threads * thr_stride], maintained zeroed */
    Int *Qinv ;                 /* [n] oldcol -> k_global */
    uint8_t *is_singleton ;     /* [n] 1 iff k_global is a 1x1 singleton block */
    uint32_t *col_block ;       /* [n] block index containing k_global */
    uint8_t *col_a_dirty ;      /* [n] maintained zeroed; 1 iff non-singleton col changed in Ax */
    unsigned char *col_dirty_buf ; /* [n] maintained zeroed; bit0: Lx prop, bit1: Ux, bit2: Lx lubx */
    Int *L_max_row ;            /* [n] max block-local row index in L(:, k), or -1 */
    Int *L_first_dirty_row ;    /* [n] first block-local row where Lx changed, or > nk */
    size_t *L_prev_off ;        /* [n + 1] offset of L(:, kg) in Lx_prev (n >= 100k) */
    double *Lx_prev ;           /* [total_lnz_prev] propagated Lx snapshot for delta-update */
    double *L_max_abs ;         /* [n + 1] max(1.0, max_p |Lx_prev_kg[p]|) stale-pivot guard */
    size_t total_lnz_prev ;
    int lx_prev_valid ;
    int approx_dirty ;
    Int n_single ;
    Int *single_k1 ;            /* [n_single] */
    Int n_tasks ;
    KLUParTask *tasks ;         /* LPT-sorted independent tasks */
    Int *task_cols ;            /* subtree column lists */
    Int n_subtrees ;
    KLUParSubtree *subtrees ;
    Int n_seps ;
    KLUSepSched *seps ;
    long long total_work ;
    uint32_t epoch ;
    /* Optional NGSPICE_KLU_PROF=1 telemetry */
    int prof_enabled ;
    unsigned long long prof_calls ;
    unsigned long long prof_inc_calls ;
    unsigned long long prof_zero_calls ;
    unsigned long long prof_cols_tot ;
    unsigned long long prof_cols_fac ;
    unsigned long long prof_rcut_cols ;
    unsigned long long prof_val_cut_cols ;
    unsigned long long prof_sep_skip_cols ;
    unsigned long long prof_delta_cols ;
    unsigned long long prof_delta_up_used ;
    unsigned long long prof_delta_up_tot ;
    double prof_t_scan ;
    double prof_t_t1 ;
    double prof_t_t2 ;
    double prof_t_csr ;
} KLUParSched ;

static KLUParSched **g_klu_par_table = NULL ;
static int g_klu_par_len = 0 ;
static int g_klu_par_cap = 0 ;
static volatile int g_klu_par_lock = 0 ;

static inline void klu_par_spin_lock (void)
{
    while (__atomic_test_and_set (&g_klu_par_lock, __ATOMIC_ACQUIRE))
    {
        ngspice_cpu_relax (0u, 0u) ;
    }
}

static inline void klu_par_spin_unlock (void)
{
    __atomic_clear (&g_klu_par_lock, __ATOMIC_RELEASE) ;
}

static void klu_par_sched_destroy (KLUParSched *ps)
{
    if (ps == NULL) return ;
    if (ps->prof_enabled && ps->prof_calls > 0)
    {
        fprintf (stderr,
            "[KLU_PROF] n=%d nblk=%d sing=%d tasks=%d subs=%d seps=%d(nk0=%d,nsep0=%d) work=%lld "
            "calls=%llu inc=%llu zero_dirty=%llu cols_fac=%llu/%llu (%.2f%%) "
            "rcut=%llu valcut=%llu sepskip=%llu delta=%llu(up=%llu/%llu,%.2f%%) | "
            "scan=%.3fs t1=%.3fs t2=%.3fs csr=%.3fs\n",
            (int) ps->owner_n, (int) ps->owner_nblocks, (int) ps->n_single,
            (int) ps->n_tasks, (int) ps->n_subtrees, (int) ps->n_seps,
            ps->n_seps > 0 ? (int) ps->seps [0].nk : 0,
            ps->n_seps > 0 ? (int) ps->seps [0].n_sep : 0,
            ps->total_work,
            ps->prof_calls, ps->prof_inc_calls, ps->prof_zero_calls,
            ps->prof_cols_fac, ps->prof_cols_tot,
            ps->prof_cols_tot ? (100.0 * (double) ps->prof_cols_fac / (double) ps->prof_cols_tot) : 0.0,
            ps->prof_rcut_cols, ps->prof_val_cut_cols, ps->prof_sep_skip_cols,
            ps->prof_delta_cols, ps->prof_delta_up_used, ps->prof_delta_up_tot,
            ps->prof_delta_up_tot ? (100.0 * (double) ps->prof_delta_up_used / (double) ps->prof_delta_up_tot) : 0.0,
            ps->prof_t_scan, ps->prof_t_t1, ps->prof_t_t2, ps->prof_t_csr) ;
    }
    if (ps->seps != NULL)
    {
        for (Int i = 0 ; i < ps->n_seps ; i++)
        {
            free (ps->seps [i].sep_cols) ;
            free (ps->seps [i].sep_up_start) ;
            free (ps->seps [i].sep_slot_1b) ;
            free (ps->seps [i].sep_parent_slot_1b) ;
            free (ps->seps [i].sep_cand) ;
            free (ps->seps [i].active_seps) ;
            free (ps->seps [i].sep_done) ;
            free (ps->seps [i].sep_ux_off) ;
            free (ps->seps [i].sep_Ux_prev) ;
            free (ps->seps [i].sep_a_off) ;
            free (ps->seps [i].sep_A_prev) ;
#ifdef KLU_HAVE_DENSE_TAIL_HOST
            klu_dense_tail_free (&ps->seps [i].dense_tail) ;
#endif
        }
        free (ps->seps) ;
    }
    free (ps->thr_X) ;
    free (ps->Qinv) ;
    free (ps->is_singleton) ;
    free (ps->col_block) ;
    free (ps->col_a_dirty) ;
    free (ps->col_dirty_buf) ;
    free (ps->L_max_row) ;
    free (ps->L_first_dirty_row) ;
    free (ps->L_prev_off) ;
    free (ps->Lx_prev) ;
    free (ps->L_max_abs) ;
    free (ps->single_k1) ;
    free (ps->tasks) ;
    free (ps->task_cols) ;
    free (ps->subtrees) ;
    free (ps) ;
}

static void klu_par_invalidate_lx_prev (klu_numeric *Numeric)
{
    if (Numeric == NULL) return ;
    klu_par_spin_lock () ;
    for (int i = 0 ; i < g_klu_par_len ; i++)
    {
        if (g_klu_par_table [i]->owner == Numeric)
        {
            g_klu_par_table [i]->lx_prev_valid = 0 ;
            g_klu_par_table [i]->approx_dirty = 0 ;
#ifdef KLU_HAVE_DENSE_TAIL_HOST
            for (Int gi = 0 ; gi < g_klu_par_table [i]->n_seps ; gi++)
                klu_dense_tail_invalidate (&g_klu_par_table [i]->seps [gi].dense_tail) ;
#endif
            break ;
        }
    }
    klu_par_spin_unlock () ;
}

int klu_par_refactor_is_approx (klu_numeric *Numeric)
{
    if (Numeric == NULL) return 0 ;
    int res = 0 ;
    klu_par_spin_lock () ;
    for (int i = 0 ; i < g_klu_par_len ; i++)
    {
        if (g_klu_par_table [i]->owner == Numeric)
        {
            res = g_klu_par_table [i]->approx_dirty ;
            break ;
        }
    }
    klu_par_spin_unlock () ;
    return res ;
}

void klu_par_refactor_free (klu_numeric *Numeric)
{
    if (Numeric == NULL) return ;
    KLUParSched *victim = NULL ;
    klu_par_spin_lock () ;
    for (int i = 0 ; i < g_klu_par_len ; i++)
    {
        if (g_klu_par_table [i]->owner == Numeric)
        {
            victim = g_klu_par_table [i] ;
            g_klu_par_table [i] = g_klu_par_table [--g_klu_par_len] ;
            break ;
        }
    }
    klu_par_spin_unlock () ;
    klu_par_sched_destroy (victim) ;
}

static inline Int klu_uf_find (Int *uf, Int x)
{
    Int r = x ;
    while (uf [r] != r) r = uf [r] ;
    while (uf [x] != r) { Int nx = uf [x] ; uf [x] = r ; x = nx ; }
    return r ;
}

static int klu_cmp_task_desc (const void *a, const void *b)
{
    long long wa = ((const KLUParTask *) a)->work ;
    long long wb = ((const KLUParTask *) b)->work ;
    return (wb > wa) - (wb < wa) ;
}

static KLUParSched *klu_par_sched_build (KLU_symbolic *Symbolic, KLU_numeric *Numeric, int init_threads)
{
    KLUParSched *ps = (KLUParSched *) calloc (1, sizeof (KLUParSched)) ;
    if (ps == NULL) return NULL ;

    ps->owner = Numeric ;
    ps->owner_n = Numeric->n ;
    ps->owner_nblocks = Numeric->nblocks ;
    ps->owner_lnz = Numeric->lnz ;
    ps->owner_unz = Numeric->unz ;
    ps->owner_lubx = Numeric->LUbx ;
    ps->max_threads = (init_threads > 1) ? init_threads : 2 ;
    ps->thr_stride = (((size_t) Symbolic->maxblock + 15u) & ~15u) ;
    if (ps->thr_stride < 16u) ps->thr_stride = 16u ;
    ps->thr_X = klu_alloc_zeroed_huge ((size_t) ps->max_threads * ps->thr_stride) ;
    ps->epoch = 1 ;

    Int n = Symbolic->n ;
    Int nblocks = Symbolic->nblocks ;
    const Int *R = Symbolic->R ;
    const Int *Q = Symbolic->Q ;
    Unit **LUbx = (Unit **) Numeric->LUbx ;

    ps->prof_enabled = (getenv ("NGSPICE_KLU_PROF") != NULL) ? 1 : 0 ;
    ps->can_fast_off = (Numeric->Offp != NULL && Numeric->Offp [n] == Numeric->ref_poff) ? 1 : 0 ;

    ps->Qinv              = (Int *) malloc ((size_t) (n + 1) * sizeof (Int)) ;
    ps->is_singleton      = (uint8_t *) calloc ((size_t) (n + 1), sizeof (uint8_t)) ;
    ps->col_block         = (uint32_t *) malloc ((size_t) (n + 1) * sizeof (uint32_t)) ;
    ps->col_a_dirty       = (uint8_t *) calloc ((size_t) (n + 1), sizeof (uint8_t)) ;
    ps->col_dirty_buf     = (unsigned char *) calloc ((size_t) (n + 1), sizeof (unsigned char)) ;
    ps->L_max_row         = (Int *) malloc ((size_t) (n + 1) * sizeof (Int)) ;
    ps->L_first_dirty_row = (Int *) malloc ((size_t) (n + 1) * sizeof (Int)) ;
    ps->single_k1         = (Int *) malloc ((size_t) (nblocks + 1) * sizeof (Int)) ;
    Int cap_tasks         = (nblocks > 256 ? nblocks / 4 : 64) + 512 ;
    ps->tasks             = (KLUParTask *) malloc ((size_t) cap_tasks * sizeof (KLUParTask)) ;
    Int cap_tcols         = n + 16 ;
    ps->task_cols         = (Int *) malloc ((size_t) cap_tcols * sizeof (Int)) ;
    Int cap_subs          = (n > 1024 ? n / 8 : 128) + 64 ;
    ps->subtrees          = (KLUParSubtree *) malloc ((size_t) cap_subs * sizeof (KLUParSubtree)) ;
    ps->seps              = (KLUSepSched *) calloc ((size_t) (nblocks + 1), sizeof (KLUSepSched)) ;

    if (ps->thr_X == NULL || ps->Qinv == NULL || ps->is_singleton == NULL ||
        ps->col_block == NULL || ps->col_a_dirty == NULL || ps->col_dirty_buf == NULL ||
        ps->L_max_row == NULL || ps->L_first_dirty_row == NULL ||
        ps->single_k1 == NULL || ps->tasks == NULL || ps->task_cols == NULL ||
        ps->subtrees == NULL || ps->seps == NULL)
    {
        klu_par_sched_destroy (ps) ;
        return NULL ;
    }

    for (Int k = 0 ; k < n ; k++)
    {
        ps->Qinv [Q [k]] = k ;
        ps->L_max_row [k] = -1 ;
        ps->L_first_dirty_row [k] = n + 1 ;
    }

    int all_sorted = 1 ;
    Int n_tcols = 0 ;
    long long total_work = 0 ;
    Int range_b0 = -1 ;
    long long range_work = 0 ;

    for (Int b = 0 ; b < nblocks ; b++)
    {
        Int k1 = R [b], nk = R [b + 1] - k1 ;
        for (Int k = 0 ; k < nk ; k++) ps->col_block [k1 + k] = (uint32_t) b ;
        if (nk == 1)
        {
            ps->is_singleton [k1] = 1 ;
            ps->single_k1 [ps->n_single++] = k1 ;
            total_work += 2 ;
            continue ;
        }

        const Int *Lip  = Numeric->Lip  + k1 ;
        const Int *Llen = Numeric->Llen + k1 ;
        const Int *Uip  = Numeric->Uip  + k1 ;
        const Int *Ulen = Numeric->Ulen + k1 ;
        Unit *LU = LUbx [b] ;
        long long bw = 0 ;
        for (Int k = 0 ; k < nk ; k++)
        {
            Int *Ui, *Li, ulen, llen ;
            double *Ux, *Lx ;
            GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
            (void) Ux ;
            GET_POINTER (LU, Lip, Llen, Li, Lx, k, llen) ;
            (void) Lx ;
            if (llen > 0)
            {
                ps->L_max_row [k1 + k] = Li [llen - 1] ;
                if (all_sorted)
                {
                    for (Int p = 0 ; p + 1 < llen ; p++)
                    {
                        if (Li [p] >= Li [p + 1]) { all_sorted = 0 ; break ; }
                    }
                }
            }
            if (all_sorted)
            {
                for (Int up = 0 ; up + 1 < ulen ; up++)
                {
                    if (Ui [up] >= Ui [up + 1]) { all_sorted = 0 ; break ; }
                }
            }
            long long cw = 2 + llen + ulen ;
            for (Int up = 0 ; up < ulen ; up++) cw += Llen [Ui [up]] ;
            bw += cw ;
        }
        total_work += bw ;

        /* Coalesce consecutive small multi-node blocks into >=32k-op ranges */
        if (nk < 2048 && bw < 32768)
        {
            if (range_b0 < 0) range_b0 = b ;
            range_work += bw ;
            if (range_work >= 32768)
            {
                if (ps->n_tasks >= cap_tasks)
                {
                    cap_tasks *= 2 ;
                    ps->tasks = (KLUParTask *) realloc (ps->tasks, (size_t) cap_tasks * sizeof (KLUParTask)) ;
                }
                ps->tasks [ps->n_tasks++] = (KLUParTask) { 1, range_b0, b + 1, 0, 0, 0, 0, -1, range_work } ;
                range_b0 = -1 ;
                range_work = 0 ;
            }
            continue ;
        }

        if (range_b0 >= 0)
        {
            if (ps->n_tasks >= cap_tasks)
            {
                cap_tasks *= 2 ;
                ps->tasks = (KLUParTask *) realloc (ps->tasks, (size_t) cap_tasks * sizeof (KLUParTask)) ;
            }
            ps->tasks [ps->n_tasks++] = (KLUParTask) { 1, range_b0, b, 0, 0, 0, 0, -1, range_work } ;
            range_b0 = -1 ;
            range_work = 0 ;
        }

        if (nk < 2048 || bw < 200000)
        {
            if (ps->n_tasks >= cap_tasks)
            {
                cap_tasks *= 2 ;
                ps->tasks = (KLUParTask *) realloc (ps->tasks, (size_t) cap_tasks * sizeof (KLUParTask)) ;
            }
            ps->tasks [ps->n_tasks++] = (KLUParTask) { 0, b, k1, -1, nk, 0, 0, -1, bw } ;
            continue ;
        }

        /* Giant block: build exact column coalescence forest & separator */
        Int *uf     = (Int *) malloc ((size_t) nk * sizeof (Int)) ;
        Int *tpar   = (Int *) malloc ((size_t) nk * sizeof (Int)) ;
        long long *subw = (long long *) malloc ((size_t) nk * sizeof (long long)) ;
        Int *root_of = (Int *) malloc ((size_t) nk * sizeof (Int)) ;
        if (uf == NULL || tpar == NULL || subw == NULL || root_of == NULL)
        {
            free (uf) ; free (tpar) ; free (subw) ; free (root_of) ;
            if (ps->n_tasks >= cap_tasks)
            {
                cap_tasks *= 2 ;
                ps->tasks = (KLUParTask *) realloc (ps->tasks, (size_t) cap_tasks * sizeof (KLUParTask)) ;
            }
            ps->tasks [ps->n_tasks++] = (KLUParTask) { 0, b, k1, -1, nk, 0, 0, -1, bw } ;
            continue ;
        }

        for (Int k = 0 ; k < nk ; k++)
        {
            Int *Ui, ulen ;
            double *Ux ;
            GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
            (void) Ux ;
            long long w = 2 + Llen [k] + ulen ;
            uf [k] = k ;
            tpar [k] = -1 ;
            subw [k] = 0 ;
            for (Int up = 0 ; up < ulen ; up++)
            {
                Int j = Ui [up] ;
                w += Llen [j] ;
                Int r = klu_uf_find (uf, j) ;
                if (r != k)
                {
                    tpar [r] = k ;
                    uf [r] = k ;
                    subw [k] += subw [r] ;
                }
            }
            subw [k] += w ;
        }

        long long thresh = bw / 256 ;
        if (thresh > 1000000LL) thresh = 1000000LL ;
        if (thresh < 8192LL) thresh = 8192LL ;

        Int n_sep = 0 ;
        for (Int k = nk - 1 ; k >= 0 ; k--)
        {
            if (subw [k] > thresh)
            {
                root_of [k] = -1 ;
                n_sep++ ;
            }
            else if (tpar [k] == -1 || subw [tpar [k]] > thresh)
            {
                root_of [k] = k ;
            }
            else
            {
                root_of [k] = root_of [tpar [k]] ;
            }
        }

        Int cur_sep_idx = -1 ;
        KLUSepSched *ss = NULL ;
        if (n_sep > 0)
        {
            cur_sep_idx = ps->n_seps++ ;
            ss = &ps->seps [cur_sep_idx] ;
            ss->block = b ;
            ss->k1 = k1 ;
            ss->nk = nk ;
            ss->n_sep = n_sep ;
            ss->sep_cols            = (Int *) malloc ((size_t) n_sep * sizeof (Int)) ;
            ss->sep_up_start        = (Int *) malloc ((size_t) n_sep * sizeof (Int)) ;
            ss->sep_slot_1b         = (Int *) calloc ((size_t) nk, sizeof (Int)) ;
            ss->sep_parent_slot_1b  = (Int *) calloc ((size_t) n_sep, sizeof (Int)) ;
            ss->sep_cand            = (uint8_t *) calloc ((size_t) n_sep, sizeof (uint8_t)) ;
            ss->active_seps         = (Int *) malloc ((size_t) n_sep * sizeof (Int)) ;
            ss->sep_done            = (uint32_t *) calloc ((size_t) n_sep * 16u, sizeof (uint32_t)) ;
            Int s = 0 ;
            for (Int k = 0 ; k < nk ; k++)
            {
                if (root_of [k] < 0)
                {
                    ss->sep_cols [s] = k ;
                    ss->sep_slot_1b [k] = s + 1 ;
                    s++ ;
                }
            }
            for (Int si = 0 ; si < n_sep ; si++)
            {
                Int k = ss->sep_cols [si] ;
                Int par = tpar [k] ;
                ss->sep_parent_slot_1b [si] = (par >= 0) ? ss->sep_slot_1b [par] : 0 ;
                Int *Ui, ulen ;
                double *Ux ;
                GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
                (void) Ux ;
                Int fst = ulen ;
                for (Int up = 0 ; up < ulen ; up++)
                {
                    if (ss->sep_slot_1b [Ui [up]] > 0) { fst = up ; break ; }
                }
                ss->sep_up_start [si] = fst ;
            }
#ifdef KLU_HAVE_DENSE_TAIL_HOST
            (void) klu_dense_tail_build_handle (
                &ss->dense_tail, LU, Lip, Llen, Uip, Ulen,
                nk, n_sep, ss->sep_cols, all_sorted, ps->max_threads) ;
#endif
        }

        Int *root_cnt   = (Int *) calloc ((size_t) nk, sizeof (Int)) ;
        Int *root_off   = (Int *) malloc ((size_t) nk * sizeof (Int)) ;
        Int *roots_list = (Int *) malloc ((size_t) nk * sizeof (Int)) ;
        for (Int k = 0 ; k < nk ; k++)
        {
            if (root_of [k] >= 0) root_cnt [root_of [k]]++ ;
        }
        Int n_roots = 0, cur_off = 0 ;
        for (Int r = 0 ; r < nk ; r++)
        {
            if (root_cnt [r] > 0)
            {
                root_off [r] = cur_off ;
                cur_off += root_cnt [r] ;
                roots_list [n_roots++] = r ;
            }
        }
        Int *grouped  = (Int *) malloc ((size_t) (cur_off + 1) * sizeof (Int)) ;
        Int *fill_ptr = (Int *) malloc ((size_t) nk * sizeof (Int)) ;
        memcpy (fill_ptr, root_off, (size_t) nk * sizeof (Int)) ;
        for (Int k = 0 ; k < nk ; k++)
        {
            Int r = root_of [k] ;
            if (r >= 0) grouped [fill_ptr [r]++] = k ;
        }

        Int batch_start = n_tcols, batch_len = 0 ;
        Int batch_sub_start = ps->n_subtrees, batch_sub_cnt = 0 ;
        long long batch_work = 0 ;
        for (Int ri = 0 ; ri < n_roots ; ri++)
        {
            Int r = roots_list [ri] ;
            Int cnt = root_cnt [r] ;
            long long rw = subw [r] ;
            if (n_tcols + cnt >= cap_tcols)
            {
                cap_tcols = (cap_tcols + cnt) * 2 ;
                ps->task_cols = (Int *) realloc (ps->task_cols, (size_t) cap_tcols * sizeof (Int)) ;
            }
            if (ps->n_subtrees >= cap_subs)
            {
                cap_subs *= 2 ;
                ps->subtrees = (KLUParSubtree *) realloc (ps->subtrees, (size_t) cap_subs * sizeof (KLUParSubtree)) ;
            }
            Int par = tpar [r] ;
            Int pslot = (par >= 0 && ss != NULL) ? ss->sep_slot_1b [par] : 0 ;
            ps->subtrees [ps->n_subtrees++] = (KLUParSubtree) { n_tcols, cnt, pslot } ;
            memcpy (ps->task_cols + n_tcols, grouped + root_off [r], (size_t) cnt * sizeof (Int)) ;
            n_tcols += cnt ;
            batch_len += cnt ;
            batch_sub_cnt++ ;
            batch_work += rw ;
            if (batch_work >= 32768 || ri == n_roots - 1)
            {
                if (ps->n_tasks >= cap_tasks)
                {
                    cap_tasks *= 2 ;
                    ps->tasks = (KLUParTask *) realloc (ps->tasks, (size_t) cap_tasks * sizeof (KLUParTask)) ;
                }
                ps->tasks [ps->n_tasks++] = (KLUParTask) {
                    2, b, k1, batch_start, batch_len,
                    batch_sub_start, batch_sub_cnt, cur_sep_idx, batch_work
                } ;
                batch_start = n_tcols ;
                batch_len = 0 ;
                batch_sub_start = ps->n_subtrees ;
                batch_sub_cnt = 0 ;
                batch_work = 0 ;
            }
        }

        free (uf) ; free (tpar) ; free (subw) ; free (root_of) ;
        free (root_cnt) ; free (root_off) ; free (roots_list) ;
        free (grouped) ; free (fill_ptr) ;
    }

    if (range_b0 >= 0)
    {
        if (ps->n_tasks >= cap_tasks)
        {
            cap_tasks *= 2 ;
            ps->tasks = (KLUParTask *) realloc (ps->tasks, (size_t) cap_tasks * sizeof (KLUParTask)) ;
        }
        ps->tasks [ps->n_tasks++] = (KLUParTask) { 1, range_b0, nblocks, 0, 0, 0, 0, -1, range_work } ;
    }

    if (ps->n_tasks > 1)
    {
        qsort (ps->tasks, (size_t) ps->n_tasks, sizeof (KLUParTask), klu_cmp_task_desc) ;
    }
    ps->li_sorted = all_sorted ;
    ps->total_work = total_work ;

    int want_lx_prev = (((n >= 32768 && total_work >= 5000000LL) ||
                         (n >= 100000 && total_work >= 500000000LL)) ||
                        getenv ("NGSPICE_KLU_INC_REL_FORCE") != NULL) ? 1 : 0 ;
    if (want_lx_prev)
    {
        ps->L_prev_off = (size_t *) malloc ((size_t) (n + 1) * sizeof (size_t)) ;
        if (ps->L_prev_off != NULL)
        {
            size_t loff = 0 ;
            for (Int b = 0 ; b < nblocks ; b++)
            {
                Int k1 = R [b], nk = R [b + 1] - k1 ;
                if (nk == 1)
                {
                    ps->L_prev_off [k1] = loff ;
                }
                else
                {
                    for (Int k = 0 ; k < nk ; k++)
                    {
                        ps->L_prev_off [k1 + k] = loff ;
                        Int llen_k = Numeric->Llen [k1 + k] ;
                        if (llen_k > 0) loff += (size_t) llen_k ;
                    }
                }
            }
            ps->L_prev_off [n] = loff ;
            ps->total_lnz_prev = loff ;
            ps->Lx_prev = klu_alloc_zeroed_huge (loff > 0 ? loff : 1u) ;
            ps->L_max_abs = (double *) malloc ((size_t) (n + 1) * sizeof (double)) ;
            if (ps->Lx_prev == NULL || ps->L_max_abs == NULL)
            {
                free (ps->L_prev_off) ;
                free (ps->Lx_prev) ;
                free (ps->L_max_abs) ;
                ps->L_prev_off = NULL ;
                ps->Lx_prev = NULL ;
                ps->L_max_abs = NULL ;
                ps->total_lnz_prev = 0 ;
            }
            else
            {
                for (Int k = 0 ; k <= n ; k++) ps->L_max_abs [k] = 1.0 ;
                for (Int gi = 0 ; gi < ps->n_seps ; gi++)
                {
                    KLUSepSched *ss = &ps->seps [gi] ;
                    Int k1_s = ss->k1, n_sep = ss->n_sep ;
                    ss->sep_ux_off = (size_t *) malloc ((size_t) (n_sep + 1) * sizeof (size_t)) ;
                    if (ss->sep_ux_off == NULL) continue ;
                    size_t uoff = 0 ;
                    for (Int si = 0 ; si < n_sep ; si++)
                    {
                        ss->sep_ux_off [si] = uoff ;
                        Int ulen_s = Numeric->Ulen [k1_s + ss->sep_cols [si]] ;
                        if (ulen_s > 0) uoff += (size_t) ulen_s ;
                    }
                    ss->sep_ux_off [n_sep] = uoff ;
                    ss->sep_Ux_prev = klu_alloc_zeroed_huge (uoff > 0 ? uoff : 1u) ;
                    if (ss->sep_Ux_prev == NULL)
                    {
                        free (ss->sep_ux_off) ;
                        ss->sep_ux_off = NULL ;
                    }
                    if (Numeric->ref_blk_col != NULL)
                    {
                        ss->sep_a_off = (size_t *) malloc ((size_t) (n_sep + 1) * sizeof (size_t)) ;
                        if (ss->sep_a_off != NULL)
                        {
                            size_t aoff = 0 ;
                            for (Int si = 0 ; si < n_sep ; si++)
                            {
                                ss->sep_a_off [si] = aoff ;
                                Int gk = k1_s + ss->sep_cols [si] ;
                                Int alen_s = Numeric->ref_blk_col [gk + 1] - Numeric->ref_blk_col [gk] ;
                                if (alen_s > 0) aoff += (size_t) alen_s ;
                            }
                            ss->sep_a_off [n_sep] = aoff ;
                            ss->sep_A_prev = klu_alloc_zeroed_huge (aoff > 0 ? aoff : 1u) ;
                            if (ss->sep_A_prev == NULL)
                            {
                                free (ss->sep_a_off) ;
                                ss->sep_a_off = NULL ;
                            }
                        }
                    }
                }
            }
        }
    }

    return ps ;
}

static KLUParSched *klu_par_sched_get_or_create (KLU_symbolic *Symbolic, KLU_numeric *Numeric, int req_threads)
{
    KLUParSched *found = NULL ;
    KLUParSched *stale = NULL ;

    klu_par_spin_lock () ;
    for (int i = 0 ; i < g_klu_par_len ; i++)
    {
        KLUParSched *cand = g_klu_par_table [i] ;
        if (cand->owner == Numeric)
        {
            if (cand->owner_n == Numeric->n &&
                cand->owner_nblocks == Numeric->nblocks &&
                cand->owner_lnz == Numeric->lnz &&
                cand->owner_unz == Numeric->unz &&
                cand->owner_lubx == Numeric->LUbx)
            {
                found = cand ;
            }
            else
            {
                stale = cand ;
                g_klu_par_table [i] = g_klu_par_table [--g_klu_par_len] ;
            }
            break ;
        }
    }
    klu_par_spin_unlock () ;

    if (stale != NULL)
    {
        klu_par_sched_destroy (stale) ;
    }

    if (found == NULL)
    {
        found = klu_par_sched_build (Symbolic, Numeric, req_threads) ;
        if (found == NULL) return NULL ;
        klu_par_spin_lock () ;
        if (g_klu_par_len >= g_klu_par_cap)
        {
            int ncap = (g_klu_par_cap == 0) ? 16 : (g_klu_par_cap * 2) ;
            KLUParSched **ntab = (KLUParSched **) realloc (g_klu_par_table, (size_t) ncap * sizeof (KLUParSched *)) ;
            if (ntab != NULL)
            {
                g_klu_par_table = ntab ;
                g_klu_par_cap = ncap ;
            }
        }
        if (g_klu_par_len < g_klu_par_cap)
        {
            g_klu_par_table [g_klu_par_len++] = found ;
        }
        klu_par_spin_unlock () ;
    }

    if (req_threads > found->max_threads)
    {
        double *new_X = klu_alloc_zeroed_huge ((size_t) req_threads * found->thr_stride) ;
        if (new_X == NULL) return NULL ;
        free (found->thr_X) ;
        found->thr_X = new_X ;
        found->max_threads = req_threads ;
#ifdef KLU_HAVE_DENSE_TAIL_HOST
        for (Int gi = 0 ; gi < found->n_seps ; gi++)
            klu_dense_tail_resize (&found->seps [gi].dense_tail, req_threads) ;
#endif
    }
    return found ;
}

static inline int klu_par_refactor_col
(
    Int k, Int nk, Int k1, Unit *LU,
    const Int *Lip, const Int *Llen, const Int *Uip, const Int *Ulen,
    const Int * restrict ref_blk_col, const Int * restrict ref_blk_p, const Int * restrict ref_blk_row,
    const Int * restrict Ai, const double * restrict Az, const double * restrict invRs,
    int scale_pos, int li_sorted, const Int * restrict L_max_row_blk,
    Int * restrict L_first_dirty_row_blk,
    double * restrict Udiag, double * restrict ref_inv_udiag,
    int use_inc, int force_full_col, int use_rel, double lx_rel, double lx_abs,
    const double * restrict Lx_prev, const size_t * restrict L_prev_off,
    const uint8_t * restrict col_a_dirty_blk, unsigned char * restrict col_dirty,
    double * restrict Xr,
    const Int * restrict sep_slot_1b, uint32_t * restrict sep_done,
    Int sep_up_start, uint32_t cur_epoch, Int my_sep_idx,
    int halt_if_sing, volatile int *abort_sing_p, Int *min_sing_col, int *has_nan_p,
    unsigned long long *rcut_cnt_p, unsigned long long *val_cut_p, unsigned long long *sep_skip_p
)
{
    Int *Ui, *Li ;
    double *Ux, *Lx ;
    Int ulen, llen, p, up ;
    Int start_up = 0 ;

    GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;

    if (use_inc)
    {
        uint8_t a_dirty = force_full_col ? 1u : col_a_dirty_blk [k] ;
        Int t0 = ref_blk_col [k + k1], t1 = ref_blk_col [k + k1 + 1] ;

        if (!a_dirty && li_sorted)
        {
            /* Theorem 4B (Exact Dynamic r_dirty Frontier):
             * While j = Ui[up] < r_dirty, no entry in Xr[0..j] has changed from the
             * previous refactor, so Ux[up] is 100% bit-identical to Ux_old[up]! */
            Int r_dirty = nk + 1 ;
            Int fup = ulen ;
            Int wait_from = (sep_slot_1b == NULL) ? ulen : sep_up_start ;
            for (up = 0 ; up < ulen ; up++)
            {
                Int j = Ui [up] ;
                if (up >= wait_from)
                {
                    Int sl = sep_slot_1b [j] ;
                    if (sl > 0)
                    {
                        const uint32_t *flagp = &sep_done [(size_t) (sl - 1) * 16u] ;
                        uint32_t sp_cnt = 0 ;
                        while (__atomic_load_n (flagp, __ATOMIC_ACQUIRE) != cur_epoch)
                        {
                            KLU_REFACTOR_SPIN_PAUSE (sp_cnt) ;
                        }
                    }
                }
                if (j >= r_dirty)
                {
                    fup = up ;
                    break ;
                }
                if ((col_dirty [j] & 1u) != 0 && Ux [up] != 0.0)
                {
                    Int fdr = L_first_dirty_row_blk [j] ;
                    if (fdr < r_dirty) r_dirty = fdr ;
                }
            }

            if (r_dirty > nk)
            {
                if (my_sep_idx >= 0)
                {
                    if (sep_skip_p != NULL) (*sep_skip_p)++ ;
                    __atomic_store_n (&sep_done [(size_t) my_sep_idx * 16u], cur_epoch, __ATOMIC_RELEASE) ;
                }
                return 0 ;
            }

            Int r_cut = (r_dirty < k) ? r_dirty : k ;
            if (rcut_cnt_p != NULL) (*rcut_cnt_p)++ ;
            if (scale_pos)
            {
                for (p = t0 ; p < t1 ; p++)
                {
                    Int row = ref_blk_row [p] ;
                    if (row >= r_cut)
                    {
                        Int idx = ref_blk_p [p] ;
                        Xr [row] = Az [idx] * invRs [Ai [idx]] ;
                    }
                }
            }
            else
            {
                for (p = t0 ; p < t1 ; p++)
                {
                    Int row = ref_blk_row [p] ;
                    if (row >= r_cut)
                    {
                        Xr [row] = Az [ref_blk_p [p]] ;
                    }
                }
            }
            for (up = 0 ; up < fup ; up++)
            {
                double ujk = Ux [up] ;
                if (ujk != 0.0)
                {
                    Int j = Ui [up] ;
                    if (L_max_row_blk [j] >= r_cut)
                    {
                        GET_POINTER (LU, Lip, Llen, Li, Lx, j, llen) ;
                        const double *Lx_eff = (!use_rel || Lx_prev == NULL || (col_dirty [j] & 1u) != 0)
                            ? Lx : (Lx_prev + L_prev_off [k1 + j]) ;
                        Int lo = 0, hi = llen ;
                        while (lo < hi)
                        {
                            Int mid = (lo + hi) >> 1 ;
                            if (Li [mid] < r_cut) lo = mid + 1 ;
                            else hi = mid ;
                        }
                        klu_scatter_sub_sorted (Xr, Li + lo, Lx_eff + lo, ujk, llen - lo) ;
                    }
                }
            }
            start_up = fup ;
        }
        else
        {
            if (!a_dirty)
            {
                int any_up_dirty = 0 ;
                Int wait_from = (sep_slot_1b == NULL) ? ulen : sep_up_start ;
                for (up = 0 ; up < ulen ; up++)
                {
                    Int j = Ui [up] ;
                    if (up >= wait_from)
                    {
                        Int sl = sep_slot_1b [j] ;
                        if (sl > 0)
                        {
                            const uint32_t *flagp = &sep_done [(size_t) (sl - 1) * 16u] ;
                            uint32_t sp_cnt = 0 ;
                            while (__atomic_load_n (flagp, __ATOMIC_ACQUIRE) != cur_epoch)
                            {
                                KLU_REFACTOR_SPIN_PAUSE (sp_cnt) ;
                            }
                        }
                    }
                    if ((col_dirty [j] & 1u) != 0) { any_up_dirty = 1 ; break ; }
                }
                if (!any_up_dirty)
                {
                    if (my_sep_idx >= 0)
                    {
                        if (sep_skip_p != NULL) (*sep_skip_p)++ ;
                        __atomic_store_n (&sep_done [(size_t) my_sep_idx * 16u], cur_epoch, __ATOMIC_RELEASE) ;
                    }
                    return 0 ;
                }
            }
            if (scale_pos)
            {
                for (p = t0 ; p < t1 ; p++)
                {
                    Int idx = ref_blk_p [p] ;
                    Xr [ref_blk_row [p]] = Az [idx] * invRs [Ai [idx]] ;
                }
            }
            else
            {
                for (p = t0 ; p < t1 ; p++)
                {
                    Xr [ref_blk_row [p]] = Az [ref_blk_p [p]] ;
                }
            }
        }
    }
    else if (scale_pos)
    {
        Int t0 = ref_blk_col [k + k1], t1 = ref_blk_col [k + k1 + 1] ;
        for (p = t0 ; p < t1 ; p++)
        {
            Int idx = ref_blk_p [p] ;
            Xr [ref_blk_row [p]] = Az [idx] * invRs [Ai [idx]] ;
        }
    }
    else
    {
        Int t0 = ref_blk_col [k + k1], t1 = ref_blk_col [k + k1 + 1] ;
        for (p = t0 ; p < t1 ; p++)
        {
            Xr [ref_blk_row [p]] = Az [ref_blk_p [p]] ;
        }
    }

    uint64_t ux_diff = 0, lx_diff = 0, lx_lubx_diff = 0 ;
    Int fdr = nk + 1 ;
    Int fast_end = (sep_slot_1b == NULL) ? ulen : ((sep_up_start > start_up) ? sep_up_start : start_up) ;
    int use_lx_eff = (use_inc && use_rel && Lx_prev != NULL) ? 1 : 0 ;
    if (li_sorted)
    {
        for (up = start_up ; up < fast_end ; up++)
        {
            Int j = Ui [up] ;
            double ujk = Xr [j] ;
            Xr [j] = 0.0 ;
            if (use_inc) ux_diff |= (klu_dbl_bits (ujk) ^ klu_dbl_bits (Ux [up])) ;
            Ux [up] = ujk ;
            if (ujk != 0.0)
            {
                GET_POINTER (LU, Lip, Llen, Li, Lx, j, llen) ;
                const double *Lx_s = (!use_lx_eff || (col_dirty [j] & 1u) != 0)
                    ? Lx : (Lx_prev + L_prev_off [k1 + j]) ;
                klu_scatter_sub_sorted (Xr, Li, Lx_s, ujk, llen) ;
            }
        }
        for (up = fast_end ; up < ulen ; up++)
        {
            Int j = Ui [up] ;
            Int sl = sep_slot_1b [j] ;
            if (sl > 0)
            {
                const uint32_t *flagp = &sep_done [(size_t) (sl - 1) * 16u] ;
                uint32_t sp_cnt = 0 ;
                while (__atomic_load_n (flagp, __ATOMIC_ACQUIRE) != cur_epoch)
                {
                    KLU_REFACTOR_SPIN_PAUSE (sp_cnt) ;
                }
            }
            double ujk = Xr [j] ;
            Xr [j] = 0.0 ;
            if (use_inc) ux_diff |= (klu_dbl_bits (ujk) ^ klu_dbl_bits (Ux [up])) ;
            Ux [up] = ujk ;
            if (ujk != 0.0)
            {
                GET_POINTER (LU, Lip, Llen, Li, Lx, j, llen) ;
                const double *Lx_s = (!use_lx_eff || (col_dirty [j] & 1u) != 0)
                    ? Lx : (Lx_prev + L_prev_off [k1 + j]) ;
                klu_scatter_sub_sorted (Xr, Li, Lx_s, ujk, llen) ;
            }
        }
    }
    else
    {
        for (up = start_up ; up < fast_end ; up++)
        {
            Int j = Ui [up] ;
            double ujk = Xr [j] ;
            Xr [j] = 0.0 ;
            if (use_inc) ux_diff |= (klu_dbl_bits (ujk) ^ klu_dbl_bits (Ux [up])) ;
            Ux [up] = ujk ;
            if (ujk != 0.0)
            {
                GET_POINTER (LU, Lip, Llen, Li, Lx, j, llen) ;
                const double *Lx_s = (!use_lx_eff || (col_dirty [j] & 1u) != 0)
                    ? Lx : (Lx_prev + L_prev_off [k1 + j]) ;
                klu_scatter_sub (Xr, Li, Lx_s, ujk, llen) ;
            }
        }
        for (up = fast_end ; up < ulen ; up++)
        {
            Int j = Ui [up] ;
            Int sl = sep_slot_1b [j] ;
            if (sl > 0)
            {
                const uint32_t *flagp = &sep_done [(size_t) (sl - 1) * 16u] ;
                uint32_t sp_cnt = 0 ;
                while (__atomic_load_n (flagp, __ATOMIC_ACQUIRE) != cur_epoch)
                {
                    KLU_REFACTOR_SPIN_PAUSE (sp_cnt) ;
                }
            }
            double ujk = Xr [j] ;
            Xr [j] = 0.0 ;
            if (use_inc) ux_diff |= (klu_dbl_bits (ujk) ^ klu_dbl_bits (Ux [up])) ;
            Ux [up] = ujk ;
            if (ujk != 0.0)
            {
                GET_POINTER (LU, Lip, Llen, Li, Lx, j, llen) ;
                const double *Lx_s = (!use_lx_eff || (col_dirty [j] & 1u) != 0)
                    ? Lx : (Lx_prev + L_prev_off [k1 + j]) ;
                klu_scatter_sub (Xr, Li, Lx_s, ujk, llen) ;
            }
        }
    }

    double ukk = Xr [k] ;
    Xr [k] = 0.0 ;
    if (ukk == 0.0)
    {
        if (k + k1 < *min_sing_col) *min_sing_col = k + k1 ;
        __atomic_store_n (has_nan_p, 1, __ATOMIC_RELAXED) ;
        if (halt_if_sing) __atomic_store_n (abort_sing_p, 1, __ATOMIC_RELAXED) ;
    }
    else if (SCALAR_IS_NAN (ukk))
    {
        __atomic_store_n (has_nan_p, 1, __ATOMIC_RELAXED) ;
    }
    Udiag [k + k1] = ukk ;
    GET_POINTER (LU, Lip, Llen, Li, Lx, k, llen) ;
    if (ukk != 0.0)
    {
        double inv_ukk = 1.0 / ukk ;
        if (ref_inv_udiag != NULL) ref_inv_udiag [k + k1] = inv_ukk ;
        if (llen > 0)
        {
            const Int * restrict Lir = Li ;
            double * restrict Lxr = Lx ;
            if (use_lx_eff)
            {
                const double * restrict lprev_k = Lx_prev + L_prev_off [k1 + k] ;
                for (p = 0 ; p < llen ; p++)
                {
                    Int i = Lir [p] ;
                    double nl = Xr [i] * inv_ukk ;
                    Xr [i] = 0.0 ;
                    double old_lubx = Lxr [p] ;
                    Lxr [p] = nl ;
                    lx_lubx_diff |= (klu_dbl_bits (nl) ^ klu_dbl_bits (old_lubx)) ;
                    double pl = lprev_k [p] ;
                    uint64_t dp = klu_dbl_bits (nl) ^ klu_dbl_bits (pl) ;
                    if (dp != 0)
                    {
                        if (fdr > nk) fdr = i ;
                        if (!(fabs (nl - pl) <= lx_rel * fabs (pl) + lx_abs))
                        {
                            lx_diff = 1u ;
                        }
                    }
                }
                if (lx_diff == 0) fdr = nk + 1 ;
            }
            else if (use_inc)
            {
                p = 0 ;
#if NGSPICE_OPT_SIMD && ARCH_HAS_NEON
                if (li_sorted && llen >= 12)
                {
                    const float64x2_t vinv = vdupq_n_f64 (inv_ukk) ;
                    const float64x2_t vzero = vdupq_n_f64 (0.0) ;
                    while (p + 11 < llen && Lir [p + 11] - Lir [p] == 11)
                    {
                        Int i0 = Lir [p] ;
                        double * restrict xp = Xr + i0 ;
                        double * restrict lp = Lxr + p ;
                        float64x2_t n0 = vmulq_f64 (vld1q_f64 (xp + 0),  vinv) ;
                        float64x2_t n1 = vmulq_f64 (vld1q_f64 (xp + 2),  vinv) ;
                        float64x2_t n2 = vmulq_f64 (vld1q_f64 (xp + 4),  vinv) ;
                        float64x2_t n3 = vmulq_f64 (vld1q_f64 (xp + 6),  vinv) ;
                        float64x2_t n4 = vmulq_f64 (vld1q_f64 (xp + 8),  vinv) ;
                        float64x2_t n5 = vmulq_f64 (vld1q_f64 (xp + 10), vinv) ;
                        vst1q_f64 (xp + 0,  vzero) ; vst1q_f64 (xp + 2,  vzero) ;
                        vst1q_f64 (xp + 4,  vzero) ; vst1q_f64 (xp + 6,  vzero) ;
                        vst1q_f64 (xp + 8,  vzero) ; vst1q_f64 (xp + 10, vzero) ;
                        uint64x2_t d0 = veorq_u64 (vreinterpretq_u64_f64 (n0), vreinterpretq_u64_f64 (vld1q_f64 (lp + 0))) ;
                        uint64x2_t d1 = veorq_u64 (vreinterpretq_u64_f64 (n1), vreinterpretq_u64_f64 (vld1q_f64 (lp + 2))) ;
                        uint64x2_t d2 = veorq_u64 (vreinterpretq_u64_f64 (n2), vreinterpretq_u64_f64 (vld1q_f64 (lp + 4))) ;
                        uint64x2_t d3 = veorq_u64 (vreinterpretq_u64_f64 (n3), vreinterpretq_u64_f64 (vld1q_f64 (lp + 6))) ;
                        uint64x2_t d4 = veorq_u64 (vreinterpretq_u64_f64 (n4), vreinterpretq_u64_f64 (vld1q_f64 (lp + 8))) ;
                        uint64x2_t d5 = veorq_u64 (vreinterpretq_u64_f64 (n5), vreinterpretq_u64_f64 (vld1q_f64 (lp + 10))) ;
                        uint64x2_t da = vorrq_u64 (vorrq_u64 (vorrq_u64 (d0, d1), vorrq_u64 (d2, d3)), vorrq_u64 (d4, d5)) ;
                        if (vmaxvq_u32 (vreinterpretq_u32_u64 (da)) != 0u)
                        {
                            lx_diff |= (vgetq_lane_u64 (da, 0) | vgetq_lane_u64 (da, 1)) ;
                            if (fdr > nk)
                            {
                                uint64_t dm [12] ;
                                vst1q_u64 (dm + 0,  d0) ; vst1q_u64 (dm + 2,  d1) ;
                                vst1q_u64 (dm + 4,  d2) ; vst1q_u64 (dm + 6,  d3) ;
                                vst1q_u64 (dm + 8,  d4) ; vst1q_u64 (dm + 10, d5) ;
                                for (Int m = 0 ; m < 12 ; m++)
                                {
                                    if (dm [m] != 0u) { fdr = i0 + m ; break ; }
                                }
                            }
                        }
                        vst1q_f64 (lp + 0,  n0) ; vst1q_f64 (lp + 2,  n1) ;
                        vst1q_f64 (lp + 4,  n2) ; vst1q_f64 (lp + 6,  n3) ;
                        vst1q_f64 (lp + 8,  n4) ; vst1q_f64 (lp + 10, n5) ;
                        p += 12 ;
                    }
                }
#endif
                for ( ; p + 3 < llen ; p += 4)
                {
                    Int i0 = Lir [p], i1 = Lir [p + 1], i2 = Lir [p + 2], i3 = Lir [p + 3] ;
                    double nl0 = Xr [i0] * inv_ukk, nl1 = Xr [i1] * inv_ukk ;
                    double nl2 = Xr [i2] * inv_ukk, nl3 = Xr [i3] * inv_ukk ;
                    Xr [i0] = 0.0 ; Xr [i1] = 0.0 ; Xr [i2] = 0.0 ; Xr [i3] = 0.0 ;
                    uint64_t d0 = klu_dbl_bits (nl0) ^ klu_dbl_bits (Lxr [p]) ;
                    uint64_t d1 = klu_dbl_bits (nl1) ^ klu_dbl_bits (Lxr [p + 1]) ;
                    uint64_t d2 = klu_dbl_bits (nl2) ^ klu_dbl_bits (Lxr [p + 2]) ;
                    uint64_t d3 = klu_dbl_bits (nl3) ^ klu_dbl_bits (Lxr [p + 3]) ;
                    uint64_t d_any = (d0 | d1) | (d2 | d3) ;
                    if (d_any != 0)
                    {
                        lx_diff |= d_any ;
                        if (fdr > nk)
                        {
                            if (d0 != 0) fdr = i0 ;
                            else if (d1 != 0) fdr = i1 ;
                            else if (d2 != 0) fdr = i2 ;
                            else fdr = i3 ;
                        }
                    }
                    Lxr [p]     = nl0 ;
                    Lxr [p + 1] = nl1 ;
                    Lxr [p + 2] = nl2 ;
                    Lxr [p + 3] = nl3 ;
                }
                for ( ; p < llen ; p++)
                {
                    Int i = Lir [p] ;
                    double nl = Xr [i] * inv_ukk ;
                    Xr [i] = 0.0 ;
                    uint64_t d = klu_dbl_bits (nl) ^ klu_dbl_bits (Lxr [p]) ;
                    if (d != 0)
                    {
                        lx_diff |= d ;
                        if (fdr > nk) fdr = i ;
                    }
                    Lxr [p] = nl ;
                }
            }
            else
            {
                p = 0 ;
#if NGSPICE_OPT_SIMD && ARCH_HAS_NEON
                if (li_sorted && llen >= 12)
                {
                    const float64x2_t vinv = vdupq_n_f64 (inv_ukk) ;
                    const float64x2_t vzero = vdupq_n_f64 (0.0) ;
                    while (p + 11 < llen && Lir [p + 11] - Lir [p] == 11)
                    {
                        double * restrict xp = Xr + Lir [p] ;
                        double * restrict lp = Lxr + p ;
                        float64x2_t n0 = vmulq_f64 (vld1q_f64 (xp + 0),  vinv) ;
                        float64x2_t n1 = vmulq_f64 (vld1q_f64 (xp + 2),  vinv) ;
                        float64x2_t n2 = vmulq_f64 (vld1q_f64 (xp + 4),  vinv) ;
                        float64x2_t n3 = vmulq_f64 (vld1q_f64 (xp + 6),  vinv) ;
                        float64x2_t n4 = vmulq_f64 (vld1q_f64 (xp + 8),  vinv) ;
                        float64x2_t n5 = vmulq_f64 (vld1q_f64 (xp + 10), vinv) ;
                        vst1q_f64 (xp + 0,  vzero) ; vst1q_f64 (xp + 2,  vzero) ;
                        vst1q_f64 (xp + 4,  vzero) ; vst1q_f64 (xp + 6,  vzero) ;
                        vst1q_f64 (xp + 8,  vzero) ; vst1q_f64 (xp + 10, vzero) ;
                        vst1q_f64 (lp + 0,  n0) ; vst1q_f64 (lp + 2,  n1) ;
                        vst1q_f64 (lp + 4,  n2) ; vst1q_f64 (lp + 6,  n3) ;
                        vst1q_f64 (lp + 8,  n4) ; vst1q_f64 (lp + 10, n5) ;
                        p += 12 ;
                    }
                }
#endif
                for ( ; p + 3 < llen ; p += 4)
                {
                    Int i0 = Lir [p], i1 = Lir [p + 1], i2 = Lir [p + 2], i3 = Lir [p + 3] ;
                    double x0 = Xr [i0], x1 = Xr [i1], x2 = Xr [i2], x3 = Xr [i3] ;
                    Xr [i0] = 0.0 ; Xr [i1] = 0.0 ; Xr [i2] = 0.0 ; Xr [i3] = 0.0 ;
                    Lxr [p]     = x0 * inv_ukk ;
                    Lxr [p + 1] = x1 * inv_ukk ;
                    Lxr [p + 2] = x2 * inv_ukk ;
                    Lxr [p + 3] = x3 * inv_ukk ;
                }
                for ( ; p < llen ; p++)
                {
                    Int i = Lir [p] ;
                    Lxr [p] = Xr [i] * inv_ukk ;
                    Xr [i] = 0.0 ;
                }
            }
        }
    }
    else
    {
        if (use_inc)
        {
            lx_diff = 1u ;
            ux_diff = 1u ;
            if (llen > 0) fdr = Li [0] ;
        }
        for (p = 0 ; p < llen ; p++)
        {
            Int i = Li [p] ;
            Lx [p] = Xr [i] / ukk ;
            Xr [i] = 0.0 ;
        }
    }

    int ret_changed = 1 ;
    if (use_inc)
    {
        /* Theorem 5 (Value-Change Cutoff):
         * Downstream columns m > k ONLY read L(:, k): bit 0 propagates + syncs Lx_prev + Lx_csr;
         * bit 1 triggers Ux_csr copy; bit 2 triggers Lx_csr copy on sub-threshold LUbx update. */
        L_first_dirty_row_blk [k] = fdr ;
        unsigned char dflags = ((lx_diff != 0) ? 1u : 0u)
                             | ((ux_diff != 0) ? 2u : 0u)
                             | ((lx_diff == 0 && lx_lubx_diff != 0) ? 4u : 0u) ;
        col_dirty [k] = dflags ;
        if (lx_diff == 0 && val_cut_p != NULL) (*val_cut_p)++ ;
        ret_changed = (dflags != 0) ? 1 : 0 ;
    }

    if (my_sep_idx >= 0)
    {
        __atomic_store_n (&sep_done [(size_t) my_sep_idx * 16u], cur_epoch, __ATOMIC_RELEASE) ;
    }
    return ret_changed ;
}

/* Sparse Schur-Complement Delta-Update for Tier-2 Separator Columns (!a_dirty_b[k] && li_sorted):
 * Accumulates DX = X_new - X_old in Xr with zero-drift Ux_prev_k domino cutoff! */
static inline int klu_par_refactor_col_delta
(
    Int k, Int nk, Int k1, Unit *LU,
    const Int *Lip, const Int *Llen, const Int *Uip, const Int *Ulen,
    const Int * restrict ref_blk_col, const Int * restrict ref_blk_p, const Int * restrict ref_blk_row,
    const Int * restrict Ai, const double * restrict Az_eff, const double * restrict invRs,
    int scale_pos, const Int * restrict L_max_row_blk, Int * restrict L_first_dirty_row_blk,
    double * restrict Udiag, double * restrict ref_inv_udiag,
    double lx_rel, double lx_abs,
    const double * restrict Lx_prev, const size_t * restrict L_prev_off,
    const double * restrict L_max_abs_blk, double * restrict Ux_prev_k,
    int a_dirty_k, double * restrict A_prev_k,
    const uint8_t * restrict col_a_dirty_blk, unsigned char * restrict col_dirty,
    double * restrict Xr,
    const Int * restrict sep_slot_1b, uint32_t * restrict sep_done,
    Int sep_up_start, uint32_t cur_epoch, Int my_sep_idx,
    int halt_if_sing, volatile int *abort_sing_p, Int *min_sing_col, int *has_nan_p,
    unsigned long long *rcut_cnt_p, unsigned long long *val_cut_p, unsigned long long *sep_skip_p,
    unsigned long long *delta_cols_p, unsigned long long *delta_up_used_p, unsigned long long *delta_up_tot_p
)
{
    Int *Ui, *Li ;
    double *Ux, *Lx ;
    Int ulen, llen, p, up ;
    (void) L_max_abs_blk ;
    GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;

    double ukk_old = Udiag [k + k1] ;
    if (ukk_old == 0.0 || SCALAR_IS_NAN (ukk_old))
    {
        int rc_fb = klu_par_refactor_col (k, nk, k1, LU, Lip, Llen, Uip, Ulen,
            ref_blk_col, ref_blk_p, ref_blk_row, Ai, Az_eff, invRs,
            scale_pos, 1, L_max_row_blk, L_first_dirty_row_blk, Udiag, ref_inv_udiag,
            1, 1, 1, lx_rel, lx_abs, Lx_prev, L_prev_off, col_a_dirty_blk, col_dirty, Xr,
            sep_slot_1b, sep_done, sep_up_start, cur_epoch, my_sep_idx,
            halt_if_sing, abort_sing_p, min_sing_col, has_nan_p,
            rcut_cnt_p, val_cut_p, sep_skip_p) ;
        if (ulen > 0) memcpy (Ux_prev_k, Ux, (size_t) ulen * sizeof (double)) ;
        if (a_dirty_k && A_prev_k != NULL)
        {
            Int t0 = ref_blk_col [k + k1], t1 = ref_blk_col [k + k1 + 1] ;
            if (scale_pos)
            {
                for (Int t = t0, ai = 0 ; t < t1 ; t++, ai++)
                {
                    Int idx = ref_blk_p [t] ;
                    A_prev_k [ai] = Az_eff [idx] * invRs [Ai [idx]] ;
                }
            }
            else
            {
                for (Int t = t0, ai = 0 ; t < t1 ; t++, ai++)
                    A_prev_k [ai] = Az_eff [ref_blk_p [t]] ;
            }
        }
        return rc_fb ;
    }

    int any_a_delta = 0 ;
    if (a_dirty_k && A_prev_k != NULL)
    {
        Int t0 = ref_blk_col [k + k1], t1 = ref_blk_col [k + k1 + 1] ;
        if (scale_pos)
        {
            for (Int t = t0, ai = 0 ; t < t1 ; t++, ai++)
            {
                Int idx = ref_blk_p [t] ;
                double nv = Az_eff [idx] * invRs [Ai [idx]] ;
                double da = nv - A_prev_k [ai] ;
                if (da != 0.0)
                {
                    A_prev_k [ai] = nv ;
                    Xr [ref_blk_row [t]] += da ;
                    any_a_delta = 1 ;
                }
            }
        }
        else
        {
            for (Int t = t0, ai = 0 ; t < t1 ; t++, ai++)
            {
                double nv = Az_eff [ref_blk_p [t]] ;
                double da = nv - A_prev_k [ai] ;
                if (da != 0.0)
                {
                    A_prev_k [ai] = nv ;
                    Xr [ref_blk_row [t]] += da ;
                    any_a_delta = 1 ;
                }
            }
        }
    }

    Int fast_end = (sep_up_start < ulen) ? sep_up_start : ulen ;
    int any_scatter = any_a_delta ;
    unsigned char ux_changed = 0 ;
    unsigned long long up_used = 0 ;
    double abs_ukk_old = fabs (ukk_old) ;
    double ux_zero_tol = 1.0e-10 * abs_ukk_old ;

    for (up = 0 ; up < fast_end ; up++)
    {
        Int j = Ui [up] ;
        double du = Xr [j] ;
        unsigned char dj = col_dirty [j] & 1u ;
        if ((dj == 0) & (du == 0.0)) continue ;
        Xr [j] = 0.0 ;
        double u_true = Ux [up] + du ;
        if (du != 0.0)
        {
            Ux [up] = u_true ;
            ux_changed = 2u ;
        }
        double u_scat_old = Ux_prev_k [up] ;
        if (dj == 0)
        {
            double du_scat = u_true - u_scat_old ;
            if (fabs (du_scat) <= lx_rel * fabs (u_scat_old) + ux_zero_tol)
            {
                continue ;
            }
            Ux_prev_k [up] = u_true ;
            Int *Li_j, llen_j ;
            double *Lx_dummy ;
            GET_POINTER (LU, Lip, Llen, Li_j, Lx_dummy, j, llen_j) ;
            (void) Lx_dummy ;
            if (llen_j > 0)
            {
                klu_scatter_sub_sorted (Xr, Li_j, Lx_prev + L_prev_off [k1 + j], du_scat, llen_j) ;
                any_scatter = 1 ;
                up_used++ ;
            }
        }
        else
        {
            Ux_prev_k [up] = u_true ;
            if (u_true != 0.0 || u_scat_old != 0.0)
            {
                Int *Li_j, llen_j ;
                double *Lx_j ;
                GET_POINTER (LU, Lip, Llen, Li_j, Lx_j, j, llen_j) ;
                if (llen_j > 0)
                {
                    klu_scatter_delta_sorted (Xr, Li_j, Lx_j, Lx_prev + L_prev_off [k1 + j],
                                              u_true, u_scat_old, llen_j) ;
                    any_scatter = 1 ;
                    up_used++ ;
                }
            }
        }
    }

    for (up = fast_end ; up < ulen ; up++)
    {
        Int j = Ui [up] ;
        Int sl = sep_slot_1b [j] ;
        if (sl > 0)
        {
            const uint32_t *flagp = &sep_done [(size_t) (sl - 1) * 16u] ;
            uint32_t sp_cnt = 0 ;
            while (__atomic_load_n (flagp, __ATOMIC_ACQUIRE) != cur_epoch)
            {
                KLU_REFACTOR_SPIN_PAUSE (sp_cnt) ;
            }
        }
        double du = Xr [j] ;
        unsigned char dj = col_dirty [j] & 1u ;
        if ((dj == 0) & (du == 0.0)) continue ;
        Xr [j] = 0.0 ;
        double u_true = Ux [up] + du ;
        if (du != 0.0)
        {
            Ux [up] = u_true ;
            ux_changed = 2u ;
        }
        double u_scat_old = Ux_prev_k [up] ;
        if (dj == 0)
        {
            double du_scat = u_true - u_scat_old ;
            if (fabs (du_scat) <= lx_rel * fabs (u_scat_old) + ux_zero_tol)
            {
                continue ;
            }
            Ux_prev_k [up] = u_true ;
            Int *Li_j, llen_j ;
            double *Lx_dummy ;
            GET_POINTER (LU, Lip, Llen, Li_j, Lx_dummy, j, llen_j) ;
            (void) Lx_dummy ;
            if (llen_j > 0)
            {
                klu_scatter_sub_sorted (Xr, Li_j, Lx_prev + L_prev_off [k1 + j], du_scat, llen_j) ;
                any_scatter = 1 ;
                up_used++ ;
            }
        }
        else
        {
            Ux_prev_k [up] = u_true ;
            if (u_true != 0.0 || u_scat_old != 0.0)
            {
                Int *Li_j, llen_j ;
                double *Lx_j ;
                GET_POINTER (LU, Lip, Llen, Li_j, Lx_j, j, llen_j) ;
                if (llen_j > 0)
                {
                    klu_scatter_delta_sorted (Xr, Li_j, Lx_j, Lx_prev + L_prev_off [k1 + j],
                                              u_true, u_scat_old, llen_j) ;
                    any_scatter = 1 ;
                    up_used++ ;
                }
            }
        }
    }

    if (!any_scatter)
    {
        L_first_dirty_row_blk [k] = nk + 1 ;
        col_dirty [k] = ux_changed ;
        if (ux_changed == 0 && sep_skip_p != NULL) (*sep_skip_p)++ ;
        if (my_sep_idx >= 0)
        {
            __atomic_store_n (&sep_done [(size_t) my_sep_idx * 16u], cur_epoch, __ATOMIC_RELEASE) ;
        }
        return (ux_changed != 0) ? 1 : 0 ;
    }

    if (delta_cols_p != NULL)
    {
        (*delta_cols_p)++ ;
        (*delta_up_used_p) += up_used ;
        (*delta_up_tot_p) += (unsigned long long) ulen ;
    }

    double dukk = Xr [k] ;
    Xr [k] = 0.0 ;
    double ukk_new = ukk_old + dukk ;
    GET_POINTER (LU, Lip, Llen, Li, Lx, k, llen) ;

    /* Guard against near-singular pivot cancellation: recompute single column directly */
    if (ukk_new == 0.0 || SCALAR_IS_NAN (ukk_new) || fabs (ukk_new) < 1.0e-2 * abs_ukk_old)
    {
        for (p = 0 ; p < llen ; p++) Xr [Li [p]] = 0.0 ;
        int rc_fb = klu_par_refactor_col (k, nk, k1, LU, Lip, Llen, Uip, Ulen,
            ref_blk_col, ref_blk_p, ref_blk_row, Ai, Az_eff, invRs,
            scale_pos, 1, L_max_row_blk, L_first_dirty_row_blk, Udiag, ref_inv_udiag,
            1, 1, 1, lx_rel, lx_abs, Lx_prev, L_prev_off, col_a_dirty_blk, col_dirty, Xr,
            sep_slot_1b, sep_done, ulen, cur_epoch, my_sep_idx,
            halt_if_sing, abort_sing_p, min_sing_col, has_nan_p,
            rcut_cnt_p, val_cut_p, sep_skip_p) ;
        if (ulen > 0) memcpy (Ux_prev_k, Ux, (size_t) ulen * sizeof (double)) ;
        return rc_fb ;
    }

    unsigned char lx_prop_changed = 0 ;
    unsigned char lx_lubx_changed = 0 ;
    Int fdr = nk + 1 ;
    const Int * restrict Lir = Li ;
    double * restrict Lxr = Lx ;
    const double * restrict lprev_k = Lx_prev + L_prev_off [k1 + k] ;

    if (dukk == 0.0)
    {
        double inv_ukk = (ref_inv_udiag != NULL && ref_inv_udiag [k + k1] != 0.0)
            ? ref_inv_udiag [k + k1] : (1.0 / ukk_old) ;
        Int first_mod_p = llen ;
        for (p = 0 ; p < llen ; p++)
        {
            Int i = Lir [p] ;
            double dx = Xr [i] ;
            if (dx == 0.0) continue ;
            if (first_mod_p == llen) first_mod_p = p ;
            Xr [i] = 0.0 ;
            double nl = Lxr [p] + dx * inv_ukk ;
            Lxr [p] = nl ;
            lx_lubx_changed = 4u ;
            double pl = lprev_k [p] ;
            if (fdr > nk && klu_dbl_bits (nl) != klu_dbl_bits (pl)) fdr = i ;
            if (!(fabs (nl - pl) <= lx_rel * fabs (pl) + lx_abs))
            {
                lx_prop_changed = 1u ;
            }
        }
        if (lx_prop_changed)
        {
            for (Int q = 0 ; q < first_mod_p ; q++)
            {
                if (klu_dbl_bits (Lxr [q]) != klu_dbl_bits (lprev_k [q]))
                {
                    fdr = Lir [q] ;
                    break ;
                }
            }
        }
        else
        {
            fdr = nk + 1 ;
        }
    }
    else
    {
        Udiag [k + k1] = ukk_new ;
        double inv_ukk = 1.0 / ukk_new ;
        if (ref_inv_udiag != NULL) ref_inv_udiag [k + k1] = inv_ukk ;
        for (p = 0 ; p < llen ; p++)
        {
            Int i = Lir [p] ;
            double dx = Xr [i] ;
            Xr [i] = 0.0 ;
            double old_lubx = Lxr [p] ;
            double nl = (old_lubx * ukk_old + dx) * inv_ukk ;
            Lxr [p] = nl ;
            if (klu_dbl_bits (nl) != klu_dbl_bits (old_lubx)) lx_lubx_changed = 4u ;
            double pl = lprev_k [p] ;
            if (fdr > nk && klu_dbl_bits (nl) != klu_dbl_bits (pl)) fdr = i ;
            if (!(fabs (nl - pl) <= lx_rel * fabs (pl) + lx_abs))
            {
                lx_prop_changed = 1u ;
            }
        }
        if (!lx_prop_changed) fdr = nk + 1 ;
    }

    L_first_dirty_row_blk [k] = fdr ;
    unsigned char dflags = lx_prop_changed | ux_changed
                         | ((lx_prop_changed == 0) ? lx_lubx_changed : 0u) ;
    col_dirty [k] = dflags ;
    if (lx_prop_changed == 0 && val_cut_p != NULL) (*val_cut_p)++ ;

    if (my_sep_idx >= 0)
    {
        __atomic_store_n (&sep_done [(size_t) my_sep_idx * 16u], cur_epoch, __ATOMIC_RELEASE) ;
    }
    return (dflags != 0) ? 1 : 0 ;
}

static Int klu_refactor_parallel_exec
(
    const Int *Ap, const Int *Ai, const double *Az,
    KLU_symbolic *Symbolic, KLU_numeric *Numeric, KLU_common *Common,
    KLUParSched *ps, int eff_threads, int use_partial, int inc_disabled, int partial_disabled
)
{
    Int n = Symbolic->n ;
    Int nz = Ap [n] ;
    Int scale = Common->scale ;
    int scale_pos = (scale > 0) ? 1 : 0 ;
    int halt_if_sing = Common->halt_if_singular ? 1 : 0 ;
    int use_inc = (use_partial && !inc_disabled && ps->can_fast_off &&
                   Numeric->ref_az_prev != NULL && Numeric->ref_dirty != NULL) ? 1 : 0 ;

    double rel_tol = 0.0 ;
    if (((n >= 32768 && ps->total_work >= 5000000LL) ||
         (n >= 100000 && ps->total_work >= 500000000LL)) ||
        getenv ("NGSPICE_KLU_INC_REL_FORCE") != NULL)
    {
        const char *rel_env = getenv ("NGSPICE_KLU_INC_REL") ;
        rel_tol = (rel_env != NULL) ? strtod (rel_env, NULL) : 1.5e-3 ;
        if (rel_tol < 0.0) rel_tol = 0.0 ;
    }
    int want_rel = (rel_tol > 0.0 && ps->Lx_prev != NULL && ps->L_prev_off != NULL &&
                    ps->L_max_abs != NULL) ? 1 : 0 ;
    if (use_inc && want_rel && !ps->lx_prev_valid)
    {
        /* Populate Lx_prev & sep_Ux_prev cleanly via one full parallel refactor */
        use_inc = 0 ;
    }
    int use_rel = (use_inc && want_rel) ? 1 : 0 ;
    double az_rel = 0.25 * rel_tol ;
    double lx_rel = rel_tol ;
    double lx_abs = 1.0e-13 ;
    if (use_rel)
    {
        const char *azr_env = getenv ("NGSPICE_KLU_INC_AZ_REL") ;
        const char *lxr_env = getenv ("NGSPICE_KLU_INC_LX_REL") ;
        const char *lxa_env = getenv ("NGSPICE_KLU_INC_LX_ABS") ;
        if (azr_env != NULL) az_rel = strtod (azr_env, NULL) ;
        if (lxr_env != NULL) lx_rel = strtod (lxr_env, NULL) ;
        if (lxa_env != NULL) lx_abs = strtod (lxa_env, NULL) ;
    }

    double *Rs = Numeric->Rs ;
    double *Xwork = (double *) Numeric->Xwork ;
    double *invRs = use_partial ? Numeric->ref_inv_rs : (scale_pos ? (Xwork + n) : NULL) ;

    uint32_t cur_epoch = ++ps->epoch ;
    if (cur_epoch == 0)
    {
        for (Int gi = 0 ; gi < ps->n_seps ; gi++)
        {
            memset (ps->seps [gi].sep_done, 0, (size_t) ps->seps [gi].n_sep * 16u * sizeof (uint32_t)) ;
        }
        cur_epoch = ++ps->epoch ;
    }

    const Int * restrict ref_off_p   = Numeric->ref_off_p ;
    const Int * restrict ref_blk_col = Numeric->ref_blk_col ;
    const Int * restrict ref_blk_p   = Numeric->ref_blk_p ;
    const Int * restrict ref_blk_row = Numeric->ref_blk_row ;
    const Int * restrict Offp        = Numeric->Offp ;
    const Int *R = Symbolic->R ;
    double * restrict Offx = (double *) Numeric->Offx ;
    double * restrict Udiag = (double *) Numeric->Udiag ;
    double * restrict ref_inv_udiag = Numeric->ref_inv_udiag ;
    Unit **LUbx = (Unit **) Numeric->LUbx ;
    Int npoff = Numeric->ref_poff ;
    int li_sorted = ps->li_sorted ;

    Int min_sing_col = n ;
    int shared_bad = 0 ;
    Int shared_block_dirty = 0 ;
    Int shared_factored_t1 = 0 ;
    Int shared_factored_t2 = 0 ;
    unsigned long long rcut_cols = 0 ;
    unsigned long long valcut_cols = 0 ;
    unsigned long long sepskip_cols = 0 ;
    unsigned long long delta_cols = 0 ;
    unsigned long long delta_up_used = 0 ;
    unsigned long long delta_up_tot = 0 ;
    volatile int abort_sing = 0 ;
    KLUSolveSched *solve_sched = klu_solve_sched_get (Numeric) ;

    int prof = ps->prof_enabled ;
    double t_p0 = prof ? omp_get_wtime () : 0.0 ;
    double t_p1 = 0.0, t_p2 = 0.0, t_p3 = 0.0 ;
    int shared_dt_approx = 0 ;
    omp_set_schedule (ngspice_topo_is_hybrid () ? omp_sched_guided : omp_sched_static, 1024) ;

    #pragma omp parallel num_threads(eff_threads) \
        reduction(min:min_sing_col) \
        reduction(|:shared_dt_approx) \
        reduction(+:rcut_cols, valcut_cols, sepskip_cols, delta_cols, delta_up_used, delta_up_tot)
    {
        KLU_REF_HEAL_AFFINITY () ;
        int tid = omp_get_thread_num () ;
        double * restrict Xr = ps->thr_X + (size_t) tid * ps->thr_stride ;

        if (use_inc)
        {
            /* Fast streaming 64-bit IEEE-754 dirty scan over contiguous CSC columns of Az,
             * fused with bounded-drift row-scaled tolerance, Offx (+ Offx_csr), and singletons!
             * Invariant: col_a_dirty[0..n-1] and col_dirty_buf[0..n-1] are all zero on entry! */
            const uint64_t * restrict Az_u64 = (const uint64_t *) Az ;
            uint64_t * restrict prev_u64 = (uint64_t *) Numeric->ref_az_prev ;
            const double * restrict prev_dbl = Numeric->ref_az_prev ;
            const Int * restrict Qinv = ps->Qinv ;
            const uint8_t * restrict is_sing = ps->is_singleton ;
            uint8_t * restrict col_a_dirty = ps->col_a_dirty ;
            const Int * restrict Off_csc2csr = (solve_sched != NULL) ? solve_sched->Off_csc2csr : NULL ;
            double * restrict Offx_csr = (solve_sched != NULL) ? solve_sched->Offx_csr : NULL ;
            Int my_bdirty = 0 ;

            #pragma omp for schedule(runtime) nowait
            for (Int oldcol = 0 ; oldcol < n ; oldcol++)
            {
                Int p0 = Ap [oldcol], p1 = Ap [oldcol + 1] ;
                uint64_t diff = 0 ;
                for (Int p = p0 ; p < p1 ; p++)
                {
                    diff |= (Az_u64 [p] ^ prev_u64 [p]) ;
                }
                if (diff == 0)
                {
                    continue ;
                }

                if (use_rel)
                {
                    int sig_dirty = 0 ;
                    for (Int p = p0 ; p < p1 ; p++)
                    {
                        if (Az_u64 [p] == prev_u64 [p]) continue ;
                        double a = Az [p], b = prev_dbl [p] ;
                        double da = fabs (a - b), pa = fabs (b) ;
                        if (!(da <= az_rel * pa))
                        {
                            sig_dirty = 1 ;
                            break ;
                        }
                    }
                    if (!sig_dirty) continue ;
                }

                for (Int p = p0 ; p < p1 ; p++)
                {
                    prev_u64 [p] = Az_u64 [p] ;
                }

                Int kg = Qinv [oldcol] ;
                Int op0 = Offp [kg], op1 = Offp [kg + 1] ;
                if (scale_pos)
                {
                    for (Int op = op0 ; op < op1 ; op++)
                    {
                        Int idx = ref_off_p [op] ;
                        double val = Az [idx] * invRs [Ai [idx]] ;
                        Offx [op] = val ;
                        if (Off_csc2csr != NULL) Offx_csr [Off_csc2csr [op]] = val ;
                    }
                }
                else
                {
                    for (Int op = op0 ; op < op1 ; op++)
                    {
                        double val = Az [ref_off_p [op]] ;
                        Offx [op] = val ;
                        if (Off_csc2csr != NULL) Offx_csr [Off_csc2csr [op]] = val ;
                    }
                }

                if (is_sing [kg])
                {
                    Int t0 = ref_blk_col [kg], t1 = ref_blk_col [kg + 1] ;
                    double sv = 0.0 ;
                    if (scale_pos)
                    {
                        for (Int t = t0 ; t < t1 ; t++)
                        {
                            Int idx = ref_blk_p [t] ;
                            sv = Az [idx] * invRs [Ai [idx]] ;
                        }
                    }
                    else
                    {
                        for (Int t = t0 ; t < t1 ; t++)
                        {
                            sv = Az [ref_blk_p [t]] ;
                        }
                    }
                    Udiag [kg] = sv ;
                    if (ref_inv_udiag != NULL)
                        ref_inv_udiag [kg] = (sv != 0.0) ? (1.0 / sv) : 0.0 ;
                    if (SCALAR_IS_NAN (sv)) __atomic_store_n (&shared_bad, 1, __ATOMIC_RELAXED) ;
                }
                else
                {
                    col_a_dirty [kg] = 1 ;
                    my_bdirty++ ;
                }
            }
            if (my_bdirty > 0)
                __atomic_fetch_add (&shared_block_dirty, my_bdirty, __ATOMIC_RELAXED) ;
            #pragma omp barrier

            if (prof && tid == 0) t_p1 = omp_get_wtime () ;

            /* Zero non-singleton columns changed -> LUbx, Lx_prev, Lx_csr, Ux_csr unchanged! */
            if (shared_block_dirty > 0)
            {
                if (use_rel && (long long) shared_block_dirty * ((eff_threads == 1) ? 4LL : 32LL) > (long long) n)
                {
                    /* Global ramp / dt change (>3.125% dirty): refresh exact LU + Lx_prev + sep_Ux_prev + CSR */
                    #pragma omp for schedule(static) nowait
                    for (Int p = 0 ; p < nz ; p++) Numeric->ref_az_prev [p] = Az [p] ;

                    if (scale_pos)
                    {
                        #pragma omp for schedule(static) nowait
                        for (Int p = 0 ; p < npoff ; p++)
                        {
                            Int idx = ref_off_p [p] ;
                            Offx [p] = Az [idx] * invRs [Ai [idx]] ;
                        }
                    }
                    else
                    {
                        #pragma omp for schedule(static) nowait
                        for (Int p = 0 ; p < npoff ; p++) Offx [p] = Az [ref_off_p [p]] ;
                    }

                    #pragma omp for schedule(static) nowait
                    for (Int s = 0 ; s < ps->n_single ; s++)
                    {
                        Int k1 = ps->single_k1 [s] ;
                        Int t0 = ref_blk_col [k1], t1 = ref_blk_col [k1 + 1] ;
                        double sv = 0.0 ;
                        if (scale_pos)
                        {
                            for (Int p = t0 ; p < t1 ; p++)
                            {
                                Int idx = ref_blk_p [p] ;
                                sv = Az [idx] * invRs [Ai [idx]] ;
                            }
                        }
                        else
                        {
                            for (Int p = t0 ; p < t1 ; p++) sv = Az [ref_blk_p [p]] ;
                        }
                        Udiag [k1] = sv ;
                        if (ref_inv_udiag != NULL)
                            ref_inv_udiag [k1] = (sv != 0.0) ? (1.0 / sv) : 0.0 ;
                        if (SCALAR_IS_NAN (sv)) __atomic_store_n (&shared_bad, 1, __ATOMIC_RELAXED) ;
                    }

                    #pragma omp for schedule(static)
                    for (Int k = 0 ; k < n ; k++) col_a_dirty [k] = 0 ;

                    const Int * restrict L_max_row = ps->L_max_row ;
                    Int my_ft1 = 0 ;
                    #pragma omp for schedule(dynamic, 1)
                    for (Int ti = 0 ; ti < ps->n_tasks ; ti++)
                    {
                        if (halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED)) continue ;
                        KLUParTask wt = ps->tasks [ti] ;
                        if (wt.kind == 0)
                        {
                            Int k1 = wt.k1, nk = wt.col_len ;
                            Unit *LU = LUbx [wt.block] ;
                            const Int *Lip = Numeric->Lip + k1, *Llen = Numeric->Llen + k1 ;
                            const Int *Uip = Numeric->Uip + k1, *Ulen = Numeric->Ulen + k1 ;
                            const Int * restrict lmax_b = L_max_row + k1 ;
                            for (Int k = 0 ; k < nk ; k++)
                            {
                                if (halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED)) break ;
                                my_ft1 += klu_par_refactor_col (k, nk, k1, LU, Lip, Llen, Uip, Ulen,
                                    ref_blk_col, ref_blk_p, ref_blk_row, Ai, Az, invRs,
                                    scale_pos, li_sorted, lmax_b, NULL, Udiag, ref_inv_udiag,
                                    0, 0, 0, 0.0, 0.0, NULL, NULL, NULL, NULL, Xr,
                                    NULL, NULL, 0, cur_epoch, -1,
                                    halt_if_sing, &abort_sing, &min_sing_col, &shared_bad,
                                    NULL, NULL, NULL) ;
                            }
                        }
                        else if (wt.kind == 1)
                        {
                            for (Int b = wt.block ; b < wt.k1 ; b++)
                            {
                                Int k1 = R [b], nk = R [b + 1] - k1 ;
                                if (nk <= 1) continue ;
                                if (halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED)) break ;
                                Unit *LU = LUbx [b] ;
                                const Int *Lip = Numeric->Lip + k1, *Llen = Numeric->Llen + k1 ;
                                const Int *Uip = Numeric->Uip + k1, *Ulen = Numeric->Ulen + k1 ;
                                const Int * restrict lmax_b = L_max_row + k1 ;
                                for (Int k = 0 ; k < nk ; k++)
                                {
                                    if (halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED)) break ;
                                    my_ft1 += klu_par_refactor_col (k, nk, k1, LU, Lip, Llen, Uip, Ulen,
                                        ref_blk_col, ref_blk_p, ref_blk_row, Ai, Az, invRs,
                                        scale_pos, li_sorted, lmax_b, NULL, Udiag, ref_inv_udiag,
                                        0, 0, 0, 0.0, 0.0, NULL, NULL, NULL, NULL, Xr,
                                        NULL, NULL, 0, cur_epoch, -1,
                                        halt_if_sing, &abort_sing, &min_sing_col, &shared_bad,
                                        NULL, NULL, NULL) ;
                                }
                            }
                        }
                        else
                        {
                            Int k1 = wt.k1, nk = R [wt.block + 1] - k1 ;
                            Unit *LU = LUbx [wt.block] ;
                            const Int *Lip = Numeric->Lip + k1, *Llen = Numeric->Llen + k1 ;
                            const Int *Uip = Numeric->Uip + k1, *Ulen = Numeric->Ulen + k1 ;
                            const Int * restrict lmax_b = L_max_row + k1 ;
                            const Int *cols = ps->task_cols + wt.col_start ;
                            for (Int ci = 0 ; ci < wt.col_len ; ci++)
                            {
                                if (halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED)) break ;
                                my_ft1 += klu_par_refactor_col (cols [ci], nk, k1, LU, Lip, Llen, Uip, Ulen,
                                    ref_blk_col, ref_blk_p, ref_blk_row, Ai, Az, invRs,
                                    scale_pos, li_sorted, lmax_b, NULL, Udiag, ref_inv_udiag,
                                    0, 0, 0, 0.0, 0.0, NULL, NULL, NULL, NULL, Xr,
                                    NULL, NULL, 0, cur_epoch, -1,
                                    halt_if_sing, &abort_sing, &min_sing_col, &shared_bad,
                                    NULL, NULL, NULL) ;
                            }
                        }
                    }
                    if (my_ft1 > 0)
                        __atomic_fetch_add (&shared_factored_t1, my_ft1, __ATOMIC_RELAXED) ;
                    if (prof && tid == 0) t_p2 = omp_get_wtime () ;

                    Int my_ft2 = 0 ;
                    for (Int gi = 0 ; gi < ps->n_seps ; gi++)
                    {
                        KLUSepSched *ss = &ps->seps [gi] ;
                        Int k1 = ss->k1, nk = ss->nk, n_sep = ss->n_sep ;
                        Unit *LU = LUbx [ss->block] ;
                        const Int *Lip = Numeric->Lip + k1, *Llen = Numeric->Llen + k1 ;
                        const Int *Uip = Numeric->Uip + k1, *Ulen = Numeric->Ulen + k1 ;
                        const Int * restrict lmax_b = L_max_row + k1 ;
                        #pragma omp single
                        {
                            ss->next_sep_cursor = 0 ;
                            ss->n_active_seps = n_sep ;
                        }
#ifdef KLU_HAVE_DENSE_TAIL_HOST
                        Int sep_lim_1 = klu_dense_tail_active (&ss->dense_tail)
                            ? ss->dense_tail.meta.si_start : n_sep ;
#else
                        Int sep_lim_1 = n_sep ;
#endif
                        for (;;)
                        {
                            Int si = __atomic_fetch_add (&ss->next_sep_cursor, 1, __ATOMIC_RELAXED) ;
                            if (si >= sep_lim_1) break ;
                            if (halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED))
                            {
                                __atomic_store_n (&ss->sep_done [(size_t) si * 16u], cur_epoch, __ATOMIC_RELEASE) ;
                                continue ;
                            }
                            my_ft2 += klu_par_refactor_col (ss->sep_cols [si], nk, k1, LU, Lip, Llen, Uip, Ulen,
                                ref_blk_col, ref_blk_p, ref_blk_row, Ai, Az, invRs,
                                scale_pos, li_sorted, lmax_b, NULL, Udiag, ref_inv_udiag,
                                0, 0, 0, 0.0, 0.0, NULL, NULL, NULL, NULL, Xr,
                                ss->sep_slot_1b, ss->sep_done, ss->sep_up_start [si],
                                cur_epoch, si, halt_if_sing, &abort_sing, &min_sing_col, &shared_bad,
                                NULL, NULL, NULL) ;
                        }
                        #pragma omp barrier
#ifdef KLU_HAVE_DENSE_TAIL_HOST
                        if (klu_dense_tail_active (&ss->dense_tail) &&
                            !(halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED)))
                        {
                            int dt_approx = 0 ;
                            ss->dense_tail.ops->exec_omp (
                                ss->dense_tail.ctx, tid, eff_threads, k1, nk, LU,
                                Lip, Llen, Uip, Ulen, ref_blk_col, ref_blk_p, ref_blk_row,
                                Ai, Az, invRs, scale_pos, Udiag, ref_inv_udiag,
                                0, 0.0, NULL, NULL, NULL,
                                NULL, NULL, ss->sep_Ux_prev, ss->sep_ux_off,
                                ss->sep_A_prev, ss->sep_a_off,
                                ss->sep_done, cur_epoch, Xr,
                                halt_if_sing, &abort_sing, &min_sing_col, &shared_bad,
                                &dt_approx) ;
                            if (dt_approx) shared_dt_approx = 1 ;
                            if (tid == 0) my_ft2 += ss->dense_tail.meta.S ;
                        }
#endif
                    }
                    if (my_ft2 > 0)
                        __atomic_fetch_add (&shared_factored_t2, my_ft2, __ATOMIC_RELAXED) ;
                    if (prof && tid == 0) t_p3 = omp_get_wtime () ;

                    if (!(halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED)))
                    {
                        if (solve_sched != NULL) klu_solve_sched_update_omp (solve_sched, Numeric) ;
                        if (ps->Lx_prev != NULL && !__atomic_load_n (&shared_bad, __ATOMIC_RELAXED))
                        {
                            const uint32_t * restrict col_blk = ps->col_block ;
                            const size_t * restrict loff_arr = ps->L_prev_off ;
                            double * restrict lx_prev_arr = ps->Lx_prev ;
                            double * restrict lmax_abs_arr = ps->L_max_abs ;
                            #pragma omp for schedule(static, 1024) nowait
                            for (Int kg = 0 ; kg < n ; kg++)
                            {
                                if (is_sing [kg]) { lmax_abs_arr [kg] = 1.0 ; continue ; }
                                Int b = (Int) col_blk [kg] ;
                                Int k1 = R [b], kc = kg - k1 ;
                                const Int *Lip_b = Numeric->Lip + k1, *Llen_b = Numeric->Llen + k1 ;
                                Unit *LU_b = LUbx [b] ;
                                Int *Li_c, llen_c ;
                                double *Lx_c ;
                                GET_POINTER (LU_b, Lip_b, Llen_b, Li_c, Lx_c, kc, llen_c) ;
                                (void) Li_c ;
                                double lmx = 1.0 ;
                                if (llen_c > 0)
                                {
                                    memcpy (lx_prev_arr + loff_arr [kg], Lx_c, (size_t) llen_c * sizeof (double)) ;
                                    for (Int pm = 0 ; pm < llen_c ; pm++)
                                    {
                                        double av = fabs (Lx_c [pm]) ;
                                        if (av > lmx) lmx = av ;
                                    }
                                }
                                lmax_abs_arr [kg] = lmx ;
                            }
                            for (Int gi = 0 ; gi < ps->n_seps ; gi++)
                            {
                                KLUSepSched *ss = &ps->seps [gi] ;
                                if (ss->sep_Ux_prev == NULL || ss->sep_ux_off == NULL) continue ;
                                Int k1_s = ss->k1, n_sep_s = ss->n_sep ;
                                const Int *Uip_s = Numeric->Uip + k1_s, *Ulen_s = Numeric->Ulen + k1_s ;
                                Unit *LU_s = LUbx [ss->block] ;
                                #pragma omp for schedule(static, 64) nowait
                                for (Int si = 0 ; si < n_sep_s ; si++)
                                {
                                    Int sk = ss->sep_cols [si], ulen_s ;
                                    Int *Ui_s ;
                                    double *Ux_s ;
                                    GET_POINTER (LU_s, Uip_s, Ulen_s, Ui_s, Ux_s, sk, ulen_s) ;
                                    (void) Ui_s ;
                                    if (ulen_s > 0)
                                        memcpy (ss->sep_Ux_prev + ss->sep_ux_off [si], Ux_s,
                                                (size_t) ulen_s * sizeof (double)) ;
                                    if (ss->sep_A_prev != NULL && ss->sep_a_off != NULL)
                                    {
                                        Int t0 = ref_blk_col [k1_s + sk], t1 = ref_blk_col [k1_s + sk + 1] ;
                                        double *ap_k = ss->sep_A_prev + ss->sep_a_off [si] ;
                                        if (scale_pos)
                                        {
                                            for (Int t = t0, ai = 0 ; t < t1 ; t++, ai++)
                                            {
                                                Int idx = ref_blk_p [t] ;
                                                ap_k [ai] = Az [idx] * invRs [Ai [idx]] ;
                                            }
                                        }
                                        else
                                        {
                                            for (Int t = t0, ai = 0 ; t < t1 ; t++, ai++)
                                                ap_k [ai] = Az [ref_blk_p [t]] ;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                else
                {
                    unsigned char * restrict all_dirty = ps->col_dirty_buf ;
                    const Int * restrict L_max_row = ps->L_max_row ;
                    Int * restrict L_fdr = ps->L_first_dirty_row ;
                    const double * restrict Az_eff = use_rel ? Numeric->ref_az_prev : Az ;
                    const double * restrict lx_prev_arr = use_rel ? ps->Lx_prev : NULL ;
                    const size_t * restrict loff_arr = use_rel ? ps->L_prev_off : NULL ;
                    Int my_ft1 = 0 ;
                    Int my_ft2 = 0 ;

                    /* Tier 1: LPT-scheduled independent blocks & subtrees with O(cnt) clean-skip */
                    #pragma omp for schedule(dynamic, 1) nowait
                    for (Int ti = 0 ; ti < ps->n_tasks ; ti++)
                    {
                        if (halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED))
                            continue ;
                        KLUParTask wt = ps->tasks [ti] ;
                        if (wt.kind == 0)
                        {
                            Int k1 = wt.k1, nk = wt.col_len ;
                            if (memchr (col_a_dirty + k1, 1, (size_t) nk) == NULL)
                                continue ;
                            Unit *LU = LUbx [wt.block] ;
                            const Int *Lip = Numeric->Lip + k1, *Llen = Numeric->Llen + k1 ;
                            const Int *Uip = Numeric->Uip + k1, *Ulen = Numeric->Ulen + k1 ;
                            unsigned char * restrict col_dirty = all_dirty + k1 ;
                            const uint8_t * restrict a_dirty_b = col_a_dirty + k1 ;
                            const Int * restrict lmax_b = L_max_row + k1 ;
                            Int * restrict lfdr_b = L_fdr + k1 ;
                            for (Int k = 0 ; k < nk ; k++)
                            {
                                if (halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED)) break ;
                                my_ft1 += klu_par_refactor_col (k, nk, k1, LU, Lip, Llen, Uip, Ulen,
                                    ref_blk_col, ref_blk_p, ref_blk_row, Ai, Az_eff, invRs,
                                    scale_pos, li_sorted, lmax_b, lfdr_b, Udiag, ref_inv_udiag,
                                    1, 0, use_rel, lx_rel, lx_abs, lx_prev_arr, loff_arr,
                                    a_dirty_b, col_dirty, Xr,
                                    NULL, NULL, 0, cur_epoch, -1,
                                    halt_if_sing, &abort_sing, &min_sing_col, &shared_bad,
                                    prof ? &rcut_cols : NULL, prof ? &valcut_cols : NULL, NULL) ;
                            }
                        }
                        else if (wt.kind == 1)
                        {
                            Int k_lo = R [wt.block], k_hi = R [wt.k1] ;
                            if (k_hi <= k_lo || memchr (col_a_dirty + k_lo, 1, (size_t) (k_hi - k_lo)) == NULL)
                                continue ;
                            for (Int b = wt.block ; b < wt.k1 ; b++)
                            {
                                Int k1 = R [b], nk = R [b + 1] - k1 ;
                                if (nk <= 1) continue ;
                                if (memchr (col_a_dirty + k1, 1, (size_t) nk) == NULL) continue ;
                                if (halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED)) break ;
                                Unit *LU = LUbx [b] ;
                                const Int *Lip = Numeric->Lip + k1, *Llen = Numeric->Llen + k1 ;
                                const Int *Uip = Numeric->Uip + k1, *Ulen = Numeric->Ulen + k1 ;
                                unsigned char * restrict col_dirty = all_dirty + k1 ;
                                const uint8_t * restrict a_dirty_b = col_a_dirty + k1 ;
                                const Int * restrict lmax_b = L_max_row + k1 ;
                                Int * restrict lfdr_b = L_fdr + k1 ;
                                for (Int k = 0 ; k < nk ; k++)
                                {
                                    if (halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED)) break ;
                                    my_ft1 += klu_par_refactor_col (k, nk, k1, LU, Lip, Llen, Uip, Ulen,
                                        ref_blk_col, ref_blk_p, ref_blk_row, Ai, Az_eff, invRs,
                                        scale_pos, li_sorted, lmax_b, lfdr_b, Udiag, ref_inv_udiag,
                                        1, 0, use_rel, lx_rel, lx_abs, lx_prev_arr, loff_arr,
                                        a_dirty_b, col_dirty, Xr,
                                        NULL, NULL, 0, cur_epoch, -1,
                                        halt_if_sing, &abort_sing, &min_sing_col, &shared_bad,
                                        prof ? &rcut_cols : NULL, prof ? &valcut_cols : NULL, NULL) ;
                                }
                            }
                        }
                        else
                        {
                            Int k1 = wt.k1 ;
                            Int nk = R [wt.block + 1] - k1 ;
                            Unit *LU = LUbx [wt.block] ;
                            const Int *Lip = Numeric->Lip + k1, *Llen = Numeric->Llen + k1 ;
                            const Int *Uip = Numeric->Uip + k1, *Ulen = Numeric->Ulen + k1 ;
                            unsigned char * restrict col_dirty = all_dirty + k1 ;
                            const uint8_t * restrict a_dirty_b = col_a_dirty + k1 ;
                            const Int * restrict lmax_b = L_max_row + k1 ;
                            Int * restrict lfdr_b = L_fdr + k1 ;
                            uint8_t *sep_cand = (wt.sep_idx >= 0) ? ps->seps [wt.sep_idx].sep_cand : NULL ;
                            const KLUParSubtree *subs = ps->subtrees + wt.sub_start ;

                            for (Int sb = 0 ; sb < wt.sub_cnt ; sb++)
                            {
                                if (halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED)) break ;
                                const Int *cols = ps->task_cols + subs [sb].col_start ;
                                Int clen = subs [sb].col_len ;
                                Int first_ci = -1 ;
                                for (Int ci = 0 ; ci < clen ; ci++)
                                {
                                    if (a_dirty_b [cols [ci]]) { first_ci = ci ; break ; }
                                }
                                if (first_ci < 0) continue ;

                                unsigned char sub_lx_dirty = 0 ;
                                for (Int ci = first_ci ; ci < clen ; ci++)
                                {
                                    if (halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED)) break ;
                                    Int col = cols [ci] ;
                                    my_ft1 += klu_par_refactor_col (col, nk, k1, LU, Lip, Llen, Uip, Ulen,
                                        ref_blk_col, ref_blk_p, ref_blk_row, Ai, Az_eff, invRs,
                                        scale_pos, li_sorted, lmax_b, lfdr_b, Udiag, ref_inv_udiag,
                                        1, 0, use_rel, lx_rel, lx_abs, lx_prev_arr, loff_arr,
                                        a_dirty_b, col_dirty, Xr,
                                        NULL, NULL, 0, cur_epoch, -1,
                                        halt_if_sing, &abort_sing, &min_sing_col, &shared_bad,
                                        prof ? &rcut_cols : NULL, prof ? &valcut_cols : NULL, NULL) ;
                                    sub_lx_dirty |= (col_dirty [col] & 1u) ;
                                }
                                if (sub_lx_dirty != 0)
                                {
                                    Int pslot = subs [sb].sep_parent_slot_1b ;
                                    if (pslot > 0 && sep_cand != NULL)
                                    {
                                        __atomic_store_n (&sep_cand [pslot - 1], 1, __ATOMIC_RELAXED) ;
                                    }
                                }
                            }
                        }
                    }
                    if (my_ft1 > 0)
                        __atomic_fetch_add (&shared_factored_t1, my_ft1, __ATOMIC_RELAXED) ;
                    #pragma omp barrier
                    if (prof && tid == 0) t_p2 = omp_get_wtime () ;

                    /* Tier 2: Candidate separator compaction + sparse delta-update / r_dirty wavefront */
                    int use_inc_t2 = (use_rel || ((long long) shared_block_dirty * 8LL <= (long long) n)) ? 1 : 0 ;
                    for (Int gi = 0 ; gi < ps->n_seps ; gi++)
                    {
                        KLUSepSched *ss = &ps->seps [gi] ;
                        Int k1 = ss->k1, nk = ss->nk, n_sep = ss->n_sep ;
                        Unit *LU = LUbx [ss->block] ;
                        const Int *Lip = Numeric->Lip + k1, *Llen = Numeric->Llen + k1 ;
                        const Int *Uip = Numeric->Uip + k1, *Ulen = Numeric->Ulen + k1 ;
                        unsigned char * restrict col_dirty = all_dirty + k1 ;
                        const uint8_t * restrict a_dirty_b = col_a_dirty + k1 ;
                        const Int * restrict lmax_b = L_max_row + k1 ;
                        Int * restrict lfdr_b = L_fdr + k1 ;

                        #pragma omp single
                        {
                            uint8_t * restrict sep_cand = ss->sep_cand ;
                            const Int * restrict sep_cols = ss->sep_cols ;
                            const Int * restrict sep_par = ss->sep_parent_slot_1b ;
                            Int * restrict active_seps = ss->active_seps ;
                            uint32_t * restrict sep_done = ss->sep_done ;
                            Int n_act = 0 ;

                            for (Int si = 0 ; si < n_sep ; si++)
                            {
                                uint8_t cd = sep_cand [si] ;
                                sep_cand [si] = 0 ;
                                Int k = sep_cols [si] ;
                                if (a_dirty_b [k]) cd = 1 ;
                                if (!cd)
                                {
                                    sep_done [(size_t) si * 16u] = cur_epoch ;
                                    continue ;
                                }
                                Int pslot = sep_par [si] ;
                                if (pslot > 0) sep_cand [pslot - 1] = 1 ;
                                active_seps [n_act++] = si ;
                            }
                            ss->n_active_seps = n_act ;
                            ss->next_sep_cursor = 0 ;
#ifdef KLU_HAVE_DENSE_TAIL_HOST
                            ss->n_active_pre = n_act ;
                            ss->use_dense_tail = 0 ;
                            if (klu_dense_tail_active (&ss->dense_tail) && n_act > 0)
                            {
                                Int pre = 0 ;
                                Int si_st = ss->dense_tail.meta.si_start ;
                                while (pre < n_act && active_seps [pre] < si_st) pre++ ;
                                if (n_act - pre > 0)
                                {
                                    ss->n_active_pre = pre ;
                                    ss->use_dense_tail = 1 ;
                                }
                            }
#endif
                        }
                        /* Implicit barrier at end of omp single */

                        Int n_act = ss->n_active_seps ;
#ifdef KLU_HAVE_DENSE_TAIL_HOST
                        Int n_act_pre = ss->use_dense_tail ? ss->n_active_pre : n_act ;
                        int do_dense_tail = ss->use_dense_tail ;
#else
                        Int n_act_pre = n_act ;
#endif
                        if (n_act > 0)
                        {
                            if (use_inc_t2)
                            {
                                int can_delta = (use_rel && li_sorted && lx_prev_arr != NULL &&
                                                 ps->L_max_abs != NULL &&
                                                 ss->sep_Ux_prev != NULL && ss->sep_ux_off != NULL) ? 1 : 0 ;
                                const double * restrict lmax_abs_b = can_delta ? (ps->L_max_abs + k1) : NULL ;
                                for (;;)
                                {
                                    Int idx = __atomic_fetch_add (&ss->next_sep_cursor, 1, __ATOMIC_RELAXED) ;
                                    if (idx >= n_act_pre) break ;
                                    Int si = ss->active_seps [idx] ;
                                    if (halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED))
                                    {
                                        __atomic_store_n (&ss->sep_done [(size_t) si * 16u], cur_epoch, __ATOMIC_RELEASE) ;
                                        continue ;
                                    }
                                    Int sk = ss->sep_cols [si] ;
                                    int has_sep_a = (ss->sep_A_prev != NULL && ss->sep_a_off != NULL) ? 1 : 0 ;
                                    if (can_delta && (!a_dirty_b [sk] || has_sep_a))
                                    {
                                        my_ft2 += klu_par_refactor_col_delta (sk, nk, k1, LU, Lip, Llen, Uip, Ulen,
                                            ref_blk_col, ref_blk_p, ref_blk_row, Ai, Az_eff, invRs,
                                            scale_pos, lmax_b, lfdr_b, Udiag, ref_inv_udiag,
                                            lx_rel, lx_abs, lx_prev_arr, loff_arr,
                                            lmax_abs_b, ss->sep_Ux_prev + ss->sep_ux_off [si],
                                            (int) a_dirty_b [sk],
                                            has_sep_a ? (ss->sep_A_prev + ss->sep_a_off [si]) : NULL,
                                            a_dirty_b, col_dirty, Xr,
                                            ss->sep_slot_1b, ss->sep_done, ss->sep_up_start [si],
                                            cur_epoch, si, halt_if_sing, &abort_sing, &min_sing_col, &shared_bad,
                                            prof ? &rcut_cols : NULL, prof ? &valcut_cols : NULL,
                                            prof ? &sepskip_cols : NULL, prof ? &delta_cols : NULL,
                                            prof ? &delta_up_used : NULL, prof ? &delta_up_tot : NULL) ;
                                    }
                                    else
                                    {
                                        my_ft2 += klu_par_refactor_col (sk, nk, k1, LU, Lip, Llen, Uip, Ulen,
                                            ref_blk_col, ref_blk_p, ref_blk_row, Ai, Az_eff, invRs,
                                            scale_pos, li_sorted, lmax_b, lfdr_b, Udiag, ref_inv_udiag,
                                            1, 0, use_rel, lx_rel, lx_abs, lx_prev_arr, loff_arr,
                                            a_dirty_b, col_dirty, Xr,
                                            ss->sep_slot_1b, ss->sep_done, ss->sep_up_start [si],
                                            cur_epoch, si, halt_if_sing, &abort_sing, &min_sing_col, &shared_bad,
                                            prof ? &rcut_cols : NULL, prof ? &valcut_cols : NULL, prof ? &sepskip_cols : NULL) ;
                                        if (can_delta)
                                        {
                                            Int *Ui_s, ulen_s ;
                                            double *Ux_s ;
                                            GET_POINTER (LU, Uip, Ulen, Ui_s, Ux_s, sk, ulen_s) ;
                                            (void) Ui_s ;
                                            if (ulen_s > 0)
                                                memcpy (ss->sep_Ux_prev + ss->sep_ux_off [si], Ux_s,
                                                        (size_t) ulen_s * sizeof (double)) ;
                                        }
                                    }
                                }
                            }
                            else
                            {
                                for (;;)
                                {
                                    Int idx = __atomic_fetch_add (&ss->next_sep_cursor, 1, __ATOMIC_RELAXED) ;
                                    if (idx >= n_act_pre) break ;
                                    Int si = ss->active_seps [idx] ;
                                    if (halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED))
                                    {
                                        __atomic_store_n (&ss->sep_done [(size_t) si * 16u], cur_epoch, __ATOMIC_RELEASE) ;
                                        continue ;
                                    }
                                    my_ft2 += klu_par_refactor_col (ss->sep_cols [si], nk, k1, LU, Lip, Llen, Uip, Ulen,
                                        ref_blk_col, ref_blk_p, ref_blk_row, Ai, Az_eff, invRs,
                                        scale_pos, li_sorted, lmax_b, NULL, Udiag, ref_inv_udiag,
                                        0, 0, 0, 0.0, 0.0, NULL, NULL, NULL, NULL, Xr,
                                        ss->sep_slot_1b, ss->sep_done, ss->sep_up_start [si],
                                        cur_epoch, si, halt_if_sing, &abort_sing, &min_sing_col, &shared_bad,
                                        NULL, NULL, NULL) ;
                                }
                            }
                            #pragma omp barrier
#ifdef KLU_HAVE_DENSE_TAIL_HOST
                            if (do_dense_tail && klu_dense_tail_active (&ss->dense_tail) &&
                                !(halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED)))
                            {
                                int dt_approx = 0 ;
                                ss->dense_tail.ops->exec_omp (
                                    ss->dense_tail.ctx, tid, eff_threads, k1, nk, LU,
                                    Lip, Llen, Uip, Ulen, ref_blk_col, ref_blk_p, ref_blk_row,
                                    Ai, Az_eff, invRs, scale_pos, Udiag, ref_inv_udiag,
                                    (use_inc_t2 && use_rel) ? 1 : 0, lx_rel,
                                    lx_prev_arr, loff_arr, a_dirty_b,
                                    col_dirty, lfdr_b, ss->sep_Ux_prev, ss->sep_ux_off,
                                    ss->sep_A_prev, ss->sep_a_off,
                                    ss->sep_done, cur_epoch, Xr,
                                    halt_if_sing, &abort_sing, &min_sing_col, &shared_bad,
                                    &dt_approx) ;
                                if (dt_approx) shared_dt_approx = 1 ;
                                if (tid == 0) my_ft2 += ss->dense_tail.meta.S ;
                            }
                            else if (tid == 0 && klu_dense_tail_active (&ss->dense_tail))
                            {
                                klu_dense_tail_invalidate (&ss->dense_tail) ;
                            }
#endif
                        }
                    }
                    if (my_ft2 > 0)
                        __atomic_fetch_add (&shared_factored_t2, my_ft2, __ATOMIC_RELAXED) ;
                    #pragma omp barrier
                    if (prof && tid == 0) t_p3 = omp_get_wtime () ;

                    /* Incremental CSR + Lx_prev sync for modified columns */
                    if (!(halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED)))
                    {
                        if (solve_sched != NULL)
                        {
                            Int eff_dirty_csr = use_inc_t2 ? (shared_factored_t1 + shared_factored_t2) : n ;
                            klu_solve_sched_update_inc_omp (solve_sched, Numeric, all_dirty, eff_dirty_csr) ;
                        }
                        if (use_rel && lx_prev_arr != NULL && !__atomic_load_n (&shared_bad, __ATOMIC_RELAXED))
                        {
                            const uint32_t * restrict col_blk = ps->col_block ;
                            double * restrict lx_prev_mut = ps->Lx_prev ;
                            double * restrict lmax_abs_mut = ps->L_max_abs ;
                            #pragma omp for schedule(dynamic, 1024) nowait
                            for (Int kg = 0 ; kg < n ; kg++)
                            {
                                if ((all_dirty [kg] & 1u) == 0) continue ;
                                Int b = (Int) col_blk [kg] ;
                                Int k1 = R [b], kc = kg - k1 ;
                                const Int *Lip_b = Numeric->Lip + k1, *Llen_b = Numeric->Llen + k1 ;
                                Unit *LU_b = LUbx [b] ;
                                Int *Li_c, llen_c ;
                                double *Lx_c ;
                                GET_POINTER (LU_b, Lip_b, Llen_b, Li_c, Lx_c, kc, llen_c) ;
                                (void) Li_c ;
                                double lmx = 1.0 ;
                                if (llen_c > 0)
                                {
                                    memcpy (lx_prev_mut + loff_arr [kg], Lx_c, (size_t) llen_c * sizeof (double)) ;
                                    for (Int pm = 0 ; pm < llen_c ; pm++)
                                    {
                                        double av = fabs (Lx_c [pm]) ;
                                        if (av > lmx) lmx = av ;
                                    }
                                }
                                lmax_abs_mut [kg] = lmx ;
                            }
                        }
                    }
                    #pragma omp barrier

                    /* Restore zeroed-buffer invariant for next incremental call */
                    #pragma omp for schedule(static) nowait
                    for (Int k = 0 ; k < n ; k++)
                    {
                        col_a_dirty [k] = 0 ;
                        all_dirty [k] = 0 ;
                    }
                }
            }
        }
        else
        {
            /* Full Parallel Refactor (1st refactor, scale==0 without cache, or NGSPICE_NO_KLU_INC=1) */
            if (scale_pos && !use_partial)
            {
                #pragma omp for schedule(static)
                for (Int k = 0 ; k < n ; k++) Rs [k] = 0.0 ;

                if (scale >= 2)
                {
                    uint64_t * restrict Rs_u64 = (uint64_t *) Rs ;
                    #pragma omp for schedule(static)
                    for (Int p = 0 ; p < nz ; p++)
                    {
                        double a = fabs (Az [p]) ;
                        if (a > 0.0)
                        {
                            uint64_t ua ;
                            memcpy (&ua, &a, sizeof (ua)) ;
                            uint64_t *slot = &Rs_u64 [Ai [p]] ;
                            uint64_t cur = __atomic_load_n (slot, __ATOMIC_RELAXED) ;
                            while (ua > cur)
                            {
                                if (__atomic_compare_exchange_n (slot, &cur, ua, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
                                    break ;
                            }
                        }
                    }
                }
                else
                {
                    /* scale == 1: preserve exact sequential sum order */
                    #pragma omp single
                    {
                        for (Int p = 0 ; p < nz ; p++) Rs [Ai [p]] += fabs (Az [p]) ;
                    }
                }

                #pragma omp for schedule(static)
                for (Int k = 0 ; k < n ; k++)
                {
                    double rk = Rs [k] ;
                    if (rk == 0.0) { Rs [k] = 1.0 ; invRs [k] = 1.0 ; }
                    else invRs [k] = 1.0 / rk ;
                }
            }

            if (scale_pos)
            {
                #pragma omp for schedule(static) nowait
                for (Int p = 0 ; p < npoff ; p++)
                {
                    Int idx = ref_off_p [p] ;
                    Offx [p] = Az [idx] * invRs [Ai [idx]] ;
                }
            }
            else
            {
                #pragma omp for schedule(static) nowait
                for (Int p = 0 ; p < npoff ; p++)
                {
                    Offx [p] = Az [ref_off_p [p]] ;
                }
            }

            #pragma omp for schedule(static) nowait
            for (Int s = 0 ; s < ps->n_single ; s++)
            {
                Int k1 = ps->single_k1 [s] ;
                Int t0 = ref_blk_col [k1], t1 = ref_blk_col [k1 + 1] ;
                double sv = 0.0 ;
                if (scale_pos)
                {
                    for (Int p = t0 ; p < t1 ; p++)
                    {
                        Int idx = ref_blk_p [p] ;
                        sv = Az [idx] * invRs [Ai [idx]] ;
                    }
                }
                else
                {
                    for (Int p = t0 ; p < t1 ; p++)
                    {
                        sv = Az [ref_blk_p [p]] ;
                    }
                }
                Udiag [k1] = sv ;
                if (ref_inv_udiag != NULL)
                    ref_inv_udiag [k1] = (sv != 0.0) ? (1.0 / sv) : 0.0 ;
                if (SCALAR_IS_NAN (sv)) __atomic_store_n (&shared_bad, 1, __ATOMIC_RELAXED) ;
            }

            if (prof && tid == 0) t_p1 = omp_get_wtime () ;

            const Int * restrict L_max_row = ps->L_max_row ;
            Int my_ft1 = 0 ;

            /* Tier 1: LPT-scheduled independent blocks & subtrees */
            #pragma omp for schedule(dynamic, 1)
            for (Int ti = 0 ; ti < ps->n_tasks ; ti++)
            {
                if (halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED))
                    continue ;
                KLUParTask wt = ps->tasks [ti] ;
                if (wt.kind == 0)
                {
                    Int k1 = wt.k1, nk = wt.col_len ;
                    Unit *LU = LUbx [wt.block] ;
                    const Int *Lip = Numeric->Lip + k1, *Llen = Numeric->Llen + k1 ;
                    const Int *Uip = Numeric->Uip + k1, *Ulen = Numeric->Ulen + k1 ;
                    const Int * restrict lmax_b = L_max_row + k1 ;
                    for (Int k = 0 ; k < nk ; k++)
                    {
                        if (halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED)) break ;
                        my_ft1 += klu_par_refactor_col (k, nk, k1, LU, Lip, Llen, Uip, Ulen,
                            ref_blk_col, ref_blk_p, ref_blk_row, Ai, Az, invRs,
                            scale_pos, li_sorted, lmax_b, NULL, Udiag, ref_inv_udiag,
                            0, 0, 0, 0.0, 0.0, NULL, NULL, NULL, NULL, Xr,
                            NULL, NULL, 0, cur_epoch, -1,
                            halt_if_sing, &abort_sing, &min_sing_col, &shared_bad,
                            NULL, NULL, NULL) ;
                    }
                }
                else if (wt.kind == 1)
                {
                    for (Int b = wt.block ; b < wt.k1 ; b++)
                    {
                        Int k1 = R [b], nk = R [b + 1] - k1 ;
                        if (nk <= 1) continue ;
                        if (halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED)) break ;
                        Unit *LU = LUbx [b] ;
                        const Int *Lip = Numeric->Lip + k1, *Llen = Numeric->Llen + k1 ;
                        const Int *Uip = Numeric->Uip + k1, *Ulen = Numeric->Ulen + k1 ;
                        const Int * restrict lmax_b = L_max_row + k1 ;
                        for (Int k = 0 ; k < nk ; k++)
                        {
                            if (halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED)) break ;
                            my_ft1 += klu_par_refactor_col (k, nk, k1, LU, Lip, Llen, Uip, Ulen,
                                ref_blk_col, ref_blk_p, ref_blk_row, Ai, Az, invRs,
                                scale_pos, li_sorted, lmax_b, NULL, Udiag, ref_inv_udiag,
                                0, 0, 0, 0.0, 0.0, NULL, NULL, NULL, NULL, Xr,
                                NULL, NULL, 0, cur_epoch, -1,
                                halt_if_sing, &abort_sing, &min_sing_col, &shared_bad,
                                NULL, NULL, NULL) ;
                        }
                    }
                }
                else
                {
                    Int k1 = wt.k1 ;
                    Int nk = R [wt.block + 1] - k1 ;
                    Unit *LU = LUbx [wt.block] ;
                    const Int *Lip = Numeric->Lip + k1, *Llen = Numeric->Llen + k1 ;
                    const Int *Uip = Numeric->Uip + k1, *Ulen = Numeric->Ulen + k1 ;
                    const Int * restrict lmax_b = L_max_row + k1 ;
                    const Int *cols = ps->task_cols + wt.col_start ;
                    for (Int ci = 0 ; ci < wt.col_len ; ci++)
                    {
                        if (halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED)) break ;
                        my_ft1 += klu_par_refactor_col (cols [ci], nk, k1, LU, Lip, Llen, Uip, Ulen,
                            ref_blk_col, ref_blk_p, ref_blk_row, Ai, Az, invRs,
                            scale_pos, li_sorted, lmax_b, NULL, Udiag, ref_inv_udiag,
                            0, 0, 0, 0.0, 0.0, NULL, NULL, NULL, NULL, Xr,
                            NULL, NULL, 0, cur_epoch, -1,
                            halt_if_sing, &abort_sing, &min_sing_col, &shared_bad,
                            NULL, NULL, NULL) ;
                    }
                }
            }
            if (prof && my_ft1 > 0)
                __atomic_fetch_add (&shared_factored_t1, my_ft1, __ATOMIC_RELAXED) ;
            if (prof && tid == 0) t_p2 = omp_get_wtime () ;

            /* Tier 2: Dynamic pipelined wavefront across giant-block separator columns */
            for (Int gi = 0 ; gi < ps->n_seps ; gi++)
            {
                KLUSepSched *ss = &ps->seps [gi] ;
                Int k1 = ss->k1, nk = ss->nk, n_sep = ss->n_sep ;
                Unit *LU = LUbx [ss->block] ;
                const Int *Lip = Numeric->Lip + k1, *Llen = Numeric->Llen + k1 ;
                const Int *Uip = Numeric->Uip + k1, *Ulen = Numeric->Ulen + k1 ;
                const Int * restrict lmax_b = L_max_row + k1 ;

                #pragma omp single
                {
                    ss->next_sep_cursor = 0 ;
                    ss->n_active_seps = n_sep ;
                }

#ifdef KLU_HAVE_DENSE_TAIL_HOST
                Int sep_lim_3 = klu_dense_tail_active (&ss->dense_tail)
                    ? ss->dense_tail.meta.si_start : n_sep ;
#else
                Int sep_lim_3 = n_sep ;
#endif
                for (;;)
                {
                    Int si = __atomic_fetch_add (&ss->next_sep_cursor, 1, __ATOMIC_RELAXED) ;
                    if (si >= sep_lim_3) break ;
                    if (halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED))
                    {
                        __atomic_store_n (&ss->sep_done [(size_t) si * 16u], cur_epoch, __ATOMIC_RELEASE) ;
                        continue ;
                    }
                    klu_par_refactor_col (ss->sep_cols [si], nk, k1, LU, Lip, Llen, Uip, Ulen,
                        ref_blk_col, ref_blk_p, ref_blk_row, Ai, Az, invRs,
                        scale_pos, li_sorted, lmax_b, NULL, Udiag, ref_inv_udiag,
                        0, 0, 0, 0.0, 0.0, NULL, NULL, NULL, NULL, Xr,
                        ss->sep_slot_1b, ss->sep_done, ss->sep_up_start [si],
                        cur_epoch, si, halt_if_sing, &abort_sing, &min_sing_col, &shared_bad,
                        NULL, NULL, NULL) ;
                }
                #pragma omp barrier
#ifdef KLU_HAVE_DENSE_TAIL_HOST
                if (klu_dense_tail_active (&ss->dense_tail) &&
                    !(halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED)))
                {
                    int dt_approx = 0 ;
                    ss->dense_tail.ops->exec_omp (
                        ss->dense_tail.ctx, tid, eff_threads, k1, nk, LU,
                        Lip, Llen, Uip, Ulen, ref_blk_col, ref_blk_p, ref_blk_row,
                        Ai, Az, invRs, scale_pos, Udiag, ref_inv_udiag,
                        0, 0.0, NULL, NULL, NULL,
                        NULL, NULL, ss->sep_Ux_prev, ss->sep_ux_off,
                        ss->sep_A_prev, ss->sep_a_off,
                        ss->sep_done, cur_epoch, Xr,
                        halt_if_sing, &abort_sing, &min_sing_col, &shared_bad,
                        &dt_approx) ;
                    if (dt_approx) shared_dt_approx = 1 ;
                }
#endif
            }
            if (prof && tid == 0) t_p3 = omp_get_wtime () ;

            /* Permute Rs and populate partial-refactor caches */
            if (!use_partial && !(halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED)))
            {
                int ok_cache = !__atomic_load_n (&shared_bad, __ATOMIC_RELAXED) ;
                if (scale_pos)
                {
                    const Int * restrict Pnum = Numeric->Pnum ;
                    if (!partial_disabled && ok_cache &&
                        Numeric->ref_az_prev != NULL && Numeric->ref_inv_rs != NULL &&
                        Numeric->ref_inv_rs_perm != NULL && Numeric->ref_dirty != NULL)
                    {
                        #pragma omp for schedule(static)
                        for (Int k = 0 ; k < n ; k++)
                        {
                            Numeric->ref_inv_rs [k] = invRs [k] ;
                            Numeric->ref_inv_rs_perm [k] = invRs [Pnum [k]] ;
                            Xwork [k] = Rs [Pnum [k]] ;
                        }
                        #pragma omp for schedule(static) nowait
                        for (Int k = 0 ; k < n ; k++) Rs [k] = Xwork [k] ;
                        #pragma omp for schedule(static)
                        for (Int p = 0 ; p < nz ; p++) Numeric->ref_az_prev [p] = Az [p] ;
                    }
                    else
                    {
                        #pragma omp for schedule(static)
                        for (Int k = 0 ; k < n ; k++) Xwork [k] = Rs [Pnum [k]] ;
                        #pragma omp for schedule(static)
                        for (Int k = 0 ; k < n ; k++) Rs [k] = Xwork [k] ;
                    }
                }
                else if (!partial_disabled && ok_cache &&
                         Numeric->ref_az_prev != NULL && Numeric->ref_dirty != NULL)
                {
                    #pragma omp for schedule(static)
                    for (Int p = 0 ; p < nz ; p++) Numeric->ref_az_prev [p] = Az [p] ;
                }
            }
            else if (use_partial && !__atomic_load_n (&shared_bad, __ATOMIC_RELAXED) &&
                     !(halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED)) &&
                     Numeric->ref_az_prev != NULL)
            {
                #pragma omp for schedule(static) nowait
                for (Int p = 0 ; p < nz ; p++) Numeric->ref_az_prev [p] = Az [p] ;
            }

            /* Sync Lx_prev snapshot & CSR gather inside existing OpenMP team */
            if (!(halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED)))
            {
                if (ps->Lx_prev != NULL && !__atomic_load_n (&shared_bad, __ATOMIC_RELAXED))
                {
                    const uint8_t * restrict is_sing = ps->is_singleton ;
                    const uint32_t * restrict col_blk = ps->col_block ;
                    const size_t * restrict loff_arr = ps->L_prev_off ;
                    double * restrict lx_prev_arr = ps->Lx_prev ;
                    double * restrict lmax_abs_arr = ps->L_max_abs ;
                    #pragma omp for schedule(static, 1024) nowait
                    for (Int kg = 0 ; kg < n ; kg++)
                    {
                        if (is_sing [kg]) { lmax_abs_arr [kg] = 1.0 ; continue ; }
                        Int b = (Int) col_blk [kg] ;
                        Int k1 = R [b], kc = kg - k1 ;
                        const Int *Lip_b = Numeric->Lip + k1, *Llen_b = Numeric->Llen + k1 ;
                        Unit *LU_b = LUbx [b] ;
                        Int *Li_c, llen_c ;
                        double *Lx_c ;
                        GET_POINTER (LU_b, Lip_b, Llen_b, Li_c, Lx_c, kc, llen_c) ;
                        (void) Li_c ;
                        double lmx = 1.0 ;
                        if (llen_c > 0)
                        {
                            memcpy (lx_prev_arr + loff_arr [kg], Lx_c, (size_t) llen_c * sizeof (double)) ;
                            for (Int pm = 0 ; pm < llen_c ; pm++)
                            {
                                double av = fabs (Lx_c [pm]) ;
                                if (av > lmx) lmx = av ;
                            }
                        }
                        lmax_abs_arr [kg] = lmx ;
                    }
                    for (Int gi = 0 ; gi < ps->n_seps ; gi++)
                    {
                        KLUSepSched *ss = &ps->seps [gi] ;
                        if (ss->sep_Ux_prev == NULL || ss->sep_ux_off == NULL) continue ;
                        Int k1_s = ss->k1, n_sep_s = ss->n_sep ;
                        const Int *Uip_s = Numeric->Uip + k1_s, *Ulen_s = Numeric->Ulen + k1_s ;
                        Unit *LU_s = LUbx [ss->block] ;
                        #pragma omp for schedule(static, 64) nowait
                        for (Int si = 0 ; si < n_sep_s ; si++)
                        {
                            Int sk = ss->sep_cols [si], ulen_s ;
                            Int *Ui_s ;
                            double *Ux_s ;
                            GET_POINTER (LU_s, Uip_s, Ulen_s, Ui_s, Ux_s, sk, ulen_s) ;
                            (void) Ui_s ;
                            if (ulen_s > 0)
                                memcpy (ss->sep_Ux_prev + ss->sep_ux_off [si], Ux_s,
                                        (size_t) ulen_s * sizeof (double)) ;
                            if (ss->sep_A_prev != NULL && ss->sep_a_off != NULL)
                            {
                                Int t0 = ref_blk_col [k1_s + sk], t1 = ref_blk_col [k1_s + sk + 1] ;
                                double *ap_k = ss->sep_A_prev + ss->sep_a_off [si] ;
                                if (scale_pos)
                                {
                                    for (Int t = t0, ai = 0 ; t < t1 ; t++, ai++)
                                    {
                                        Int idx = ref_blk_p [t] ;
                                        ap_k [ai] = Az [idx] * invRs [Ai [idx]] ;
                                    }
                                }
                                else
                                {
                                    for (Int t = t0, ai = 0 ; t < t1 ; t++, ai++)
                                        ap_k [ai] = Az [ref_blk_p [t]] ;
                                }
                            }
                        }
                    }
                }
                if (solve_sched != NULL)
                {
                    klu_solve_sched_update_omp (solve_sched, Numeric) ;
                }
            }
        }
    }

    if (prof)
    {
        double t_p4 = omp_get_wtime () ;
        ps->prof_calls++ ;
        ps->prof_cols_tot += (unsigned long long) (n - ps->n_single) ;
        ps->prof_rcut_cols += rcut_cols ;
        ps->prof_val_cut_cols += valcut_cols ;
        ps->prof_sep_skip_cols += sepskip_cols ;
        ps->prof_delta_cols += delta_cols ;
        ps->prof_delta_up_used += delta_up_used ;
        ps->prof_delta_up_tot += delta_up_tot ;
        if (use_inc)
        {
            ps->prof_inc_calls++ ;
            ps->prof_t_scan += (t_p1 - t_p0) ;
            if (shared_block_dirty == 0)
            {
                ps->prof_zero_calls++ ;
            }
            else
            {
                ps->prof_cols_fac += (unsigned long long) (shared_factored_t1 + shared_factored_t2) ;
                ps->prof_t_t1  += (t_p2 - t_p1) ;
                ps->prof_t_t2  += (t_p3 - t_p2) ;
                ps->prof_t_csr += (t_p4 - t_p3) ;
            }
        }
        else
        {
            Int tot_sep = 0 ;
            for (Int gi = 0 ; gi < ps->n_seps ; gi++)
                tot_sep += ps->seps [gi].n_sep ;
            ps->prof_cols_fac += (unsigned long long) (shared_factored_t1 + tot_sep) ;
            ps->prof_t_scan += (t_p1 - t_p0) ;
            ps->prof_t_t1   += (t_p2 - t_p1) ;
            ps->prof_t_t2   += (t_p3 - t_p2) ;
            ps->prof_t_csr  += (t_p4 - t_p3) ;
        }
    }

    if (min_sing_col < n)
    {
        Common->status = KLU_SINGULAR ;
        Common->numerical_rank = min_sing_col ;
        Common->singular_col = Symbolic->Q [min_sing_col] ;
        Numeric->ref_prev_valid = 0 ;
        ps->lx_prev_valid = 0 ;
        ps->approx_dirty = 0 ;
#ifdef KLU_HAVE_DENSE_TAIL_HOST
        for (Int gi = 0 ; gi < ps->n_seps ; gi++)
            klu_dense_tail_invalidate (&ps->seps [gi].dense_tail) ;
#endif
        if (halt_if_sing)
        {
            Numeric->ref_inv_udiag_valid = 0 ;
            return (FALSE) ;
        }
    }
    else if (shared_bad)
    {
        Numeric->ref_prev_valid = 0 ;
        ps->lx_prev_valid = 0 ;
        ps->approx_dirty = 0 ;
#ifdef KLU_HAVE_DENSE_TAIL_HOST
        for (Int gi = 0 ; gi < ps->n_seps ; gi++)
            klu_dense_tail_invalidate (&ps->seps [gi].dense_tail) ;
#endif
    }
    else
    {
        if (!use_partial && !partial_disabled &&
            Numeric->ref_az_prev != NULL && Numeric->ref_dirty != NULL &&
            (!scale_pos || (Numeric->ref_inv_rs != NULL && Numeric->ref_inv_rs_perm != NULL)))
        {
            if (scale_pos) Numeric->ref_inv_rs_ver++ ;
            Numeric->ref_prev_valid = 1 ;
        }
        if (ps->Lx_prev != NULL)
        {
            if (!use_inc || use_rel)
                ps->lx_prev_valid = 1 ;
            else if (shared_block_dirty > 0)
                ps->lx_prev_valid = 0 ;
        }
        /* KLU-C3: Keep approx_dirty=1 whenever approximate az_rel/lx_rel or GPU FP32/Ozaki ran! */
        if (shared_dt_approx)
            ps->approx_dirty = 1 ;
        else if (!use_inc)
            ps->approx_dirty = 0 ;
        else if (use_rel)
            ps->approx_dirty = 1 ;
    }

    if (Common->status == KLU_OK && !shared_bad && scale_pos && Numeric->ref_inv_udiag != NULL)
        Numeric->ref_inv_udiag_valid = 1 ;
    else
        Numeric->ref_inv_udiag_valid = 0 ;

    return (TRUE) ;
}

#elif !defined(COMPLEX) && !defined(DLONG)
int klu_par_refactor_is_approx (klu_numeric *Numeric)
{
    (void) Numeric ;
    return 0 ;
}
#endif /* !defined(COMPLEX) && !defined(DLONG) && NGSPICE_OPT_KLU_PAR */


/* ========================================================================== */
/* === KLU_refactor ========================================================= */
/* ========================================================================== */

Int KLU_refactor        /* returns TRUE if successful, FALSE otherwise */
(
    /* inputs, not modified */
    Int Ap [ ],         /* size n+1, column pointers */
    Int Ai [ ],         /* size nz, row indices */
    double Ax [ ],
    KLU_symbolic *Symbolic,

    /* input/output */
    KLU_numeric *Numeric,
    KLU_common  *Common
)
{
    Entry ukk, ujk, s ;
    Entry *Offx, *Lx, *Ux, *X, *Az, *Udiag ;
    double *Rs ;
    Int *P, *Q, *R, *Pnum, *Offp, *Offi, *Ui, *Li, *Pinv, *Lip, *Uip, *Llen,
        *Ulen ;
    Unit **LUbx ;
    Unit *LU ;
    Int k1, k2, nk, k, block, oldcol, pend, oldrow, n, p, newrow, scale,
        nblocks, poff, i, j, up, ulen, llen, maxblock, nzoff ;

    /* ---------------------------------------------------------------------- */
    /* check inputs */
    /* ---------------------------------------------------------------------- */

    if (Common == NULL)
    {
        return (FALSE) ;
    }
    if (Common->status == KLU_EMPTY_MATRIX)
    {
        return (FALSE) ;
    }
    Common->status = KLU_OK ;

    if (Numeric == NULL)
    {
        /* invalid Numeric object */
        Common->status = KLU_INVALID ;
        return (FALSE) ;
    }

    Common->numerical_rank = EMPTY ;
    Common->singular_col = EMPTY ;
    Numeric->lu_finite = -1 ;

    Az = (Entry *) Ax ;

#if defined(KLU_JIT_X64_AVAILABLE)
    if (Symbolic != NULL && klu_jit_try_refactor (Ap, Ai, Ax, Symbolic, Numeric, Common))
    {
        return (TRUE) ;
    }
#endif

    /* ---------------------------------------------------------------------- */
    /* get the contents of the Symbolic object */
    /* ---------------------------------------------------------------------- */

    n = Symbolic->n ;
    P = Symbolic->P ;
    Q = Symbolic->Q ;
    R = Symbolic->R ;
    nblocks = Symbolic->nblocks ;
    maxblock = Symbolic->maxblock ;

    /* ---------------------------------------------------------------------- */
    /* get the contents of the Numeric object */
    /* ---------------------------------------------------------------------- */

    Pnum = Numeric->Pnum ;
    Offp = Numeric->Offp ;
    Offi = Numeric->Offi ;
    Offx = (Entry *) Numeric->Offx ;

    LUbx = (Unit **) Numeric->LUbx ;

    scale = Common->scale ;
    if (scale > 0)
    {
        /* factorization was not scaled, but refactorization is scaled */
        if (Numeric->Rs == NULL)
        {
            Numeric->Rs = KLU_malloc (n, sizeof (double), Common) ;
            if (Common->status < KLU_OK)
            {
                Common->status = KLU_OUT_OF_MEMORY ;
                return (FALSE) ;
            }
        }
    }
    else
    {
        /* no scaling for refactorization; ensure Numeric->Rs is freed.  This
         * does nothing if Numeric->Rs is already NULL. */
        Numeric->Rs = KLU_free (Numeric->Rs, n, sizeof (double), Common) ;
    }
    Rs = Numeric->Rs ;

    Pinv = Numeric->Pinv ;
    X = (Entry *) Numeric->Xwork ;
    Common->nrealloc = 0 ;
    Udiag = Numeric->Udiag ;
    nzoff = Symbolic->nzoff ;

    /* ---------------------------------------------------------------------- */
    /* check the input matrix & build lazy scatter map                        */
    /* ---------------------------------------------------------------------- */

    double *invRs = NULL ;
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
    static int partial_init = 0, partial_disabled = 0, inc_disabled = 0, par_disabled = 0 ;
    if (!partial_init)
    {
        partial_disabled = (getenv ("NGSPICE_NO_PARTIAL_KLU") != NULL) ;
        inc_disabled     = (getenv ("NGSPICE_NO_KLU_INC") != NULL) ;
        par_disabled     = (getenv ("NGSPICE_NO_PAR_KLU") != NULL) ;
        partial_init = 1 ;
    }
    int use_partial = (!partial_disabled && scale > 0 &&
        Numeric->ref_prev_valid && Numeric->ref_blk_col != NULL &&
        n > 0 && Ap != NULL && Ai != NULL && Az != NULL && Rs != NULL &&
        Ap [0] == 0 && Ap [n] == Numeric->ref_nz &&
        Numeric->ref_az_prev != NULL && Numeric->ref_inv_rs != NULL &&
        Numeric->ref_dirty != NULL) ;
    int use_inc = (use_partial && !inc_disabled) ;
#else
    int use_partial = 0 ;
    int use_inc = 0 ;
#endif

    if (scale > 0)
    {
        if (n <= 0 || Ap == NULL || Ai == NULL || Az == NULL || Rs == NULL ||
            Ap [0] != 0 || Ap [n] < 0)
        {
            Common->status = KLU_INVALID ;
            return (FALSE) ;
        }
    }
    else if (scale == 0)
    {
        if (n <= 0 || Ap == NULL || Ai == NULL || Az == NULL ||
            Ap [0] != 0 || Ap [n] < 0)
        {
            Common->status = KLU_INVALID ;
            return (FALSE) ;
        }
    }

#if NGSPICE_OPT_GENERAL
    if (Numeric->ref_blk_col == NULL && n > 0 && Ap != NULL && Ai != NULL &&
        Ap [0] == 0 && Ap [n] >= 0)
    {
        Int nz_map = Ap [n] ;
        Int *r_off_p   = KLU_malloc (nzoff + 1, sizeof (Int), Common) ;
        Int *r_blk_col = KLU_malloc (n + 1, sizeof (Int), Common) ;
        Int *r_blk_p   = KLU_malloc (nz_map + 1, sizeof (Int), Common) ;
        Int *r_blk_row = KLU_malloc (nz_map + 1, sizeof (Int), Common) ;
        if (r_off_p != NULL && r_blk_col != NULL && r_blk_p != NULL &&
            r_blk_row != NULL && Common->status >= KLU_OK)
        {
            Int poff_b = 0, bidx = 0 ;
            for (block = 0 ; block < nblocks ; block++)
            {
                k1 = R [block] ;
                k2 = R [block+1] ;
                for (k = k1 ; k < k2 ; k++)
                {
                    r_blk_col [k] = bidx ;
                    oldcol = Q [k] ;
                    pend = Ap [oldcol+1] ;
                    for (p = Ap [oldcol] ; p < pend ; p++)
                    {
                        newrow = Pinv [Ai [p]] - k1 ;
                        if (newrow < 0 && poff_b < nzoff)
                        {
                            r_off_p [poff_b++] = p ;
                        }
                        else
                        {
                            r_blk_p [bidx] = p ;
                            r_blk_row [bidx] = newrow ;
                            bidx++ ;
                        }
                    }
                }
            }
            r_blk_col [n] = bidx ;
            Numeric->ref_nz = nz_map ;
            Numeric->ref_poff = poff_b ;
            Numeric->ref_off_p = r_off_p ;
            Numeric->ref_blk_col = r_blk_col ;
            Numeric->ref_blk_p = r_blk_p ;
            Numeric->ref_blk_row = r_blk_row ;
#ifndef COMPLEX
            Numeric->ref_inv_udiag = KLU_malloc (n + 1, sizeof (double), Common) ;
            if (Numeric->ref_inv_udiag == NULL || Common->status < KLU_OK)
            {
                KLU_free (Numeric->ref_inv_udiag, n + 1, sizeof (double), Common) ;
                Numeric->ref_inv_udiag = NULL ;
                Common->status = KLU_OK ;
            }
            if (!partial_disabled)
            {
                Numeric->ref_az_prev     = KLU_malloc (nz_map + 1, sizeof (double), Common) ;
                Numeric->ref_inv_rs      = KLU_malloc (n + 1, sizeof (double), Common) ;
                Numeric->ref_inv_rs_perm = KLU_malloc (n + 1, sizeof (double), Common) ;
                Numeric->ref_dirty       = KLU_malloc (n + 1, sizeof (unsigned char), Common) ;
                if (Numeric->ref_az_prev == NULL || Numeric->ref_inv_rs == NULL ||
                    Numeric->ref_inv_rs_perm == NULL || Numeric->ref_dirty == NULL ||
                    Common->status < KLU_OK)
                {
                    KLU_free (Numeric->ref_az_prev,     nz_map + 1, sizeof (double), Common) ;
                    KLU_free (Numeric->ref_inv_rs,      n + 1, sizeof (double), Common) ;
                    KLU_free (Numeric->ref_inv_rs_perm, n + 1, sizeof (double), Common) ;
                    KLU_free (Numeric->ref_dirty,       n + 1, sizeof (unsigned char), Common) ;
                    Numeric->ref_az_prev     = NULL ;
                    Numeric->ref_inv_rs      = NULL ;
                    Numeric->ref_inv_rs_perm = NULL ;
                    Numeric->ref_dirty       = NULL ;
                    Common->status = KLU_OK ;
                }
            }
#endif
        }
        else
        {
            KLU_free (r_off_p,   nzoff + 1, sizeof (Int), Common) ;
            KLU_free (r_blk_col, n + 1, sizeof (Int), Common) ;
            KLU_free (r_blk_p,   nz_map + 1, sizeof (Int), Common) ;
            KLU_free (r_blk_row, nz_map + 1, sizeof (Int), Common) ;
            Common->status = KLU_OK ;
        }
    }

    const Int * restrict ref_off_p   = Numeric->ref_off_p ;
    const Int * restrict ref_blk_col = Numeric->ref_blk_col ;
    const Int * restrict ref_blk_p   = Numeric->ref_blk_p ;
    const Int * restrict ref_blk_row = Numeric->ref_blk_row ;
    int have_ref_map = (n > 0 && Ap != NULL && Numeric->ref_blk_col != NULL && Numeric->ref_nz == Ap [n]) ;
#else
    const Int * restrict ref_off_p   = NULL ;
    const Int * restrict ref_blk_col = NULL ;
    const Int * restrict ref_blk_p   = NULL ;
    const Int * restrict ref_blk_row = NULL ;
    int have_ref_map = 0 ;
#endif

#if !defined(COMPLEX) && !defined(DLONG) && NGSPICE_OPT_KLU_PAR
    if (!par_disabled && n >= 2048 && scale >= 0 && have_ref_map &&
        (long long) Numeric->lnz + (long long) Numeric->unz >= 100000LL &&
        ((!omp_in_parallel () && g_klu_dd_sub_threads != 1) || g_klu_dd_sub_threads > 1))
    {
        int max_t = (g_klu_dd_sub_threads > 0) ? g_klu_dd_sub_threads : omp_get_max_threads () ;
        if (g_klu_dd_sub_threads <= 0 && max_t > 1)
        {
            static int s_klu_max_t_init = 0 ;
            static int s_klu_max_t_env  = 0 ;
            if (!s_klu_max_t_init)
            {
                const char *ev = getenv ("NGSPICE_KLU_MAX_THREADS") ;
                s_klu_max_t_env  = (ev && ev [0]) ? atoi (ev) : 0 ;
                s_klu_max_t_init = 1 ;
            }
            if (s_klu_max_t_env > 0)
            {
                if (max_t > s_klu_max_t_env) max_t = s_klu_max_t_env ;
            }
            else
            {
                /* Multi-LLC & hybrid clamp: keep small/medium (n <= 8192) inside a
                 * single LLC domain when active CPUs span multiple LLCs (incl. big-only
                 * multi-cluster pins like N1X 15-19,5-9), and clamp large/SLS to big
                 * cores only on true hybrid CPU sets (homogeneous servers unclamped!). */
                const OptPlatformTopology *topo = ngspice_get_topo () ;
                if (n <= 8192 && topo->primary_llc_big_cores > 0 &&
                    topo->primary_llc_big_cores < topo->total_phys_cores)
                {
                    if (max_t > topo->primary_llc_big_cores)
                        max_t = topo->primary_llc_big_cores ;
                }
                else if (topo->is_hybrid && topo->big_core_count > 0)
                {
                    if (max_t > topo->big_core_count)
                        max_t = topo->big_core_count ;
                }
            }
        }
        int allow_1t_dt = 0 ;
#ifdef KLU_HAVE_DENSE_TAIL_HOST
        if (max_t == 1 && n >= 100000 &&
            (long long) Numeric->lnz + (long long) Numeric->unz >= 5000000LL &&
            klu_dense_tail_allow_1t_entry ())
        {
            allow_1t_dt = 1 ;
        }
#endif
        if (max_t > 1 || (max_t == 1 && (use_partial || allow_1t_dt)))
        {
            KLUParSched *ps = klu_par_sched_get_or_create (Symbolic, Numeric, max_t) ;
            if (ps != NULL && ps->total_work >= 250000LL)
            {
                int run_1t = 1 ;
                if (max_t == 1 && !use_partial && allow_1t_dt)
                {
                    run_1t = 0 ;
#ifdef KLU_HAVE_DENSE_TAIL_HOST
                    for (Int gi = 0 ; gi < ps->n_seps ; gi++)
                    {
                        if (klu_dense_tail_active (&ps->seps [gi].dense_tail))
                        {
                            run_1t = 1 ;
                            break ;
                        }
                    }
#endif
                }
                if (max_t > 1 || run_1t)
                {
                    int eff_t = 1 ;
                    if (max_t > 1)
                    {
                        long long w_cap = ps->total_work / 120000LL ;
                        if (w_cap < 2) w_cap = 2 ;
                        eff_t = (w_cap < (long long) max_t) ? (int) w_cap : max_t ;
                        if (n < 100000 && ps->total_work < 500000000LL)
                        {
                            if (eff_t > 32) eff_t = 32 ;
                        }
                        else if (ps->total_work < 100000000LL && eff_t > 32) eff_t = 32 ;
                        else if (ps->total_work < 2000000000LL && eff_t > 48) eff_t = 48 ;
                        else if (ps->total_work < 4000000000LL && eff_t > 64) eff_t = 64 ;
                        else if (eff_t > 128) eff_t = 128 ;
                    }
                    Int par_ret = klu_refactor_parallel_exec (Ap, Ai, Az, Symbolic, Numeric,
                        Common, ps, eff_t, use_partial, inc_disabled, partial_disabled) ;
#if defined(KLU_JIT_X64_AVAILABLE)
                    if (par_ret && Common->status == KLU_OK)
                    {
                        klu_jit_post_std_refactor (Ap, Ai, Ax, Symbolic, Numeric, Common) ;
                    }
#endif
                    return par_ret ;
                }
            }
        }
    }
    klu_par_invalidate_lx_prev (Numeric) ;
#endif

    /* do no scale, or check the input matrix, if scale < 0 */
    if (scale > 0)
    {
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
        if (use_partial)
        {
            invRs = Numeric->ref_inv_rs ;
        }
        else
#endif
        {
        Int nz = Ap [n] ;
        for (k = 0 ; k < n ; k++)
        {
            Rs [k] = 0.0 ;
        }
        if (scale == 1)
        {
            const Int * restrict Air = Ai ;
            double * restrict Rsr = Rs ;
            for (p = 0 ; p < nz ; p++)
            {
                double a ;
#ifndef COMPLEX
                a = fabs (Az [p]) ;
#else
                ABS (a, Az [p]) ;
#endif
                Rsr [Air [p]] += a ;
            }
        }
        else
        {
            const Int * restrict Air = Ai ;
            double * restrict Rsr = Rs ;
            for (p = 0 ; p < nz ; p++)
            {
                double a ;
#ifndef COMPLEX
                a = fabs (Az [p]) ;
#else
                ABS (a, Az [p]) ;
#endif
                Int r = Air [p] ;
                double cur = Rsr [r] ;
                Rsr [r] = (a > cur) ? a : cur ;
            }
        }
        /* Numeric->Xwork has size 4*n Entry's; X[0..n-1] is used for scatter,
         * and Iwork is unused during refactor, so (double*)(X + n) has >= 3*n doubles. */
        invRs = (double *) (X + n) ;
        for (k = 0 ; k < n ; k++)
        {
            double rk = Rs [k] ;
            if (rk == 0.0)
            {
                Rs [k] = 1.0 ;
                invRs [k] = 1.0 ;
            }
            else
            {
                invRs [k] = 1.0 / rk ;
            }
        }
        }
    }

    /* ---------------------------------------------------------------------- */
    /* clear workspace X */
    /* ---------------------------------------------------------------------- */

    for (k = 0 ; k < maxblock ; k++)
    {
        /* X [k] = 0 */
        CLEAR (X [k]) ;
    }

    poff = 0 ;

    /* ---------------------------------------------------------------------- */
    /* factor each block */
    /* ---------------------------------------------------------------------- */

    if (scale <= 0)
    {

        /* ------------------------------------------------------------------ */
        /* no scaling */
        /* ------------------------------------------------------------------ */

        if (have_ref_map)
        {
            Int npoff = Numeric->ref_poff ;
            for (p = 0 ; p < npoff ; p++)
            {
                Offx [p] = Az [ref_off_p [p]] ;
            }
            poff = npoff ;
        }

        for (block = 0 ; block < nblocks ; block++)
        {

            /* -------------------------------------------------------------- */
            /* the block is from rows/columns k1 to k2-1 */
            /* -------------------------------------------------------------- */

            k1 = R [block] ;
            k2 = R [block+1] ;
            nk = k2 - k1 ;

            if (nk == 1)
            {

                /* ---------------------------------------------------------- */
                /* singleton case */
                /* ---------------------------------------------------------- */

                CLEAR (s) ;
                if (have_ref_map)
                {
                    Int t0 = ref_blk_col [k1] ;
                    Int t1 = ref_blk_col [k1 + 1] ;
                    for (p = t0 ; p < t1 ; p++)
                    {
                        s = Az [ref_blk_p [p]] ;
                    }
                }
                else
                {
                    oldcol = Q [k1] ;
                    pend = Ap [oldcol+1] ;
                    for (p = Ap [oldcol] ; p < pend ; p++)
                    {
                        newrow = Pinv [Ai [p]] - k1 ;
                        if (newrow < 0 && poff < nzoff)
                        {
                            /* entry in off-diagonal block */
                            Offx [poff] = Az [p] ;
                            poff++ ;
                        }
                        else
                        {
                            /* singleton */
                            s = Az [p] ;
                        }
                    }
                }
                Udiag [k1] = s ;
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
                if (Numeric->ref_inv_udiag != NULL)
                    Numeric->ref_inv_udiag [k1] = (s != 0.0) ? (1.0 / s) : 0.0 ;
#endif

            }
            else
            {

                /* ---------------------------------------------------------- */
                /* construct and factor the kth block */
                /* ---------------------------------------------------------- */

                Lip  = Numeric->Lip  + k1 ;
                Llen = Numeric->Llen + k1 ;
                Uip  = Numeric->Uip  + k1 ;
                Ulen = Numeric->Ulen + k1 ;
                LU = LUbx [block] ;

                for (k = 0 ; k < nk ; k++)
                {

                    /* ------------------------------------------------------ */
                    /* scatter kth column of the block into workspace X */
                    /* ------------------------------------------------------ */

                    if (have_ref_map)
                    {
                        Int t0 = ref_blk_col [k + k1] ;
                        Int t1 = ref_blk_col [k + k1 + 1] ;
                        for (p = t0 ; p < t1 ; p++)
                        {
                            X [ref_blk_row [p]] = Az [ref_blk_p [p]] ;
                        }
                    }
                    else
                    {
                        oldcol = Q [k+k1] ;
                        pend = Ap [oldcol+1] ;
                        for (p = Ap [oldcol] ; p < pend ; p++)
                        {
                            newrow = Pinv [Ai [p]] - k1 ;
                            if (newrow < 0 && poff < nzoff)
                            {
                                /* entry in off-diagonal block */
                                Offx [poff] = Az [p] ;
                                poff++ ;
                            }
                            else
                            {
                                /* (newrow,k) is an entry in the block */
                                X [newrow] = Az [p] ;
                            }
                        }
                    }

                    /* ------------------------------------------------------ */
                    /* compute kth column of U, and update kth column of A */
                    /* ------------------------------------------------------ */

                    GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
                    for (up = 0 ; up < ulen ; up++)
                    {
                        j = Ui [up] ;
                        ujk = X [j] ;
                        /* X [j] = 0 */
                        CLEAR (X [j]) ;
                        Ux [up] = ujk ;
                        if (IS_NONZERO (ujk))
                        {
                            GET_POINTER (LU, Lip, Llen, Li, Lx, j, llen) ;
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
                            klu_scatter_sub (X, Li, Lx, ujk, llen) ;
#else
                            for (p = 0 ; p < llen ; p++)
                            {
                                /* X [Li [p]] -= Lx [p] * ujk */
                                MULT_SUB (X [Li [p]], Lx [p], ujk) ;
                            }
#endif
                        }
                    }
                    /* get the diagonal entry of U */
                    ukk = X [k] ;
                    /* X [k] = 0 */
                    CLEAR (X [k]) ;
                    /* singular case */
                    if (IS_ZERO (ukk))
                    {
                        /* matrix is numerically singular */
                        Common->status = KLU_SINGULAR ;
                        if (Common->numerical_rank == EMPTY)
                        {
                            Common->numerical_rank = k+k1 ;
                            Common->singular_col = Q [k+k1] ;
                        }
                        if (Common->halt_if_singular)
                        {
                            /* do not continue the factorization */
                            Numeric->ref_prev_valid = 0 ;
                            Numeric->ref_inv_udiag_valid = 0 ;
                            return (FALSE) ;
                        }
                    }
                    Udiag [k+k1] = ukk ;
                    /* gather and divide by pivot to get kth column of L */
                    GET_POINTER (LU, Lip, Llen, Li, Lx, k, llen) ;
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
                    if (!IS_ZERO (ukk))
                    {
                        double inv_ukk = 1.0 / ukk ;
                        if (Numeric->ref_inv_udiag != NULL)
                            Numeric->ref_inv_udiag [k + k1] = inv_ukk ;
                        if (llen > 0)
                        {
                            double * restrict Xr = X ;
                            const Int * restrict Lir = Li ;
                            double * restrict Lxr = Lx ;
                            for (p = 0 ; p + 3 < llen ; p += 4)
                            {
                                Int i0 = Lir [p] ;
                                Int i1 = Lir [p + 1] ;
                                Int i2 = Lir [p + 2] ;
                                Int i3 = Lir [p + 3] ;
                                double x0 = Xr [i0] ;
                                double x1 = Xr [i1] ;
                                double x2 = Xr [i2] ;
                                double x3 = Xr [i3] ;
                                Xr [i0] = 0.0 ;
                                Xr [i1] = 0.0 ;
                                Xr [i2] = 0.0 ;
                                Xr [i3] = 0.0 ;
                                Lxr [p]     = x0 * inv_ukk ;
                                Lxr [p + 1] = x1 * inv_ukk ;
                                Lxr [p + 2] = x2 * inv_ukk ;
                                Lxr [p + 3] = x3 * inv_ukk ;
                            }
                            for ( ; p < llen ; p++)
                            {
                                i = Lir [p] ;
                                Lxr [p] = Xr [i] * inv_ukk ;
                                Xr [i] = 0.0 ;
                            }
                        }
                    }
                    else
#elif defined(COMPLEX) && NGSPICE_OPT_GENERAL
                    if (!IS_ZERO (ukk) && llen > 1)
                    {
                        Entry inv_ukk, one_c, xi_tmp ;
                        one_c.Real = 1.0 ;
                        one_c.Imag = 0.0 ;
                        DIV (inv_ukk, one_c, ukk) ;
                        for (p = 0 ; p < llen ; p++)
                        {
                            i = Li [p] ;
                            xi_tmp = X [i] ;
                            CLEAR (X [i]) ;
                            MULT (Lx [p], xi_tmp, inv_ukk) ;
                        }
                    }
                    else
#endif
                    for (p = 0 ; p < llen ; p++)
                    {
                        i = Li [p] ;
                        DIV (Lx [p], X [i], ukk) ;
                        CLEAR (X [i]) ;
                    }

                }
            }
        }

    }
    else
    {

        /* ------------------------------------------------------------------ */
        /* scaling */
        /* ------------------------------------------------------------------ */

        if (have_ref_map)
        {
            Int npoff = Numeric->ref_poff ;
            const Int * restrict Air = Ai ;
            const double * restrict iRs = invRs ;
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
            if (use_inc)
            {
                const uint64_t * restrict Az_u64 = (const uint64_t *) Az ;
                uint64_t * restrict prev_u64 = (uint64_t *) Numeric->ref_az_prev ;
                for (p = 0 ; p < npoff ; p++)
                {
                    Int idx = ref_off_p [p] ;
                    if (Az_u64 [idx] != prev_u64 [idx])
                    {
                        prev_u64 [idx] = Az_u64 [idx] ;
                        Offx [p] = Az [idx] * iRs [Air [idx]] ;
                    }
                }
            }
            else
#endif
            for (p = 0 ; p < npoff ; p++)
            {
                Int idx = ref_off_p [p] ;
                oldrow = Air [idx] ;
#ifndef COMPLEX
                Offx [p] = Az [idx] * iRs [oldrow] ;
#else
                Offx [p].Real = Az [idx].Real * iRs [oldrow] ;
                Offx [p].Imag = Az [idx].Imag * iRs [oldrow] ;
#endif
            }
            poff = npoff ;
        }

        for (block = 0 ; block < nblocks ; block++)
        {

            /* -------------------------------------------------------------- */
            /* the block is from rows/columns k1 to k2-1 */
            /* -------------------------------------------------------------- */

            k1 = R [block] ;
            k2 = R [block+1] ;
            nk = k2 - k1 ;

            if (nk == 1)
            {

                /* ---------------------------------------------------------- */
                /* singleton case */
                /* ---------------------------------------------------------- */

                CLEAR (s) ;
                if (have_ref_map)
                {
                    Int t0 = ref_blk_col [k1] ;
                    Int t1 = ref_blk_col [k1 + 1] ;
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
                    if (use_inc && t0 + 1 == t1)
                    {
                        Int idx = ref_blk_p [t0] ;
                        const uint64_t * restrict Az_u64 = (const uint64_t *) Az ;
                        uint64_t * restrict prev_u64 = (uint64_t *) Numeric->ref_az_prev ;
                        if (Az_u64 [idx] != prev_u64 [idx])
                        {
                            double u = Az [idx] * invRs [Ai [idx]] ;
                            prev_u64 [idx] = Az_u64 [idx] ;
                            Udiag [k1] = u ;
                            if (Numeric->ref_inv_udiag != NULL && u != 0.0)
                                Numeric->ref_inv_udiag [k1] = 1.0 / u ;
                        }
                        continue ;
                    }
#endif
                    for (p = t0 ; p < t1 ; p++)
                    {
                        Int idx = ref_blk_p [p] ;
                        oldrow = Ai [idx] ;
#ifndef COMPLEX
                        s = Az [idx] * invRs [oldrow] ;
#if NGSPICE_OPT_GENERAL
                        if (use_inc) Numeric->ref_az_prev [idx] = Az [idx] ;
#endif
#else
                        s.Real = Az [idx].Real * invRs [oldrow] ;
                        s.Imag = Az [idx].Imag * invRs [oldrow] ;
#endif
                    }
                }
                else
                {
                    oldcol = Q [k1] ;
                    pend = Ap [oldcol+1] ;
                    for (p = Ap [oldcol] ; p < pend ; p++)
                    {
                        oldrow = Ai [p] ;
                        newrow = Pinv [oldrow] - k1 ;
                        if (newrow < 0 && poff < nzoff)
                        {
                            /* entry in off-diagonal block */
                            /* Offx [poff] = Az [p] / Rs [oldrow] */
#ifndef COMPLEX
                            Offx [poff] = Az [p] * invRs [oldrow] ;
#else
                            Offx [poff].Real = Az [p].Real * invRs [oldrow] ;
                            Offx [poff].Imag = Az [p].Imag * invRs [oldrow] ;
#endif
                            poff++ ;
                        }
                        else
                        {
                            /* singleton */
                            /* s = Az [p] / Rs [oldrow] */
#ifndef COMPLEX
                            s = Az [p] * invRs [oldrow] ;
#else
                            s.Real = Az [p].Real * invRs [oldrow] ;
                            s.Imag = Az [p].Imag * invRs [oldrow] ;
#endif
                        }
                    }
                }
                Udiag [k1] = s ;
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
                if (Numeric->ref_inv_udiag != NULL)
                    Numeric->ref_inv_udiag [k1] = (s != 0.0) ? (1.0 / s) : 0.0 ;
#endif

            }
            else
            {

                /* ---------------------------------------------------------- */
                /* construct and factor the kth block */
                /* ---------------------------------------------------------- */

                Lip  = Numeric->Lip  + k1 ;
                Llen = Numeric->Llen + k1 ;
                Uip  = Numeric->Uip  + k1 ;
                Ulen = Numeric->Ulen + k1 ;
                LU = LUbx [block] ;
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
                unsigned char * restrict col_dirty = Numeric->ref_dirty ? (Numeric->ref_dirty + k1) : NULL ;
                double * restrict azp = Numeric->ref_az_prev ;
#endif

                for (k = 0 ; k < nk ; k++)
                {

                    /* ------------------------------------------------------ */
                    /* Incremental column-dirty check: skip unchanged columns */
                    /* ------------------------------------------------------ */
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
                    if (use_inc)
                    {
                        Int t0 = ref_blk_col [k + k1] ;
                        Int t1 = ref_blk_col [k + k1 + 1] ;
                        const uint64_t * restrict Az_u64 = (const uint64_t *) Az ;
                        uint64_t * restrict prev_u64 = (uint64_t *) azp ;
                        int dirty = 0 ;
                        for (p = t0 ; p < t1 ; p++)
                        {
                            Int idx = ref_blk_p [p] ;
                            if (Az_u64 [idx] != prev_u64 [idx])
                            {
                                dirty = 1 ;
                                break ;
                            }
                        }
                        GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
                        if (!dirty)
                        {
                            const Int * restrict Uir = Ui ;
                            for (up = 0 ; up < ulen ; up++)
                            {
                                if (col_dirty [Uir [up]])
                                {
                                    dirty = 1 ;
                                    break ;
                                }
                            }
                        }
                        if (!dirty)
                        {
                            col_dirty [k] = 0 ;
                            continue ;
                        }
                        col_dirty [k] = 1 ;
                        const Int * restrict Air = Ai ;
                        const double * restrict iRs = invRs ;
                        for (p = t0 ; p < t1 ; p++)
                        {
                            Int idx = ref_blk_p [p] ;
                            double v = Az [idx] ;
                            azp [idx] = v ;
                            X [ref_blk_row [p]] = v * iRs [Air [idx]] ;
                        }
                    }
                    else
#endif
                    /* ------------------------------------------------------ */
                    /* scatter kth column of the block into workspace X */
                    /* ------------------------------------------------------ */

                    if (have_ref_map)
                    {
                        Int t0 = ref_blk_col [k + k1] ;
                        Int t1 = ref_blk_col [k + k1 + 1] ;
                        const Int * restrict Air = Ai ;
                        const double * restrict iRs = invRs ;
                        for (p = t0 ; p < t1 ; p++)
                        {
                            Int idx = ref_blk_p [p] ;
                            oldrow = Air [idx] ;
#ifndef COMPLEX
                            X [ref_blk_row [p]] = Az [idx] * iRs [oldrow] ;
#else
                            X [ref_blk_row [p]].Real = Az [idx].Real * iRs [oldrow] ;
                            X [ref_blk_row [p]].Imag = Az [idx].Imag * iRs [oldrow] ;
#endif
                        }
                    }
                    else
                    {
                        oldcol = Q [k+k1] ;
                        pend = Ap [oldcol+1] ;
                        for (p = Ap [oldcol] ; p < pend ; p++)
                        {
                            oldrow = Ai [p] ;
                            newrow = Pinv [oldrow] - k1 ;
                            if (newrow < 0 && poff < nzoff)
                            {
                                /* entry in off-diagonal part */
                                /* Offx [poff] = Az [p] / Rs [oldrow] */
#ifndef COMPLEX
                                Offx [poff] = Az [p] * invRs [oldrow] ;
#else
                                Offx [poff].Real = Az [p].Real * invRs [oldrow] ;
                                Offx [poff].Imag = Az [p].Imag * invRs [oldrow] ;
#endif
                                poff++ ;
                            }
                            else
                            {
                                /* (newrow,k) is an entry in the block */
                                /* X [newrow] = Az [p] / Rs [oldrow] */
#ifndef COMPLEX
                                X [newrow] = Az [p] * invRs [oldrow] ;
#else
                                X [newrow].Real = Az [p].Real * invRs [oldrow] ;
                                X [newrow].Imag = Az [p].Imag * invRs [oldrow] ;
#endif
                            }
                        }
                    }

                    /* ------------------------------------------------------ */
                    /* compute kth column of U, and update kth column of A */
                    /* ------------------------------------------------------ */

                    if (!use_inc)
                    {
                        GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
                    }
                    for (up = 0 ; up < ulen ; up++)
                    {
                        j = Ui [up] ;
                        ujk = X [j] ;
                        /* X [j] = 0 */
                        CLEAR (X [j]) ;
                        Ux [up] = ujk ;
                        if (IS_NONZERO (ujk))
                        {
                            GET_POINTER (LU, Lip, Llen, Li, Lx, j, llen) ;
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
                            klu_scatter_sub (X, Li, Lx, ujk, llen) ;
#else
                            for (p = 0 ; p < llen ; p++)
                            {
                                /* X [Li [p]] -= Lx [p] * ujk */
                                MULT_SUB (X [Li [p]], Lx [p], ujk) ;
                            }
#endif
                        }
                    }
                    /* get the diagonal entry of U */
                    ukk = X [k] ;
                    /* X [k] = 0 */
                    CLEAR (X [k]) ;
                    /* singular case */
                    if (IS_ZERO (ukk))
                    {
                        /* matrix is numerically singular */
                        Common->status = KLU_SINGULAR ;
                        if (Common->numerical_rank == EMPTY)
                        {
                            Common->numerical_rank = k+k1 ;
                            Common->singular_col = Q [k+k1] ;
                        }
                        if (Common->halt_if_singular)
                        {
                            /* do not continue the factorization */
                            Numeric->ref_prev_valid = 0 ;
                            Numeric->ref_inv_udiag_valid = 0 ;
                            return (FALSE) ;
                        }
                    }
                    Udiag [k+k1] = ukk ;
                    /* gather and divide by pivot to get kth column of L */
                    GET_POINTER (LU, Lip, Llen, Li, Lx, k, llen) ;
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
                    if (!IS_ZERO (ukk))
                    {
                        double inv_ukk = 1.0 / ukk ;
                        if (Numeric->ref_inv_udiag != NULL)
                            Numeric->ref_inv_udiag [k + k1] = inv_ukk ;
                        if (llen > 0)
                        {
                            double * restrict Xr = X ;
                            const Int * restrict Lir = Li ;
                            double * restrict Lxr = Lx ;
                            for (p = 0 ; p + 3 < llen ; p += 4)
                            {
                                Int i0 = Lir [p] ;
                                Int i1 = Lir [p + 1] ;
                                Int i2 = Lir [p + 2] ;
                                Int i3 = Lir [p + 3] ;
                                double x0 = Xr [i0] ;
                                double x1 = Xr [i1] ;
                                double x2 = Xr [i2] ;
                                double x3 = Xr [i3] ;
                                Xr [i0] = 0.0 ;
                                Xr [i1] = 0.0 ;
                                Xr [i2] = 0.0 ;
                                Xr [i3] = 0.0 ;
                                Lxr [p]     = x0 * inv_ukk ;
                                Lxr [p + 1] = x1 * inv_ukk ;
                                Lxr [p + 2] = x2 * inv_ukk ;
                                Lxr [p + 3] = x3 * inv_ukk ;
                            }
                            for ( ; p < llen ; p++)
                            {
                                i = Lir [p] ;
                                Lxr [p] = Xr [i] * inv_ukk ;
                                Xr [i] = 0.0 ;
                            }
                        }
                    }
                    else
#elif defined(COMPLEX) && NGSPICE_OPT_GENERAL
                    if (!IS_ZERO (ukk) && llen > 1)
                    {
                        Entry inv_ukk, one_c, xi_tmp ;
                        one_c.Real = 1.0 ;
                        one_c.Imag = 0.0 ;
                        DIV (inv_ukk, one_c, ukk) ;
                        for (p = 0 ; p < llen ; p++)
                        {
                            i = Li [p] ;
                            xi_tmp = X [i] ;
                            CLEAR (X [i]) ;
                            MULT (Lx [p], xi_tmp, inv_ukk) ;
                        }
                    }
                    else
#endif
                    for (p = 0 ; p < llen ; p++)
                    {
                        i = Li [p] ;
                        DIV (Lx [p], X [i], ukk) ;
                        CLEAR (X [i]) ;
                    }
                }
            }
        }
    }

    /* ---------------------------------------------------------------------- */
    /* permute scale factors Rs according to pivotal row order */
    /* ---------------------------------------------------------------------- */

    if (scale > 0 && !use_partial)
    {
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
        if (!partial_disabled && Common->status == KLU_OK &&
            have_ref_map && Numeric->ref_az_prev != NULL &&
            Numeric->ref_inv_rs != NULL && Numeric->ref_inv_rs_perm != NULL &&
            Numeric->ref_dirty != NULL)
        {
            memcpy (Numeric->ref_inv_rs, invRs, (size_t) n * sizeof (double)) ;
            for (k = 0 ; k < n ; k++)
                Numeric->ref_inv_rs_perm [k] = invRs [Pnum [k]] ;
            memcpy (Numeric->ref_az_prev, Az, (size_t) Ap [n] * sizeof (double)) ;
            Numeric->ref_inv_rs_ver++ ;
            Numeric->ref_prev_valid = 1 ;
        }
#endif
        for (k = 0 ; k < n ; k++)
        {
            REAL (X [k]) = Rs [Pnum [k]] ;
        }
        for (k = 0 ; k < n ; k++)
        {
            Rs [k] = REAL (X [k]) ;
        }
    }
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
    if (Common->status == KLU_OK && scale > 0 && Numeric->ref_inv_udiag != NULL)
        Numeric->ref_inv_udiag_valid = 1 ;
    else
        Numeric->ref_inv_udiag_valid = 0 ;
#endif

#ifndef NDEBUG
    ASSERT (Offp [n] == poff) ;
    ASSERT (Symbolic->nzoff == poff) ;
    PRINTF (("\n------------------- Off diagonal entries, new:\n")) ;
    ASSERT (KLU_valid (n, Offp, Offi, Offx)) ;
    if (Common->status == KLU_OK)
    {
        PRINTF (("\n ########### KLU_BTF_REFACTOR done, nblocks %d\n",nblocks));
        for (block = 0 ; block < nblocks ; block++)
        {
            k1 = R [block] ;
            k2 = R [block+1] ;
            nk = k2 - k1 ;
            PRINTF ((
                "\n================KLU_refactor output: k1 %d k2 %d nk %d\n",
                k1, k2, nk)) ;
            if (nk == 1)
            {
                PRINTF (("singleton  ")) ;
                PRINT_ENTRY (Udiag [k1]) ;
            }
            else
            {
                Lip = Numeric->Lip + k1 ;
                Llen = Numeric->Llen + k1 ;
                LU = (Unit *) Numeric->LUbx [block] ;
                PRINTF (("\n---- L block %d\n", block)) ;
                ASSERT (KLU_valid_LU (nk, TRUE, Lip, Llen, LU)) ;
                Uip = Numeric->Uip + k1 ;
                Ulen = Numeric->Ulen + k1 ;
                PRINTF (("\n---- U block %d\n", block)) ;
                ASSERT (KLU_valid_LU (nk, FALSE, Uip, Ulen, LU)) ;
            }
        }
    }
#endif

#if !defined(COMPLEX) && !defined(DLONG) && NGSPICE_OPT_KLU_PAR
    if (Common->status == KLU_OK)
    {
        klu_solve_sched_update (Numeric) ;
    }
#endif

#if defined(KLU_JIT_X64_AVAILABLE)
    if (Common->status == KLU_OK)
    {
        klu_jit_post_std_refactor (Ap, Ai, Ax, Symbolic, Numeric, Common) ;
    }
#endif

    return (TRUE) ;
}
