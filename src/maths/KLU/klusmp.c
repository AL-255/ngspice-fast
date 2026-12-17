/* KLU to SMP Interface
 * Francesco Lannutti
 * July 2020
*/

#include "ngspice/config.h"
#include <assert.h>
#include <stdio.h>
#include <math.h>
#include "ngspice/spmatrix.h"
#include "../sparse/spdefs.h"
#include "ngspice/smpdefs.h"
#include "ngspice/fteext.h"
#include "klu_jit_x64.h"

#if defined (_MSC_VER)
extern double scalbn(double, int);
#define logb _logb
extern double logb(double);
#endif

#ifdef HAS_WINGUI
#include "ngspice/wstdio.h"
#endif

#include "ngspice/mif.h"
#include "ngspice/evt.h"
#include "ngspice/amd.h"
#include <stdint.h>
#include <sys/stat.h>
#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif
#ifdef USE_OMP
#include <omp.h>
/* Owned by klusmp.c so klu_sptrsv (NGSPICE_OPT_KLU_PAR) and klu_dd
 * (NGSPICE_OPT_KLU_DD) compile and link completely independently. */
__thread int g_klu_dd_sub_threads = 0 ;
#endif
#include "ngspice/opt_omp.h"
#include "klu_dd.h"
#if NGSPICE_OPT_LATENCY
#include "ngspice/latency_engine.h"
#endif
#if NGSPICE_OPT_LATENCY_PERIODIC
#include "ngspice/periodic_latency.h"
#if NGSPICE_OPT_GENERAL
static void klu_per_lu_full_on_reorder (KLUmatrix *km, double Gmin) ;
static void klu_per_lu_full_post_reorder (KLUmatrix *km, double Gmin) ;
static int  klu_per_lu_full_try_factor_bucket (KLUmatrix *km, double Gmin) ;
static void klu_per_lu_full_note_chord_commit (KLUmatrix *km) ;
#endif
#endif

static int
CircuitIsDigital (void)
{
#ifdef XSPICE
    return g_mif_info.ckt && g_mif_info.ckt->evt && g_mif_info.ckt->evt->counts.num_nodes != 0 ;
#else
    return 0 ;
#endif
}

static void LoadGmin_CSC (double **diag, unsigned int n, double Gmin) ;
static void LoadGmin (SMPmatrix *eMatrix, double Gmin) ;

typedef struct sElement {
    unsigned int row ;
    unsigned int col ;
    double *pointer ;
    unsigned int group ;
} Element ;

static int
CompareRow (const void *a, const void *b)
{
    Element *A = (Element *) a ;
    Element *B = (Element *) b ;

    return
        (A->row > B->row) ?  1 :
        (A->row < B->row) ? -1 :
        0 ;
}

static int
CompareColumn (const void *a, const void *b)
{
    Element *A = (Element *) a ;
    Element *B = (Element *) b ;

    return
        (A->col > B->col) ?  1 :
        (A->col < B->col) ? -1 :
        0 ;
}

static void
Compress (unsigned int *Ai, unsigned int *Bp, unsigned int n, unsigned int nz)
{
    unsigned int i, j ;

    for (i = 0 ; i <= Ai [0] ; i++)
        Bp [i] = 0 ;

    j = Ai [0] + 1 ;
    for (i = 1 ; i < nz ; i++)
    {
        if (Ai [i] == Ai [i - 1] + 1)
        {
            Bp [j] = i ;
            j++ ;
        }
        else if (Ai [i] > Ai [i - 1] + 1)
        {
            for ( ; j <= Ai [i] ; j++)
                Bp [j] = i ;
        }
    }

    for ( ; j <= n ; j++)
        Bp [j] = i ;
}

int
BindCompare (const void *a, const void *b)
{
    BindElement *A = (BindElement *) a ;
    BindElement *B = (BindElement *) b ;

    return
        (A->COO > B->COO) ?  1 :
        (A->COO < B->COO) ? -1 :
        0 ;
}

static void
klu_sort_bind_range (BindElement * restrict arr, BindElement * restrict tmp, size_t n)
{
    if (n <= 24)
    {
        for (size_t i = 1 ; i < n ; i++)
        {
            BindElement v = arr [i] ;
            uintptr_t kv = (uintptr_t) v.COO ;
            size_t j = i ;
            while (j > 0 && (uintptr_t) arr [j - 1].COO > kv)
            {
                arr [j] = arr [j - 1] ;
                j-- ;
            }
            arr [j] = v ;
        }
        return ;
    }
    size_t mid = n >> 1 ;
    klu_sort_bind_range (arr, tmp, mid) ;
    klu_sort_bind_range (arr + mid, tmp + mid, n - mid) ;
    if ((uintptr_t) arr [mid - 1].COO <= (uintptr_t) arr [mid].COO)
        return ;
    size_t i = 0, j = mid, k = 0 ;
    while (i < mid && j < n)
    {
        if ((uintptr_t) arr [i].COO <= (uintptr_t) arr [j].COO)
            tmp [k++] = arr [i++] ;
        else
            tmp [k++] = arr [j++] ;
    }
    while (i < mid) tmp [k++] = arr [i++] ;
    while (j < n)   tmp [k++] = arr [j++] ;
    memcpy (arr, tmp, n * sizeof (BindElement)) ;
}

#ifdef USE_OMP
#define KLU_SMP_HEAL_AFFINITY() ngspice_heal_thread_affinity ()

static inline int
klu_topo_clamp_threads (int t, int prefer_llc)
{
    static int s_init = 0 ;
    static int s_env  = 0 ;
    if (!s_init)
    {
        const char *ev = getenv ("NGSPICE_KLU_MAX_THREADS") ;
        s_env  = (ev && ev [0]) ? atoi (ev) : 0 ;
        s_init = 1 ;
    }
    if (s_env > 0)
        return (t > s_env) ? s_env : t ;
    const OptPlatformTopology *topo = ngspice_get_topo () ;
    if (prefer_llc)
    {
        int llc_cap = (topo->primary_llc_big_cores > 0) ? topo->primary_llc_big_cores : 1 ;
        if (llc_cap < topo->total_phys_cores && t > llc_cap)
            return llc_cap ;
        return t ;
    }
    if (!topo->is_hybrid)
        return t ;
    int cap = (topo->big_core_count > 0) ? topo->big_core_count : 1 ;
    return (t > cap) ? cap : t ;
}
#endif

static void
klu_sort_bind_fast (BindElement *arr, size_t n)
{
    if (n <= 1) return ;
    BindElement *tmp = (BindElement *) malloc (n * sizeof (BindElement)) ;
    if (!tmp)
    {
        qsort (arr, n, sizeof (BindElement), BindCompare) ;
        return ;
    }
#ifdef USE_OMP
    int max_t = omp_get_max_threads () ;
    if (n >= 65536 && max_t > 1 && !omp_in_parallel ())
    {
        int P = 1 ;
        while (P * 2 <= max_t && P < 16) P *= 2 ;
        size_t bounds [17] ;
        for (int p = 0 ; p <= P ; p++)
            bounds [p] = (n * (size_t) p) / (size_t) P ;

        #pragma omp parallel for num_threads(P) schedule(static, 1)
        for (int p = 0 ; p < P ; p++)
        {
            size_t s = bounds [p], e = bounds [p + 1] ;
            klu_sort_bind_range (arr + s, tmp + s, e - s) ;
        }

        for (int step = 1 ; step < P ; step *= 2)
        {
            int pairs = P / (2 * step) ;
            #pragma omp parallel for num_threads(pairs) schedule(static, 1) if(pairs > 1)
            for (int pr = 0 ; pr < pairs ; pr++)
            {
                size_t s = bounds [pr * 2 * step] ;
                size_t m = bounds [pr * 2 * step + step] ;
                size_t e = bounds [pr * 2 * step + 2 * step] ;
                if (m > s && e > m && (uintptr_t) arr [m - 1].COO > (uintptr_t) arr [m].COO)
                {
                    size_t i = s, j = m, k = s ;
                    while (i < m && j < e)
                    {
                        if ((uintptr_t) arr [i].COO <= (uintptr_t) arr [j].COO)
                            tmp [k++] = arr [i++] ;
                        else
                            tmp [k++] = arr [j++] ;
                    }
                    while (i < m) tmp [k++] = arr [i++] ;
                    while (j < e) tmp [k++] = arr [j++] ;
                    memcpy (arr + s, tmp + s, (e - s) * sizeof (BindElement)) ;
                }
            }
        }
        free (tmp) ;
        return ;
    }
#endif
    klu_sort_bind_range (arr, tmp, n) ;
    free (tmp) ;
}

#ifdef CIDER
int
BindCompareKLUforCIDER (const void *a, const void *b)
{
    BindElementKLUforCIDER *A = (BindElementKLUforCIDER *) a ;
    BindElementKLUforCIDER *B = (BindElementKLUforCIDER *) b ;

    return
        (A->COO > B->COO) ?  1 :
        (A->COO < B->COO) ? -1 :
        0 ;
}

int
BindKluCompareCSCKLUforCIDER (const void *a, const void *b)
{
    BindElementKLUforCIDER *A = (BindElementKLUforCIDER *) a ;
    BindElementKLUforCIDER *B = (BindElementKLUforCIDER *) b ;

    return
        (A->CSC_Complex > B->CSC_Complex) ?  1 :
        (A->CSC_Complex < B->CSC_Complex) ? -1 :
        0 ;
}
#endif

void SMPconvertCOOtoCSC (SMPmatrix *Matrix)
{
    Element *MatrixCOO ;
    unsigned int *Ap_COO, current_group, i, j ;

    if (Matrix->SMPkluMatrix->KLUmatrixLinkedListNZ == 0) {
        /* Assign N and NZ */
        Matrix->SMPkluMatrix->KLUmatrixN = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixNrhs = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixNZ = 0 ;

        /* Allocate Diag Gmin CSC Vector */
        Matrix->SMPkluMatrix->KLUmatrixDiag = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixAxTls = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsTls = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixAxTlsStride = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixRhsTlsStride = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixTlsThreads = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixAxResConst = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixResConstValid = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixResVersion = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixAxCapUnit = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixCapUnitValid = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixCapVersion = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixAxResCapBase = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixResCapAg0 = 0.0 ;
        Matrix->SMPkluMatrix->KLUmatrixResCapValid = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixResCapHasRes = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixRhsCapCache = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsCapLen = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixRhsCapValid = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixIdentityMap = -1 ;
        Matrix->SMPkluMatrix->KLUmatrixAxLatentDC = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixAxLatentCap = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsLatentDC = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsLatentCap = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsLatentLen = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixLatentCount = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixLatentOps = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixResCapHasLatent = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixAxStep0 = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsStep0 = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsStep0Len = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixStep0Valid = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixStep0HasAx = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixStep0JobEpoch = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixStep0Time = -1.0 ;
        Matrix->SMPkluMatrix->KLUmatrixStep0Ag0 = 0.0 ;
        Matrix->SMPkluMatrix->KLUmatrixStep0Ag1 = 0.0 ;
        Matrix->SMPkluMatrix->KLUmatrixStep0Gmin = 0.0 ;
        Matrix->SMPkluMatrix->KLUmatrixSubCache = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixExpFast = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixResCapGen = 0ULL ;
        Matrix->SMPkluMatrix->KLUmatrixLatentEpoch = 0ULL ;
        Matrix->SMPkluMatrix->KLUmatrixLatentLastOps = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixRhsIncLax = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsIncCap = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixRhsIncXprev = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsIncAxprev = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsIncChg = NULL ;

        /* Allocate the temporary COO Column Index */
        Ap_COO = NULL ;

        /* Allocate the needed KLU data structures */
        Matrix->SMPkluMatrix->KLUmatrixAp = (int *) malloc (sizeof (int)) ;
        Matrix->SMPkluMatrix->KLUmatrixAi = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixBindStructCOO = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixAx = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixAxComplex = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixIntermediate = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixIntermediateComplex = NULL ;

        /* Set the Matrix as Real */
        Matrix->SMPkluMatrix->KLUmatrixIsComplex = KLUmatrixReal ;

        return ;
    }

    /* Consume the O(1) contiguous flat COO arena directly */
    unsigned int nz_coo = Matrix->SMPkluMatrix->KLUmatrixLinkedListNZ ;
    Element *raw_coo = (Element *) Matrix->SMPkluMatrix->KLUmatrixFlatCOO ;
    Matrix->SMPkluMatrix->KLUmatrixFlatCOO = NULL ;
    Matrix->SMPkluMatrix->KLUmatrixFlatCap = 0 ;
    MatrixCOO = (Element *) malloc ((size_t) nz_coo * sizeof (Element)) ;

    unsigned int max_col = Matrix->SMPkluMatrix->KLUmatrixFlatMaxCol ;
    Matrix->SMPkluMatrix->KLUmatrixFlatMaxCol = 0 ;
    if (raw_coo != NULL)
    {
        /* O(NZ + max_col) bucket sort by column + parallel per-column row sort */
        unsigned int n_cols_orig = max_col + 1 ;
        unsigned int *col_off = (unsigned int *) calloc ((size_t) (n_cols_orig + 1), sizeof (unsigned int)) ;
        unsigned int *col_cur = (unsigned int *) malloc ((size_t) n_cols_orig * sizeof (unsigned int)) ;
        if (col_off != NULL && col_cur != NULL)
        {
            for (i = 0 ; i < nz_coo ; i++)
                col_off [raw_coo [i].col + 1]++ ;
            for (unsigned int c = 0 ; c < n_cols_orig ; c++)
                col_off [c + 1] += col_off [c] ;
            memcpy (col_cur, col_off, (size_t) n_cols_orig * sizeof (unsigned int)) ;
            for (i = 0 ; i < nz_coo ; i++)
                MatrixCOO [col_cur [raw_coo [i].col]++] = raw_coo [i] ;
            free (raw_coo) ;
            free (col_cur) ;

#ifdef USE_OMP
            #pragma omp parallel for schedule(dynamic, 1024) if(nz_coo >= 32768)
#endif
            for (int c = 0 ; c < (int) n_cols_orig ; c++)
            {
                unsigned int s = col_off [c], e = col_off [c + 1] ;
                unsigned int len = e - s ;
                if (len <= 1) continue ;
                if (len <= 32)
                {
                    Element *base = MatrixCOO + s ;
                    for (unsigned int a = 1 ; a < len ; a++)
                    {
                        Element v = base [a] ;
                        unsigned int b = a ;
                        while (b > 0 && base [b - 1].row > v.row)
                        {
                            base [b] = base [b - 1] ;
                            b-- ;
                        }
                        base [b] = v ;
                    }
                }
                else
                {
                    qsort (MatrixCOO + s, len, sizeof (Element), CompareRow) ;
                }
            }
            free (col_off) ;
        }
        else
        {
            memcpy (MatrixCOO, raw_coo, (size_t) nz_coo * sizeof (Element)) ;
            free (raw_coo) ;
            free (col_off) ;
            free (col_cur) ;
            qsort (MatrixCOO, nz_coo, sizeof (Element), CompareColumn) ;
            i = 0 ;
            while (i < nz_coo)
            {
                for (j = i + 1 ; j < nz_coo && MatrixCOO [j].col == MatrixCOO [i].col ; j++) ;
                qsort (MatrixCOO + i, j - i, sizeof (Element), CompareRow) ;
                i = j ;
            }
        }
    }

    /* Look for columns with all structural zeroes - O(N + NZ) prefix-sum compaction */
    unsigned int n = MatrixCOO [nz_coo - 1].col + 1 ;
    unsigned int max_rc = n - 1 ;
    for (i = 0 ; i < nz_coo ; i++) {
        if (MatrixCOO [i].row > max_rc)
            max_rc = MatrixCOO [i].row ;
    }
    unsigned int n_alloc = max_rc + 1 ;
    Matrix->SMPkluMatrix->KLUmatrixNodeCollapsingNewToOld = (unsigned int *) malloc ((size_t) (n_alloc + 1) * sizeof (unsigned int)) ;

    int has_gap = (MatrixCOO [0].col > 0) ;
    if (!has_gap) {
        for (i = 0 ; i + 1 < nz_coo ; i++) {
            if (MatrixCOO [i + 1].col - MatrixCOO [i].col > 1) {
                has_gap = 1 ;
                break ;
            }
        }
    }

    if (!has_gap) {
        for (unsigned int c = 0 ; c <= n_alloc ; c++)
            Matrix->SMPkluMatrix->KLUmatrixNodeCollapsingNewToOld [c] = c ;
    } else {
        unsigned int *col_remap = (unsigned int *) calloc ((size_t) (n_alloc + 1), sizeof (unsigned int)) ;
        for (i = 0 ; i < nz_coo ; i++)
            col_remap [MatrixCOO [i].col] = 1 ;
        unsigned int cur_new = 0 ;
        for (unsigned int c = 0 ; c <= n_alloc ; c++) {
            unsigned int present = col_remap [c] ;
            col_remap [c] = cur_new ;
            if (present) {
                Matrix->SMPkluMatrix->KLUmatrixNodeCollapsingNewToOld [cur_new] = c ;
                cur_new++ ;
            }
        }
        Matrix->SMPkluMatrix->KLUmatrixNodeCollapsingNewToOld [cur_new] = n ;
        for (i = 0 ; i < nz_coo ; i++) {
            MatrixCOO [i].col = col_remap [MatrixCOO [i].col] ;
            MatrixCOO [i].row = col_remap [MatrixCOO [i].row] ;
        }
        free (col_remap) ;
    }

    /* Assign labels to avoid duplicates */
    for (i = 0, j = 1 ; i < nz_coo - 1 ; i++, j++) {
        if ((MatrixCOO [i].col == MatrixCOO [j].col) && (MatrixCOO [i].row == MatrixCOO [j].row)) {
            MatrixCOO [j].group = MatrixCOO [i].group ;
        } else if ((MatrixCOO [i].col != MatrixCOO [j].col) || (MatrixCOO [i].row != MatrixCOO [j].row)) {
            MatrixCOO [j].group = MatrixCOO [i].group + 1 ;
        } else {
            printf ("Error: Strange behavior during label assignment\n") ;
        }
    }

    /* Assign N and NZ */
    Matrix->SMPkluMatrix->KLUmatrixN = (unsigned int)MatrixCOO [nz_coo - 1].col + 1 ;
    Matrix->SMPkluMatrix->KLUmatrixNrhs = Matrix->SMPkluMatrix->KLUmatrixN + 1 ;
    Matrix->SMPkluMatrix->KLUmatrixNZ = MatrixCOO [nz_coo - 1].group + 1 ;

    /* Allocate Diag Gmin CSC Vector */
    Matrix->SMPkluMatrix->KLUmatrixDiag = (double **) calloc ((size_t) Matrix->SMPkluMatrix->KLUmatrixN, sizeof (double *)) ;

    /* Allocate the temporary COO Column Index */
    Ap_COO = (unsigned int *) malloc ((size_t) Matrix->SMPkluMatrix->KLUmatrixNZ * sizeof (unsigned int)) ;

    /* Allocate the needed KLU data structures */
    Matrix->SMPkluMatrix->KLUmatrixAp = (int *) malloc ((size_t) (Matrix->SMPkluMatrix->KLUmatrixN + 1) * sizeof (int)) ;
    Matrix->SMPkluMatrix->KLUmatrixAi = (int *) malloc ((size_t) Matrix->SMPkluMatrix->KLUmatrixNZ * sizeof (int)) ;
    Matrix->SMPkluMatrix->KLUmatrixBindStructCOO = (BindElement *) malloc ((size_t) nz_coo * sizeof (BindElement)) ;
    /* +1 extra trailing element serves as a branchless trash sink for ground-node stamps */
    Matrix->SMPkluMatrix->KLUmatrixAx = (double *) malloc ((size_t) (Matrix->SMPkluMatrix->KLUmatrixNZ + 1) * sizeof (double)) ;
    if (Matrix->SMPkluMatrix->KLUmatrixAx)
        Matrix->SMPkluMatrix->KLUmatrixAx[Matrix->SMPkluMatrix->KLUmatrixNZ] = 0.0 ;
    Matrix->SMPkluMatrix->KLUmatrixAxComplex = (double *) malloc (2 * (size_t) Matrix->SMPkluMatrix->KLUmatrixNZ * sizeof (double)) ;
    Matrix->SMPkluMatrix->KLUmatrixIntermediate = (double *) malloc ((size_t) Matrix->SMPkluMatrix->KLUmatrixN * sizeof (double)) ;
    Matrix->SMPkluMatrix->KLUmatrixIntermediateComplex = (double *) malloc (2 * (size_t) Matrix->SMPkluMatrix->KLUmatrixN * sizeof (double)) ;

    /* Copy back the Matrix in partial CSC and populate BindStructCOO directly in O(1) sorted token order */
    int need_bind_sort = 0 ;
    for (i = 0, current_group = 0 ; i < nz_coo ; i++)
    {
        if (MatrixCOO [i].group > current_group) {
            current_group = MatrixCOO [i].group ;
        }

        Ap_COO [current_group] = MatrixCOO [i].col ;
        Matrix->SMPkluMatrix->KLUmatrixAi [current_group] = (int)MatrixCOO [i].row ;
        double *csc_ptr = &(Matrix->SMPkluMatrix->KLUmatrixAx [current_group]) ;
        double *csc_cplx = &(Matrix->SMPkluMatrix->KLUmatrixAxComplex [2 * (size_t) current_group]) ;
        uintptr_t u = (uintptr_t) MatrixCOO [i].pointer ;
        uintptr_t base = (uintptr_t) KLU_COO_TOKEN_BASE ;
        size_t bidx = (u >= base) ? (size_t) ((u - base) / sizeof (double)) : (size_t) nz_coo ;
        if (bidx < (size_t) nz_coo) {
            Matrix->SMPkluMatrix->KLUmatrixBindStructCOO [bidx].COO = MatrixCOO [i].pointer ;
            Matrix->SMPkluMatrix->KLUmatrixBindStructCOO [bidx].CSC = csc_ptr ;
            Matrix->SMPkluMatrix->KLUmatrixBindStructCOO [bidx].CSC_Complex = csc_cplx ;
        } else {
            need_bind_sort = 1 ;
            Matrix->SMPkluMatrix->KLUmatrixBindStructCOO [i].COO = MatrixCOO [i].pointer ;
            Matrix->SMPkluMatrix->KLUmatrixBindStructCOO [i].CSC = csc_ptr ;
            Matrix->SMPkluMatrix->KLUmatrixBindStructCOO [i].CSC_Complex = csc_cplx ;
        }
        if (MatrixCOO [i].col == MatrixCOO [i].row) {
            Matrix->SMPkluMatrix->KLUmatrixDiag [MatrixCOO [i].col] = csc_ptr ;
        }
    }

    /* Compress the COO Column Index to CSC Column Index */
    Compress (Ap_COO, (unsigned int *)Matrix->SMPkluMatrix->KLUmatrixAp, Matrix->SMPkluMatrix->KLUmatrixN, Matrix->SMPkluMatrix->KLUmatrixNZ) ;

    /* Free the temporary stuff */
    free (Ap_COO) ;
    free (MatrixCOO) ;

    /* Sort the Binding Table only if non-arena pointers were present */
    if (need_bind_sort)
        klu_sort_bind_fast (Matrix->SMPkluMatrix->KLUmatrixBindStructCOO, (size_t) nz_coo) ;

    /* Set the Matrix as Real */
    Matrix->SMPkluMatrix->KLUmatrixIsComplex = KLUmatrixReal ;

    return ;
}

#ifdef CIDER
typedef struct sElementKLUforCIDER {
    unsigned int row ;
    unsigned int col ;
    double *pointer ;
} ElementKLUforCIDER ;

void SMPconvertCOOtoCSCKLUforCIDER (SMPmatrix *Matrix)
{
    ElementKLUforCIDER *MatrixCOO ;
    unsigned int *Ap_COO, i, j, nz ;

    /* Count the non-zero elements and store it */
    nz = 0 ;
    for (i = 0 ; i < Matrix->SMPkluMatrix->KLUmatrixN * Matrix->SMPkluMatrix->KLUmatrixN ; i++) {
        if ((Matrix->SMPkluMatrix->KLUmatrixRowCOOforCIDER [i] != -1) && (Matrix->SMPkluMatrix->KLUmatrixColCOOforCIDER [i] != -1)) {
            nz++ ;
        }
    }
    Matrix->SMPkluMatrix->KLUmatrixNZ = nz ;

    /* Allocate the compressed COO elements */
    MatrixCOO = (ElementKLUforCIDER *) malloc (nz * sizeof (ElementKLUforCIDER)) ;

    /* Allocate the temporary COO Column Index */
    Ap_COO = (unsigned int *) malloc (nz * sizeof (unsigned int)) ;

    /* Allocate the needed KLU data structures */
    Matrix->SMPkluMatrix->KLUmatrixAp = (int *) malloc ((Matrix->SMPkluMatrix->KLUmatrixN + 1) * sizeof (int)) ;
    Matrix->SMPkluMatrix->KLUmatrixAi = (int *) malloc (nz * sizeof (int)) ;
    Matrix->SMPkluMatrix->KLUmatrixBindStructForCIDER = (BindElementKLUforCIDER *) malloc (nz * sizeof (BindElementKLUforCIDER)) ;
    Matrix->SMPkluMatrix->KLUmatrixAxComplex = (double *) malloc (2 * nz * sizeof (double)) ;
    Matrix->SMPkluMatrix->KLUmatrixIntermediateComplex = (double *) malloc (2 * Matrix->SMPkluMatrix->KLUmatrixN * sizeof (double)) ;

    /* Populate the compressed COO elements and COO value of Binding Table */
    j = 0 ;
    for (i = 0 ; i < Matrix->SMPkluMatrix->KLUmatrixN * Matrix->SMPkluMatrix->KLUmatrixN ; i++) {
        if ((Matrix->SMPkluMatrix->KLUmatrixRowCOOforCIDER [i] != -1) && (Matrix->SMPkluMatrix->KLUmatrixColCOOforCIDER [i] != -1)) {
            MatrixCOO [j].row = (unsigned int)Matrix->SMPkluMatrix->KLUmatrixRowCOOforCIDER [i] ;
            MatrixCOO [j].col = (unsigned int)Matrix->SMPkluMatrix->KLUmatrixColCOOforCIDER [i] ;
            MatrixCOO [j].pointer = &(Matrix->SMPkluMatrix->KLUmatrixValueComplexCOOforCIDER [2 * i]) ;
            j++ ;
        }
    }

    /* Order the MatrixCOO along the columns */
    qsort (MatrixCOO, nz, sizeof (ElementKLUforCIDER), CompareColumn) ;

    /* Order the MatrixCOO along the rows */
    i = 0 ;
    while (i < nz)
    {
        /* Look for the next column */
        for (j = i + 1 ; j < nz ; j++)
        {
            if (MatrixCOO [j].col != MatrixCOO [i].col)
            {
                break ;
            }
        }

        qsort (MatrixCOO + i, j - i, sizeof (ElementKLUforCIDER), CompareRow) ;

        i = j ;
    }

    /* Copy back the Matrix in partial CSC */
    for (i = 0 ; i < nz ; i++)
    {
        Ap_COO [i] = MatrixCOO [i].col ;
        Matrix->SMPkluMatrix->KLUmatrixAi [i] = (int)MatrixCOO [i].row ;
        Matrix->SMPkluMatrix->KLUmatrixBindStructForCIDER [i].COO = MatrixCOO [i].pointer ;
        Matrix->SMPkluMatrix->KLUmatrixBindStructForCIDER [i].CSC_Complex = &(Matrix->SMPkluMatrix->KLUmatrixAxComplex [2 * i]) ;
    }

    /* Compress the COO Column Index to CSC Column Index */
    Compress (Ap_COO, (unsigned int *)Matrix->SMPkluMatrix->KLUmatrixAp, Matrix->SMPkluMatrix->KLUmatrixN, nz) ;

    /* Free the temporary stuff */
    free (Ap_COO) ;
    free (MatrixCOO) ;

    /* Sort the Binding Table */
    qsort (Matrix->SMPkluMatrix->KLUmatrixBindStructForCIDER, nz, sizeof (BindElementKLUforCIDER), BindCompareKLUforCIDER) ;

    return ;
}
#endif

/*
 * SMPmakeElt()
 */
double *
SMPmakeElt (SMPmatrix *Matrix, int Row, int Col)
{
    if (Matrix->CKTkluMODE) {
        if ((Row > 0) && (Col > 0)) {
            KLUmatrix *km = Matrix->SMPkluMatrix ;
            unsigned int r = (unsigned int) (Row - 1) ;
            unsigned int c = (unsigned int) (Col - 1) ;
            unsigned int idx = km->KLUmatrixLinkedListNZ ;
            if (idx >= km->KLUmatrixFlatCap) {
                unsigned int ncap = km->KLUmatrixFlatCap ? (km->KLUmatrixFlatCap * 2u) : 4096u ;
                KluFlatCOO *nf = (KluFlatCOO *) realloc (km->KLUmatrixFlatCOO, (size_t) ncap * sizeof (KluFlatCOO)) ;
                if (!nf) return NULL ;
                km->KLUmatrixFlatCOO = nf ;
                km->KLUmatrixFlatCap = ncap ;
            }
            double *tok = KLU_COO_TOKEN_BASE + (size_t) idx ;
            km->KLUmatrixFlatCOO [idx].row = r ;
            km->KLUmatrixFlatCOO [idx].col = c ;
            km->KLUmatrixFlatCOO [idx].pointer = tok ;
            km->KLUmatrixFlatCOO [idx].group = 0 ;
            if (c > km->KLUmatrixFlatMaxCol)
                km->KLUmatrixFlatMaxCol = c ;
            km->KLUmatrixLinkedListNZ = idx + 1u ;
            return tok ;
        } else {
            return Matrix->SMPkluMatrix->KLUmatrixTrashCOO ;
        }
    } else {
        return spGetElement (Matrix->SPmatrix, Row, Col) ;
    }
}

#ifdef CIDER
double *
SMPmakeEltKLUforCIDER (SMPmatrix *Matrix, int Row, int Col)
{
    if (Matrix->CKTkluMODE) {
        if ((Row > 0) && (Col > 0)) {
            Row = Row - 1 ;
            Col = Col - 1 ;
            Matrix->SMPkluMatrix->KLUmatrixRowCOOforCIDER [Row * (int)Matrix->SMPkluMatrix->KLUmatrixN + Col] = Row ;
            Matrix->SMPkluMatrix->KLUmatrixColCOOforCIDER [Row * (int)Matrix->SMPkluMatrix->KLUmatrixN + Col] = Col ;
            return &(Matrix->SMPkluMatrix->KLUmatrixValueComplexCOOforCIDER [2 * (Row * (int)Matrix->SMPkluMatrix->KLUmatrixN + Col)]) ;
        } else {
            return Matrix->SMPkluMatrix->KLUmatrixTrashCOO ;
        }
    } else {
        return spGetElement (Matrix->SPmatrix, Row, Col) ;
    }
}
#endif

/*
 * SMPcClear()
 */

void
SMPcClear (SMPmatrix *Matrix)
{
    if (Matrix->CKTkluMODE)
    {
        if (Matrix->SMPkluMatrix->KLUmatrixNZ > 0)
            memset (Matrix->SMPkluMatrix->KLUmatrixAxComplex, 0,
                    2 * (size_t) Matrix->SMPkluMatrix->KLUmatrixNZ * sizeof (double)) ;
    } else {
        spClear (Matrix->SPmatrix) ;
    }
}

/*
 * SMPclear()
 */

void
SMPclear (SMPmatrix *Matrix)
{
    if (Matrix->CKTkluMODE)
    {
        Matrix->SMPkluMatrix->KLUmatrixStep0Valid = 0 ;
        if (Matrix->SMPkluMatrix->KLUmatrixNZ > 0)
            memset (Matrix->SMPkluMatrix->KLUmatrixAx, 0,
                    (size_t) Matrix->SMPkluMatrix->KLUmatrixNZ * sizeof (double)) ;
    } else {
        spClear (Matrix->SPmatrix) ;
    }
}

#ifdef CIDER
void
SMPclearKLUforCIDER (SMPmatrix *Matrix)
{
    unsigned int i ;

    for (i = 0 ; i < 2 * Matrix->SMPkluMatrix->KLUmatrixNZ ; i++) {
        Matrix->SMPkluMatrix->KLUmatrixAxComplex [i] = 0 ;
    }
}
#endif

#define NG_IGNORE(x)  (void)x

/*
 * SMPcLUfac()
 */
/*ARGSUSED*/

int
SMPcLUfac (SMPmatrix *Matrix, double PivTol)
{
    int ret ;

    NG_IGNORE (PivTol) ;

    if (Matrix->CKTkluMODE)
    {
        if (CircuitIsDigital() && Matrix->SMPkluMatrix->KLUmatrixN == 0) {
          // XSPICE pure digital circuits produce empty KLU matrix
          return 0 ;
        }

        if (Matrix->SMPkluMatrix->KLUmatrixNumericComplex == NULL) {
            return E_SINGULAR ;
        }
        ret = klu_z_refactor (Matrix->SMPkluMatrix->KLUmatrixAp, Matrix->SMPkluMatrix->KLUmatrixAi, Matrix->SMPkluMatrix->KLUmatrixAxComplex,
                              Matrix->SMPkluMatrix->KLUmatrixSymbolic, Matrix->SMPkluMatrix->KLUmatrixNumericComplex, Matrix->SMPkluMatrix->KLUmatrixCommon) ;

        if (ret == 0)
        {
            if (Matrix->SMPkluMatrix->KLUmatrixCommon == NULL) {
                fprintf(stderr, "Error (ReFactor Complex): KLUcommon object is NULL. A problem occurred\n");
                return 0 ;
            }
            if (Matrix->SMPkluMatrix->KLUmatrixCommon->status == KLU_SINGULAR) {
                if (ft_ngdebug) {
                    fprintf(stderr, "Warning (ReFactor Complex): KLU Matrix is SINGULAR\n");
                    fprintf(stderr, "  Numerical Rank: %d\n", Matrix->SMPkluMatrix->KLUmatrixCommon->numerical_rank);
                    fprintf(stderr, "  Singular Node: %d\n", Matrix->SMPkluMatrix->KLUmatrixCommon->singular_col + 1);
                }
                return E_SINGULAR ;
            }
            if (Matrix->SMPkluMatrix->KLUmatrixCommon->status == KLU_EMPTY_MATRIX)
            {
                fprintf (stderr, "Error (ReFactor Complex): KLU Matrix is empty\n") ;
                return 0 ;
            }
            if (Matrix->SMPkluMatrix->KLUmatrixNumericComplex == NULL) {
                fprintf (stderr, "Error (ReFactor Complex): KLUnumeric object is NULL. A problem occurred\n") ;
            }
            return 1 ;
        } else {
            return 0 ;
        }
    } else {
        spSetComplex (Matrix->SPmatrix) ;
        return spFactor (Matrix->SPmatrix) ;
    }
}

/*
 * SMPluFac()
 */
/*ARGSUSED*/

int
SMPluFac (SMPmatrix *Matrix, double PivTol, double Gmin)
{
    int ret ;

    NG_IGNORE (PivTol) ;

    if (Matrix->CKTkluMODE)
    {
        if (CircuitIsDigital() && Matrix->SMPkluMatrix->KLUmatrixN == 0) {
          // XSPICE pure digital circuits produce empty KLU matrix
          return 0 ;
        }

        if (Matrix->SMPkluMatrix->KLUloadDiagGmin) {
            LoadGmin_CSC (Matrix->SMPkluMatrix->KLUmatrixDiag, Matrix->SMPkluMatrix->KLUmatrixN, Gmin) ;
        }
#if defined(KLU_JIT_X64_AVAILABLE)
        klu_jit_bind_km (Matrix->SMPkluMatrix) ;
        if (Matrix->SMPkluMatrix->KLUmatrixResCapAg0 > 0.0) {
            klu_jit_maybe_reorder_linear_first (Matrix->SMPkluMatrix, Gmin) ;
        }
#endif

#if NGSPICE_OPT_KLU_DD
        if (klu_dd_is_active (Matrix->SMPkluMatrix)) {
            if (klu_dd_refactor (Matrix->SMPkluMatrix))
                return 0 ;
            if (Matrix->SMPkluMatrix->KLUmatrixNumeric == NULL) {
                Matrix->SMPkluMatrix->KLUmatrixNumeric = klu_factor (
                    Matrix->SMPkluMatrix->KLUmatrixAp, Matrix->SMPkluMatrix->KLUmatrixAi,
                    Matrix->SMPkluMatrix->KLUmatrixAx, Matrix->SMPkluMatrix->KLUmatrixSymbolic,
                    Matrix->SMPkluMatrix->KLUmatrixCommon) ;
                return (Matrix->SMPkluMatrix->KLUmatrixNumeric != NULL) ? 0 : 1 ;
            }
        }
#endif
#if NGSPICE_OPT_LATENCY_PERIODIC && NGSPICE_OPT_GENERAL
        {
            int per_res = klu_per_lu_full_try_factor_bucket (Matrix->SMPkluMatrix, Gmin) ;
            if (per_res > 0)
                return 0 ;
            if (per_res < 0) {
                ret = 0 ;
            } else {
                ret = klu_refactor (Matrix->SMPkluMatrix->KLUmatrixAp, Matrix->SMPkluMatrix->KLUmatrixAi, Matrix->SMPkluMatrix->KLUmatrixAx,
                                    Matrix->SMPkluMatrix->KLUmatrixSymbolic, Matrix->SMPkluMatrix->KLUmatrixNumeric, Matrix->SMPkluMatrix->KLUmatrixCommon) ;
            }
        }
#else
        ret = klu_refactor (Matrix->SMPkluMatrix->KLUmatrixAp, Matrix->SMPkluMatrix->KLUmatrixAi, Matrix->SMPkluMatrix->KLUmatrixAx,
                            Matrix->SMPkluMatrix->KLUmatrixSymbolic, Matrix->SMPkluMatrix->KLUmatrixNumeric, Matrix->SMPkluMatrix->KLUmatrixCommon) ;
#endif

        if (ret == 0)
        {
            if (Matrix->SMPkluMatrix->KLUmatrixCommon == NULL) {
                fprintf (stderr, "Error (ReFactor): KLUcommon object is NULL. A problem occurred\n") ;
                return 1;
            }
            if (Matrix->SMPkluMatrix->KLUmatrixCommon->status == KLU_SINGULAR) {
                if (ft_ngdebug) {
                    fprintf(stderr, "Warning (ReFactor): KLU Matrix is SINGULAR\n");
                    fprintf(stderr, "  Numerical Rank: %d\n", Matrix->SMPkluMatrix->KLUmatrixCommon->numerical_rank);
                    fprintf(stderr, "  Singular Node: %d\n", Matrix->SMPkluMatrix->KLUmatrixCommon->singular_col + 1);
                }
                return E_SINGULAR ;
            }
            if (Matrix->SMPkluMatrix->KLUmatrixCommon->status == KLU_EMPTY_MATRIX)
            {
                fprintf (stderr, "Error (ReFactor): KLU Matrix is empty\n") ;
                return 0 ;
            }
            if (Matrix->SMPkluMatrix->KLUmatrixNumeric == NULL) {
                fprintf (stderr, "Error (ReFactor): KLUnumeric object is NULL. A problem occurred\n") ;
                return 1 ;
            }
            return 1;
        } else {
            return 0 ;
        }
    } else {
        spSetReal (Matrix->SPmatrix) ;
        LoadGmin (Matrix, Gmin) ;
        return spFactor (Matrix->SPmatrix) ;
    }
}

#ifdef CIDER
int
SMPluFacKLUforCIDER (SMPmatrix *Matrix)
{
    unsigned int i ;
    double *KLUmatrixAx ;
    int ret ;

    if (Matrix->CKTkluMODE)
    {
        if (CircuitIsDigital() && Matrix->SMPkluMatrix->KLUmatrixN == 0) {
          // XSPICE pure digital circuits produce empty KLU matrix
          return 0 ;
        }

        if (Matrix->SMPkluMatrix->KLUmatrixIsComplex) {
            ret = klu_z_refactor (Matrix->SMPkluMatrix->KLUmatrixAp, Matrix->SMPkluMatrix->KLUmatrixAi, Matrix->SMPkluMatrix->KLUmatrixAxComplex,
                                  Matrix->SMPkluMatrix->KLUmatrixSymbolic, Matrix->SMPkluMatrix->KLUmatrixNumericComplex, Matrix->SMPkluMatrix->KLUmatrixCommon) ;
        } else {
            /* Allocate the Real Matrix */
            KLUmatrixAx = (double *) malloc (Matrix->SMPkluMatrix->KLUmatrixNZ * sizeof(double)) ;

            /* Copy the Complex Matrix into the Real Matrix */
            for (i = 0 ; i < Matrix->SMPkluMatrix->KLUmatrixNZ ; i++) {
                KLUmatrixAx [i] = Matrix->SMPkluMatrix->KLUmatrixAxComplex [2 * i] ;
            }

            /* Re-Factor the Real Matrix */
            ret = klu_refactor (Matrix->SMPkluMatrix->KLUmatrixAp, Matrix->SMPkluMatrix->KLUmatrixAi, KLUmatrixAx,
                                Matrix->SMPkluMatrix->KLUmatrixSymbolic, Matrix->SMPkluMatrix->KLUmatrixNumeric, Matrix->SMPkluMatrix->KLUmatrixCommon) ;

            /* Free the Real Matrix Storage */
            free (KLUmatrixAx) ;
        }

        if (ret == 0)
        {
            if (Matrix->SMPkluMatrix->KLUmatrixCommon == NULL) {
                fprintf (stderr, "Error (ReFactor for CIDER): KLUcommon object is NULL. A problem occurred\n") ;
                return 1;
            }
            if (Matrix->SMPkluMatrix->KLUmatrixCommon->status == KLU_SINGULAR) {
                if (ft_ngdebug) {
                    fprintf(stderr, "Warning (ReFactor for CIDER): KLU Matrix is SINGULAR\n");
                    fprintf(stderr, "  Numerical Rank: %d\n", Matrix->SMPkluMatrix->KLUmatrixCommon->numerical_rank);
                    fprintf(stderr, "  Singular Node: %d\n", Matrix->SMPkluMatrix->KLUmatrixCommon->singular_col + 1);
                }
                return E_SINGULAR ;
            }
            if (Matrix->SMPkluMatrix->KLUmatrixCommon->status == KLU_EMPTY_MATRIX)
            {
                fprintf (stderr, "Error (ReFactor for CIDER): KLU Matrix is empty\n") ;
                return 0 ;
            }
            if ((Matrix->SMPkluMatrix->KLUmatrixIsComplex ? Matrix->SMPkluMatrix->KLUmatrixNumericComplex : Matrix->SMPkluMatrix->KLUmatrixNumeric) == NULL) {
                fprintf (stderr, "Error (ReFactor for CIDER): KLUnumeric object is NULL. A problem occurred\n") ;
                return 1 ;
            }
            return 1;
        } else {
            return 0 ;
        }
    } else {
        return spFactor (Matrix->SPmatrix) ;
    }
}
#endif

/*
 * SMPcReorder()
 */

int
SMPcReorder (SMPmatrix *Matrix, double PivTol, double PivRel, int *NumSwaps)
{
    if (Matrix->CKTkluMODE)
    {
        if (CircuitIsDigital() && Matrix->SMPkluMatrix->KLUmatrixN == 0) {
          // XSPICE pure digital circuits produce empty KLU matrix
          return 0 ;
        }

        Matrix->SMPkluMatrix->KLUmatrixCommon->tol = PivRel ;

        if (Matrix->SMPkluMatrix->KLUmatrixNumericComplex != NULL) {
            klu_z_free_numeric (&(Matrix->SMPkluMatrix->KLUmatrixNumericComplex), Matrix->SMPkluMatrix->KLUmatrixCommon) ;
        }
        Matrix->SMPkluMatrix->KLUmatrixNumericComplex = klu_z_factor (Matrix->SMPkluMatrix->KLUmatrixAp, Matrix->SMPkluMatrix->KLUmatrixAi,
                                                                      Matrix->SMPkluMatrix->KLUmatrixAxComplex, Matrix->SMPkluMatrix->KLUmatrixSymbolic,
                                                                      Matrix->SMPkluMatrix->KLUmatrixCommon) ;

        if (Matrix->SMPkluMatrix->KLUmatrixNumericComplex == NULL)
        {
            if (Matrix->SMPkluMatrix->KLUmatrixCommon->status == KLU_SINGULAR) {
                if (ft_ngdebug) {
                    fprintf(stderr, "Warning (Factor Complex): KLU Matrix is SINGULAR\n");
                    fprintf(stderr, "  Numerical Rank: %d\n", Matrix->SMPkluMatrix->KLUmatrixCommon->numerical_rank);
                    fprintf(stderr, "  Singular Node: %d\n", Matrix->SMPkluMatrix->KLUmatrixCommon->singular_col + 1);
                }
                return E_SINGULAR ;
            }
            if (Matrix->SMPkluMatrix->KLUmatrixCommon == NULL) {
                fprintf (stderr, "Error (Factor Complex): KLUnumeric object is NULL. A problem occurred\n") ;
                fprintf (stderr, "Error (Factor Complex): KLUcommon object is NULL. A problem occurred\n") ;
            }
            if (Matrix->SMPkluMatrix->KLUmatrixCommon->status == KLU_EMPTY_MATRIX) {
                fprintf (stderr, "Error (Factor Complex): KLU Matrix is empty\n") ;
                return 0 ;
            }
            if (Matrix->SMPkluMatrix->KLUmatrixSymbolic == NULL) {
                fprintf (stderr, "Error (Factor Complex): KLUnumeric object is NULL. A problem occurred\n") ;
                fprintf (stderr, "Error (Factor Complex): KLUsymbolic object is NULL. A problem occurred\n") ;
            }
            return 1 ;
        } else {
            return 0 ;
        }
    } else {
        *NumSwaps = 1 ;
        spSetComplex (Matrix->SPmatrix) ;
        return spOrderAndFactor (Matrix->SPmatrix, NULL, (spREAL)PivRel, (spREAL)PivTol, YES) ;
    }
}

/*
 * SMPreorder()
 */

int
SMPreorder (SMPmatrix *Matrix, double PivTol, double PivRel, double Gmin)
{
    if (Matrix->CKTkluMODE)
    {
        if (CircuitIsDigital() && Matrix->SMPkluMatrix->KLUmatrixN == 0) {
          // XSPICE pure digital circuits produce empty KLU matrix
          return 0 ;
        }

        if (Matrix->SMPkluMatrix->KLUloadDiagGmin) {
            LoadGmin_CSC (Matrix->SMPkluMatrix->KLUmatrixDiag, Matrix->SMPkluMatrix->KLUmatrixN, Gmin) ;
        }
        Matrix->SMPkluMatrix->KLUmatrixCommon->tol = PivRel ;

#if NGSPICE_OPT_LATENCY_PERIODIC && NGSPICE_OPT_GENERAL
        klu_per_lu_full_on_reorder (Matrix->SMPkluMatrix, Gmin) ;
#endif
        if (Matrix->SMPkluMatrix->KLUmatrixNumeric != NULL) {
            klu_free_numeric (&(Matrix->SMPkluMatrix->KLUmatrixNumeric), Matrix->SMPkluMatrix->KLUmatrixCommon) ;
        }

#if NGSPICE_OPT_KLU_DD
        if (klu_dd_build_and_factor (Matrix->SMPkluMatrix)) {
            return 0 ;
        }
#endif
        Matrix->SMPkluMatrix->KLUmatrixNumeric = klu_factor (Matrix->SMPkluMatrix->KLUmatrixAp, Matrix->SMPkluMatrix->KLUmatrixAi,
                                                             Matrix->SMPkluMatrix->KLUmatrixAx, Matrix->SMPkluMatrix->KLUmatrixSymbolic,
                                                             Matrix->SMPkluMatrix->KLUmatrixCommon) ;
        if (Matrix->SMPkluMatrix->KLUmatrixNumeric != NULL && getenv("NGSPICE_SETUP_PROF")) {
            klu_symbolic *sym = Matrix->SMPkluMatrix->KLUmatrixSymbolic;
            klu_numeric *num = Matrix->SMPkluMatrix->KLUmatrixNumeric;
            fprintf(stderr, "[SETUP_PROF] KLU_MATRIX: N=%u orig_NZ=%u lnz=%d unz=%d nzoff=%d total_klu_nz=%d nblocks=%d maxblock=%d\n",
                    Matrix->SMPkluMatrix->KLUmatrixN, Matrix->SMPkluMatrix->KLUmatrixNZ,
                    num->lnz, num->unz, num->nzoff, num->lnz + num->unz + num->nzoff,
                    sym ? sym->nblocks : -1, sym ? sym->maxblock : -1);
        }

        if (Matrix->SMPkluMatrix->KLUmatrixNumeric == NULL)
        {
            if (Matrix->SMPkluMatrix->KLUmatrixCommon->status == KLU_SINGULAR) {
                if (ft_ngdebug) {
                    fprintf(stderr, "Warning (Factor): KLU Matrix is SINGULAR\n");
                    fprintf(stderr, "  Numerical Rank: %d\n", Matrix->SMPkluMatrix->KLUmatrixCommon->numerical_rank);
                    fprintf(stderr, "  Singular Node: %d\n", Matrix->SMPkluMatrix->KLUmatrixCommon->singular_col + 1);
                }
                return E_SINGULAR ;
            }
            if (Matrix->SMPkluMatrix->KLUmatrixCommon == NULL) {
                fprintf (stderr, "Error (Factor): KLUnumeric object is NULL. A problem occurred\n") ;
                fprintf (stderr, "Error (Factor): KLUcommon object is NULL. A problem occurred\n") ;
                return 1;
            }
            if (Matrix->SMPkluMatrix->KLUmatrixCommon->status == KLU_EMPTY_MATRIX) {
                fprintf (stderr, "Error (Factor): KLU Matrix is empty\n") ;
                return 0 ;
            }
            if (Matrix->SMPkluMatrix->KLUmatrixSymbolic == NULL) {
                fprintf (stderr, "Error (Factor): KLUnumeric object is NULL. A problem occurred\n") ;
                fprintf (stderr, "Error (Factor): KLUsymbolic object is NULL. A problem occurred\n") ;
            }
            return 1 ;
        } else {
#if NGSPICE_OPT_LATENCY_PERIODIC && NGSPICE_OPT_GENERAL
            klu_per_lu_full_post_reorder (Matrix->SMPkluMatrix, Gmin) ;
#endif
            return 0 ;
        }
    } else {
        spSetReal (Matrix->SPmatrix) ;
        LoadGmin (Matrix, Gmin) ;
        return spOrderAndFactor (Matrix->SPmatrix, NULL, (spREAL)PivRel, (spREAL)PivTol, YES) ;
    }
}

#ifdef CIDER
int
SMPreorderKLUforCIDER (SMPmatrix *Matrix)
{
    unsigned int i ;
    double *KLUmatrixAx ;

    if (Matrix->CKTkluMODE)
    {
        if (CircuitIsDigital() && Matrix->SMPkluMatrix->KLUmatrixN == 0) {
          // XSPICE pure digital circuits produce empty KLU matrix
          return 0 ;
        }

        if (Matrix->SMPkluMatrix->KLUmatrixIsComplex) {
            if (Matrix->SMPkluMatrix->KLUmatrixNumericComplex != NULL) {
                klu_z_free_numeric (&(Matrix->SMPkluMatrix->KLUmatrixNumericComplex), Matrix->SMPkluMatrix->KLUmatrixCommon) ;
            }
            Matrix->SMPkluMatrix->KLUmatrixNumericComplex = klu_z_factor (Matrix->SMPkluMatrix->KLUmatrixAp, Matrix->SMPkluMatrix->KLUmatrixAi,
                                                                          Matrix->SMPkluMatrix->KLUmatrixAxComplex, Matrix->SMPkluMatrix->KLUmatrixSymbolic,
                                                                          Matrix->SMPkluMatrix->KLUmatrixCommon) ;
        } else {
            if (Matrix->SMPkluMatrix->KLUmatrixNumeric != NULL) {
                klu_free_numeric (&(Matrix->SMPkluMatrix->KLUmatrixNumeric), Matrix->SMPkluMatrix->KLUmatrixCommon) ;
            }
            /* Allocate the Real Matrix */
            KLUmatrixAx = (double *) malloc (Matrix->SMPkluMatrix->KLUmatrixNZ * sizeof(double)) ;

            /* Copy the Complex Matrix into the Real Matrix */
            for (i = 0 ; i < Matrix->SMPkluMatrix->KLUmatrixNZ ; i++) {
                KLUmatrixAx [i] = Matrix->SMPkluMatrix->KLUmatrixAxComplex [2 * i] ;
            }

            /* Factor the Real Matrix */
            Matrix->SMPkluMatrix->KLUmatrixNumeric = klu_factor (Matrix->SMPkluMatrix->KLUmatrixAp, Matrix->SMPkluMatrix->KLUmatrixAi,
                                                                 KLUmatrixAx, Matrix->SMPkluMatrix->KLUmatrixSymbolic,
                                                                 Matrix->SMPkluMatrix->KLUmatrixCommon) ;

            /* Free the Real Matrix Storage */
            free (KLUmatrixAx) ;
        }

        if ((Matrix->SMPkluMatrix->KLUmatrixIsComplex ? Matrix->SMPkluMatrix->KLUmatrixNumericComplex : Matrix->SMPkluMatrix->KLUmatrixNumeric) == NULL)
        {
            if (Matrix->SMPkluMatrix->KLUmatrixCommon == NULL) {
                fprintf (stderr, "Error (Factor for CIDER): KLUnumeric object is NULL. A problem occurred\n") ;
                fprintf (stderr, "Error (Factor for CIDER): KLUcommon object is NULL. A problem occurred\n") ;
                return 1;
            }
            if (Matrix->SMPkluMatrix->KLUmatrixCommon->status == KLU_SINGULAR) {
                if (ft_ngdebug) {
                    fprintf(stderr, "Warning (Factor for CIDER): KLU Matrix is SINGULAR\n");
                    fprintf(stderr, "  Numerical Rank: %d\n", Matrix->SMPkluMatrix->KLUmatrixCommon->numerical_rank);
                    fprintf(stderr, "  Singular Node: %d\n", Matrix->SMPkluMatrix->KLUmatrixCommon->singular_col + 1);
                }
                return E_SINGULAR ;
            }
            if (Matrix->SMPkluMatrix->KLUmatrixCommon->status == KLU_EMPTY_MATRIX) {
                fprintf (stderr, "Error (Factor for CIDER): KLU Matrix is empty\n") ;
                return 0 ;
            }
            if (Matrix->SMPkluMatrix->KLUmatrixSymbolic == NULL) {
                fprintf (stderr, "Error (Factor for CIDER): KLUnumeric object is NULL. A problem occurred\n") ;
                fprintf (stderr, "Error (Factor for CIDER): KLUsymbolic object is NULL. A problem occurred\n") ;
                return 1 ;
            }
            return 1;
        } else {
            return 0 ;
        }
    } else {
        return spFactor (Matrix->SPmatrix) ;
    }
}
#endif

/*
 * SMPcaSolve()
 */
void
SMPcaSolve (SMPmatrix *Matrix, double RHS[], double iRHS[], double Spare[], double iSpare[])
{
    int ret ;
    unsigned int i ;

    NG_IGNORE (iSpare) ;
    NG_IGNORE (Spare) ;

    if (Matrix->CKTkluMODE)
    {
        for (i = 0 ; i < Matrix->SMPkluMatrix->KLUmatrixN ; i++)
        {
            Matrix->SMPkluMatrix->KLUmatrixIntermediateComplex [2 * i] = RHS [i + 1] ;
            Matrix->SMPkluMatrix->KLUmatrixIntermediateComplex [2 * i + 1] = iRHS [i + 1] ;
        }

        ret = klu_z_solve (Matrix->SMPkluMatrix->KLUmatrixSymbolic, Matrix->SMPkluMatrix->KLUmatrixNumericComplex, (int)Matrix->SMPkluMatrix->KLUmatrixN, 1,
                           Matrix->SMPkluMatrix->KLUmatrixIntermediateComplex, Matrix->SMPkluMatrix->KLUmatrixCommon) ;

        for (i = 0 ; i < Matrix->SMPkluMatrix->KLUmatrixN ; i++)
        {
            RHS [i + 1] = Matrix->SMPkluMatrix->KLUmatrixIntermediateComplex [2 * i] ;
            iRHS [i + 1] = Matrix->SMPkluMatrix->KLUmatrixIntermediateComplex [2 * i + 1] ;
        }
    } else {
        spSolveTransposed (Matrix->SPmatrix, RHS, RHS, iRHS, iRHS) ;
    }
}

/*
 * SMPcSolve()
 */

void
SMPcSolve (SMPmatrix *Matrix, double RHS[], double iRHS[], double Spare[], double iSpare[])
{
    int ret ;
    unsigned int i ;

    NG_IGNORE (iSpare) ;
    NG_IGNORE (Spare) ;

    if (Matrix->CKTkluMODE)
    {
        for (i = 0 ; i < Matrix->SMPkluMatrix->KLUmatrixN ; i++)
        {
            Matrix->SMPkluMatrix->KLUmatrixIntermediateComplex [2 * i] = RHS [i + 1] ;
            Matrix->SMPkluMatrix->KLUmatrixIntermediateComplex [2 * i + 1] = iRHS [i + 1] ;
        }

        ret = klu_z_solve (Matrix->SMPkluMatrix->KLUmatrixSymbolic, Matrix->SMPkluMatrix->KLUmatrixNumericComplex, (int)Matrix->SMPkluMatrix->KLUmatrixN, 1,
                           Matrix->SMPkluMatrix->KLUmatrixIntermediateComplex, Matrix->SMPkluMatrix->KLUmatrixCommon) ;

        for (i = 0 ; i < Matrix->SMPkluMatrix->KLUmatrixN ; i++)
        {
            RHS [i + 1] = Matrix->SMPkluMatrix->KLUmatrixIntermediateComplex [2 * i] ;
            iRHS [i + 1] = Matrix->SMPkluMatrix->KLUmatrixIntermediateComplex [2 * i + 1] ;
        }
    } else {
        spSolve (Matrix->SPmatrix, RHS, RHS, iRHS, iRHS) ;
    }
}

/*
 * SMPsolve()
 */

#if NGSPICE_OPT_KLU_PAR
extern int klu_par_refactor_is_approx (klu_numeric *Numeric) ;
#endif
#if NGSPICE_OPT_GENERAL && defined(USE_OMP)
static int klu_ir_solve_compressed (KLUmatrix *km, double *x_vec, double *r_ext) ;
#endif

void
SMPsolve (SMPmatrix *Matrix, double RHS[], double Spare[])
{
    int ret ;
    unsigned int i ;

    NG_IGNORE (Spare) ;

    if (Matrix->CKTkluMODE)
    {
        if (CircuitIsDigital() && Matrix->SMPkluMatrix->KLUmatrixN == 0) {
          // XSPICE pure digital circuits produce empty KLU matrix
          return ;
        }

#if NGSPICE_OPT_GENERAL
        {
            KLUmatrix *km = Matrix->SMPkluMatrix ;
            unsigned int n = km->KLUmatrixN ;
#if defined(KLU_JIT_X64_AVAILABLE)
            if (klu_jit_try_smp_solve_km (km, RHS))
            {
                return ;
            }
#endif
            if (km->KLUmatrixIdentityMap < 0) {
                int is_id = 1 ;
                const unsigned int *map = km->KLUmatrixNodeCollapsingNewToOld ;
                for (i = 0 ; i < n ; i++) {
                    if (map [i + 1] != i + 1) {
                        is_id = 0 ;
                        break ;
                    }
                }
                km->KLUmatrixIdentityMap = is_id ;
            }
            if (km->KLUmatrixIdentityMap == 1) {
#if defined(USE_OMP)
                ret = klu_ir_solve_compressed (km, RHS + 1, km->KLUmatrixIntermediate) ;
#else
                ret = klu_solve (km->KLUmatrixSymbolic, km->KLUmatrixNumeric, (int)n, 1,
                                 RHS + 1, km->KLUmatrixCommon) ;
#endif
                if (ret == 0) {
                    if (km->KLUmatrixCommon == NULL)
                        fprintf (stderr, "Error (Solve): KLUcommon object is NULL. A problem occurred\n") ;
                    else if (km->KLUmatrixCommon->status == KLU_SINGULAR && ft_ngdebug)
                        fprintf(stderr, "Warning (Solve): KLU Matrix is SINGULAR\n") ;
                }
                RHS [0] = 0.0 ;
                if (km->KLUmatrixNrhs > n + 1)
                    memset (RHS + n + 1, 0, (size_t)(km->KLUmatrixNrhs - (n + 1)) * sizeof (double)) ;
                return ;
            }
#if defined(KLU_JIT_X64_AVAILABLE)
            if (km->KLUmatrixNumeric != NULL &&
                klu_jit_try_smp_solve (km->KLUmatrixSymbolic, km->KLUmatrixNumeric,
                                       km->KLUmatrixCommon, km->KLUmatrixNodeCollapsingNewToOld,
                                       n, km->KLUmatrixNrhs, RHS))
            {
                return ;
            }
#endif
        }
#endif
        {
            KLUmatrix *km = Matrix->SMPkluMatrix ;
            unsigned int n = km->KLUmatrixN ;
            const unsigned int * restrict map = km->KLUmatrixNodeCollapsingNewToOld ;
            double * restrict inter = km->KLUmatrixIntermediate ;
            unsigned int nrhs_len = km->KLUmatrixNrhs ;
#ifdef USE_OMP
            int slv_t = omp_get_max_threads () ;
            int slv_cap = (n >= 100000u) ? 64 : 16 ;
            if (slv_t > slv_cap) slv_t = slv_cap ;
            slv_t = klu_topo_clamp_threads (slv_t, 1) ;
            if (n >= 8192 && slv_t > 1)
            {
                int use_guided = ngspice_topo_is_hybrid () ;
                #pragma omp parallel num_threads(slv_t)
                {
                    KLU_SMP_HEAL_AFFINITY () ;
                    if (use_guided)
                    {
                        #pragma omp for schedule(guided, 1024)
                        for (i = 0 ; i < n ; i++) {
                            unsigned int idx = map [i + 1] ;
                            if (idx != 0) inter [i] = RHS [idx] ;
                        }
                    }
                    else
                    {
                        #pragma omp for schedule(static)
                        for (i = 0 ; i < n ; i++) {
                            unsigned int idx = map [i + 1] ;
                            if (idx != 0) inter [i] = RHS [idx] ;
                        }
                    }
                }
            }
            else
            {
                for (i = 0 ; i < n ; i++) {
                    unsigned int idx = map [i + 1] ;
                    if (idx != 0) inter [i] = RHS [idx] ;
                }
            }
#else
            for (i = 0 ; i < n ; i++) {
                unsigned int idx = map [i + 1] ;
                if (idx != 0) {
                    inter [i] = RHS [idx] ;
                }
            }
#endif

#if NGSPICE_OPT_GENERAL && defined(USE_OMP)
            ret = klu_ir_solve_compressed (km, inter, NULL) ;
#else
            ret = klu_solve (km->KLUmatrixSymbolic, km->KLUmatrixNumeric, (int) n, 1,
                             inter, km->KLUmatrixCommon) ;
#endif

            if (ret == 0)
            {
                if (km->KLUmatrixCommon->status == KLU_SINGULAR) {
                    if (ft_ngdebug) {
                        fprintf(stderr, "Warning (Solve): KLU Matrix is SINGULAR\n");
                        fprintf(stderr, "  Numerical Rank: %d\n", km->KLUmatrixCommon->numerical_rank);
                        fprintf(stderr, "  Singular Node: %d\n", km->KLUmatrixCommon->singular_col + 1);
                    }
                }
                if (km->KLUmatrixCommon == NULL) {
                    fprintf (stderr, "Error (Solve): KLUcommon object is NULL. A problem occurred\n") ;
                }
                if (km->KLUmatrixCommon->status == KLU_EMPTY_MATRIX)
                {
                    fprintf (stderr, "Error (Solve): KLU Matrix is empty\n") ;
                }
                if (km->KLUmatrixNumeric == NULL) {
                    fprintf (stderr, "Error (Solve): KLUnumeric object is NULL. A problem occurred\n") ;
                }
                if (km->KLUmatrixSymbolic == NULL) {
                    fprintf (stderr, "Error (Solve): KLUsymbolic object is NULL. A problem occurred\n") ;
                }
            }

#ifdef USE_OMP
            if (n >= 8192 && slv_t > 1 && !omp_in_parallel ())
            {
                int use_guided = ngspice_topo_is_hybrid () ;
                #pragma omp parallel num_threads(slv_t)
                {
                    KLU_SMP_HEAL_AFFINITY () ;
                    if (use_guided)
                    {
                        #pragma omp for schedule(guided, 2048)
                        for (unsigned int k = 0 ; k < nrhs_len ; k++)
                            RHS [k] = 0.0 ;
                        #pragma omp for schedule(guided, 1024)
                        for (unsigned int k = 0 ; k < n ; k++) {
                            unsigned int idx = map [k + 1] ;
                            if (idx != 0) RHS [idx] = inter [k] ;
                        }
                    }
                    else
                    {
                        #pragma omp for schedule(static)
                        for (unsigned int k = 0 ; k < nrhs_len ; k++)
                            RHS [k] = 0.0 ;
                        #pragma omp for schedule(static)
                        for (unsigned int k = 0 ; k < n ; k++) {
                            unsigned int idx = map [k + 1] ;
                            if (idx != 0) RHS [idx] = inter [k] ;
                        }
                    }
                }
            }
            else
#endif
            {
                if (nrhs_len > 0) {
                    memset (RHS, 0, (size_t) nrhs_len * sizeof (double)) ;
                }
                for (i = 0 ; i < n ; i++) {
                    unsigned int idx = map [i + 1] ;
                    if (idx != 0) {
                        RHS [idx] = inter [i] ;
                    }
                }
            }
        }
    } else {
        spSolve (Matrix->SPmatrix, RHS, RHS, NULL, NULL) ;
    }
}

#if NGSPICE_OPT_GENERAL
void
SMPkluSetExpFast (SMPmatrix *Matrix, int exp_fast)
{
#if defined(KLU_JIT_X64_AVAILABLE)
    if (Matrix && Matrix->CKTkluMODE && Matrix->SMPkluMatrix)
        klu_jit_set_exp_fast (Matrix->SMPkluMatrix, exp_fast) ;
#else
    NG_IGNORE (Matrix) ;
    NG_IGNORE (exp_fast) ;
#endif
}

int
SMPkluSolveDelta (SMPmatrix *Matrix, double RHS[], const double Xold[], int exp_fast)
{
#if defined(KLU_JIT_X64_AVAILABLE)
    if (!Matrix || !Matrix->CKTkluMODE || !Matrix->SMPkluMatrix || !RHS || !Xold)
        return 0 ;
    if (CircuitIsDigital () && Matrix->SMPkluMatrix->KLUmatrixN == 0)
        return 1 ;
    return klu_jit_try_smp_solve_delta (Matrix->SMPkluMatrix, RHS, Xold, exp_fast) ;
#else
    NG_IGNORE (Matrix) ;
    NG_IGNORE (RHS) ;
    NG_IGNORE (Xold) ;
    NG_IGNORE (exp_fast) ;
    return 0 ;
#endif
}

#define KLU_CHORD_MAX_BANDS 64

typedef struct sKLUChordCache {
    KLUmatrix *owner ;
    const int *Ap_ref ;
    const int *Ai_ref ;
    unsigned int n ;
    unsigned int nz ;
    int n_bands ;
    unsigned int b_row_lo [KLU_CHORD_MAX_BANDS + 1] ;
    int b_col_base [KLU_CHORD_MAX_BANDS + 1] ;
    int *col_id ;
    int *col_ptr ;
    int *b_row ;
    int *b_ax_pos ;
    double *x_comp ;
    double *b_save ;
    int prof_enabled ;
    unsigned long long prof_calls ;
    double prof_t_res ;
    double prof_t_slv ;
    unsigned long long ir_calls ;
    unsigned long long ir_applied ;
    double ir_t_res ;
    double ir_t_slv ;
} KLUChordCache ;

static KLUChordCache **g_chord_table = NULL ;
static int g_chord_len = 0 ;
static int g_chord_cap = 0 ;

static void
klu_chord_cache_free_entry (KLUChordCache *c)
{
    if (!c) return ;
    if (c->prof_enabled && (c->prof_calls > 0 || c->ir_calls > 0))
    {
        fprintf (stderr,
            "[KLU_CHORD_PROF] n=%u nz=%u bands=%d calls=%llu | res=%.3fs slv=%.3fs | ir=%llu/%llu ir_res=%.3fs ir_slv=%.3fs\n",
            c->n, c->nz, c->n_bands, c->prof_calls,
            c->prof_t_res, c->prof_t_slv,
            c->ir_applied, c->ir_calls, c->ir_t_res, c->ir_t_slv) ;
    }
    free (c->col_id) ;
    free (c->col_ptr) ;
    free (c->b_row) ;
    free (c->b_ax_pos) ;
    free (c->x_comp) ;
    free (c->b_save) ;
    free (c) ;
}

static void
SMPkluChordDestroy (KLUmatrix *km)
{
    if (!km || g_chord_len == 0) return ;
    for (int i = 0 ; i < g_chord_len ; i++)
    {
        if (g_chord_table [i] && g_chord_table [i]->owner == km)
        {
            klu_chord_cache_free_entry (g_chord_table [i]) ;
            g_chord_table [i] = g_chord_table [--g_chord_len] ;
            return ;
        }
    }
}

static KLUChordCache *
klu_chord_cache_get (KLUmatrix *km)
{
    unsigned int n = km->KLUmatrixN ;
    unsigned int nz = km->KLUmatrixNZ ;
    const int *Ap = km->KLUmatrixAp ;
    const int *Ai = km->KLUmatrixAi ;

    for (int i = 0 ; i < g_chord_len ; i++)
    {
        KLUChordCache *c = g_chord_table [i] ;
        if (c && c->owner == km)
        {
            if (c->n == n && c->nz == nz && c->Ap_ref == Ap && c->Ai_ref == Ai)
                return c ;
            SMPkluChordDestroy (km) ;
            break ;
        }
    }

    KLUChordCache *c = (KLUChordCache *) calloc (1, sizeof (KLUChordCache)) ;
    if (!c) return NULL ;
    c->owner   = km ;
    c->Ap_ref  = Ap ;
    c->Ai_ref  = Ai ;
    c->n       = n ;
    c->nz      = nz ;
    int nbands = (n >= 100000u) ? 64 : 16 ;
    c->n_bands = nbands ;
    c->prof_enabled = (getenv ("NGSPICE_KLU_PROF") != NULL) ? 1 : 0 ;

    /* Cache-line aligned (multiples of 8 doubles) disjoint row bands */
    unsigned int base_chunk = (((n + (unsigned int) nbands - 1u) / (unsigned int) nbands) + 7u) & ~7u ;
    if (base_chunk < 8u) base_chunk = 8u ;
    c->b_row_lo [0] = 0 ;
    for (int b = 0 ; b < nbands ; b++)
    {
        unsigned int hi = c->b_row_lo [b] + base_chunk ;
        if (hi > n || b == nbands - 1) hi = n ;
        c->b_row_lo [b + 1] = hi ;
    }

    unsigned char *band_of_row = (unsigned char *) malloc ((size_t) n) ;
    if (!band_of_row)
    {
        klu_chord_cache_free_entry (c) ;
        return NULL ;
    }
    for (int b = 0 ; b < nbands ; b++)
    {
        for (unsigned int r = c->b_row_lo [b] ; r < c->b_row_lo [b + 1] ; r++)
            band_of_row [r] = (unsigned char) b ;
    }

    /* Pass 1: count nonzeros and active columns per band */
    int b_nnz [KLU_CHORD_MAX_BANDS] = {0} ;
    int b_ncols [KLU_CHORD_MAX_BANDS] = {0} ;
    for (unsigned int col = 0 ; col < n ; col++)
    {
        uint64_t seen_mask = 0 ;
        int pend = Ap [col + 1] ;
        for (int p = Ap [col] ; p < pend ; p++)
        {
            int b = band_of_row [Ai [p]] ;
            b_nnz [b]++ ;
            seen_mask |= (1ULL << b) ;
        }
        while (seen_mask)
        {
            int b = __builtin_ctzll (seen_mask) ;
            b_ncols [b]++ ;
            seen_mask &= seen_mask - 1ULL ;
        }
    }

    c->b_col_base [0] = 0 ;
    int b_nz_off [KLU_CHORD_MAX_BANDS + 1] ;
    b_nz_off [0] = 0 ;
    for (int b = 0 ; b < nbands ; b++)
    {
        c->b_col_base [b + 1] = c->b_col_base [b] + b_ncols [b] ;
        b_nz_off [b + 1]      = b_nz_off [b] + b_nnz [b] ;
    }
    int total_bcols = c->b_col_base [nbands] ;

    c->col_id   = (int *) malloc ((size_t) (total_bcols > 0 ? total_bcols : 1) * sizeof (int)) ;
    c->col_ptr  = (int *) malloc ((size_t) (total_bcols + 1) * sizeof (int)) ;
    c->b_row    = (int *) malloc ((size_t) (nz > 0 ? nz : 1) * sizeof (int)) ;
    c->b_ax_pos = (int *) malloc ((size_t) (nz > 0 ? nz : 1) * sizeof (int)) ;
    c->x_comp   = (double *) malloc ((size_t) n * sizeof (double)) ;
    c->b_save   = (double *) malloc ((size_t) n * sizeof (double)) ;
    if (!c->col_id || !c->col_ptr || !c->b_row || !c->b_ax_pos || !c->x_comp || !c->b_save)
    {
        free (band_of_row) ;
        klu_chord_cache_free_entry (c) ;
        return NULL ;
    }

    /* Pass 2: populate monotonic column-major slices per row band */
    int cur_col_slot [KLU_CHORD_MAX_BANDS] ;
    int cur_nz_slot [KLU_CHORD_MAX_BANDS] ;
    int last_col_in_band [KLU_CHORD_MAX_BANDS] ;
    for (int b = 0 ; b < nbands ; b++)
    {
        cur_col_slot [b]     = c->b_col_base [b] ;
        cur_nz_slot [b]      = b_nz_off [b] ;
        last_col_in_band [b] = -1 ;
    }

    for (unsigned int col = 0 ; col < n ; col++)
    {
        int pend = Ap [col + 1] ;
        for (int p = Ap [col] ; p < pend ; p++)
        {
            int row = Ai [p] ;
            int b = band_of_row [row] ;
            if (last_col_in_band [b] != (int) col)
            {
                int cs = cur_col_slot [b]++ ;
                c->col_id [cs]  = (int) col ;
                c->col_ptr [cs] = cur_nz_slot [b] ;
                last_col_in_band [b] = (int) col ;
            }
            int ns = cur_nz_slot [b]++ ;
            c->b_row [ns]    = row ;
            c->b_ax_pos [ns] = p ;
        }
    }
    c->col_ptr [total_bcols] = (int) nz ;
    for (int b = 0 ; b < nbands ; b++)
    {
        int end_cs = c->b_col_base [b + 1] ;
        if (end_cs <= total_bcols)
            c->col_ptr [end_cs] = b_nz_off [b + 1] ;
    }
    free (band_of_row) ;

    if (g_chord_len == g_chord_cap)
    {
        int ncap = (g_chord_cap == 0) ? 8 : g_chord_cap * 2 ;
        KLUChordCache **ntab = (KLUChordCache **) realloc (g_chord_table,
            (size_t) ncap * sizeof (KLUChordCache *)) ;
        if (!ntab)
        {
            klu_chord_cache_free_entry (c) ;
            return NULL ;
        }
        g_chord_table = ntab ;
        g_chord_cap   = ncap ;
    }
    g_chord_table [g_chord_len++] = c ;
    return c ;
}

#if defined(USE_OMP)
static int
klu_dd_fallback_ensure_numeric (KLUmatrix *km)
{
    if (!km || !km->KLUmatrixSymbolic)
        return 0 ;
    if (km->KLUmatrixNumeric != NULL) {
        int ok = klu_refactor (km->KLUmatrixAp, km->KLUmatrixAi, km->KLUmatrixAx,
                               km->KLUmatrixSymbolic, km->KLUmatrixNumeric, km->KLUmatrixCommon) ;
        if (ok && km->KLUmatrixCommon->status == KLU_OK)
            return 1 ;
        klu_free_numeric (&(km->KLUmatrixNumeric), km->KLUmatrixCommon) ;
    }
    km->KLUmatrixNumeric = klu_factor (km->KLUmatrixAp, km->KLUmatrixAi, km->KLUmatrixAx,
                                       km->KLUmatrixSymbolic, km->KLUmatrixCommon) ;
    return (km->KLUmatrixNumeric != NULL) ? 1 : 0 ;
}

static int
klu_ir_solve_compressed (KLUmatrix *km, double *x_vec, double *r_ext)
{
    unsigned int n = km->KLUmatrixN ;
    static int ir_env_checked = 0 ;
    static int ir_disabled = 0 ;
    if (!ir_env_checked)
    {
        ir_disabled = (getenv ("NGSPICE_NO_KLU_IR") != NULL) ? 1 : 0 ;
        ir_env_checked = 1 ;
    }

    /* Coarse-Grained N-Way Schur-Complement Domain Decomposition solve */
    if (!km->KLUmatrixIsComplex && klu_dd_is_active (km)) {
        if (klu_dd_solve (km, (int) n, x_vec))
            return 1 ;
        if (!klu_dd_fallback_ensure_numeric (km))
            return 0 ;
    }

    /* KLU-C3: Run 1-step IR whenever approximate incremental refactor was used (e.g. N >= 32,768)! */
#if NGSPICE_OPT_KLU_PAR
    if (ir_disabled || km->KLUmatrixIsComplex || omp_in_parallel () ||
        !klu_par_refactor_is_approx (km->KLUmatrixNumeric))
#else
    (void) ir_disabled ;
    if (1)
#endif
    {
        return klu_solve (km->KLUmatrixSymbolic, km->KLUmatrixNumeric, (int) n, 1,
                          x_vec, km->KLUmatrixCommon) ;
    }

    KLUChordCache *cc = klu_chord_cache_get (km) ;
    if (cc == NULL || cc->b_save == NULL)
    {
        return klu_solve (km->KLUmatrixSymbolic, km->KLUmatrixNumeric, (int) n, 1,
                          x_vec, km->KLUmatrixCommon) ;
    }

    int ir_t = omp_get_max_threads () ;
    int ir_cap = (ir_t > 64 && cc->n_bands >= 64) ? 64 : 32 ;
    if (ir_t > ir_cap) ir_t = ir_cap ;
    ir_t = klu_topo_clamp_threads (ir_t, (n <= 8192u) ? 1 : 0) ;
    if (ir_t < 1) ir_t = 1 ;

    double * restrict b_sv = cc->b_save ;
    double * restrict r_buf = (r_ext != NULL) ? r_ext : cc->x_comp ;
    memcpy (b_sv, x_vec, (size_t) n * sizeof (double)) ;

    int ret = klu_solve (km->KLUmatrixSymbolic, km->KLUmatrixNumeric, (int) n, 1,
                         x_vec, km->KLUmatrixCommon) ;
    if (ret == 0)
        return 0 ;

    double t_ir0 = cc->prof_enabled ? omp_get_wtime () : 0.0 ;
    const double * restrict Ax = km->KLUmatrixAx ;
    const int * restrict col_id   = cc->col_id ;
    const int * restrict col_ptr  = cc->col_ptr ;
    const int * restrict b_row    = cc->b_row ;
    const int * restrict b_ax_pos = cc->b_ax_pos ;
    int nbands = cc->n_bands ;

    #pragma omp parallel num_threads(ir_t)
    {
    KLU_SMP_HEAL_AFFINITY () ;
    #pragma omp for schedule(dynamic, 1)
    for (int b = 0 ; b < nbands ; b++)
    {
        unsigned int r_lo = cc->b_row_lo [b] ;
        unsigned int r_hi = cc->b_row_lo [b + 1] ;
        if (r_lo >= r_hi) continue ;
        memcpy (r_buf + r_lo, b_sv + r_lo, (size_t) (r_hi - r_lo) * sizeof (double)) ;
        int cs_start = cc->b_col_base [b] ;
        int cs_end   = cc->b_col_base [b + 1] ;
        for (int cs = cs_start ; cs < cs_end ; cs++)
        {
            double xj = x_vec [col_id [cs]] ;
            if (xj == 0.0) continue ;
            int q = col_ptr [cs], qend = col_ptr [cs + 1] ;
            for ( ; q + 3 < qend ; q += 4)
            {
                int i0 = b_row [q],     i1 = b_row [q + 1] ;
                int i2 = b_row [q + 2], i3 = b_row [q + 3] ;
                double r0 = r_buf [i0] - Ax [b_ax_pos [q]]     * xj ;
                double r1 = r_buf [i1] - Ax [b_ax_pos [q + 1]] * xj ;
                double r2 = r_buf [i2] - Ax [b_ax_pos [q + 2]] * xj ;
                double r3 = r_buf [i3] - Ax [b_ax_pos [q + 3]] * xj ;
                r_buf [i0] = r0 ; r_buf [i1] = r1 ;
                r_buf [i2] = r2 ; r_buf [i3] = r3 ;
            }
            for ( ; q < qend ; q++)
            {
                r_buf [b_row [q]] -= Ax [b_ax_pos [q]] * xj ;
            }
        }
    }
    }

    double t_ir1 = cc->prof_enabled ? omp_get_wtime () : 0.0 ;
    int ret2 = klu_solve (km->KLUmatrixSymbolic, km->KLUmatrixNumeric, (int) n, 1,
                          r_buf, km->KLUmatrixCommon) ;
    if (ret2 != 0)
    {
        double max_x0 = 0.0, max_dx = 0.0 ;
        int bad_ir = 0 ;
        int use_guided = ngspice_topo_is_hybrid () ;
        #pragma omp parallel num_threads(ir_t) reduction(max:max_x0, max_dx) reduction(|:bad_ir)
        {
            KLU_SMP_HEAL_AFFINITY () ;
            if (use_guided)
            {
                #pragma omp for schedule(guided, 2048)
                for (unsigned int k = 0 ; k < n ; k++)
                {
                    double ax0 = fabs (x_vec [k]) ;
                    double adx = fabs (r_buf [k]) ;
                    if (!(adx < 1.0e50)) bad_ir = 1 ;
                    else { if (ax0 > max_x0) max_x0 = ax0 ; if (adx > max_dx) max_dx = adx ; }
                }
            }
            else
            {
                #pragma omp for schedule(static)
                for (unsigned int k = 0 ; k < n ; k++)
                {
                    double ax0 = fabs (x_vec [k]) ;
                    double adx = fabs (r_buf [k]) ;
                    if (!(adx < 1.0e50)) bad_ir = 1 ;
                    else { if (ax0 > max_x0) max_x0 = ax0 ; if (adx > max_dx) max_dx = adx ; }
                }
            }
        }
        if (!bad_ir && max_dx <= 0.5 * max_x0 + 1.0e-12)
        {
            #pragma omp parallel num_threads(ir_t)
            {
                KLU_SMP_HEAL_AFFINITY () ;
                if (use_guided)
                {
                    #pragma omp for schedule(guided, 2048)
                    for (unsigned int k = 0 ; k < n ; k++)
                        x_vec [k] += r_buf [k] ;
                }
                else
                {
                    #pragma omp for schedule(static)
                    for (unsigned int k = 0 ; k < n ; k++)
                        x_vec [k] += r_buf [k] ;
                }
            }
            if (cc->prof_enabled) cc->ir_applied++ ;
        }
    }
    if (cc->prof_enabled)
    {
        double t_ir2 = omp_get_wtime () ;
        cc->ir_calls++ ;
        cc->ir_t_res += (t_ir1 - t_ir0) ;
        cc->ir_t_slv += (t_ir2 - t_ir1) ;
    }
    return ret ;
}
#endif

/*
 * Shamanskii / Modified Chord Newton step for KLU:
 * Computes exact nonlinear residual r = RHS - (A + Gmin*I) * Xold into
 * KLUmatrixIntermediate, solves L_old U_old dx = r reusing the existing
 * KLUmatrixNumeric factors, and returns max_j |dx[j]| in *dx_norm_out.
 * Leaves RHS and KLUmatrixAx untouched so the caller can seamlessly fall
 * back to SMPluFac + SMPsolve if contraction is insufficient.
 */
int
SMPkluChordSolve (SMPmatrix *Matrix, const double RHS[], const double Xold[],
                  double Gmin, double *dx_norm_out)
{
    KLUmatrix *km ;
    unsigned int n, j ;
    const unsigned int * restrict map ;
    const int * restrict Ap ;
    const int * restrict Ai ;
    const double * restrict Ax ;
    double * restrict r ;
    int ret ;

    if (!Matrix->CKTkluMODE)
        return 0 ;
    km = Matrix->SMPkluMatrix ;
    if (!km || km->KLUmatrixN == 0 || !km->KLUmatrixSymbolic ||
        (!km->KLUmatrixNumeric
#if defined(USE_OMP)
         && !klu_dd_is_active (km)
#endif
        ))
        return 0 ;

    n   = km->KLUmatrixN ;
    map = km->KLUmatrixNodeCollapsingNewToOld ;
    Ap  = km->KLUmatrixAp ;
    Ai  = km->KLUmatrixAi ;
    Ax  = km->KLUmatrixAx ;
    r   = km->KLUmatrixIntermediate ;

#ifdef USE_OMP
    int max_t = omp_get_max_threads () ;
    if (n >= 8192 && max_t > 1 && !omp_in_parallel ())
    {
        KLUChordCache *cc = klu_chord_cache_get (km) ;
        if (cc != NULL)
        {
            int chord_t = max_t ;
            if (km->KLUmatrixNZ < 3000000u && n < 100000u)
            {
                if (chord_t > 8) chord_t = 8 ;
            }
            else if (n < 100000u)
            {
                if (chord_t > 16) chord_t = 16 ;
            }
            else
            {
                int chord_cap = (max_t > 64 && cc->n_bands >= 64) ? 64 : 32 ;
                if (chord_t > chord_cap) chord_t = chord_cap ;
            }
            chord_t = klu_topo_clamp_threads (chord_t, (n <= 8192u) ? 1 : 0) ;

            if (km->KLUmatrixIdentityMap < 0)
            {
                int is_id = 1 ;
                for (unsigned int k = 0 ; k < n ; k++)
                {
                    if (map [k + 1] != k + 1) { is_id = 0 ; break ; }
                }
                km->KLUmatrixIdentityMap = is_id ;
            }

            double * restrict xc = cc->x_comp ;
            const int * restrict col_id   = cc->col_id ;
            const int * restrict col_ptr  = cc->col_ptr ;
            const int * restrict b_row    = cc->b_row ;
            const int * restrict b_ax_pos = cc->b_ax_pos ;
            int is_id = (km->KLUmatrixIdentityMap == 1) ;
            int nbands = cc->n_bands ;
            double t_c0 = cc->prof_enabled ? omp_get_wtime () : 0.0 ;

            int use_guided_ch = ngspice_topo_is_hybrid () ;
            #pragma omp parallel num_threads(chord_t)
            {
                KLU_SMP_HEAL_AFFINITY () ;
                if (is_id)
                {
                    if (use_guided_ch)
                    {
                        #pragma omp for schedule(guided, 2048)
                        for (unsigned int k = 0 ; k < n ; k++)
                            xc [k] = Xold [k + 1] ;
                    }
                    else
                    {
                        #pragma omp for schedule(static)
                        for (unsigned int k = 0 ; k < n ; k++)
                            xc [k] = Xold [k + 1] ;
                    }
                }
                else
                {
                    if (use_guided_ch)
                    {
                        #pragma omp for schedule(guided, 2048)
                        for (unsigned int k = 0 ; k < n ; k++)
                        {
                            unsigned int idx = map [k + 1] ;
                            xc [k] = idx ? Xold [idx] : 0.0 ;
                        }
                    }
                    else
                    {
                        #pragma omp for schedule(static)
                        for (unsigned int k = 0 ; k < n ; k++)
                        {
                            unsigned int idx = map [k + 1] ;
                            xc [k] = idx ? Xold [idx] : 0.0 ;
                        }
                    }
                }

                /* L2-resident row-band streaming CSC residual (100% IEEE-754 bit-exact) */
                #pragma omp for schedule(dynamic, 1)
                for (int b = 0 ; b < nbands ; b++)
                {
                    unsigned int r_lo = cc->b_row_lo [b] ;
                    unsigned int r_hi = cc->b_row_lo [b + 1] ;
                    if (r_lo >= r_hi) continue ;

                    if (is_id)
                    {
                        for (unsigned int row = r_lo ; row < r_hi ; row++)
                            r [row] = RHS [row + 1] ;
                    }
                    else
                    {
                        for (unsigned int row = r_lo ; row < r_hi ; row++)
                        {
                            unsigned int idx = map [row + 1] ;
                            r [row] = idx ? RHS [idx] : 0.0 ;
                        }
                    }

                    int cs_start = cc->b_col_base [b] ;
                    int cs_end   = cc->b_col_base [b + 1] ;
                    unsigned int g_row = r_lo ;

                    for (int cs = cs_start ; cs < cs_end ; cs++)
                    {
                        int col = col_id [cs] ;
                        if (Gmin != 0.0)
                        {
                            while (g_row < r_hi && (int) g_row <= col)
                            {
                                double xg = xc [g_row] ;
                                if (xg != 0.0) r [g_row] -= Gmin * xg ;
                                g_row++ ;
                            }
                        }
                        double xj = xc [col] ;
                        if (xj == 0.0) continue ;
                        int q = col_ptr [cs] ;
                        int qend = col_ptr [cs + 1] ;
                        for ( ; q + 3 < qend ; q += 4)
                        {
                            int i0 = b_row [q],     i1 = b_row [q + 1] ;
                            int i2 = b_row [q + 2], i3 = b_row [q + 3] ;
                            double r0 = r [i0] - Ax [b_ax_pos [q]]     * xj ;
                            double r1 = r [i1] - Ax [b_ax_pos [q + 1]] * xj ;
                            double r2 = r [i2] - Ax [b_ax_pos [q + 2]] * xj ;
                            double r3 = r [i3] - Ax [b_ax_pos [q + 3]] * xj ;
                            r [i0] = r0 ; r [i1] = r1 ; r [i2] = r2 ; r [i3] = r3 ;
                        }
                        for ( ; q < qend ; q++)
                        {
                            r [b_row [q]] -= Ax [b_ax_pos [q]] * xj ;
                        }
                    }
                    if (Gmin != 0.0)
                    {
                        while (g_row < r_hi)
                        {
                            double xg = xc [g_row] ;
                            if (xg != 0.0) r [g_row] -= Gmin * xg ;
                            g_row++ ;
                        }
                    }
                }
            }

            double t_c1 = cc->prof_enabled ? omp_get_wtime () : 0.0 ;
#if defined(USE_OMP)
            if (klu_dd_solve (km, (int) n, r))
                ret = 1 ;
            else
#endif
#if defined(KLU_JIT_X64_AVAILABLE)
            if (!(ret = klu_jit_try_chord_solve (km->KLUmatrixSymbolic, km->KLUmatrixNumeric, (int) n,
                                                 r, km->KLUmatrixCommon)))
#endif
                ret = klu_solve (km->KLUmatrixSymbolic, km->KLUmatrixNumeric, (int) n, 1,
                                 r, km->KLUmatrixCommon) ;
            if (ret == 0)
                return 0 ;

            double max_dx = 0.0 ;
            int bad_val = 0 ;
            #pragma omp parallel num_threads(chord_t) reduction(max:max_dx) reduction(|:bad_val)
            {
                KLU_SMP_HEAL_AFFINITY () ;
                if (use_guided_ch)
                {
                    #pragma omp for schedule(guided, 2048)
                    for (unsigned int k = 0 ; k < n ; k++)
                    {
                        double a = fabs (r [k]) ;
                        if (!(a < 1.0e100)) bad_val = 1 ;
                        else if (a > max_dx) max_dx = a ;
                    }
                }
                else
                {
                    #pragma omp for schedule(static)
                    for (unsigned int k = 0 ; k < n ; k++)
                    {
                        double a = fabs (r [k]) ;
                        if (!(a < 1.0e100)) bad_val = 1 ;
                        else if (a > max_dx) max_dx = a ;
                    }
                }
            }
            if (cc->prof_enabled)
            {
                double t_c2 = omp_get_wtime () ;
                cc->prof_calls++ ;
                cc->prof_t_res += (t_c1 - t_c0) ;
                cc->prof_t_slv += (t_c2 - t_c1) ;
            }
            if (bad_val)
                return 0 ;
            *dx_norm_out = max_dx ;
            return 1 ;
        }
    }
#endif

    if (km->KLUmatrixIdentityMap < 0)
    {
        int is_id = 1 ;
        for (unsigned int k = 0 ; k < n ; k++)
        {
            if (map [k + 1] != k + 1) { is_id = 0 ; break ; }
        }
        km->KLUmatrixIdentityMap = is_id ;
    }

    if (km->KLUmatrixIdentityMap == 1)
    {
        memcpy (r, RHS + 1, (size_t) n * sizeof (double)) ;
        if (Gmin == 0.0)
        {
            for (j = 0 ; j < n ; j++) {
                double xj = Xold [j + 1] ;
                if (xj == 0.0)
                    continue ;
                int p = Ap [j] ;
                int pend = Ap [j + 1] ;
                for ( ; p + 3 < pend ; p += 4) {
                    int i0 = Ai [p], i1 = Ai [p + 1], i2 = Ai [p + 2], i3 = Ai [p + 3] ;
                    double r0 = r [i0] - Ax [p]     * xj ;
                    double r1 = r [i1] - Ax [p + 1] * xj ;
                    double r2 = r [i2] - Ax [p + 2] * xj ;
                    double r3 = r [i3] - Ax [p + 3] * xj ;
                    r [i0] = r0 ; r [i1] = r1 ; r [i2] = r2 ; r [i3] = r3 ;
                }
                for ( ; p < pend ; p++)
                    r [Ai [p]] -= Ax [p] * xj ;
            }
        }
        else
        {
            for (j = 0 ; j < n ; j++) {
                double xj = Xold [j + 1] ;
                if (xj == 0.0)
                    continue ;
                r [j] -= Gmin * xj ;
                int p = Ap [j] ;
                int pend = Ap [j + 1] ;
                for ( ; p + 3 < pend ; p += 4) {
                    int i0 = Ai [p], i1 = Ai [p + 1], i2 = Ai [p + 2], i3 = Ai [p + 3] ;
                    double r0 = r [i0] - Ax [p]     * xj ;
                    double r1 = r [i1] - Ax [p + 1] * xj ;
                    double r2 = r [i2] - Ax [p + 2] * xj ;
                    double r3 = r [i3] - Ax [p + 3] * xj ;
                    r [i0] = r0 ; r [i1] = r1 ; r [i2] = r2 ; r [i3] = r3 ;
                }
                for ( ; p < pend ; p++)
                    r [Ai [p]] -= Ax [p] * xj ;
            }
        }
    }
    else
    {
        for (j = 0 ; j < n ; j++) {
            unsigned int idx = map [j + 1] ;
            r [j] = idx ? RHS [idx] : 0.0 ;
        }

        for (j = 0 ; j < n ; j++) {
            unsigned int idx = map [j + 1] ;
            double xj = idx ? Xold [idx] : 0.0 ;
            if (xj == 0.0)
                continue ;
            if (Gmin != 0.0)
                r [j] -= Gmin * xj ;
            int p = Ap [j] ;
            int pend = Ap [j + 1] ;
            for ( ; p + 3 < pend ; p += 4) {
                int i0 = Ai [p], i1 = Ai [p + 1], i2 = Ai [p + 2], i3 = Ai [p + 3] ;
                double r0 = r [i0], r1 = r [i1], r2 = r [i2], r3 = r [i3] ;
                r0 -= Ax [p]     * xj ;
                r1 -= Ax [p + 1] * xj ;
                r2 -= Ax [p + 2] * xj ;
                r3 -= Ax [p + 3] * xj ;
                r [i0] = r0 ; r [i1] = r1 ; r [i2] = r2 ; r [i3] = r3 ;
            }
            for ( ; p < pend ; p++)
                r [Ai [p]] -= Ax [p] * xj ;
        }
    }

#if defined(USE_OMP)
    if (klu_dd_is_active (km)) {
        if (klu_dd_solve (km, (int) n, r))
            ret = 1 ;
        else if (!klu_dd_fallback_ensure_numeric (km))
            return 0 ;
        else
            ret = klu_solve (km->KLUmatrixSymbolic, km->KLUmatrixNumeric, (int) n, 1,
                             r, km->KLUmatrixCommon) ;
    }
    else
#endif
#if defined(KLU_JIT_X64_AVAILABLE)
    if (!(ret = klu_jit_try_chord_solve (km->KLUmatrixSymbolic, km->KLUmatrixNumeric, (int) n,
                                         r, km->KLUmatrixCommon)))
#endif
        ret = klu_solve (km->KLUmatrixSymbolic, km->KLUmatrixNumeric, (int) n, 1,
                         r, km->KLUmatrixCommon) ;
    if (ret == 0)
        return 0 ;

    {
        const uint64_t * restrict ru = (const uint64_t *) r ;
        uint64_t max_u = 0ULL ;
        for (j = 0 ; j < n ; j++) {
            uint64_t au = ru [j] & 0x7FFFFFFFFFFFFFFFULL ;
            if (au > max_u)
                max_u = au ;
        }
        /* IEEE-754 double: 1.0e100 == 0x54B249AD2594C37DULL; NaN/Inf/>=1e100 all satisfy max_u >= 1e100_bits! */
        if (max_u >= 0x54B249AD2594C37DULL)
            return 0 ;
        union { uint64_t u ; double d ; } cvt ;
        cvt.u = max_u ;
        *dx_norm_out = cvt.d ;
    }
    return 1 ;
}

/*
 * Direct Delta-Form Modified-Newton (Chord) solve:
 * Given MinusF[1..n] = -F(Xold) directly assembled by CKTloadRhsOnly (with zero
 * KLUmatrixAx assembly and zero full-matrix Ax*Xold SpMV!), solves:
 *     L_frozen * U_frozen * dx = -F(Xold)
 * into km->KLUmatrixIntermediate and outputs max_j |dx[j]| in *dx_norm_out.
 * Caller invokes SMPkluChordCommit(Matrix, RHS, Xold) if contraction is accepted.
 */
int
SMPkluDeltaSolve (SMPmatrix *Matrix, const double MinusF[], double *dx_norm_out)
{
    KLUmatrix *km ;
    unsigned int n, j ;
    const unsigned int * restrict map ;
    double * restrict r ;
    int ret ;

    if (!Matrix->CKTkluMODE)
        return 0 ;
    km = Matrix->SMPkluMatrix ;
    if (!km || km->KLUmatrixN == 0 || !km->KLUmatrixSymbolic ||
        (!km->KLUmatrixNumeric
#if defined(USE_OMP)
         && !klu_dd_is_active (km)
#endif
        ))
        return 0 ;

    n   = km->KLUmatrixN ;
    map = km->KLUmatrixNodeCollapsingNewToOld ;
    r   = km->KLUmatrixIntermediate ;

    if (km->KLUmatrixIdentityMap < 0)
    {
        int is_id = 1 ;
        for (unsigned int k = 0 ; k < n ; k++)
        {
            if (map [k + 1] != k + 1) { is_id = 0 ; break ; }
        }
        km->KLUmatrixIdentityMap = is_id ;
    }

    if (km->KLUmatrixIdentityMap == 1)
    {
        memcpy (r, MinusF + 1, (size_t) n * sizeof (double)) ;
    }
    else
    {
        for (j = 0 ; j < n ; j++) {
            unsigned int idx = map [j + 1] ;
            r [j] = idx ? MinusF [idx] : 0.0 ;
        }
    }

#if defined(USE_OMP)
    if (klu_dd_is_active (km)) {
        if (klu_dd_solve (km, (int) n, r))
            ret = 1 ;
        else if (!klu_dd_fallback_ensure_numeric (km))
            return 0 ;
        else
            ret = klu_solve (km->KLUmatrixSymbolic, km->KLUmatrixNumeric, (int) n, 1,
                             r, km->KLUmatrixCommon) ;
    }
    else
#endif
#if defined(KLU_JIT_X64_AVAILABLE)
    if (!(ret = klu_jit_try_chord_solve (km->KLUmatrixSymbolic, km->KLUmatrixNumeric, (int) n,
                                         r, km->KLUmatrixCommon)))
#endif
        ret = klu_solve (km->KLUmatrixSymbolic, km->KLUmatrixNumeric, (int) n, 1,
                         r, km->KLUmatrixCommon) ;
    if (ret == 0)
        return 0 ;

    {
        const uint64_t * restrict ru = (const uint64_t *) r ;
        uint64_t max_u = 0ULL ;
        for (j = 0 ; j < n ; j++) {
            uint64_t au = ru [j] & 0x7FFFFFFFFFFFFFFFULL ;
            if (au > max_u)
                max_u = au ;
        }
        if (max_u >= 0x54B249AD2594C37DULL)
            return 0 ;
        union { uint64_t u ; double d ; } cvt ;
        cvt.u = max_u ;
        *dx_norm_out = cvt.d ;
    }
    return 1 ;
}

void
SMPkluChordCommit (SMPmatrix *Matrix, double RHS[], const double Xold[])
{
    KLUmatrix *km = Matrix->SMPkluMatrix ;
#if NGSPICE_OPT_LATENCY_PERIODIC && NGSPICE_OPT_GENERAL
    klu_per_lu_full_note_chord_commit (km) ;
#endif
    unsigned int n = km->KLUmatrixN ;
    const unsigned int * restrict map = km->KLUmatrixNodeCollapsingNewToOld ;
    const double * restrict dx = km->KLUmatrixIntermediate ;
    unsigned int j ;

#ifdef USE_OMP
    int max_t = omp_get_max_threads () ;
    if (n >= 8192 && max_t > 1 && !omp_in_parallel ())
    {
        int commit_cap = (n >= 100000u) ? 64 : 16 ;
        int commit_t = (max_t > commit_cap) ? commit_cap : max_t ;
        commit_t = klu_topo_clamp_threads (commit_t, (n <= 8192u) ? 1 : 0) ;
        int use_guided_cm = ngspice_topo_is_hybrid () ;
        if (km->KLUmatrixIdentityMap == 1)
        {
            RHS [0] = 0.0 ;
            #pragma omp parallel num_threads(commit_t)
            {
                KLU_SMP_HEAL_AFFINITY () ;
                if (use_guided_cm)
                {
                    #pragma omp for schedule(guided, 2048)
                    for (j = 0 ; j < n ; j++)
                        RHS [j + 1] = Xold [j + 1] + dx [j] ;
                }
                else
                {
                    #pragma omp for schedule(static)
                    for (j = 0 ; j < n ; j++)
                        RHS [j + 1] = Xold [j + 1] + dx [j] ;
                }
            }
            if (km->KLUmatrixNrhs > n + 1)
                memset (RHS + n + 1, 0, (size_t) (km->KLUmatrixNrhs - (n + 1)) * sizeof (double)) ;
            return ;
        }
        else
        {
            unsigned int nrhs_len = km->KLUmatrixNrhs ;
            #pragma omp parallel num_threads(commit_t)
            {
                KLU_SMP_HEAL_AFFINITY () ;
                if (use_guided_cm)
                {
                    #pragma omp for schedule(guided, 2048)
                    for (unsigned int k = 0 ; k < nrhs_len ; k++)
                        RHS [k] = 0.0 ;
                    #pragma omp for schedule(guided, 1024)
                    for (unsigned int k = 0 ; k < n ; k++)
                    {
                        unsigned int idx = map [k + 1] ;
                        if (idx != 0) RHS [idx] = Xold [idx] + dx [k] ;
                    }
                }
                else
                {
                    #pragma omp for schedule(static)
                    for (unsigned int k = 0 ; k < nrhs_len ; k++)
                        RHS [k] = 0.0 ;
                    #pragma omp for schedule(static)
                    for (unsigned int k = 0 ; k < n ; k++)
                    {
                        unsigned int idx = map [k + 1] ;
                        if (idx != 0) RHS [idx] = Xold [idx] + dx [k] ;
                    }
                }
            }
            return ;
        }
    }
#endif

    if (km->KLUmatrixIdentityMap == 1)
    {
        RHS [0] = 0.0 ;
        for (j = 0 ; j < n ; j++)
            RHS [j + 1] = Xold [j + 1] + dx [j] ;
        if (km->KLUmatrixNrhs > n + 1)
            memset (RHS + n + 1, 0, (size_t) (km->KLUmatrixNrhs - (n + 1)) * sizeof (double)) ;
        return ;
    }

    if (km->KLUmatrixNrhs > 0)
        memset (RHS, 0, (size_t) km->KLUmatrixNrhs * sizeof (double)) ;
    for (j = 0 ; j < n ; j++) {
        unsigned int idx = map [j + 1] ;
        if (idx != 0)
            RHS [idx] = Xold [idx] + dx [j] ;
    }
}

/* ==========================================================================
 * Prototype 3: Compound-Fast Active-Submatrix KLU Engine (NGSPICE_MR_COMPFAST)
 *
 * Solves A_FF * x_F = b_F - A_FS * x_S on the small active partition F during
 * multirate micro-steps while caching up to 16 active-set symbolic/numeric
 * factorizations (LRU) and supporting submatrix Shamanskii Chord Newton.
 * ========================================================================== */

#define KLU_SUB_CACHE_SIZE 128
#define KLU_SUB_MAX_RAILS  8
#if NGSPICE_OPT_LATENCY_PERIODIC
#define KLU_PER_LU_MAX_BUCKETS 32

typedef struct sKLUperLuSlot {
    klu_numeric *Numeric ;
    double       lu_ag0 ;
    double       lu_gmin ;
    int          valid ;
} KLUperLuSlot ;
#endif

typedef struct sKLUsubEntry {
    unsigned long long hash ;
    unsigned long long last_tick ;
    int valid ;
    int numeric_valid ;
    int is_periodic ;
    int nF ;
    int sub_nz ;
    int bnd_nz ;
    int n_wake ;
    int *SubToRhs ;      /* [nF] 1-based RHS equation indices */
    unsigned char *InSub ; /* [in_sub_len] 1 iff 1-based RHS node is in this submatrix */
    int in_sub_len ;
    int *SubAp ;         /* [nF + 1] CSC column pointers */
    int *SubAi ;         /* [sub_nz] CSC row indices */
    int *SubAxMap ;      /* [sub_nz] index into full KLUmatrixAx */
    int *SubDiag ;       /* [nF] index into SubAx for diagonal, or -1 */
    double *SubAx ;      /* [sub_nz + 1] gathered numerical values */
    double *SubRhs ;     /* [nF] RHS / solution scratch */
    double *SubBaseAx ;  /* [sub_nz + 1] cached linear+latent base for current (ag0, latOps) */
    double *BndBaseAx ;  /* [bnd_nz + 1] cached linear+latent base for current (ag0, latOps) */
    double *RailBaseAx ; /* [rail_total + 1] cached linear+latent base for current (ag0, latOps) */
    double  base_ag0 ;
    int     base_lat_ops ;
    int     base_lat_cnt ;
    int     base_flags ;
    int     base_valid ;
    int *BndRow ;        /* [bnd_nz] submatrix row index 0..nF-1 */
    int *BndColRhs ;     /* [bnd_nz] slow 1-based RHS index */
    int *BndAxMap ;      /* [bnd_nz] index into full KLUmatrixAx */
    int *WakeRhs ;       /* [n_wake] fast 1-based RHS nodes adjacent to non-rail slow nodes */
    double *WakeScale ;  /* [n_wake] optional sensitivity weight max|A_{S,F}/A_{S,S}| (NULL => 1.0) */
    /* Grounded DC rail full-row maps (excluding rail branch col) for exact i(Vvdd) */
    int n_rails ;
    int rail_node [KLU_SUB_MAX_RAILS] ;
    int rail_br_col [KLU_SUB_MAX_RAILS] ;
    int rail_f_ptr [KLU_SUB_MAX_RAILS + 1] ;
    int *RailFAxMap ;
    int *RailFColRhs ;
    double rail_saved_rhs [KLU_SUB_MAX_RAILS] ;
    int    rail_delta_valid ;
    double lu_ag0 ;
    double lu_gmin ;
    klu_common Common ;
    klu_symbolic *Symbolic ;
    klu_numeric *Numeric ;
    int sax_factored_valid ;
    double sax_factored_gmin ;
    /* Optional row-oriented CSR views of A_FF & A_FS for lock-free MT SpMV */
    int  csr_built ;
    int *SubRp ;         /* [nF + 1] CSR row pointers for A_FF */
    int *SubCsrCol ;     /* [sub_nz] local submatrix col index 0..nF-1 */
    int *SubCsrPos ;     /* [sub_nz] index into SubAx / SubBaseAx */
    int *BndRp ;         /* [nF + 1] CSR row pointers for A_FS */
    int *BndCsrColRhs ;  /* [bnd_nz] slow 1-based RHS index */
    int *BndCsrAxMap ;   /* [bnd_nz] index into full KLUmatrixAx */
    int *BndCsrBaseIdx ; /* [bnd_nz] index into BndBaseAx */
    /* Optional scratch for 1-step IR when parallel KLU approx refactor is active */
    double *IrBsave ;    /* [nF] */
    double *IrRes ;      /* [nF] */
#if NGSPICE_OPT_LATENCY_PERIODIC
    /* Phase-Indexed Periodic LU cache for this active submatrix */
    KLUperLuSlot *PerLu ;
    int           per_lu_cap ;
    int           cur_per_bucket ; /* bucket currently checked out in e->Numeric (-1 if none) */
    int           per_sub_steps ;  /* count of periodic micro-step solves on this submatrix */
    int           per_lu_hits ;    /* per-entry hits for adaptive auto-throttle */
    int           per_lu_misses ;  /* per-entry misses for adaptive auto-throttle */
    int           per_lu_disabled ;/* 1 if auto-throttled due to low hit rate */
#endif
} KLUsubEntry ;

typedef struct sKLUsubCache {
    unsigned long long tick ;
    KLUsubEntry entries [KLU_SUB_CACHE_SIZE] ;
    KLUsubEntry *active ;
    /* Lazy symmetric adjacency CSR in 1-based RHS node space for O(deg) 1-hop expansion */
    int adj_built ;
    int adj_n_rhs ;
    int *adj_p ;
    int *adj_i ;
    /* Scratch buffers for pattern extraction */
    int scratch_n ;
    int *sub_idx ;       /* [N] full KLU col/row -> sub index 0..nF-1, or -1 */
    int *tmp_fast_rhs ;  /* [N] */
    unsigned char *tmp_wake_mark ; /* [N] */
    double *tmp_wake_scale ;       /* [N] */
    /* MT & Large-N (N > 100k) configuration */
    int mt_enable ;      /* 1 = enable OpenMP parallel COMPFAST kernels */
    int par_nz_thresh ;  /* parallel work threshold (default 32768) */
    int max_cache_slots ;/* adaptive LRU capacity to bound memory for N > 100k */
    volatile int lock ;  /* lightweight spinlock for cache/adj initialization */
#if NGSPICE_OPT_LATENCY_PERIODIC
    /* Periodic-Replay active-submatrix boundary state (COMPFAST-Periodic) */
    int                  per_enable ;
    int                  per_n_rhs ;
    const double        *per_v_replay ;
    const double        *per_v_replay_prev ;
    const unsigned char *per_is_replayed ;
    /* Phase-Indexed Periodic LU / Chord Cache (both submatrix & full-circuit) */
    int                  per_lu_enable ;
    int                  per_lu_full_enable ;
    int                  per_lu_nbuckets ;
    int                  per_lu_bucket ;
    unsigned long long   per_lu_hits ;
    unsigned long long   per_lu_misses ;
    KLUperLuSlot        *full_per_lu ;
    int                  full_per_lu_cap ;
    int                  full_cur_bucket ;
    double               full_cur_gmin ;
    int                  full_per_lu_swapped ;
    klu_symbolic        *full_per_lu_sym ;
#endif
} KLUsubCache ;

static inline void
klu_sub_spin_lock (volatile int *lk)
{
    while (__atomic_test_and_set (lk, __ATOMIC_ACQUIRE))
        ngspice_cpu_relax (0u, 0u) ;
}

static inline void
klu_sub_spin_unlock (volatile int *lk)
{
    __atomic_clear (lk, __ATOMIC_RELEASE) ;
}

static inline int
klu_sub_use_par (const KLUsubCache *sc, int work)
{
#ifdef USE_OMP
    if (!sc || !sc->mt_enable)
        return 0 ;
    int thresh = (sc->par_nz_thresh > 0) ? sc->par_nz_thresh : 32768 ;
    return (work >= thresh && omp_get_max_threads () > 1 && !omp_in_parallel ()) ? 1 : 0 ;
#else
    (void) sc ; (void) work ;
    return 0 ;
#endif
}

static inline int
klu_sub_par_threads (int work, int min_per_thread)
{
#ifdef USE_OMP
    int mt = omp_get_max_threads () ;
    if (mt <= 1) return 1 ;
    int by_work = (min_per_thread > 0) ? (work / min_per_thread) : mt ;
    if (by_work < 2) return 1 ;
    if (by_work < mt) mt = by_work ;
    int big = ngspice_topo_big_core_count () ;
    if (ngspice_topo_is_hybrid () && big > 0 && work < 262144 && mt > big)
        mt = big ;
    return mt ;
#else
    (void) work ; (void) min_per_thread ;
    return 1 ;
#endif
}

static void
klu_sub_free_entry (KLUsubEntry *e)
{
    if (!e || !e->valid)
        return ;
    if (e->Numeric)
        klu_free_numeric (&e->Numeric, &e->Common) ;
#if NGSPICE_OPT_LATENCY_PERIODIC
    if (e->PerLu) {
        for (int b = 0 ; b < e->per_lu_cap ; b++) {
            if (e->PerLu [b].Numeric)
                klu_free_numeric (&e->PerLu [b].Numeric, &e->Common) ;
        }
        free (e->PerLu) ;
    }
#endif
    if (e->Symbolic)
        klu_free_symbolic (&e->Symbolic, &e->Common) ;
    free (e->SubToRhs) ;
    free (e->InSub) ;
    free (e->SubAp) ;
    free (e->SubAi) ;
    free (e->SubAxMap) ;
    free (e->SubDiag) ;
    free (e->SubAx) ;
    free (e->SubRhs) ;
    free (e->SubBaseAx) ;
    free (e->BndBaseAx) ;
    free (e->RailBaseAx) ;
    free (e->BndRow) ;
    free (e->BndColRhs) ;
    free (e->BndAxMap) ;
    free (e->WakeRhs) ;
    free (e->WakeScale) ;
    free (e->RailFAxMap) ;
    free (e->RailFColRhs) ;
    free (e->SubRp) ;
    free (e->SubCsrCol) ;
    free (e->SubCsrPos) ;
    free (e->BndRp) ;
    free (e->BndCsrColRhs) ;
    free (e->BndCsrAxMap) ;
    free (e->BndCsrBaseIdx) ;
    free (e->IrBsave) ;
    free (e->IrRes) ;
    memset (e, 0, sizeof (*e)) ;
}

static void
SMPkluSubDestroy (KLUmatrix *km)
{
    if (!km || !km->KLUmatrixSubCache)
        return ;
    KLUsubCache *sc = km->KLUmatrixSubCache ;
    for (int i = 0 ; i < KLU_SUB_CACHE_SIZE ; i++)
        klu_sub_free_entry (&sc->entries [i]) ;
#if NGSPICE_OPT_LATENCY_PERIODIC
    if (sc->full_per_lu) {
        for (int b = 0 ; b < sc->full_per_lu_cap ; b++) {
            if (sc->full_per_lu [b].Numeric)
                klu_free_numeric (&sc->full_per_lu [b].Numeric, km->KLUmatrixCommon) ;
        }
        free (sc->full_per_lu) ;
        sc->full_per_lu = NULL ;
    }
#endif
    free (sc->adj_p) ;
    free (sc->adj_i) ;
    free (sc->sub_idx) ;
    free (sc->tmp_fast_rhs) ;
    free (sc->tmp_wake_mark) ;
    free (sc->tmp_wake_scale) ;
    free (sc) ;
    km->KLUmatrixSubCache = NULL ;
}

static KLUsubCache *
klu_sub_ensure_cache (KLUmatrix *km)
{
    KLUsubCache *sc = __atomic_load_n (&km->KLUmatrixSubCache, __ATOMIC_ACQUIRE) ;
    if (sc)
        return sc ;
    sc = (KLUsubCache *) calloc (1, sizeof (KLUsubCache)) ;
    if (!sc)
        return NULL ;
    /* Initialize MT & large-N defaults from env vars (overridable via SMPkluSubSetMtConfig) */
    int mt_en = 0 ;
    const char *em = getenv ("NGSPICE_MR_COMPFAST_MT") ;
    if (em && em [0]) {
        mt_en = (atoi (em) > 0) ? 1 : 0 ;
    } else {
        const char *el = getenv ("NGSPICE_LATENCY") ;
        const char *ep_lat = getenv ("NGSPICE_LAT_PERIODIC") ;
        if ((el && atoi (el) > 0) || (ep_lat && atoi (ep_lat) > 0))
            mt_en = 1 ;
    }
    int par_nz = 32768 ;
    const char *ep = getenv ("NGSPICE_MR_CF_PAR_NZ") ;
    if (ep && ep [0]) {
        int v = atoi (ep) ;
        if (v >= 2048) par_nz = v ;
    }
    int n = (int) km->KLUmatrixN ;
    sc->mt_enable = mt_en ;
    sc->par_nz_thresh = par_nz ;
    sc->max_cache_slots = (n >= 500000) ? 16 : ((n >= 100000) ? 32 : KLU_SUB_CACHE_SIZE) ;
#if NGSPICE_OPT_LATENCY_PERIODIC
    sc->per_lu_bucket = -1 ;
    sc->full_cur_bucket = -1 ;
    {
        const char *ef = getenv ("NGSPICE_PER_LU_FULL") ;
        sc->per_lu_full_enable = (ef && atoi (ef) > 0) ? 1 : 0 ;
    }
#endif
    __atomic_store_n (&km->KLUmatrixSubCache, sc, __ATOMIC_RELEASE) ;
    return sc ;
}

#if NGSPICE_OPT_LATENCY_PERIODIC
static inline int
klu_per_lu_map_bucket (int raw_bucket, int nbuckets, int cap)
{
    if (raw_bucket < 0 || cap <= 0)
        return -1 ;
    if (nbuckets <= 0 || cap >= nbuckets)
        return (raw_bucket < cap) ? raw_bucket : (raw_bucket % cap) ;
    int b = (raw_bucket * cap) / nbuckets ;
    if (b >= cap) b = cap - 1 ;
    return b ;
}

static void
klu_per_lu_free_full_slots (KLUmatrix *km, KLUsubCache *sc)
{
    if (!km || !sc)
        return ;
    if (sc->full_per_lu) {
        for (int b = 0 ; b < sc->full_per_lu_cap ; b++) {
            if (sc->full_per_lu [b].Numeric)
                klu_free_numeric (&sc->full_per_lu [b].Numeric, km->KLUmatrixCommon) ;
            sc->full_per_lu [b].valid = 0 ;
        }
    }
    sc->full_cur_bucket = -1 ;
    sc->full_per_lu_swapped = 0 ;
    sc->full_per_lu_sym = km->KLUmatrixSymbolic ;
}

static void
klu_per_lu_full_on_reorder (KLUmatrix *km, double Gmin)
{
    if (!km || !km->KLUmatrixSubCache)
        return ;
    KLUsubCache *sc = km->KLUmatrixSubCache ;
    klu_per_lu_free_full_slots (km, sc) ;
    sc->full_cur_gmin = Gmin ;
}

static void
klu_per_lu_full_post_reorder (KLUmatrix *km, double Gmin)
{
    if (!km || !km->KLUmatrixSubCache)
        return ;
    KLUsubCache *sc = km->KLUmatrixSubCache ;
    sc->full_cur_gmin = Gmin ;
    sc->full_per_lu_sym = km->KLUmatrixSymbolic ;
    sc->full_per_lu_swapped = 0 ;
    if (sc->per_lu_enable && sc->per_lu_full_enable &&
        sc->per_lu_bucket >= 0 && sc->per_lu_nbuckets > 0 &&
        km->KLUmatrixN <= 100000u && km->KLUmatrixIsComplex == KLUmatrixReal)
    {
        if (!sc->full_per_lu) {
            int cap = sc->per_lu_nbuckets ;
            if (cap > KLU_PER_LU_MAX_BUCKETS) cap = KLU_PER_LU_MAX_BUCKETS ;
            if (km->KLUmatrixNZ > 1000000u && cap > 8) cap = 8 ;
            else if (km->KLUmatrixNZ > 300000u && cap > 16) cap = 16 ;
            if (cap < 1) cap = 1 ;
            sc->full_per_lu = (KLUperLuSlot *) calloc ((size_t) cap, sizeof (KLUperLuSlot)) ;
            if (sc->full_per_lu)
                sc->full_per_lu_cap = cap ;
        }
        if (sc->full_per_lu && sc->full_per_lu_cap > 0)
            sc->full_cur_bucket = klu_per_lu_map_bucket (sc->per_lu_bucket, sc->per_lu_nbuckets, sc->full_per_lu_cap) ;
    } else {
        sc->full_cur_bucket = -1 ;
    }
}

static int
klu_per_lu_full_try_factor_bucket (KLUmatrix *km, double Gmin)
{
    if (!km || !km->KLUmatrixSubCache || km->KLUmatrixN > 100000u ||
        km->KLUmatrixIsComplex != KLUmatrixReal || !km->KLUmatrixSymbolic)
        return 0 ;
#if NGSPICE_OPT_KLU_DD
    if (klu_dd_is_active (km))
        return 0 ;
#endif
    KLUsubCache *sc = km->KLUmatrixSubCache ;
    if (!sc->per_lu_enable || !sc->per_lu_full_enable ||
        sc->per_lu_bucket < 0 || sc->per_lu_nbuckets <= 0)
        return 0 ;
    if (sc->full_per_lu_sym != km->KLUmatrixSymbolic)
        klu_per_lu_free_full_slots (km, sc) ;
    if (!sc->full_per_lu) {
        int cap = sc->per_lu_nbuckets ;
        if (cap > KLU_PER_LU_MAX_BUCKETS) cap = KLU_PER_LU_MAX_BUCKETS ;
        if (km->KLUmatrixNZ > 1000000u && cap > 8) cap = 8 ;
        else if (km->KLUmatrixNZ > 300000u && cap > 16) cap = 16 ;
        if (cap < 1) cap = 1 ;
        sc->full_per_lu = (KLUperLuSlot *) calloc ((size_t) cap, sizeof (KLUperLuSlot)) ;
        if (!sc->full_per_lu)
            return 0 ;
        sc->full_per_lu_cap = cap ;
    }
    int pb = klu_per_lu_map_bucket (sc->per_lu_bucket, sc->per_lu_nbuckets, sc->full_per_lu_cap) ;
    if (pb < 0 || pb >= sc->full_per_lu_cap)
        return 0 ;
    sc->full_per_lu_swapped = 0 ;
    if (sc->full_cur_bucket == pb) {
        sc->full_cur_gmin = Gmin ;
        return 0 ; /* refactor current bucket in-place */
    }
    /* Park the outgoing bucket's Numeric so we preserve it for the next cycle */
    if (km->KLUmatrixNumeric != NULL && sc->full_cur_bucket >= 0 && sc->full_cur_bucket < sc->full_per_lu_cap) {
        int old_b = sc->full_cur_bucket ;
        if (sc->full_per_lu [old_b].Numeric)
            klu_free_numeric (&sc->full_per_lu [old_b].Numeric, km->KLUmatrixCommon) ;
        sc->full_per_lu [old_b].Numeric = km->KLUmatrixNumeric ;
        sc->full_per_lu [old_b].lu_gmin = sc->full_cur_gmin ;
        sc->full_per_lu [old_b].valid   = 1 ;
        km->KLUmatrixNumeric = NULL ;
    }
    if (sc->full_per_lu [pb].valid && sc->full_per_lu [pb].Numeric != NULL) {
        /* Target bucket already has a factor: swap it in and let SMPluFac klu_refactor in-place */
        if (km->KLUmatrixNumeric != NULL)
            klu_free_numeric (&km->KLUmatrixNumeric, km->KLUmatrixCommon) ;
        km->KLUmatrixNumeric = sc->full_per_lu [pb].Numeric ;
        sc->full_per_lu [pb].Numeric = NULL ;
        sc->full_per_lu [pb].valid   = 0 ;
        sc->full_cur_bucket = pb ;
        sc->full_cur_gmin   = Gmin ;
        sc->per_lu_misses++ ;
        return 0 ;
    }
    /* Target bucket is empty: allocate a fresh Numeric for pb via klu_factor */
    if (km->KLUmatrixNumeric != NULL)
        klu_free_numeric (&km->KLUmatrixNumeric, km->KLUmatrixCommon) ;
    km->KLUmatrixNumeric = klu_factor (km->KLUmatrixAp, km->KLUmatrixAi, km->KLUmatrixAx,
                                       km->KLUmatrixSymbolic, km->KLUmatrixCommon) ;
    sc->per_lu_misses++ ;
    if (km->KLUmatrixNumeric != NULL) {
        sc->full_cur_bucket = pb ;
        sc->full_cur_gmin   = Gmin ;
        return 1 ;
    }
    sc->full_cur_bucket = -1 ;
    return -1 ;
}

static void
klu_per_lu_full_note_chord_commit (KLUmatrix *km)
{
    if (!km || !km->KLUmatrixSubCache)
        return ;
    KLUsubCache *sc = km->KLUmatrixSubCache ;
    if (sc->per_lu_enable && sc->full_per_lu_swapped) {
        sc->per_lu_hits++ ;
        sc->full_per_lu_swapped = 0 ;
    }
}
#endif

static void
klu_sub_ensure_adj (KLUmatrix *km, KLUsubCache *sc, int n_rhs)
{
    if (sc->adj_built && sc->adj_n_rhs == n_rhs)
        return ;
    free (sc->adj_p) ;
    free (sc->adj_i) ;
    sc->adj_p = NULL ;
    sc->adj_i = NULL ;
    sc->adj_built = 0 ;

    int n = (int) km->KLUmatrixN ;
    const int * restrict Ap = km->KLUmatrixAp ;
    const int * restrict Ai = km->KLUmatrixAi ;
    const unsigned int * restrict map = km->KLUmatrixNodeCollapsingNewToOld ;
    if (n <= 0 || !Ap || !Ai || !map)
        return ;

    int *deg = (int *) calloc ((size_t) (n_rhs + 1), sizeof (int)) ;
    if (!deg)
        return ;

    /* Undirected edges: for each off-diagonal (r, c), add r->c and c->r */
    for (int j = 0 ; j < n ; j++) {
        int cj = (int) map [j + 1] ;
        if (cj <= 0 || cj >= n_rhs) continue ;
        int p0 = Ap [j], p1 = Ap [j + 1] ;
        for (int p = p0 ; p < p1 ; p++) {
            int i = Ai [p] ;
            if (i == j) continue ;
            int ri = (int) map [i + 1] ;
            if (ri <= 0 || ri >= n_rhs) continue ;
            deg [cj]++ ;
            deg [ri]++ ;
        }
    }

    int *adj_p = (int *) malloc ((size_t) (n_rhs + 1) * sizeof (int)) ;
    if (!adj_p) { free (deg) ; return ; }
    adj_p [0] = 0 ;
    for (int u = 0 ; u < n_rhs ; u++)
        adj_p [u + 1] = adj_p [u] + deg [u] ;
    int total = adj_p [n_rhs] ;
    int *adj_i = (int *) malloc ((size_t) (total + 1) * sizeof (int)) ;
    if (!adj_i) { free (deg) ; free (adj_p) ; return ; }

    memcpy (deg, adj_p, (size_t) n_rhs * sizeof (int)) ;
    for (int j = 0 ; j < n ; j++) {
        int cj = (int) map [j + 1] ;
        if (cj <= 0 || cj >= n_rhs) continue ;
        int p0 = Ap [j], p1 = Ap [j + 1] ;
        for (int p = p0 ; p < p1 ; p++) {
            int i = Ai [p] ;
            if (i == j) continue ;
            int ri = (int) map [i + 1] ;
            if (ri <= 0 || ri >= n_rhs) continue ;
            adj_i [deg [cj]++] = ri ;
            adj_i [deg [ri]++] = cj ;
        }
    }
    free (deg) ;
    sc->adj_p = adj_p ;
    sc->adj_i = adj_i ;
    sc->adj_n_rhs = n_rhs ;
    sc->adj_built = 1 ;
}

static void
klu_sub_build_csr (KLUsubEntry *e)
{
    if (!e || e->csr_built)
        return ;
    int nF  = e->nF ;
    int snz = e->sub_nz ;
    int bnz = e->bnd_nz ;
    if (nF <= 0)
        return ;

    int *sub_rp   = (int *) calloc ((size_t) (nF + 1), sizeof (int)) ;
    int *sub_col  = (int *) malloc ((size_t) (snz > 0 ? snz : 1) * sizeof (int)) ;
    int *sub_pos  = (int *) malloc ((size_t) (snz > 0 ? snz : 1) * sizeof (int)) ;
    int *bnd_rp   = (int *) calloc ((size_t) (nF + 1), sizeof (int)) ;
    int *bnd_col  = (int *) malloc ((size_t) (bnz > 0 ? bnz : 1) * sizeof (int)) ;
    int *bnd_amap = (int *) malloc ((size_t) (bnz > 0 ? bnz : 1) * sizeof (int)) ;
    int *bnd_bidx = (int *) malloc ((size_t) (bnz > 0 ? bnz : 1) * sizeof (int)) ;
    int *cur      = (int *) malloc ((size_t) nF * sizeof (int)) ;
    if (!sub_rp || !sub_col || !sub_pos || !bnd_rp || !bnd_col || !bnd_amap || !bnd_bidx || !cur) {
        free (sub_rp) ; free (sub_col) ; free (sub_pos) ;
        free (bnd_rp) ; free (bnd_col) ; free (bnd_amap) ; free (bnd_bidx) ; free (cur) ;
        return ;
    }

    const int * restrict sap = e->SubAp ;
    const int * restrict sai = e->SubAi ;
    for (int p = 0 ; p < snz ; p++)
        sub_rp [sai [p] + 1]++ ;
    for (int r = 0 ; r < nF ; r++)
        sub_rp [r + 1] += sub_rp [r] ;
    memcpy (cur, sub_rp, (size_t) nF * sizeof (int)) ;
    for (int j = 0 ; j < nF ; j++) {
        int p0 = sap [j], p1 = sap [j + 1] ;
        for (int p = p0 ; p < p1 ; p++) {
            int r = sai [p] ;
            int idx = cur [r]++ ;
            sub_col [idx] = j ;
            sub_pos [idx] = p ;
        }
    }

    const int * restrict brow = e->BndRow ;
    const int * restrict bcol = e->BndColRhs ;
    const int * restrict bmap = e->BndAxMap ;
    for (int k = 0 ; k < bnz ; k++)
        bnd_rp [brow [k] + 1]++ ;
    for (int r = 0 ; r < nF ; r++)
        bnd_rp [r + 1] += bnd_rp [r] ;
    memcpy (cur, bnd_rp, (size_t) nF * sizeof (int)) ;
    for (int k = 0 ; k < bnz ; k++) {
        int r = brow [k] ;
        int idx = cur [r]++ ;
        bnd_col  [idx] = bcol [k] ;
        bnd_amap [idx] = bmap [k] ;
        bnd_bidx [idx] = k ;
    }
    free (cur) ;

    e->SubRp        = sub_rp ;
    e->SubCsrCol    = sub_col ;
    e->SubCsrPos    = sub_pos ;
    e->BndRp        = bnd_rp ;
    e->BndCsrColRhs = bnd_col ;
    e->BndCsrAxMap  = bnd_amap ;
    e->BndCsrBaseIdx= bnd_bidx ;
    e->csr_built    = 1 ;
}

void
SMPkluSubExpand1Hop (SMPmatrix *Matrix, unsigned char *is_fast, int n_rhs,
                     const unsigned char *is_rail)
{
    if (!Matrix || !Matrix->CKTkluMODE || !Matrix->SMPkluMatrix)
        return ;
    KLUmatrix *km = Matrix->SMPkluMatrix ;
    int n = (int) km->KLUmatrixN ;
    if (n <= 0) return ;

    static int eps_init = 0, has_eps_ov = 0 ;
    static double eps_ov = 0.0 ;
    if (!__atomic_load_n (&eps_init, __ATOMIC_ACQUIRE)) {
        const char *s = getenv ("NGSPICE_MR_CF_EDGE_EPS") ;
        if (s && s[0]) {
            eps_ov = atof (s) ;
            has_eps_ov = 1 ;
        }
        __atomic_store_n (&eps_init, 1, __ATOMIC_RELEASE) ;
    }
    double edge_eps = has_eps_ov ? eps_ov : ((n >= 10000) ? 0.02 : 0.0) ;
    KLUsubCache *sc = klu_sub_ensure_cache (km) ;

    /* Strong-coupling directional 1-hop expansion for VLSI-scale matrices:
     * Pull slow node `row` into F only if fast node `j` exerts significant
     * sensitivity |A_{row,j}| >= edge_eps * |A_{row,row}| (breaks weak fF
     * OpenRCX coupling caps, OFF MOSFETs, and backward drain->gate unioning). */
    if (edge_eps > 0.0 && km->KLUmatrixAp && km->KLUmatrixAi &&
        km->KLUmatrixAx && km->KLUmatrixNodeCollapsingNewToOld)
    {
        const int * restrict Ap = km->KLUmatrixAp ;
        const int * restrict Ai = km->KLUmatrixAi ;
        const double * restrict Ax = km->KLUmatrixAx ;
        double ** restrict Diag = km->KLUmatrixDiag ;
        const unsigned int * restrict map = km->KLUmatrixNodeCollapsingNewToOld ;
#ifdef USE_OMP
        if (klu_sub_use_par (sc, n)) {
            int nt = klu_sub_par_threads (n, 4096) ;
            if (nt > 1) {
                #pragma omp parallel num_threads(nt)
                {
                    ngspice_heal_thread_affinity () ;
                    #pragma omp for schedule(guided, 512)
                    for (int j = 0 ; j < n ; j++) {
                        int u = (int) map [j + 1] ;
                        if (u <= 0 || u >= n_rhs ||
                            __atomic_load_n (&is_fast [u], __ATOMIC_RELAXED) != 1)
                            continue ;
                        if (is_rail && is_rail [u])
                            continue ;
                        int p0 = Ap [j], p1 = Ap [j + 1] ;
                        for (int p = p0 ; p < p1 ; p++) {
                            int row = Ai [p] ;
                            int v = (int) map [row + 1] ;
                            if (v <= 0 || v >= n_rhs || (is_rail && is_rail [v]) ||
                                __atomic_load_n (&is_fast [v], __ATOMIC_RELAXED) != 0)
                                continue ;
                            double aij = fabs (Ax [p]) ;
                            if (aij == 0.0)
                                continue ;
                            double aii = (Diag && Diag [row]) ? fabs (*Diag [row]) : 0.0 ;
                            if (aii == 0.0 || aij >= edge_eps * aii)
                                __atomic_store_n (&is_fast [v], (unsigned char) 2, __ATOMIC_RELAXED) ;
                        }
                    }
                    #pragma omp for schedule(static)
                    for (int u = 1 ; u < n_rhs ; u++) {
                        if (is_fast [u] == 2)
                            is_fast [u] = 1 ;
                    }
                }
                return ;
            }
        }
#endif
        for (int j = 0 ; j < n ; j++) {
            int u = (int) map [j + 1] ;
            if (u <= 0 || u >= n_rhs || is_fast [u] != 1)
                continue ;
            if (is_rail && is_rail [u])
                continue ;
            int p0 = Ap [j], p1 = Ap [j + 1] ;
            for (int p = p0 ; p < p1 ; p++) {
                int row = Ai [p] ;
                int v = (int) map [row + 1] ;
                if (v <= 0 || v >= n_rhs || is_fast [v] != 0 || (is_rail && is_rail [v]))
                    continue ;
                double aij = fabs (Ax [p]) ;
                if (aij == 0.0)
                    continue ;
                double aii = (Diag && Diag [row]) ? fabs (*Diag [row]) : 0.0 ;
                if (aii == 0.0 || aij >= edge_eps * aii)
                    is_fast [v] = 2 ;
            }
        }
        for (int u = 1 ; u < n_rhs ; u++) {
            if (is_fast [u] == 2)
                is_fast [u] = 1 ;
        }
        return ;
    }

    if (!sc) return ;
    klu_sub_spin_lock (&sc->lock) ;
    klu_sub_ensure_adj (km, sc, n_rhs) ;
    int adj_ok = sc->adj_built ;
    klu_sub_spin_unlock (&sc->lock) ;
    if (!adj_ok) return ;

    const int * restrict ap = sc->adj_p ;
    const int * restrict ai = sc->adj_i ;

    /* Mark 1-hop non-rail neighbors with value 2, then promote to 1 */
#ifdef USE_OMP
    if (klu_sub_use_par (sc, n_rhs)) {
        int nt = klu_sub_par_threads (n_rhs, 4096) ;
        if (nt > 1) {
            #pragma omp parallel num_threads(nt)
            {
                ngspice_heal_thread_affinity () ;
                #pragma omp for schedule(guided, 512)
                for (int u = 1 ; u < n_rhs ; u++) {
                    if (__atomic_load_n (&is_fast [u], __ATOMIC_RELAXED) != 1)
                        continue ;
                    if (is_rail && is_rail [u])
                        continue ;
                    int p0 = ap [u], p1 = ap [u + 1] ;
                    for (int p = p0 ; p < p1 ; p++) {
                        int v = ai [p] ;
                        if (v > 0 && v < n_rhs && (!is_rail || !is_rail [v]) &&
                            __atomic_load_n (&is_fast [v], __ATOMIC_RELAXED) == 0)
                            __atomic_store_n (&is_fast [v], (unsigned char) 2, __ATOMIC_RELAXED) ;
                    }
                }
                #pragma omp for schedule(static)
                for (int u = 1 ; u < n_rhs ; u++) {
                    if (is_fast [u] == 2)
                        is_fast [u] = 1 ;
                }
            }
            return ;
        }
    }
#endif
    for (int u = 1 ; u < n_rhs ; u++) {
        if (is_fast [u] != 1)
            continue ;
        if (is_rail && is_rail [u])
            continue ;
        int p0 = ap [u], p1 = ap [u + 1] ;
        for (int p = p0 ; p < p1 ; p++) {
            int v = ai [p] ;
            if (v > 0 && v < n_rhs && is_fast [v] == 0 && (!is_rail || !is_rail [v]))
                is_fast [v] = 2 ;
        }
    }
    for (int u = 1 ; u < n_rhs ; u++) {
        if (is_fast [u] == 2)
            is_fast [u] = 1 ;
    }
}

static int
klu_sub_prepare_impl (SMPmatrix *Matrix, const unsigned char *is_fast,
                      const unsigned char *is_replayed, int is_periodic,
                      int n_rhs, const unsigned char *is_rail,
                      const int *rail_nodes, int n_rails,
                      int max_nF, int *n_fast_out, const int **fast_rhs_out,
                      int *same_as_prev_out,
                      unsigned long long *cache_hits_out,
                      unsigned long long *cache_misses_out)
{
    if (!Matrix || !Matrix->CKTkluMODE || !Matrix->SMPkluMatrix)
        return 0 ;
    KLUmatrix *km = Matrix->SMPkluMatrix ;
    int n = (int) km->KLUmatrixN ;
    if (n <= 0 || !km->KLUmatrixAp || !km->KLUmatrixAi || !km->KLUmatrixNodeCollapsingNewToOld)
        return 0 ;

    KLUsubCache *sc = klu_sub_ensure_cache (km) ;
    if (!sc) return 0 ;

    if (sc->scratch_n < n) {
        free (sc->sub_idx) ;
        free (sc->tmp_fast_rhs) ;
        free (sc->tmp_wake_mark) ;
        free (sc->tmp_wake_scale) ;
        sc->sub_idx        = (int *) malloc ((size_t) n * sizeof (int)) ;
        sc->tmp_fast_rhs   = (int *) malloc ((size_t) n * sizeof (int)) ;
        sc->tmp_wake_mark  = (unsigned char *) malloc ((size_t) n * sizeof (unsigned char)) ;
        sc->tmp_wake_scale = (double *) malloc ((size_t) n * sizeof (double)) ;
        if (!sc->sub_idx || !sc->tmp_fast_rhs || !sc->tmp_wake_mark || !sc->tmp_wake_scale) {
            sc->scratch_n = 0 ;
            return 0 ;
        }
        sc->scratch_n = n ;
    }

    const unsigned int * restrict map = km->KLUmatrixNodeCollapsingNewToOld ;
    int * restrict sub_idx = sc->sub_idx ;
    int * restrict tmp_fast = sc->tmp_fast_rhs ;
    KLUsubEntry *prev_active = sc->active ;

    int nF = 0 ;
    unsigned long long h = 14695981039346656037ULL ;
    /* Avoid writing the 4.4MB sub_idx[] array until we actually have a cache miss! */
    for (int j = 0 ; j < n ; j++) {
        int rn = (int) map [j + 1] ;
        if (rn > 0 && rn < n_rhs && is_fast [rn] && (!is_rail || !is_rail [rn])) {
            tmp_fast [nF] = rn ;
            h ^= (unsigned long long) rn ;
            h *= 1099511628211ULL ;
            nF++ ;
        }
    }
    if (nF <= 0)
        return 0 ;

    sc->tick++ ;

    /* 1. Check adaptive LRU cache for exact match OR tight superset match */
    int cache_slots = (sc->max_cache_slots > 0 && sc->max_cache_slots <= KLU_SUB_CACHE_SIZE)
                    ? sc->max_cache_slots : KLU_SUB_CACHE_SIZE ;
    int lru_slot = 0 ;
    unsigned long long lru_best = ~0ULL ;
    int sup_limit = (int) (1.25 * (double) nF) + 32 ;
    if (sup_limit > max_nF) sup_limit = max_nF ;
    KLUsubEntry *best_sup = NULL ;

    for (int s = 0 ; s < cache_slots ; s++) {
        KLUsubEntry *e = &sc->entries [s] ;
        if (e->valid) {
            if (e->is_periodic == is_periodic &&
                e->hash == h && e->nF == nF &&
                memcmp (e->SubToRhs, tmp_fast, (size_t) nF * sizeof (int)) == 0)
            {
                best_sup = e ;
                break ;
            }
            if (e->is_periodic == is_periodic &&
                e->nF >= nF && e->nF <= sup_limit && e->InSub && e->in_sub_len >= n_rhs &&
                (!best_sup || e->nF < best_sup->nF))
            {
                int is_sup = 1 ;
                const unsigned char * restrict ins = e->InSub ;
                for (int k = 0 ; k < nF ; k++) {
                    if (!ins [tmp_fast [k]]) { is_sup = 0 ; break ; }
                }
                if (is_sup)
                    best_sup = e ;
            }
            if (e->last_tick < lru_best) {
                lru_best = e->last_tick ;
                lru_slot = s ;
            }
        } else {
            lru_slot = s ;
            lru_best = 0 ;
        }
    }

    if (best_sup) {
        best_sup->last_tick = sc->tick ;
        sc->active = best_sup ;
        if (n_fast_out) *n_fast_out = best_sup->nF ;
        if (fast_rhs_out) *fast_rhs_out = best_sup->SubToRhs ;
        if (same_as_prev_out) *same_as_prev_out = (best_sup == prev_active) ? 1 : 0 ;
        if (cache_hits_out) (*cache_hits_out)++ ;
        return 1 ;
    }

    if (cache_misses_out) (*cache_misses_out)++ ;

    int did_union_sub_idx = 0 ;
    /* 2. Union hysteresis: if active entry + requested set stays compact, build union
     *    so subsequent bursts hit the superset cache instead of thrashing klu_analyze */
    if (prev_active && prev_active->valid && prev_active->InSub && prev_active->in_sub_len >= n_rhs) {
        const unsigned char * restrict pins = prev_active->InSub ;
        int union_cnt = 0 ;
        for (int j = 0 ; j < n ; j++) {
            int rn = (int) map [j + 1] ;
            if (rn > 0 && rn < n_rhs && (is_fast [rn] || pins [rn]) &&
                (!is_rail || !is_rail [rn]))
                union_cnt++ ;
        }
        int union_lim = (int) (1.25 * (double) nF) + 48 ;
        if (union_lim > max_nF) union_lim = max_nF ;
        if (union_cnt > nF && union_cnt <= union_lim) {
            nF = 0 ;
            h = 14695981039346656037ULL ;
            for (int j = 0 ; j < n ; j++) {
                int rn = (int) map [j + 1] ;
                if (rn > 0 && rn < n_rhs && (is_fast [rn] || pins [rn]) &&
                    (!is_rail || !is_rail [rn]))
                {
                    sub_idx [j] = nF ;
                    tmp_fast [nF] = rn ;
                    h ^= (unsigned long long) rn ;
                    h *= 1099511628211ULL ;
                    nF++ ;
                } else {
                    sub_idx [j] = -1 ;
                }
            }
            did_union_sub_idx = 1 ;
            /* Re-check cache for the union set before allocating a duplicate! */
            int union_sup_lim = (int) (1.25 * (double) nF) + 32 ;
            if (union_sup_lim > max_nF) union_sup_lim = max_nF ;
            for (int s = 0 ; s < cache_slots ; s++) {
                KLUsubEntry *eu = &sc->entries [s] ;
                if (!eu->valid || eu->is_periodic != is_periodic) continue ;
                if (eu->hash == h && eu->nF == nF &&
                    memcmp (eu->SubToRhs, tmp_fast, (size_t) nF * sizeof (int)) == 0)
                {
                    best_sup = eu ;
                    break ;
                }
                if (eu->nF >= nF && eu->nF <= union_sup_lim && eu->InSub && eu->in_sub_len >= n_rhs &&
                    (!best_sup || eu->nF < best_sup->nF))
                {
                    int is_sup = 1 ;
                    const unsigned char * restrict ins = eu->InSub ;
                    for (int k = 0 ; k < nF ; k++) {
                        if (!ins [tmp_fast [k]]) { is_sup = 0 ; break ; }
                    }
                    if (is_sup) best_sup = eu ;
                }
            }
            if (best_sup) {
                if (cache_misses_out) (*cache_misses_out)-- ;
                if (cache_hits_out) (*cache_hits_out)++ ;
                best_sup->last_tick = sc->tick ;
                sc->active = best_sup ;
                if (n_fast_out) *n_fast_out = best_sup->nF ;
                if (fast_rhs_out) *fast_rhs_out = best_sup->SubToRhs ;
                if (same_as_prev_out) *same_as_prev_out = (best_sup == prev_active) ? 1 : 0 ;
                return 1 ;
            }
        }
    }

    /* Cache miss: evict lru_slot and build new submatrix entry */
    if (!did_union_sub_idx) {
        int sf_k = 0 ;
        for (int j = 0 ; j < n ; j++) {
            int rn = (int) map [j + 1] ;
            if (rn > 0 && rn < n_rhs && is_fast [rn] && (!is_rail || !is_rail [rn]))
                sub_idx [j] = sf_k++ ;
            else
                sub_idx [j] = -1 ;
        }
    }
    KLUsubEntry *e = &sc->entries [lru_slot] ;
    if (e == prev_active)
        prev_active = NULL ;
    klu_sub_free_entry (e) ;
#if NGSPICE_OPT_LATENCY_PERIODIC
    e->cur_per_bucket = -1 ;
#endif

    const int * restrict Ap = km->KLUmatrixAp ;
    const int * restrict Ai = km->KLUmatrixAi ;

    /* Count sub_nz, bnd_nz, and full rail row entries (excluding rail branch cols) */
    int nr = (n_rails > KLU_SUB_MAX_RAILS) ? KLU_SUB_MAX_RAILS : n_rails ;
    if (nr < 0) nr = 0 ;
    int rail_klu_row [KLU_SUB_MAX_RAILS] ;
    int rail_cnt [KLU_SUB_MAX_RAILS] ;
    for (int r = 0 ; r < nr ; r++) {
        rail_klu_row [r] = -1 ;
        rail_cnt [r] = 0 ;
        e->rail_node [r] = rail_nodes [r] ;
        e->rail_br_col [r] = -1 ;
    }
    int found_rails = 0 ;
    for (int j = 0 ; j < n && found_rails < nr ; j++) {
        int rn = (int) map [j + 1] ;
        for (int r = 0 ; r < nr ; r++) {
            if (rn == rail_nodes [r] && rail_klu_row [r] < 0) {
                rail_klu_row [r] = j ;
                found_rails++ ;
            }
        }
    }

    int sub_nz = 0, bnd_nz = 0 ;
    int prep_nt = 1 ;
    int *t_sub_off = NULL, *t_bnd_off = NULL, *t_rail_off = NULL ;
#ifdef USE_OMP
    if (klu_sub_use_par (sc, n)) {
        int cand_nt = klu_sub_par_threads (n, 8192) ;
        if (cand_nt > 1) {
            if (cand_nt > 64) cand_nt = 64 ;
            t_sub_off  = (int *) calloc ((size_t) (cand_nt + 1), sizeof (int)) ;
            t_bnd_off  = (int *) calloc ((size_t) (cand_nt + 1), sizeof (int)) ;
            t_rail_off = (int *) calloc ((size_t) (cand_nt + 1) * KLU_SUB_MAX_RAILS, sizeof (int)) ;
            if (t_sub_off && t_bnd_off && t_rail_off)
                prep_nt = cand_nt ;
            else {
                free (t_sub_off) ; free (t_bnd_off) ; free (t_rail_off) ;
                t_sub_off = t_bnd_off = t_rail_off = NULL ;
            }
        }
    }
#endif
    if (prep_nt > 1) {
#ifdef USE_OMP
        #pragma omp parallel num_threads(prep_nt)
        {
            ngspice_heal_thread_affinity () ;
            int tid = omp_get_thread_num () ;
            int j0 = (int) ((long long) tid * (long long) n / (long long) prep_nt) ;
            int j1 = (int) ((long long) (tid + 1) * (long long) n / (long long) prep_nt) ;
            int l_sub = 0, l_bnd = 0 ;
            int l_rail [KLU_SUB_MAX_RAILS] = {0} ;
            for (int j = j0 ; j < j1 ; j++) {
                int p0 = Ap [j], p1 = Ap [j + 1] ;
                int col_rhs = (int) map [j + 1] ;
                int col_is_rail_br = (is_rail && col_rhs > 0 && col_rhs < n_rhs && is_rail [col_rhs]) ? 1 : 0 ;
                if (col_is_rail_br) {
                    for (int r = 0 ; r < nr ; r++) {
                        if (col_rhs == rail_nodes [r]) { col_is_rail_br = 0 ; break ; }
                    }
                }
                if (sub_idx [j] >= 0) {
                    for (int p = p0 ; p < p1 ; p++) {
                        int row = Ai [p] ;
                        if (sub_idx [row] >= 0)
                            l_sub++ ;
                        if (!col_is_rail_br && nr > 0) {
                            for (int r = 0 ; r < nr ; r++) {
                                if (row == rail_klu_row [r]) { l_rail [r]++ ; break ; }
                            }
                        }
                    }
                } else {
                    for (int p = p0 ; p < p1 ; p++) {
                        int row = Ai [p] ;
                        if (sub_idx [row] >= 0)
                            l_bnd++ ;
                        if (!col_is_rail_br && nr > 0) {
                            for (int r = 0 ; r < nr ; r++) {
                                if (row == rail_klu_row [r]) { l_rail [r]++ ; break ; }
                            }
                        }
                    }
                }
            }
            t_sub_off [tid + 1] = l_sub ;
            t_bnd_off [tid + 1] = l_bnd ;
            for (int r = 0 ; r < nr ; r++)
                t_rail_off [(tid + 1) * KLU_SUB_MAX_RAILS + r] = l_rail [r] ;
        }
        for (int t = 0 ; t < prep_nt ; t++) {
            t_sub_off [t + 1] += t_sub_off [t] ;
            t_bnd_off [t + 1] += t_bnd_off [t] ;
            for (int r = 0 ; r < nr ; r++)
                t_rail_off [(t + 1) * KLU_SUB_MAX_RAILS + r] += t_rail_off [t * KLU_SUB_MAX_RAILS + r] ;
        }
        sub_nz = t_sub_off [prep_nt] ;
        bnd_nz = t_bnd_off [prep_nt] ;
        for (int r = 0 ; r < nr ; r++)
            rail_cnt [r] = t_rail_off [prep_nt * KLU_SUB_MAX_RAILS + r] ;
#endif
    } else {
        for (int j = 0 ; j < n ; j++) {
            int p0 = Ap [j], p1 = Ap [j + 1] ;
            int col_rhs = (int) map [j + 1] ;
            /* Skip branch-current columns (is_rail && col != rail_node) when counting rail row */
            int col_is_rail_br = (is_rail && col_rhs > 0 && col_rhs < n_rhs && is_rail [col_rhs]) ? 1 : 0 ;
            if (col_is_rail_br) {
                for (int r = 0 ; r < nr ; r++) {
                    if (col_rhs == rail_nodes [r]) { col_is_rail_br = 0 ; break ; }
                }
            }
            if (sub_idx [j] >= 0) {
                for (int p = p0 ; p < p1 ; p++) {
                    int row = Ai [p] ;
                    if (sub_idx [row] >= 0)
                        sub_nz++ ;
                    if (!col_is_rail_br) {
                        for (int r = 0 ; r < nr ; r++) {
                            if (row == rail_klu_row [r]) { rail_cnt [r]++ ; break ; }
                        }
                    }
                }
            } else {
                for (int p = p0 ; p < p1 ; p++) {
                    int row = Ai [p] ;
                    if (sub_idx [row] >= 0)
                        bnd_nz++ ;
                    if (!col_is_rail_br) {
                        for (int r = 0 ; r < nr ; r++) {
                            if (row == rail_klu_row [r]) { rail_cnt [r]++ ; break ; }
                        }
                    }
                }
            }
        }
    }

    e->nF = nF ;
    e->sub_nz = sub_nz ;
    e->bnd_nz = bnd_nz ;
    e->n_rails = nr ;
    e->SubToRhs = (int *) malloc ((size_t) nF * sizeof (int)) ;
    e->InSub    = (unsigned char *) calloc ((size_t) (n_rhs + 1), sizeof (unsigned char)) ;
    e->in_sub_len = n_rhs ;
    e->SubAp    = (int *) malloc ((size_t) (nF + 1) * sizeof (int)) ;
    e->SubAi    = (int *) malloc ((size_t) (sub_nz + 1) * sizeof (int)) ;
    e->SubAxMap = (int *) malloc ((size_t) (sub_nz + 1) * sizeof (int)) ;
    e->SubDiag  = (int *) malloc ((size_t) nF * sizeof (int)) ;
    e->SubAx    = (double *) malloc ((size_t) (sub_nz + 1) * sizeof (double)) ;
    e->SubRhs   = (double *) malloc ((size_t) nF * sizeof (double)) ;
    e->SubBaseAx = (double *) malloc ((size_t) (sub_nz + 1) * sizeof (double)) ;
    e->BndBaseAx = (double *) malloc ((size_t) (bnd_nz + 1) * sizeof (double)) ;
    e->BndRow   = (int *) malloc ((size_t) (bnd_nz + 1) * sizeof (int)) ;
    e->BndColRhs= (int *) malloc ((size_t) (bnd_nz + 1) * sizeof (int)) ;
    e->BndAxMap = (int *) malloc ((size_t) (bnd_nz + 1) * sizeof (int)) ;

    int rail_total = 0 ;
    e->rail_f_ptr [0] = 0 ;
    for (int r = 0 ; r < nr ; r++) {
        rail_total += rail_cnt [r] ;
        e->rail_f_ptr [r + 1] = rail_total ;
    }
    e->RailFAxMap  = (int *) malloc ((size_t) (rail_total + 1) * sizeof (int)) ;
    e->RailFColRhs = (int *) malloc ((size_t) (rail_total + 1) * sizeof (int)) ;
    e->RailBaseAx  = (double *) malloc ((size_t) (rail_total + 1) * sizeof (double)) ;

    if (!e->SubToRhs || !e->InSub || !e->SubAp || !e->SubAi || !e->SubAxMap || !e->SubDiag ||
        !e->SubAx || !e->SubRhs || !e->SubBaseAx || !e->BndBaseAx || !e->RailBaseAx ||
        !e->BndRow || !e->BndColRhs || !e->BndAxMap ||
        !e->RailFAxMap || !e->RailFColRhs)
    {
        free (t_sub_off) ; free (t_bnd_off) ; free (t_rail_off) ;
        e->valid = 1 ;
        klu_sub_free_entry (e) ;
        return 0 ;
    }

    memcpy (e->SubToRhs, tmp_fast, (size_t) nF * sizeof (int)) ;
    for (int sf = 0 ; sf < nF ; sf++) {
        int rn = tmp_fast [sf] ;
        if (rn > 0 && rn < n_rhs)
            e->InSub [rn] = 1 ;
    }
    memset (sc->tmp_wake_mark, 0, (size_t) nF) ;
    int use_wake_scale = ((n >= 10000 || is_periodic) && km->KLUmatrixAx != NULL) ;
    if (use_wake_scale)
        memset (sc->tmp_wake_scale, 0, (size_t) nF * sizeof (double)) ;
    for (int sf = 0 ; sf < nF ; sf++)
        e->SubDiag [sf] = -1 ;

    const double * restrict Ax_full = km->KLUmatrixAx ;
    double ** restrict Diag_full = km->KLUmatrixDiag ;
    if (prep_nt > 1) {
#ifdef USE_OMP
        #pragma omp parallel num_threads(prep_nt)
        {
            ngspice_heal_thread_affinity () ;
            int tid = omp_get_thread_num () ;
            int j0 = (int) ((long long) tid * (long long) n / (long long) prep_nt) ;
            int j1 = (int) ((long long) (tid + 1) * (long long) n / (long long) prep_nt) ;
            int sp = t_sub_off [tid] ;
            int bp = t_bnd_off [tid] ;
            int rpos [KLU_SUB_MAX_RAILS] ;
            for (int r = 0 ; r < nr ; r++)
                rpos [r] = e->rail_f_ptr [r] + t_rail_off [tid * KLU_SUB_MAX_RAILS + r] ;
            for (int j = j0 ; j < j1 ; j++) {
                int p0 = Ap [j], p1 = Ap [j + 1] ;
                int sc_col = sub_idx [j] ;
                int col_rhs = (int) map [j + 1] ;
                int col_is_rail_br = (is_rail && col_rhs > 0 && col_rhs < n_rhs && is_rail [col_rhs]) ? 1 : 0 ;
                if (col_is_rail_br) {
                    for (int r = 0 ; r < nr ; r++) {
                        if (col_rhs == rail_nodes [r]) { col_is_rail_br = 0 ; break ; }
                    }
                }
                if (sc_col >= 0) {
                    e->SubAp [sc_col] = sp ;
                    for (int p = p0 ; p < p1 ; p++) {
                        int row = Ai [p] ;
                        int sr = sub_idx [row] ;
                        if (sr >= 0) {
                            e->SubAi [sp] = sr ;
                            e->SubAxMap [sp] = p ;
                            if (sr == sc_col)
                                e->SubDiag [sc_col] = sp ;
                            sp++ ;
                        } else if (use_wake_scale) {
                            int row_rhs = (int) map [row + 1] ;
                            if (row_rhs > 0 && row_rhs < n_rhs && (!is_rail || !is_rail [row_rhs])) {
                                double aij = fabs (Ax_full [p]) ;
                                double aii = (Diag_full && Diag_full [row]) ? fabs (*Diag_full [row]) : 0.0 ;
                                double ratio = (aij > 0.0) ? ((aii > 0.0) ? (aij / aii) : 1.0) : 0.0 ;
                                if (is_periodic && is_replayed && col_rhs > 0 && col_rhs < n_rhs && is_replayed [col_rhs]) {
                                    if (ratio < 0.05) ratio = 0.05 ;
                                } else if (is_periodic && ratio < 1.0e-4) {
                                    ratio = 0.0 ;
                                }
                                if (ratio > 0.0) {
                                    if (ratio > 1.0) ratio = 1.0 ;
                                    if (ratio > sc->tmp_wake_scale [sc_col]) {
                                        sc->tmp_wake_scale [sc_col] = ratio ;
                                        sc->tmp_wake_mark [sc_col] = 1 ;
                                    }
                                }
                            }
                        }
                        if (!col_is_rail_br && nr > 0) {
                            for (int r = 0 ; r < nr ; r++) {
                                if (row == rail_klu_row [r]) {
                                    int rp = rpos [r]++ ;
                                    e->RailFAxMap [rp] = p ;
                                    e->RailFColRhs [rp] = col_rhs ;
                                    break ;
                                }
                            }
                        }
                    }
                } else {
                    int col_is_rail = (is_rail && col_rhs > 0 && col_rhs < n_rhs && is_rail [col_rhs]) ? 1 : 0 ;
                    for (int p = p0 ; p < p1 ; p++) {
                        int row = Ai [p] ;
                        int sr = sub_idx [row] ;
                        if (sr >= 0) {
                            e->BndRow [bp] = sr ;
                            e->BndColRhs [bp] = col_rhs ;
                            e->BndAxMap [bp] = p ;
                            bp++ ;
                            if (!use_wake_scale && !col_is_rail)
                                __atomic_store_n (&sc->tmp_wake_mark [sr], (unsigned char) 1, __ATOMIC_RELAXED) ;
                        }
                        if (!col_is_rail_br && nr > 0) {
                            for (int r = 0 ; r < nr ; r++) {
                                if (row == rail_klu_row [r]) {
                                    int rp = rpos [r]++ ;
                                    e->RailFAxMap [rp] = p ;
                                    e->RailFColRhs [rp] = col_rhs ;
                                    break ;
                                }
                            }
                        }
                    }
                }
            }
        }
#endif
        e->SubAp [nF] = sub_nz ;
        free (t_sub_off) ; free (t_bnd_off) ; free (t_rail_off) ;
    } else {
        int rail_pos [KLU_SUB_MAX_RAILS] ;
        for (int r = 0 ; r < nr ; r++)
            rail_pos [r] = e->rail_f_ptr [r] ;

        int sp = 0, bp = 0 ;
        for (int j = 0 ; j < n ; j++) {
            int p0 = Ap [j], p1 = Ap [j + 1] ;
            int sc_col = sub_idx [j] ;
            int col_rhs = (int) map [j + 1] ;
            int col_is_rail_br = (is_rail && col_rhs > 0 && col_rhs < n_rhs && is_rail [col_rhs]) ? 1 : 0 ;
            if (col_is_rail_br) {
                for (int r = 0 ; r < nr ; r++) {
                    if (col_rhs == rail_nodes [r]) { col_is_rail_br = 0 ; break ; }
                }
            }
            if (sc_col >= 0) {
                e->SubAp [sc_col] = sp ;
                for (int p = p0 ; p < p1 ; p++) {
                    int row = Ai [p] ;
                    int sr = sub_idx [row] ;
                    if (sr >= 0) {
                        e->SubAi [sp] = sr ;
                        e->SubAxMap [sp] = p ;
                        if (sr == sc_col)
                            e->SubDiag [sc_col] = sp ;
                        sp++ ;
                    } else if (use_wake_scale) {
                        int row_rhs = (int) map [row + 1] ;
                        if (row_rhs > 0 && row_rhs < n_rhs && (!is_rail || !is_rail [row_rhs])) {
                            double aij = fabs (Ax_full [p]) ;
                            double aii = (Diag_full && Diag_full [row]) ? fabs (*Diag_full [row]) : 0.0 ;
                            double ratio = (aij > 0.0) ? ((aii > 0.0) ? (aij / aii) : 1.0) : 0.0 ;
                            if (is_periodic && is_replayed && col_rhs > 0 && col_rhs < n_rhs && is_replayed [col_rhs]) {
                                if (ratio < 0.05) ratio = 0.05 ;
                            } else if (is_periodic && ratio < 1.0e-4) {
                                ratio = 0.0 ;
                            }
                            if (ratio > 0.0) {
                                if (ratio > 1.0) ratio = 1.0 ;
                                if (ratio > sc->tmp_wake_scale [sc_col]) {
                                    sc->tmp_wake_scale [sc_col] = ratio ;
                                    sc->tmp_wake_mark [sc_col] = 1 ;
                                }
                            }
                        }
                    }
                    if (!col_is_rail_br) {
                        for (int r = 0 ; r < nr ; r++) {
                            if (row == rail_klu_row [r]) {
                                int rp = rail_pos [r]++ ;
                                e->RailFAxMap [rp] = p ;
                                e->RailFColRhs [rp] = col_rhs ;
                                break ;
                            }
                        }
                    }
                }
            } else {
                int col_is_rail = (is_rail && col_rhs > 0 && col_rhs < n_rhs && is_rail [col_rhs]) ? 1 : 0 ;
                for (int p = p0 ; p < p1 ; p++) {
                    int row = Ai [p] ;
                    int sr = sub_idx [row] ;
                    if (sr >= 0) {
                        e->BndRow [bp] = sr ;
                        e->BndColRhs [bp] = col_rhs ;
                        e->BndAxMap [bp] = p ;
                        bp++ ;
                        if (!use_wake_scale && !col_is_rail)
                            sc->tmp_wake_mark [sr] = 1 ;
                    }
                    if (!col_is_rail_br) {
                        for (int r = 0 ; r < nr ; r++) {
                            if (row == rail_klu_row [r]) {
                                int rp = rail_pos [r]++ ;
                                e->RailFAxMap [rp] = p ;
                                e->RailFColRhs [rp] = col_rhs ;
                                break ;
                            }
                        }
                    }
                }
            }
        }
        e->SubAp [nF] = sp ;
    }

    if (sc->mt_enable && (sub_nz + bnd_nz) >= sc->par_nz_thresh)
        klu_sub_build_csr (e) ;

    int n_wake = 0 ;
    for (int sf = 0 ; sf < nF ; sf++)
        if (sc->tmp_wake_mark [sf]) n_wake++ ;
    e->n_wake = n_wake ;
    e->WakeRhs = (int *) malloc ((size_t) (n_wake + 1) * sizeof (int)) ;
    e->WakeScale = use_wake_scale ? (double *) malloc ((size_t) (n_wake + 1) * sizeof (double)) : NULL ;
    if (!e->WakeRhs || (use_wake_scale && !e->WakeScale)) {
        e->valid = 1 ;
        klu_sub_free_entry (e) ;
        return 0 ;
    }
    int wi = 0 ;
    for (int sf = 0 ; sf < nF ; sf++) {
        if (sc->tmp_wake_mark [sf]) {
            e->WakeRhs [wi] = e->SubToRhs [sf] ;
            if (use_wake_scale)
                e->WakeScale [wi] = sc->tmp_wake_scale [sf] ;
            wi++ ;
        }
    }

    klu_defaults (&e->Common) ;
    e->Common.memgrow = km->KLUmatrixCommon->memgrow ;
#ifdef USE_OMP
    int prev_st_ana = g_klu_dd_sub_threads ;
    g_klu_dd_sub_threads = (nF < 4096) ? 1 : 0 ;
#endif
    e->Symbolic = klu_analyze (nF, e->SubAp, e->SubAi, &e->Common) ;
#ifdef USE_OMP
    g_klu_dd_sub_threads = prev_st_ana ;
#endif
    if (!e->Symbolic) {
        e->valid = 1 ;
        klu_sub_free_entry (e) ;
        return 0 ;
    }

    e->hash = h ;
    e->last_tick = sc->tick ;
    e->numeric_valid = 0 ;
    e->is_periodic = is_periodic ;
    e->valid = 1 ;
    sc->active = e ;

    if (n_fast_out) *n_fast_out = e->nF ;
    if (fast_rhs_out) *fast_rhs_out = e->SubToRhs ;
    if (same_as_prev_out) *same_as_prev_out = 0 ;
    return 1 ;
}

int
SMPkluSubPrepare (SMPmatrix *Matrix, const unsigned char *is_fast, int n_rhs,
                  const unsigned char *is_rail, const int *rail_nodes, int n_rails,
                  int max_nF, int *n_fast_out, const int **fast_rhs_out,
                  int *same_as_prev_out,
                  unsigned long long *cache_hits_out,
                  unsigned long long *cache_misses_out)
{
    return klu_sub_prepare_impl (Matrix, is_fast, NULL, 0, n_rhs, is_rail,
                                 rail_nodes, n_rails, max_nF, n_fast_out,
                                 fast_rhs_out, same_as_prev_out,
                                 cache_hits_out, cache_misses_out) ;
}

int
SMPkluSubGetCachedLu (SMPmatrix *Matrix, double *lu_ag0_out, double *lu_gmin_out)
{
    KLUmatrix *km = Matrix ? Matrix->SMPkluMatrix : NULL ;
    KLUsubCache *sc = km ? km->KLUmatrixSubCache : NULL ;
    KLUsubEntry *e = sc ? sc->active : NULL ;
    if (!e || !e->numeric_valid || !e->Numeric || !(e->lu_ag0 > 0.0))
        return 0 ;
    if (lu_ag0_out) *lu_ag0_out = e->lu_ag0 ;
    if (lu_gmin_out) *lu_gmin_out = e->lu_gmin ;
    return 1 ;
}

static void
klu_sub_refresh_base (KLUmatrix *km, KLUsubCache *sc, KLUsubEntry *e,
                      const double * restrict res_base, const double * restrict cap_unit,
                      const double * restrict lat_dc, const double * restrict lat_cap,
                      double ag0)
{
    int snz = e->sub_nz ;
    int bnz = e->bnd_nz ;
    int rtot = (e->n_rails > 0) ? e->rail_f_ptr [e->n_rails] : 0 ;
    int has_lat = (lat_dc != NULL && lat_cap != NULL) ? 1 : 0 ;
    int flags = (res_base != NULL ? 1 : 0) | (cap_unit != NULL ? 2 : 0) | (has_lat ? 4 : 0) ;

    if (e->base_valid && e->base_ag0 == ag0 &&
        e->base_lat_ops == km->KLUmatrixLatentOps &&
        e->base_lat_cnt == km->KLUmatrixLatentCount &&
        e->base_flags == flags)
    {
        return ;
    }

    const int * restrict smap = e->SubAxMap ;
    const int * restrict bmap = e->BndAxMap ;
    const int * restrict rmap = e->RailFAxMap ;
    double * restrict sbase = e->SubBaseAx ;
    double * restrict bbase = e->BndBaseAx ;
    double * restrict rbase = e->RailBaseAx ;
    int tot_nz = snz + bnz + rtot ;

#ifdef USE_OMP
    if (klu_sub_use_par (sc, tot_nz)) {
        int nt = klu_sub_par_threads (tot_nz, 4096) ;
        if (nt > 1) {
            #pragma omp parallel num_threads(nt)
            {
                ngspice_heal_thread_affinity () ;
                if (has_lat) {
                    if (res_base && cap_unit) {
                        #pragma omp for schedule(static) nowait
                        for (int k = 0 ; k < snz ; k++) {
                            int p = smap [k] ;
                            sbase [k] = (res_base [p] + lat_dc [p]) + ag0 * (cap_unit [p] + lat_cap [p]) ;
                        }
                        #pragma omp for schedule(static) nowait
                        for (int k = 0 ; k < bnz ; k++) {
                            int p = bmap [k] ;
                            bbase [k] = (res_base [p] + lat_dc [p]) + ag0 * (cap_unit [p] + lat_cap [p]) ;
                        }
                        #pragma omp for schedule(static) nowait
                        for (int k = 0 ; k < rtot ; k++) {
                            int p = rmap [k] ;
                            rbase [k] = (res_base [p] + lat_dc [p]) + ag0 * (cap_unit [p] + lat_cap [p]) ;
                        }
                    } else if (res_base) {
                        #pragma omp for schedule(static) nowait
                        for (int k = 0 ; k < snz ; k++) { int p = smap [k] ; sbase [k] = (res_base [p] + lat_dc [p]) + ag0 * lat_cap [p] ; }
                        #pragma omp for schedule(static) nowait
                        for (int k = 0 ; k < bnz ; k++) { int p = bmap [k] ; bbase [k] = (res_base [p] + lat_dc [p]) + ag0 * lat_cap [p] ; }
                        #pragma omp for schedule(static) nowait
                        for (int k = 0 ; k < rtot ; k++) { int p = rmap [k] ; rbase [k] = (res_base [p] + lat_dc [p]) + ag0 * lat_cap [p] ; }
                    } else if (cap_unit) {
                        #pragma omp for schedule(static) nowait
                        for (int k = 0 ; k < snz ; k++) { int p = smap [k] ; sbase [k] = lat_dc [p] + ag0 * (cap_unit [p] + lat_cap [p]) ; }
                        #pragma omp for schedule(static) nowait
                        for (int k = 0 ; k < bnz ; k++) { int p = bmap [k] ; bbase [k] = lat_dc [p] + ag0 * (cap_unit [p] + lat_cap [p]) ; }
                        #pragma omp for schedule(static) nowait
                        for (int k = 0 ; k < rtot ; k++) { int p = rmap [k] ; rbase [k] = lat_dc [p] + ag0 * (cap_unit [p] + lat_cap [p]) ; }
                    } else {
                        #pragma omp for schedule(static) nowait
                        for (int k = 0 ; k < snz ; k++) { int p = smap [k] ; sbase [k] = lat_dc [p] + ag0 * lat_cap [p] ; }
                        #pragma omp for schedule(static) nowait
                        for (int k = 0 ; k < bnz ; k++) { int p = bmap [k] ; bbase [k] = lat_dc [p] + ag0 * lat_cap [p] ; }
                        #pragma omp for schedule(static) nowait
                        for (int k = 0 ; k < rtot ; k++) { int p = rmap [k] ; rbase [k] = lat_dc [p] + ag0 * lat_cap [p] ; }
                    }
                } else if (res_base && cap_unit) {
                    #pragma omp for schedule(static) nowait
                    for (int k = 0 ; k < snz ; k++) { int p = smap [k] ; sbase [k] = res_base [p] + ag0 * cap_unit [p] ; }
                    #pragma omp for schedule(static) nowait
                    for (int k = 0 ; k < bnz ; k++) { int p = bmap [k] ; bbase [k] = res_base [p] + ag0 * cap_unit [p] ; }
                    #pragma omp for schedule(static) nowait
                    for (int k = 0 ; k < rtot ; k++) { int p = rmap [k] ; rbase [k] = res_base [p] + ag0 * cap_unit [p] ; }
                } else if (res_base) {
                    #pragma omp for schedule(static) nowait
                    for (int k = 0 ; k < snz ; k++) sbase [k] = res_base [smap [k]] ;
                    #pragma omp for schedule(static) nowait
                    for (int k = 0 ; k < bnz ; k++) bbase [k] = res_base [bmap [k]] ;
                    #pragma omp for schedule(static) nowait
                    for (int k = 0 ; k < rtot ; k++) rbase [k] = res_base [rmap [k]] ;
                } else if (cap_unit) {
                    #pragma omp for schedule(static) nowait
                    for (int k = 0 ; k < snz ; k++) sbase [k] = ag0 * cap_unit [smap [k]] ;
                    #pragma omp for schedule(static) nowait
                    for (int k = 0 ; k < bnz ; k++) bbase [k] = ag0 * cap_unit [bmap [k]] ;
                    #pragma omp for schedule(static) nowait
                    for (int k = 0 ; k < rtot ; k++) rbase [k] = ag0 * cap_unit [rmap [k]] ;
                } else {
                    #pragma omp for schedule(static) nowait
                    for (int k = 0 ; k < snz ; k++) sbase [k] = 0.0 ;
                    #pragma omp for schedule(static) nowait
                    for (int k = 0 ; k < bnz ; k++) bbase [k] = 0.0 ;
                    #pragma omp for schedule(static) nowait
                    for (int k = 0 ; k < rtot ; k++) rbase [k] = 0.0 ;
                }
            }
            e->base_ag0 = ag0 ;
            e->base_lat_ops = km->KLUmatrixLatentOps ;
            e->base_lat_cnt = km->KLUmatrixLatentCount ;
            e->base_flags = flags ;
            e->base_valid = 1 ;
            return ;
        }
    }
#else
    (void) sc ; (void) tot_nz ;
#endif

    if (has_lat) {
        if (res_base && cap_unit) {
            for (int k = 0 ; k < snz ; k++) {
                int p = smap [k] ;
                sbase [k] = (res_base [p] + lat_dc [p]) + ag0 * (cap_unit [p] + lat_cap [p]) ;
            }
            for (int k = 0 ; k < bnz ; k++) {
                int p = bmap [k] ;
                bbase [k] = (res_base [p] + lat_dc [p]) + ag0 * (cap_unit [p] + lat_cap [p]) ;
            }
            for (int k = 0 ; k < rtot ; k++) {
                int p = rmap [k] ;
                rbase [k] = (res_base [p] + lat_dc [p]) + ag0 * (cap_unit [p] + lat_cap [p]) ;
            }
        } else if (res_base) {
            for (int k = 0 ; k < snz ; k++) { int p = smap [k] ; sbase [k] = (res_base [p] + lat_dc [p]) + ag0 * lat_cap [p] ; }
            for (int k = 0 ; k < bnz ; k++) { int p = bmap [k] ; bbase [k] = (res_base [p] + lat_dc [p]) + ag0 * lat_cap [p] ; }
            for (int k = 0 ; k < rtot ; k++) { int p = rmap [k] ; rbase [k] = (res_base [p] + lat_dc [p]) + ag0 * lat_cap [p] ; }
        } else if (cap_unit) {
            for (int k = 0 ; k < snz ; k++) { int p = smap [k] ; sbase [k] = lat_dc [p] + ag0 * (cap_unit [p] + lat_cap [p]) ; }
            for (int k = 0 ; k < bnz ; k++) { int p = bmap [k] ; bbase [k] = lat_dc [p] + ag0 * (cap_unit [p] + lat_cap [p]) ; }
            for (int k = 0 ; k < rtot ; k++) { int p = rmap [k] ; rbase [k] = lat_dc [p] + ag0 * (cap_unit [p] + lat_cap [p]) ; }
        } else {
            for (int k = 0 ; k < snz ; k++) { int p = smap [k] ; sbase [k] = lat_dc [p] + ag0 * lat_cap [p] ; }
            for (int k = 0 ; k < bnz ; k++) { int p = bmap [k] ; bbase [k] = lat_dc [p] + ag0 * lat_cap [p] ; }
            for (int k = 0 ; k < rtot ; k++) { int p = rmap [k] ; rbase [k] = lat_dc [p] + ag0 * lat_cap [p] ; }
        }
    } else if (res_base && cap_unit) {
        for (int k = 0 ; k < snz ; k++) { int p = smap [k] ; sbase [k] = res_base [p] + ag0 * cap_unit [p] ; }
        for (int k = 0 ; k < bnz ; k++) { int p = bmap [k] ; bbase [k] = res_base [p] + ag0 * cap_unit [p] ; }
        for (int k = 0 ; k < rtot ; k++) { int p = rmap [k] ; rbase [k] = res_base [p] + ag0 * cap_unit [p] ; }
    } else if (res_base) {
        for (int k = 0 ; k < snz ; k++) sbase [k] = res_base [smap [k]] ;
        for (int k = 0 ; k < bnz ; k++) bbase [k] = res_base [bmap [k]] ;
        for (int k = 0 ; k < rtot ; k++) rbase [k] = res_base [rmap [k]] ;
    } else if (cap_unit) {
        for (int k = 0 ; k < snz ; k++) sbase [k] = ag0 * cap_unit [smap [k]] ;
        for (int k = 0 ; k < bnz ; k++) bbase [k] = ag0 * cap_unit [bmap [k]] ;
        for (int k = 0 ; k < rtot ; k++) rbase [k] = ag0 * cap_unit [rmap [k]] ;
    } else {
        memset (sbase, 0, (size_t) snz * sizeof (double)) ;
        memset (bbase, 0, (size_t) bnz * sizeof (double)) ;
        memset (rbase, 0, (size_t) rtot * sizeof (double)) ;
    }
    e->base_ag0 = ag0 ;
    e->base_lat_ops = km->KLUmatrixLatentOps ;
    e->base_lat_cnt = km->KLUmatrixLatentCount ;
    e->base_flags = flags ;
    e->base_valid = 1 ;
}

void
SMPkluSubInitLoad (SMPmatrix *Matrix, double * restrict ax_main, double * restrict rhs_main,
                   const double * restrict res_base, const double * restrict cap_unit,
                   const double * restrict cap_rhs, const double * restrict lat_dc,
                   const double * restrict lat_cap, const double * restrict lat_rhs_dc,
                   const double * restrict lat_rhs_cap, double ag0)
{
    KLUmatrix *km = Matrix->SMPkluMatrix ;
    KLUsubCache *sc = km ? km->KLUmatrixSubCache : NULL ;
    KLUsubEntry *e = sc ? sc->active : NULL ;
    if (!e) return ;
    e->rail_delta_valid = 0 ;

    const int * restrict smap = e->SubAxMap ;
    const int * restrict bmap = e->BndAxMap ;
    const int * restrict rmap = e->RailFAxMap ;
    const int * restrict frhs = e->SubToRhs ;
    int snz = e->sub_nz ;
    int bnz = e->bnd_nz ;
    int nF  = e->nF ;
    int rtot = (e->n_rails > 0) ? e->rail_f_ptr [e->n_rails] : 0 ;

    /* Cache linear+latent base values per (ag0, latent_ops, flags) so Newton iters 2..K
     * scatter from ONE contiguous L1/L2 buffer instead of 4 scattered full-matrix arrays! */
    klu_sub_refresh_base (km, sc, e, res_base, cap_unit, lat_dc, lat_cap, ag0) ;

    const double * restrict sbase = e->SubBaseAx ;
    const double * restrict bbase = e->BndBaseAx ;
    const double * restrict rbase = e->RailBaseAx ;

#ifdef USE_OMP
    int tot_work = snz + bnz + rtot + nF ;
    if (klu_sub_use_par (sc, tot_work)) {
        int nt = klu_sub_par_threads (tot_work, 4096) ;
        if (nt > 1) {
            #pragma omp parallel num_threads(nt)
            {
                ngspice_heal_thread_affinity () ;
                #pragma omp for schedule(static) nowait
                for (int k = 0 ; k < snz ; k++)
                    ax_main [smap [k]] = sbase [k] ;
                #pragma omp for schedule(static) nowait
                for (int k = 0 ; k < bnz ; k++)
                    ax_main [bmap [k]] = bbase [k] ;
                #pragma omp for schedule(static) nowait
                for (int k = 0 ; k < rtot ; k++)
                    ax_main [rmap [k]] = rbase [k] ;

                if (lat_rhs_dc && lat_rhs_cap) {
                    if (cap_rhs) {
                        #pragma omp for schedule(static) nowait
                        for (int sf = 0 ; sf < nF ; sf++) {
                            int f = frhs [sf] ;
                            rhs_main [f] = cap_rhs [f] + lat_rhs_dc [f] + ag0 * lat_rhs_cap [f] ;
                        }
                    } else {
                        #pragma omp for schedule(static) nowait
                        for (int sf = 0 ; sf < nF ; sf++) {
                            int f = frhs [sf] ;
                            rhs_main [f] = lat_rhs_dc [f] + ag0 * lat_rhs_cap [f] ;
                        }
                    }
                } else if (cap_rhs) {
                    #pragma omp for schedule(static) nowait
                    for (int sf = 0 ; sf < nF ; sf++) {
                        int f = frhs [sf] ;
                        rhs_main [f] = cap_rhs [f] ;
                    }
                } else {
                    #pragma omp for schedule(static) nowait
                    for (int sf = 0 ; sf < nF ; sf++)
                        rhs_main [frhs [sf]] = 0.0 ;
                }
            }
            ax_main [km->KLUmatrixNZ] = 0.0 ;
            for (int r = 0 ; r < e->n_rails ; r++) {
                int u = e->rail_node [r] ;
                double rval = (cap_rhs ? cap_rhs [u] : 0.0) ;
                if (lat_rhs_dc && lat_rhs_cap)
                    rval += lat_rhs_dc [u] + ag0 * lat_rhs_cap [u] ;
                rhs_main [u] = rval ;
            }
            return ;
        }
    }
#endif

    for (int k = 0 ; k < snz ; k++)
        ax_main [smap [k]] = sbase [k] ;
    for (int k = 0 ; k < bnz ; k++)
        ax_main [bmap [k]] = bbase [k] ;
    for (int k = 0 ; k < rtot ; k++)
        ax_main [rmap [k]] = rbase [k] ;
    ax_main [km->KLUmatrixNZ] = 0.0 ;

    /* Initialize ONLY fast RHS entries */
    if (lat_rhs_dc && lat_rhs_cap) {
        if (cap_rhs) {
            for (int sf = 0 ; sf < nF ; sf++) {
                int f = frhs [sf] ;
                rhs_main [f] = cap_rhs [f] + lat_rhs_dc [f] + ag0 * lat_rhs_cap [f] ;
            }
        } else {
            for (int sf = 0 ; sf < nF ; sf++) {
                int f = frhs [sf] ;
                rhs_main [f] = lat_rhs_dc [f] + ag0 * lat_rhs_cap [f] ;
            }
        }
    } else if (cap_rhs) {
        for (int sf = 0 ; sf < nF ; sf++) {
            int f = frhs [sf] ;
            rhs_main [f] = cap_rhs [f] ;
        }
    } else {
        for (int sf = 0 ; sf < nF ; sf++)
            rhs_main [frhs [sf]] = 0.0 ;
    }

    for (int r = 0 ; r < e->n_rails ; r++) {
        int u = e->rail_node [r] ;
        double rval = (cap_rhs ? cap_rhs [u] : 0.0) ;
        if (lat_rhs_dc && lat_rhs_cap)
            rval += lat_rhs_dc [u] + ag0 * lat_rhs_cap [u] ;
        rhs_main [u] = rval ;
    }
}

void
SMPkluSubInitLoadRhsOnly (SMPmatrix *Matrix, double * restrict rhs_main,
                          const double * restrict xold, double gmin,
                          const double * restrict res_base, const double * restrict cap_unit,
                          const double * restrict cap_rhs, const double * restrict lat_dc,
                          const double * restrict lat_cap, const double * restrict lat_rhs_dc,
                          const double * restrict lat_rhs_cap, double ag0)
{
    KLUmatrix *km = Matrix->SMPkluMatrix ;
    KLUsubCache *sc = km ? km->KLUmatrixSubCache : NULL ;
    KLUsubEntry *e = sc ? sc->active : NULL ;
    if (!e) return ;

    const int * restrict frhs = e->SubToRhs ;
    int bnz = e->bnd_nz ;
    int nF  = e->nF ;

    klu_sub_refresh_base (km, sc, e, res_base, cap_unit, lat_dc, lat_cap, ag0) ;

    const double * restrict sbase = e->SubBaseAx ;
    const double * restrict bbase = e->BndBaseAx ;
    const double * restrict rbase = e->RailBaseAx ;
    double * restrict srhs = e->SubRhs ;
    /* Note: during COMPFAST-Periodic, per_lat_begin_replay_step() has already
     * written W_P(phi(t)) into xold[p] for PER_LATENT nodes and kept live
     * CKTmrVmacro in xold[p] for DC_LATENT nodes, so reading xold directly is
     * 100% consistent with CKTload/BSIM4/CAP/DIODE and avoids stale v_dc_ref. */

#ifdef USE_OMP
    int snz = e->sub_nz ;
    if (klu_sub_use_par (sc, snz + bnz)) {
        if (!e->csr_built)
            klu_sub_build_csr (e) ;
        int nt = klu_sub_par_threads (snz + bnz, 4096) ;
        if (e->csr_built && nt > 1) {
            const int * restrict sub_rp   = e->SubRp ;
            const int * restrict sub_ccol = e->SubCsrCol ;
            const int * restrict sub_cpos = e->SubCsrPos ;
            const int * restrict bnd_rp   = e->BndRp ;
            const int * restrict bnd_ccol = e->BndCsrColRhs ;
            const int * restrict bnd_bidx = e->BndCsrBaseIdx ;
            int has_lat_rhs = (lat_rhs_dc != NULL && lat_rhs_cap != NULL) ? 1 : 0 ;

            #pragma omp parallel num_threads(nt)
            {
                ngspice_heal_thread_affinity () ;
                #pragma omp for schedule(guided, 256)
                for (int sf = 0 ; sf < nF ; sf++) {
                    int f = frhs [sf] ;
                    double val = cap_rhs ? cap_rhs [f] : 0.0 ;
                    if (has_lat_rhs)
                        val += lat_rhs_dc [f] + ag0 * lat_rhs_cap [f] ;
                    if (gmin != 0.0)
                        val -= gmin * xold [f] ;
                    int sp0 = sub_rp [sf], sp1 = sub_rp [sf + 1] ;
                    for (int p = sp0 ; p < sp1 ; p++)
                        val -= sbase [sub_cpos [p]] * xold [frhs [sub_ccol [p]]] ;
                    int bp0 = bnd_rp [sf], bp1 = bnd_rp [sf + 1] ;
                    for (int p = bp0 ; p < bp1 ; p++)
                        val -= bbase [bnd_bidx [p]] * xold [bnd_ccol [p]] ;
                    srhs [sf] = val ;
                    rhs_main [f] = val ;
                }
            }
            for (int r = 0 ; r < e->n_rails ; r++) {
                int u = e->rail_node [r] ;
                double rval = (cap_rhs ? cap_rhs [u] : 0.0) ;
                if (has_lat_rhs)
                    rval += lat_rhs_dc [u] + ag0 * lat_rhs_cap [u] ;
                int p0 = e->rail_f_ptr [r], p1 = e->rail_f_ptr [r + 1] ;
                int rlen = p1 - p0 ;
                if (rlen >= 16384 && klu_sub_use_par (sc, rlen)) {
                    double rsub = 0.0 ;
                    int rnt = klu_sub_par_threads (rlen, 4096) ;
                    const int * restrict rcol = e->RailFColRhs ;
                    #pragma omp parallel for schedule(static) num_threads(rnt) reduction(+:rsub)
                    for (int k = p0 ; k < p1 ; k++)
                        rsub += rbase [k] * xold [rcol [k]] ;
                    rval -= rsub ;
                } else {
                    for (int k = p0 ; k < p1 ; k++)
                        rval -= rbase [k] * xold [e->RailFColRhs [k]] ;
                }
                rhs_main [u] = rval ;
            }
            return ;
        }
    }
#endif

    if (lat_rhs_dc && lat_rhs_cap) {
        if (cap_rhs) {
            for (int sf = 0 ; sf < nF ; sf++) {
                int f = frhs [sf] ;
                srhs [sf] = cap_rhs [f] + lat_rhs_dc [f] + ag0 * lat_rhs_cap [f] ;
            }
        } else {
            for (int sf = 0 ; sf < nF ; sf++) {
                int f = frhs [sf] ;
                srhs [sf] = lat_rhs_dc [f] + ag0 * lat_rhs_cap [f] ;
            }
        }
    } else if (cap_rhs) {
        for (int sf = 0 ; sf < nF ; sf++)
            srhs [sf] = cap_rhs [frhs [sf]] ;
    } else {
        memset (srhs, 0, (size_t) nF * sizeof (double)) ;
    }

    if (gmin != 0.0) {
        for (int sf = 0 ; sf < nF ; sf++)
            srhs [sf] -= gmin * xold [frhs [sf]] ;
    }

    const int * restrict sap = e->SubAp ;
    const int * restrict sai = e->SubAi ;
    for (int j = 0 ; j < nF ; j++) {
        double xj = xold [frhs [j]] ;
        if (xj == 0.0) continue ;
        int p0 = sap [j], p1 = sap [j + 1] ;
        for (int p = p0 ; p < p1 ; p++)
            srhs [sai [p]] -= sbase [p] * xj ;
    }

    const int * restrict brow = e->BndRow ;
    const int * restrict bcol = e->BndColRhs ;
    for (int k = 0 ; k < bnz ; k++)
        srhs [brow [k]] -= bbase [k] * xold [bcol [k]] ;

    for (int sf = 0 ; sf < nF ; sf++)
        rhs_main [frhs [sf]] = srhs [sf] ;

    for (int r = 0 ; r < e->n_rails ; r++) {
        int u = e->rail_node [r] ;
        double rval = (cap_rhs ? cap_rhs [u] : 0.0) ;
        if (lat_rhs_dc && lat_rhs_cap)
            rval += lat_rhs_dc [u] + ag0 * lat_rhs_cap [u] ;
        int p0 = e->rail_f_ptr [r], p1 = e->rail_f_ptr [r + 1] ;
        for (int k = p0 ; k < p1 ; k++)
            rval -= rbase [k] * xold [e->RailFColRhs [k]] ;
        rhs_main [u] = rval ;
    }
}

int
SMPkluSubDeltaSolve (SMPmatrix *Matrix, const double MinusF[], double *dx_norm_out)
{
    KLUmatrix *km = Matrix ? Matrix->SMPkluMatrix : NULL ;
    KLUsubCache *sc = km ? km->KLUmatrixSubCache : NULL ;
    KLUsubEntry *e = sc ? sc->active : NULL ;
    if (!e || !e->Symbolic || !e->numeric_valid || !e->Numeric)
        return 0 ;

    int nF = e->nF ;
    const int * restrict frhs = e->SubToRhs ;
    double * restrict srhs = e->SubRhs ;

    for (int r = 0 ; r < e->n_rails ; r++)
        e->rail_saved_rhs [r] = MinusF [e->rail_node [r]] ;
    e->rail_delta_valid = 1 ;

#ifdef USE_OMP
    if (klu_sub_use_par (sc, nF)) {
        int nt = klu_sub_par_threads (nF, 4096) ;
        if (nt > 1) {
            #pragma omp parallel for schedule(static) num_threads(nt)
            for (int sf = 0 ; sf < nF ; sf++)
                srhs [sf] = MinusF [frhs [sf]] ;
        } else {
            for (int sf = 0 ; sf < nF ; sf++)
                srhs [sf] = MinusF [frhs [sf]] ;
        }
    } else
#endif
    {
        for (int sf = 0 ; sf < nF ; sf++)
            srhs [sf] = MinusF [frhs [sf]] ;
    }

#ifdef USE_OMP
    int prev_st = g_klu_dd_sub_threads ;
    g_klu_dd_sub_threads = (nF < 4096) ? 1 : 0 ;
#endif
    int ret = klu_solve (e->Symbolic, e->Numeric, nF, 1, srhs, &e->Common) ;
#ifdef USE_OMP
    g_klu_dd_sub_threads = prev_st ;
#endif
    if (ret == 0)
        return 0 ;

    double max_dx = 0.0 ;
#ifdef USE_OMP
    if (klu_sub_use_par (sc, nF)) {
        int nt = klu_sub_par_threads (nF, 4096) ;
        if (nt > 1) {
            int bad = 0 ;
            #pragma omp parallel for schedule(static) num_threads(nt) reduction(max:max_dx) reduction(|:bad)
            for (int j = 0 ; j < nF ; j++) {
                double a = fabs (srhs [j]) ;
                if (!(a < 1.0e100)) bad = 1 ;
                else if (a > max_dx) max_dx = a ;
            }
            if (bad) return 0 ;
            *dx_norm_out = max_dx ;
            return 1 ;
        }
    }
#endif
    for (int j = 0 ; j < nF ; j++) {
        double a = fabs (srhs [j]) ;
        if (!(a < 1.0e100))
            return 0 ;
        if (a > max_dx)
            max_dx = a ;
    }
    *dx_norm_out = max_dx ;
    return 1 ;
}

void
SMPkluSubDeltaCommit (SMPmatrix *Matrix, double RHS[], const double Xold[], int rhs_len)
{
    KLUmatrix *km = Matrix->SMPkluMatrix ;
    KLUsubCache *sc = km->KLUmatrixSubCache ;
    KLUsubEntry *e = sc->active ;
    int nF = e->nF ;
    const int * restrict frhs = e->SubToRhs ;
    const double * restrict srhs = e->SubRhs ;
#ifdef USE_OMP
    if (klu_sub_use_par (sc, rhs_len)) {
        int nt = klu_sub_par_threads (rhs_len, 8192) ;
        if (nt > 1) {
            #pragma omp parallel num_threads(nt)
            {
                ngspice_heal_thread_affinity () ;
                #pragma omp for schedule(static)
                for (int i = 0 ; i < rhs_len ; i++)
                    RHS [i] = Xold [i] ;
                #pragma omp for schedule(static)
                for (int sf = 0 ; sf < nF ; sf++) {
                    int idx = frhs [sf] ;
                    RHS [idx] = Xold [idx] + srhs [sf] ;
                }
            }
            return ;
        }
    }
#else
    (void) sc ;
#endif
    memcpy (RHS, Xold, (size_t) rhs_len * sizeof (double)) ;
    for (int sf = 0 ; sf < nF ; sf++)
        RHS [frhs [sf]] = Xold [frhs [sf]] + srhs [sf] ;
}

static int
klu_sub_solve_impl (SMPmatrix *Matrix, double RHS[], const double Xold[],
                    const double *Vreplay_ov, const unsigned char *IsRep_ov, int per_n_ov,
                    int rhs_len, double Gmin, double ag0, int iterno,
                    double prev_dx_norm, int chord_disabled,
                    double (*sec_fn)(void),
                    int *used_chord_out, double *dx_norm_out,
                    double *decomp_time_out, double *solve_time_out,
                    int *lu_valid_io, double *lu_ag0_io, double *lu_gmin_io,
                    int *chord_cnt_io)
{
    KLUmatrix *km = Matrix->SMPkluMatrix ;
    KLUsubCache *sc = km ? km->KLUmatrixSubCache : NULL ;
    KLUsubEntry *e = sc ? sc->active : NULL ;
    if (!e || !e->Symbolic)
        return E_SINGULAR ;

    int nF  = e->nF ;
    int snz = e->sub_nz ;
    int bnz = e->bnd_nz ;
    const double * restrict ax_main = km->KLUmatrixAx ;
    const int * restrict smap = e->SubAxMap ;
    const int * restrict frhs = e->SubToRhs ;
    double * restrict sax  = e->SubAx ;
    double * restrict srhs = e->SubRhs ;
    const int use_per = (Vreplay_ov != NULL && IsRep_ov != NULL && per_n_ov > 0) ? 1 : 0 ;
    const int use_per_scatter = (use_per && Vreplay_ov != Xold) ? 1 : 0 ;
    const double * restrict per_vr = use_per ? Vreplay_ov : NULL ;
    const unsigned char * restrict per_rep = use_per ? IsRep_ov : NULL ;
    const int per_n = use_per ? per_n_ov : 0 ;

    if (used_chord_out) *used_chord_out = 0 ;
    if (decomp_time_out) *decomp_time_out = 0.0 ;
    if (solve_time_out) *solve_time_out = 0.0 ;

    /* Save rail RHS before overwriting RHS with solution */
    e->rail_delta_valid = 0 ;
    for (int r = 0 ; r < e->n_rails ; r++)
        e->rail_saved_rhs [r] = RHS [e->rail_node [r]] ;

    int use_par_snz = klu_sub_use_par (sc, snz) ;
    int use_par_bnd = klu_sub_use_par (sc, nF + bnz) ;
    int use_par_rhs = klu_sub_use_par (sc, rhs_len) ;
#ifdef USE_OMP
    if ((use_par_snz || use_par_bnd) && !e->csr_built)
        klu_sub_build_csr (e) ;
#endif

    /* 1. Gather A_FF into SubAx (+ Gmin on diagonal if active) & check bit-exact reuse */
    uint64_t sax_diff = 0ULL ;
    {
        const uint64_t * restrict ax_u64 = (const uint64_t *) ax_main ;
        uint64_t * restrict sax_u64      = (uint64_t *) sax ;
#ifdef USE_OMP
        if (use_par_snz) {
            int nt = klu_sub_par_threads (snz, 4096) ;
            if (nt > 1) {
                #pragma omp parallel num_threads(nt) reduction(|:sax_diff)
                {
                    ngspice_heal_thread_affinity () ;
                    #pragma omp for schedule(static)
                    for (int k = 0 ; k < snz ; k++) {
                        uint64_t nv = ax_u64 [smap [k]] ;
                        sax_diff |= (nv ^ sax_u64 [k]) ;
                        sax_u64 [k] = nv ;
                    }
                    if (Gmin != 0.0) {
                        const int * restrict sdiag = e->SubDiag ;
                        #pragma omp for schedule(static)
                        for (int sf = 0 ; sf < nF ; sf++) {
                            int d = sdiag [sf] ;
                            if (d >= 0) sax [d] += Gmin ;
                        }
                    }
                }
            } else {
                for (int k = 0 ; k < snz ; k++) {
                    uint64_t nv = ax_u64 [smap [k]] ;
                    sax_diff |= (nv ^ sax_u64 [k]) ;
                    sax_u64 [k] = nv ;
                }
                if (Gmin != 0.0) {
                    const int * restrict sdiag = e->SubDiag ;
                    for (int sf = 0 ; sf < nF ; sf++) {
                        int d = sdiag [sf] ;
                        if (d >= 0) sax [d] += Gmin ;
                    }
                }
            }
        } else
#endif
        {
            for (int k = 0 ; k < snz ; k++) {
                uint64_t nv = ax_u64 [smap [k]] ;
                sax_diff |= (nv ^ sax_u64 [k]) ;
                sax_u64 [k] = nv ;
            }
            if (Gmin != 0.0) {
                const int * restrict sdiag = e->SubDiag ;
                for (int sf = 0 ; sf < nF ; sf++) {
                    int d = sdiag [sf] ;
                    if (d >= 0) sax [d] += Gmin ;
                }
            }
        }
    }
    if (sax_diff != 0ULL || Gmin != 0.0 || e->sax_factored_gmin != 0.0)
        e->sax_factored_valid = 0 ;

    /* 2. Build effective RHS: b_eff = b_F - A_FS * x_S (or A_AP * W_P(phi)) */
#ifdef USE_OMP
    if (use_par_bnd && e->csr_built) {
        int nt = klu_sub_par_threads (nF + bnz, 4096) ;
        if (nt > 1) {
            const int * restrict bnd_rp   = e->BndRp ;
            const int * restrict bnd_ccol = e->BndCsrColRhs ;
            const int * restrict bnd_amap = e->BndCsrAxMap ;
            if (__builtin_expect (use_per, 0)) {
                #pragma omp parallel for schedule(guided, 256) num_threads(nt)
                for (int sf = 0 ; sf < nF ; sf++) {
                    double val = RHS [frhs [sf]] ;
                    int bp0 = bnd_rp [sf], bp1 = bnd_rp [sf + 1] ;
                    for (int p = bp0 ; p < bp1 ; p++) {
                        int u = bnd_ccol [p] ;
                        double xu = (u > 0 && u < per_n && per_rep [u]) ? per_vr [u] : Xold [u] ;
                        val -= ax_main [bnd_amap [p]] * xu ;
                    }
                    srhs [sf] = val ;
                }
            } else {
                #pragma omp parallel for schedule(guided, 256) num_threads(nt)
                for (int sf = 0 ; sf < nF ; sf++) {
                    double val = RHS [frhs [sf]] ;
                    int bp0 = bnd_rp [sf], bp1 = bnd_rp [sf + 1] ;
                    for (int p = bp0 ; p < bp1 ; p++)
                        val -= ax_main [bnd_amap [p]] * Xold [bnd_ccol [p]] ;
                    srhs [sf] = val ;
                }
            }
        } else {
            for (int sf = 0 ; sf < nF ; sf++)
                srhs [sf] = RHS [frhs [sf]] ;
            const int * restrict brow = e->BndRow ;
            const int * restrict bcol = e->BndColRhs ;
            const int * restrict bmap = e->BndAxMap ;
            if (__builtin_expect (use_per, 0)) {
                for (int k = 0 ; k < bnz ; k++) {
                    int u = bcol [k] ;
                    double xu = (u > 0 && u < per_n && per_rep [u]) ? per_vr [u] : Xold [u] ;
                    srhs [brow [k]] -= ax_main [bmap [k]] * xu ;
                }
            } else {
                for (int k = 0 ; k < bnz ; k++)
                    srhs [brow [k]] -= ax_main [bmap [k]] * Xold [bcol [k]] ;
            }
        }
    } else
#endif
    {
        for (int sf = 0 ; sf < nF ; sf++)
            srhs [sf] = RHS [frhs [sf]] ;
        const int * restrict brow = e->BndRow ;
        const int * restrict bcol = e->BndColRhs ;
        const int * restrict bmap = e->BndAxMap ;
        if (__builtin_expect (use_per, 0)) {
            for (int k = 0 ; k < bnz ; k++) {
                int u = bcol [k] ;
                double xu = (u > 0 && u < per_n && per_rep [u]) ? per_vr [u] : Xold [u] ;
                srhs [brow [k]] -= ax_main [bmap [k]] * xu ;
            }
        } else {
            for (int k = 0 ; k < bnz ; k++)
                srhs [brow [k]] -= ax_main [bmap [k]] * Xold [bcol [k]] ;
        }
    }

    /* 3. Optional Submatrix Shamanskii Chord Newton (+ Phase-Indexed Periodic LU Checkout) */
    int per_lu_active = 0 ;
    int per_lu_pb = -1 ;
    int per_lu_checked_out = 0 ;
#if NGSPICE_OPT_LATENCY_PERIODIC
    if (sc && sc->per_lu_enable && sc->per_lu_bucket >= 0 && sc->per_lu_nbuckets > 0 &&
        e->is_periodic && !e->per_lu_disabled && e->nF <= 4096)
    {
        if (iterno == 1)
            e->per_sub_steps++ ;
        /* Only activate multi-bucket Phase-LU on proven repeating compact periodic submatrices
         * (nF <= 4096, e.g. ti12/sdm16/sar12/pll; avoids klu_factor() miss overhead on 20k+ SLS!). */
        if (e->per_sub_steps >= 8) {
            if (!e->PerLu) {
                int cap = sc->per_lu_nbuckets ;
                if (cap > KLU_PER_LU_MAX_BUCKETS) cap = KLU_PER_LU_MAX_BUCKETS ;
                if (e->sub_nz > 150000 && cap > 16) cap = 16 ;
                if (cap < 1) cap = 1 ;
                e->PerLu = (KLUperLuSlot *) calloc ((size_t) cap, sizeof (KLUperLuSlot)) ;
                if (e->PerLu) {
                    e->per_lu_cap = cap ;
                    e->cur_per_bucket = -1 ;
                }
            }
            if (e->PerLu && e->per_lu_cap > 0) {
                per_lu_active = 1 ;
                per_lu_pb = klu_per_lu_map_bucket (sc->per_lu_bucket, sc->per_lu_nbuckets, e->per_lu_cap) ;
                if (e->cur_per_bucket == per_lu_pb && e->numeric_valid && e->Numeric) {
                    per_lu_checked_out = 1 ;
                } else if (per_lu_pb >= 0 && per_lu_pb < e->per_lu_cap &&
                           e->PerLu [per_lu_pb].valid && e->PerLu [per_lu_pb].Numeric &&
                           e->PerLu [per_lu_pb].lu_gmin == Gmin)
                {
                    /* Park outgoing bucket's Numeric before checking out target phase bucket */
                    if (e->Numeric) {
                        if (e->cur_per_bucket >= 0 && e->cur_per_bucket < e->per_lu_cap && e->numeric_valid) {
                            int old_b = e->cur_per_bucket ;
                            if (e->PerLu [old_b].Numeric)
                                klu_free_numeric (&e->PerLu [old_b].Numeric, &e->Common) ;
                            e->PerLu [old_b].Numeric = e->Numeric ;
                            e->PerLu [old_b].lu_ag0  = e->lu_ag0 ;
                            e->PerLu [old_b].lu_gmin = e->lu_gmin ;
                            e->PerLu [old_b].valid   = 1 ;
                        } else {
                            klu_free_numeric (&e->Numeric, &e->Common) ;
                        }
                    }
                    e->Numeric              = e->PerLu [per_lu_pb].Numeric ;
                    e->lu_ag0               = e->PerLu [per_lu_pb].lu_ag0 ;
                    e->lu_gmin              = e->PerLu [per_lu_pb].lu_gmin ;
                    e->PerLu [per_lu_pb].Numeric = NULL ;
                    e->PerLu [per_lu_pb].valid   = 0 ;
                    e->numeric_valid        = 1 ;
                    e->sax_factored_valid   = 0 ;
                    e->cur_per_bucket       = per_lu_pb ;
                    per_lu_checked_out      = 1 ;
                    if (lu_valid_io)  *lu_valid_io  = 1 ;
                    if (lu_ag0_io)    *lu_ag0_io    = e->lu_ag0 ;
                    if (lu_gmin_io)   *lu_gmin_io   = e->lu_gmin ;
                    if (chord_cnt_io) *chord_cnt_io = 0 ;
                }
            }
        }
    }
#endif
    {
        int is_ef = (int) km->KLUmatrixExpFast ;
        int vlsi_sub = (is_ef && km->KLUmatrixN >= 10000) ;
        int exp_med_sub = (is_ef && !vlsi_sub && km->KLUmatrixN >= 2500) ;
        int max_c = (vlsi_sub || exp_med_sub || per_lu_checked_out) ? 16 : 8 ;
        double lu_ag0 = lu_ag0_io ? *lu_ag0_io : 0.0 ;
        int ag0_ok = per_lu_checked_out
            ? (lu_ag0 > 0.0 && ag0 >= 0.50 * lu_ag0 && ag0 <= 2.00 * lu_ag0)
            : (vlsi_sub
               ? (lu_ag0 > 0.0 && ag0 >= 0.75 * lu_ag0 && ag0 <= 1.33 * lu_ag0)
               : (exp_med_sub
                  ? (lu_ag0 > 0.0 && ag0 >= 0.85 * lu_ag0 && ag0 <= 1.18 * lu_ag0)
                  : (lu_ag0 == ag0))) ;
        int iter_ok = vlsi_sub
            ? (iterno == 1 || prev_dx_norm <= 0.50)
            : ((exp_med_sub || per_lu_checked_out)
               ? (iterno == 1 || prev_dx_norm <= 0.065)
               : (iterno >= 2 && prev_dx_norm <= 0.05)) ;
        if (!chord_disabled && iter_ok && e->numeric_valid && e->Numeric &&
            lu_valid_io && *lu_valid_io && ag0_ok &&
            lu_gmin_io && *lu_gmin_io == Gmin &&
            chord_cnt_io && *chord_cnt_io < max_c)
        {
            double t0 = sec_fn ? sec_fn () : 0.0 ;
            /* Residual r = b_eff - A_FF * x_F_old */
#ifdef USE_OMP
            if (use_par_snz && e->csr_built) {
                int nt = klu_sub_par_threads (snz, 4096) ;
                if (nt > 1) {
                    const int * restrict sub_rp   = e->SubRp ;
                    const int * restrict sub_ccol = e->SubCsrCol ;
                    const int * restrict sub_cpos = e->SubCsrPos ;
                    #pragma omp parallel for schedule(guided, 256) num_threads(nt)
                    for (int sf = 0 ; sf < nF ; sf++) {
                        double val = srhs [sf] ;
                        int sp0 = sub_rp [sf], sp1 = sub_rp [sf + 1] ;
                        for (int p = sp0 ; p < sp1 ; p++)
                            val -= sax [sub_cpos [p]] * Xold [frhs [sub_ccol [p]]] ;
                        srhs [sf] = val ;
                    }
                } else {
                    const int * restrict sap = e->SubAp ;
                    const int * restrict sai = e->SubAi ;
                    for (int j = 0 ; j < nF ; j++) {
                        double xj = Xold [frhs [j]] ;
                        if (xj == 0.0) continue ;
                        int p0 = sap [j], p1 = sap [j + 1] ;
                        for (int p = p0 ; p < p1 ; p++)
                            srhs [sai [p]] -= sax [p] * xj ;
                    }
                }
            } else
#endif
            {
                const int * restrict sap = e->SubAp ;
                const int * restrict sai = e->SubAi ;
                for (int j = 0 ; j < nF ; j++) {
                    double xj = Xold [frhs [j]] ;
                    if (xj == 0.0) continue ;
                    int p0 = sap [j], p1 = sap [j + 1] ;
                    for (int p = p0 ; p < p1 ; p++)
                        srhs [sai [p]] -= sax [p] * xj ;
                }
            }
#ifdef USE_OMP
            int prev_st_ch = g_klu_dd_sub_threads ;
            g_klu_dd_sub_threads = (nF < 4096) ? 1 : 0 ;
#endif
            int ret = klu_solve (e->Symbolic, e->Numeric, nF, 1, srhs, &e->Common) ;
#ifdef USE_OMP
            g_klu_dd_sub_threads = prev_st_ch ;
#endif
            if (ret != 0) {
                double max_dx = 0.0 ;
                int ok = 1 ;
#ifdef USE_OMP
                if (klu_sub_use_par (sc, nF)) {
                    int nt = klu_sub_par_threads (nF, 4096) ;
                    if (nt > 1) {
                        int bad = 0 ;
                        #pragma omp parallel for schedule(static) num_threads(nt) reduction(max:max_dx) reduction(|:bad)
                        for (int j = 0 ; j < nF ; j++) {
                            double a = fabs (srhs [j]) ;
                            if (!(a < 1.0e100)) bad = 1 ;
                            else if (a > max_dx) max_dx = a ;
                        }
                        if (bad) ok = 0 ;
                    } else {
                        for (int j = 0 ; j < nF ; j++) {
                            double a = fabs (srhs [j]) ;
                            if (!(a < 1.0e100)) { ok = 0 ; break ; }
                            if (a > max_dx) max_dx = a ;
                        }
                    }
                } else
#endif
                {
                    for (int j = 0 ; j < nF ; j++) {
                        double a = fabs (srhs [j]) ;
                        if (!(a < 1.0e100)) { ok = 0 ; break ; }
                        if (a > max_dx) max_dx = a ;
                    }
                }
                int accept = 0 ;
                if (ok) {
                    if (vlsi_sub) {
                        accept = (iterno == 1)
                            ? (max_dx < 0.05)
                            : (max_dx < 0.30 && (max_dx <= 0.65 * prev_dx_norm || max_dx <= 1.0e-4)) ;
                    } else if (exp_med_sub) {
                        accept = (iterno == 1)
                            ? (max_dx < 0.018)
                            : (max_dx < 0.045 && (max_dx <= 0.35 * prev_dx_norm || max_dx <= 5.0e-5)) ;
                    } else if (per_lu_checked_out && iterno == 1) {
                        accept = (max_dx < 0.015) ;
                    } else {
                        /* Require strict contraction in default mode (prevent stiff-LU false convergence) */
                        accept = (max_dx < 0.04 && max_dx <= 0.35 * prev_dx_norm) ;
                    }
                }
                if (accept) {
#ifdef USE_OMP
                    if (use_par_rhs) {
                        int nt = klu_sub_par_threads (rhs_len, 8192) ;
                        if (nt > 1) {
                            #pragma omp parallel num_threads(nt)
                            {
                                ngspice_heal_thread_affinity () ;
                                if (__builtin_expect (use_per_scatter, 0)) {
                                    #pragma omp for schedule(static)
                                    for (int i = 0 ; i < rhs_len ; i++)
                                        RHS [i] = (i > 0 && i < per_n && per_rep [i]) ? per_vr [i] : Xold [i] ;
                                } else {
                                    #pragma omp for schedule(static)
                                    for (int i = 0 ; i < rhs_len ; i++)
                                        RHS [i] = Xold [i] ;
                                }
                                #pragma omp for schedule(static)
                                for (int sf = 0 ; sf < nF ; sf++) {
                                    int idx = frhs [sf] ;
                                    RHS [idx] = Xold [idx] + srhs [sf] ;
                                }
                            }
                        } else {
                            if (__builtin_expect (use_per_scatter, 0)) {
                                for (int i = 0 ; i < rhs_len ; i++)
                                    RHS [i] = (i > 0 && i < per_n && per_rep [i]) ? per_vr [i] : Xold [i] ;
                            } else {
                                memcpy (RHS, Xold, (size_t) rhs_len * sizeof (double)) ;
                            }
                            for (int sf = 0 ; sf < nF ; sf++)
                                RHS [frhs [sf]] = Xold [frhs [sf]] + srhs [sf] ;
                        }
                    } else
#endif
                    {
                        if (__builtin_expect (use_per_scatter, 0)) {
                            for (int i = 0 ; i < rhs_len ; i++)
                                RHS [i] = (i > 0 && i < per_n && per_rep [i]) ? per_vr [i] : Xold [i] ;
                        } else {
                            memcpy (RHS, Xold, (size_t) rhs_len * sizeof (double)) ;
                        }
                        for (int sf = 0 ; sf < nF ; sf++)
                            RHS [frhs [sf]] = Xold [frhs [sf]] + srhs [sf] ;
                    }
                    if (solve_time_out && sec_fn) *solve_time_out = sec_fn () - t0 ;
                    if (used_chord_out) *used_chord_out = 1 ;
                    if (dx_norm_out) *dx_norm_out = max_dx ;
                    (*chord_cnt_io)++ ;
#if NGSPICE_OPT_LATENCY_PERIODIC
                    if (per_lu_active) {
                        sc->per_lu_hits++ ;
                        e->per_lu_hits++ ;
                    }
#endif
                    return spOKAY ;
                }
            }
            /* Chord did not contract enough: rebuild b_eff and fall through to refactor */
#ifdef USE_OMP
            if (use_par_bnd && e->csr_built) {
                int nt = klu_sub_par_threads (nF + bnz, 4096) ;
                if (nt > 1) {
                    const int * restrict bnd_rp   = e->BndRp ;
                    const int * restrict bnd_ccol = e->BndCsrColRhs ;
                    const int * restrict bnd_amap = e->BndCsrAxMap ;
                    if (__builtin_expect (use_per, 0)) {
                        #pragma omp parallel for schedule(guided, 256) num_threads(nt)
                        for (int sf = 0 ; sf < nF ; sf++) {
                            double val = RHS [frhs [sf]] ;
                            int bp0 = bnd_rp [sf], bp1 = bnd_rp [sf + 1] ;
                            for (int p = bp0 ; p < bp1 ; p++) {
                                int u = bnd_ccol [p] ;
                                double xu = (u > 0 && u < per_n && per_rep [u]) ? per_vr [u] : Xold [u] ;
                                val -= ax_main [bnd_amap [p]] * xu ;
                            }
                            srhs [sf] = val ;
                        }
                    } else {
                        #pragma omp parallel for schedule(guided, 256) num_threads(nt)
                        for (int sf = 0 ; sf < nF ; sf++) {
                            double val = RHS [frhs [sf]] ;
                            int bp0 = bnd_rp [sf], bp1 = bnd_rp [sf + 1] ;
                            for (int p = bp0 ; p < bp1 ; p++)
                                val -= ax_main [bnd_amap [p]] * Xold [bnd_ccol [p]] ;
                            srhs [sf] = val ;
                        }
                    }
                } else {
                    for (int sf = 0 ; sf < nF ; sf++)
                        srhs [sf] = RHS [frhs [sf]] ;
                    const int * restrict brow = e->BndRow ;
                    const int * restrict bcol = e->BndColRhs ;
                    const int * restrict bmap = e->BndAxMap ;
                    if (__builtin_expect (use_per, 0)) {
                        for (int k = 0 ; k < bnz ; k++) {
                            int u = bcol [k] ;
                            double xu = (u > 0 && u < per_n && per_rep [u]) ? per_vr [u] : Xold [u] ;
                            srhs [brow [k]] -= ax_main [bmap [k]] * xu ;
                        }
                    } else {
                        for (int k = 0 ; k < bnz ; k++)
                            srhs [brow [k]] -= ax_main [bmap [k]] * Xold [bcol [k]] ;
                    }
                }
            } else
#endif
            {
                for (int sf = 0 ; sf < nF ; sf++)
                    srhs [sf] = RHS [frhs [sf]] ;
                const int * restrict brow = e->BndRow ;
                const int * restrict bcol = e->BndColRhs ;
                const int * restrict bmap = e->BndAxMap ;
                if (__builtin_expect (use_per, 0)) {
                    for (int k = 0 ; k < bnz ; k++) {
                        int u = bcol [k] ;
                        double xu = (u > 0 && u < per_n && per_rep [u]) ? per_vr [u] : Xold [u] ;
                        srhs [brow [k]] -= ax_main [bmap [k]] * xu ;
                    }
                } else {
                    for (int k = 0 ; k < bnz ; k++)
                        srhs [brow [k]] -= ax_main [bmap [k]] * Xold [bcol [k]] ;
                }
            }
        }
    }

    /* 4. Refactor or Factor the small nF x nF submatrix */
#if NGSPICE_OPT_LATENCY_PERIODIC
    if (per_lu_active) {
        sc->per_lu_misses++ ;
        e->per_lu_misses++ ;
        /* Auto-throttle if hit rate stays below ~16.7% after 32 misses (frees parked LUs cleanly!) */
        if (e->per_lu_misses >= 32 && e->per_lu_hits * 5 < e->per_lu_misses) {
            if (e->PerLu) {
                for (int b = 0 ; b < e->per_lu_cap ; b++) {
                    if (e->PerLu [b].Numeric)
                        klu_free_numeric (&e->PerLu [b].Numeric, &e->Common) ;
                }
                free (e->PerLu) ;
                e->PerLu = NULL ;
                e->per_lu_cap = 0 ;
            }
            e->cur_per_bucket = -1 ;
            e->per_lu_disabled = 1 ;
            per_lu_active = 0 ;
        } else if (!per_lu_checked_out && e->numeric_valid && e->Numeric &&
                   e->cur_per_bucket >= 0 && e->cur_per_bucket < e->per_lu_cap &&
                   e->cur_per_bucket != per_lu_pb)
        {
            /* Park outgoing bucket's Numeric so we don't clobber its cached factorization */
            int old_b = e->cur_per_bucket ;
            if (e->PerLu [old_b].Numeric)
                klu_free_numeric (&e->PerLu [old_b].Numeric, &e->Common) ;
            e->PerLu [old_b].Numeric = e->Numeric ;
            e->PerLu [old_b].lu_ag0  = e->lu_ag0 ;
            e->PerLu [old_b].lu_gmin = e->lu_gmin ;
            e->PerLu [old_b].valid   = 1 ;
            e->Numeric = NULL ;
            e->numeric_valid = 0 ;
            e->sax_factored_valid = 0 ;
            e->cur_per_bucket = -1 ;
        }
    }
#else
    (void) per_lu_active ; (void) per_lu_pb ; (void) per_lu_checked_out ;
#endif
    double t0 = sec_fn ? sec_fn () : 0.0 ;
#ifdef USE_OMP
    int prev_st_fac = g_klu_dd_sub_threads ;
    g_klu_dd_sub_threads = (nF < 4096) ? 1 : 0 ;
#endif
    int fac_ok = 0 ;
    if (e->numeric_valid && e->Numeric &&
        e->sax_factored_valid && Gmin == 0.0 && e->sax_factored_gmin == 0.0 &&
        sax_diff == 0ULL)
    {
        fac_ok = 1 ;
    }
    else if (e->numeric_valid && e->Numeric) {
        e->sax_factored_valid = 0 ;
        fac_ok = klu_refactor (e->SubAp, e->SubAi, sax, e->Symbolic, e->Numeric, &e->Common) ;
        if (!fac_ok || e->Common.status == KLU_SINGULAR) {
            klu_free_numeric (&e->Numeric, &e->Common) ;
            e->numeric_valid = 0 ;
            fac_ok = 0 ;
        } else {
            e->sax_factored_valid = (Gmin == 0.0) ? 1 : 0 ;
            e->sax_factored_gmin  = Gmin ;
        }
    }
    if (!fac_ok) {
        e->sax_factored_valid = 0 ;
        e->Numeric = klu_factor (e->SubAp, e->SubAi, sax, e->Symbolic, &e->Common) ;
        if (!e->Numeric || e->Common.status == KLU_SINGULAR || e->Common.status < KLU_OK) {
            if (e->Numeric)
                klu_free_numeric (&e->Numeric, &e->Common) ;
            e->numeric_valid = 0 ;
#ifdef USE_OMP
            g_klu_dd_sub_threads = prev_st_fac ;
#endif
            if (lu_valid_io) *lu_valid_io = 0 ;
            if (decomp_time_out && sec_fn) *decomp_time_out = sec_fn () - t0 ;
            return E_SINGULAR ;
        }
        e->numeric_valid = 1 ;
        e->sax_factored_valid = (Gmin == 0.0) ? 1 : 0 ;
        e->sax_factored_gmin  = Gmin ;
#if defined(KLU_JIT_X64_AVAILABLE)
        klu_jit_mark_submatrix (e->Numeric) ;
#endif
    }
    double t1 = sec_fn ? sec_fn () : 0.0 ;
    if (decomp_time_out) *decomp_time_out = t1 - t0 ;

    if (lu_valid_io) *lu_valid_io = 1 ;
    if (lu_ag0_io) *lu_ag0_io = ag0 ;
    if (lu_gmin_io) *lu_gmin_io = Gmin ;
    if (chord_cnt_io) *chord_cnt_io = 0 ;
    e->lu_ag0 = ag0 ;
    e->lu_gmin = Gmin ;
#if NGSPICE_OPT_LATENCY_PERIODIC
    if (per_lu_active && per_lu_pb >= 0 && per_lu_pb < e->per_lu_cap)
        e->cur_per_bucket = per_lu_pb ;
#endif

    /* 5. Backsolve nF x nF system (with 1-step IR if parallel KLU approx refactor active) */
#if defined(USE_OMP) && NGSPICE_OPT_KLU_PAR
    int need_sub_ir = (nF >= 4096 && klu_par_refactor_is_approx (e->Numeric)) ? 1 : 0 ;
    if (need_sub_ir) {
        if (!e->IrBsave) e->IrBsave = (double *) malloc ((size_t) nF * sizeof (double)) ;
        if (!e->IrRes)   e->IrRes   = (double *) malloc ((size_t) nF * sizeof (double)) ;
        if (e->IrBsave && e->IrRes)
            memcpy (e->IrBsave, srhs, (size_t) nF * sizeof (double)) ;
        else
            need_sub_ir = 0 ;
    }
#endif
    int sret = klu_solve (e->Symbolic, e->Numeric, nF, 1, srhs, &e->Common) ;
#if defined(USE_OMP) && NGSPICE_OPT_KLU_PAR
    if (sret != 0 && need_sub_ir) {
        double * restrict rbuf = e->IrRes ;
        const double * restrict bsv = e->IrBsave ;
        if (e->csr_built && use_par_snz) {
            int nt = klu_sub_par_threads (snz, 4096) ;
            const int * restrict sub_rp   = e->SubRp ;
            const int * restrict sub_ccol = e->SubCsrCol ;
            const int * restrict sub_cpos = e->SubCsrPos ;
            #pragma omp parallel for schedule(guided, 256) num_threads(nt)
            for (int sf = 0 ; sf < nF ; sf++) {
                double rv = bsv [sf] ;
                for (int p = sub_rp [sf] ; p < sub_rp [sf + 1] ; p++)
                    rv -= sax [sub_cpos [p]] * srhs [sub_ccol [p]] ;
                rbuf [sf] = rv ;
            }
        } else {
            memcpy (rbuf, bsv, (size_t) nF * sizeof (double)) ;
            const int * restrict sap = e->SubAp ;
            const int * restrict sai = e->SubAi ;
            for (int j = 0 ; j < nF ; j++) {
                double xj = srhs [j] ;
                if (xj == 0.0) continue ;
                for (int p = sap [j] ; p < sap [j + 1] ; p++)
                    rbuf [sai [p]] -= sax [p] * xj ;
            }
        }
        if (klu_solve (e->Symbolic, e->Numeric, nF, 1, rbuf, &e->Common) != 0) {
            for (int sf = 0 ; sf < nF ; sf++)
                srhs [sf] += rbuf [sf] ;
        }
    }
#endif
#ifdef USE_OMP
    g_klu_dd_sub_threads = prev_st_fac ;
#endif
    if (sret == 0) {
        if (solve_time_out && sec_fn) *solve_time_out = sec_fn () - t1 ;
        return E_SINGULAR ;
    }

    /* 6. Scatter fast solution while keeping slow/periodic nodes exact */
    double max_dx = 0.0 ;
#ifdef USE_OMP
    if (use_par_rhs) {
        int nt = klu_sub_par_threads (rhs_len, 8192) ;
        if (nt > 1) {
            int bad = 0 ;
            #pragma omp parallel num_threads(nt) reduction(max:max_dx) reduction(|:bad)
            {
                ngspice_heal_thread_affinity () ;
                if (__builtin_expect (use_per_scatter, 0)) {
                    #pragma omp for schedule(static)
                    for (int i = 0 ; i < rhs_len ; i++)
                        RHS [i] = (i > 0 && i < per_n && per_rep [i]) ? per_vr [i] : Xold [i] ;
                } else {
                    #pragma omp for schedule(static)
                    for (int i = 0 ; i < rhs_len ; i++)
                        RHS [i] = Xold [i] ;
                }
                #pragma omp for schedule(static)
                for (int sf = 0 ; sf < nF ; sf++) {
                    int idx = frhs [sf] ;
                    double v = srhs [sf] ;
                    if (!(fabs (v) < 1.0e100)) {
                        bad = 1 ;
                    } else {
                        double d = fabs (v - Xold [idx]) ;
                        if (d > max_dx) max_dx = d ;
                        RHS [idx] = v ;
                    }
                }
            }
            if (bad) {
                if (solve_time_out && sec_fn) *solve_time_out = sec_fn () - t1 ;
                return E_SINGULAR ;
            }
            if (solve_time_out && sec_fn) *solve_time_out = sec_fn () - t1 ;
            if (dx_norm_out) *dx_norm_out = max_dx ;
            return spOKAY ;
        }
    }
#else
    (void) use_par_snz ; (void) use_par_bnd ; (void) use_par_rhs ;
#endif
    if (__builtin_expect (use_per_scatter, 0)) {
        for (int i = 0 ; i < rhs_len ; i++)
            RHS [i] = (i > 0 && i < per_n && per_rep [i]) ? per_vr [i] : Xold [i] ;
    } else {
        memcpy (RHS, Xold, (size_t) rhs_len * sizeof (double)) ;
    }
    for (int sf = 0 ; sf < nF ; sf++) {
        int idx = frhs [sf] ;
        double v = srhs [sf] ;
        if (!(fabs (v) < 1.0e100)) {
            if (solve_time_out && sec_fn) *solve_time_out = sec_fn () - t1 ;
            return E_SINGULAR ;
        }
        double d = fabs (v - Xold [idx]) ;
        if (d > max_dx) max_dx = d ;
        RHS [idx] = v ;
    }
    if (solve_time_out && sec_fn) *solve_time_out = sec_fn () - t1 ;
    if (dx_norm_out) *dx_norm_out = max_dx ;
    return spOKAY ;
}

int
SMPkluSubSolve (SMPmatrix *Matrix, double RHS[], const double Xold[],
                int rhs_len, double Gmin, double ag0, int iterno,
                double prev_dx_norm, int chord_disabled,
                double (*sec_fn)(void),
                int *used_chord_out, double *dx_norm_out,
                double *decomp_time_out, double *solve_time_out,
                int *lu_valid_io, double *lu_ag0_io, double *lu_gmin_io,
                int *chord_cnt_io)
{
    /* During COMPFAST-Periodic, per_lat_begin_replay_step() has already populated
     * Xold[p] = W_p(phi(t)) for oscillating PER_LATENT nodes while keeping live
     * CKTmrVmacro in Xold[p] for DC_LATENT nodes, guaranteeing bit-exact consistency
     * with CKTload/BSIM4/CAP/DIODE (and avoiding any sparse_mode osc/DC desync). */
    return klu_sub_solve_impl (Matrix, RHS, Xold, NULL, NULL, 0,
                               rhs_len, Gmin, ag0, iterno, prev_dx_norm,
                               chord_disabled, sec_fn, used_chord_out,
                               dx_norm_out, decomp_time_out, solve_time_out,
                               lu_valid_io, lu_ag0_io, lu_gmin_io, chord_cnt_io) ;
}

int
SMPkluSubCheckWake (SMPmatrix *Matrix, const double * restrict rhs_now,
                    const double * restrict v_macro, double v_wake)
{
    KLUmatrix *km = Matrix ? Matrix->SMPkluMatrix : NULL ;
    KLUsubCache *sc = km ? km->KLUmatrixSubCache : NULL ;
    KLUsubEntry *e = sc ? sc->active : NULL ;
    if (!e) return 1 ;

    const int * restrict wr = e->WakeRhs ;
    const double * restrict ws = e->WakeScale ;
    int nw = e->n_wake ;
#ifdef USE_OMP
    if (klu_sub_use_par (sc, nw)) {
        int nt = klu_sub_par_threads (nw, 4096) ;
        if (nt > 1) {
            int woke = 0 ;
            if (ws) {
                #pragma omp parallel for schedule(static) num_threads(nt) reduction(|:woke)
                for (int i = 0 ; i < nw ; i++) {
                    int u = wr [i] ;
                    if (ws [i] * fabs (rhs_now [u] - v_macro [u]) > v_wake)
                        woke = 1 ;
                }
            } else {
                #pragma omp parallel for schedule(static) num_threads(nt) reduction(|:woke)
                for (int i = 0 ; i < nw ; i++) {
                    int u = wr [i] ;
                    if (fabs (rhs_now [u] - v_macro [u]) > v_wake)
                        woke = 1 ;
                }
            }
            return woke ;
        }
    }
#endif
    if (ws) {
        for (int i = 0 ; i < nw ; i++) {
            int u = wr [i] ;
            if (ws [i] * fabs (rhs_now [u] - v_macro [u]) > v_wake)
                return 1 ;
        }
    } else {
        for (int i = 0 ; i < nw ; i++) {
            int u = wr [i] ;
            if (fabs (rhs_now [u] - v_macro [u]) > v_wake)
                return 1 ;
        }
    }
    return 0 ;
}

void
SMPkluSubRailUpdate (SMPmatrix *Matrix, const double * restrict ax_main,
                     const double * restrict rhs_main, double * restrict x_sol,
                     const int *rail_nodes, const int *rail_br,
                     const double *rail_sgn, int n_rails)
{
    (void) rhs_main ;
    KLUmatrix *km = Matrix ? Matrix->SMPkluMatrix : NULL ;
    KLUsubCache *sc = km ? km->KLUmatrixSubCache : NULL ;
    KLUsubEntry *e = sc ? sc->active : NULL ;
    if (!e || e->n_rails <= 0 || n_rails <= 0)
        return ;

    int nr = (e->n_rails < n_rails) ? e->n_rails : n_rails ;
    for (int r = 0 ; r < nr ; r++) {
        int u = e->rail_node [r] ;
        if (u != rail_nodes [r] || rail_br [r] <= 0)
            continue ;
        if (e->rail_delta_valid) {
            x_sol [rail_br [r]] = rail_sgn [r] * e->rail_saved_rhs [r] ;
            continue ;
        }
        double sum = e->rail_saved_rhs [r] ;
        int p0 = e->rail_f_ptr [r], p1 = e->rail_f_ptr [r + 1] ;
#ifdef USE_OMP
        int rlen = p1 - p0 ;
        if (rlen >= 16384 && klu_sub_use_par (sc, rlen)) {
            int rnt = klu_sub_par_threads (rlen, 4096) ;
            const int * restrict rmap = e->RailFAxMap ;
            const int * restrict rcol = e->RailFColRhs ;
            double rsub = 0.0 ;
            #pragma omp parallel for schedule(static) num_threads(rnt) reduction(+:rsub)
            for (int k = p0 ; k < p1 ; k++)
                rsub += ax_main [rmap [k]] * x_sol [rcol [k]] ;
            sum -= rsub ;
        } else
#endif
        {
            for (int k = p0 ; k < p1 ; k++)
                sum -= ax_main [e->RailFAxMap [k]] * x_sol [e->RailFColRhs [k]] ;
        }
        x_sol [rail_br [r]] = rail_sgn [r] * sum ;
    }
}

#if NGSPICE_OPT_LATENCY
int
SMPkluSubSetMtConfig (SMPmatrix *Matrix, int mt_enable, int par_nz_thresh)
{
    if (!Matrix || !Matrix->CKTkluMODE || !Matrix->SMPkluMatrix)
        return 0 ;
    KLUmatrix *km = Matrix->SMPkluMatrix ;
    KLUsubCache *sc = klu_sub_ensure_cache (km) ;
    if (!sc)
        return 0 ;
    klu_sub_spin_lock (&sc->lock) ;
    sc->mt_enable = mt_enable ? 1 : 0 ;
    if (par_nz_thresh >= 2048)
        sc->par_nz_thresh = par_nz_thresh ;
    klu_sub_spin_unlock (&sc->lock) ;
    return 1 ;
}

void
SMPkluDdSetLatencyConfig (SMPmatrix *Matrix, int enable, double rhs_tol, double sep_tol)
{
    KLUmatrix *km = (Matrix && Matrix->CKTkluMODE) ? Matrix->SMPkluMatrix : NULL ;
    klu_dd_set_latency_config (km, enable, rhs_tol, sep_tol) ;
}

int
SMPkluDdGetLatencyStats (SMPmatrix *Matrix, LatDdSolveStats *out)
{
    if (!out)
        return 0 ;
    memset (out, 0, sizeof (*out)) ;
    KLUmatrix *km = (Matrix && Matrix->CKTkluMODE) ? Matrix->SMPkluMatrix : NULL ;
    if (!km)
        return 0 ;
    return klu_dd_get_latency_stats (km, &out->dom_solve_total,
                                     &out->dom_solve_skipped,
                                     &out->fallback_exact) ;
}
#endif /* NGSPICE_OPT_LATENCY */

#ifdef USE_OMP
/* O(nF) submatrix-scoped TLS zero & reduction helpers for CKTload MT when CKTmrSubActive */
void
SMPkluSubZeroTls (SMPmatrix *Matrix, double * restrict my_ax, double * restrict my_rhs)
{
    KLUmatrix *km = Matrix ? Matrix->SMPkluMatrix : NULL ;
    KLUsubCache *sc = km ? km->KLUmatrixSubCache : NULL ;
    KLUsubEntry *e = sc ? sc->active : NULL ;
    if (!e) return ;
    const int * restrict smap = e->SubAxMap ;
    const int * restrict bmap = e->BndAxMap ;
    const int * restrict rmap = e->RailFAxMap ;
    const int * restrict frhs = e->SubToRhs ;
    int snz = e->sub_nz ;
    int bnz = e->bnd_nz ;
    int nF  = e->nF ;
    int rtot = (e->n_rails > 0) ? e->rail_f_ptr [e->n_rails] : 0 ;
    for (int k = 0 ; k < snz ; k++)
        my_ax [smap [k]] = 0.0 ;
    for (int k = 0 ; k < bnz ; k++)
        my_ax [bmap [k]] = 0.0 ;
    for (int k = 0 ; k < rtot ; k++)
        my_ax [rmap [k]] = 0.0 ;
    my_ax [km->KLUmatrixNZ] = 0.0 ;
    for (int sf = 0 ; sf < nF ; sf++)
        my_rhs [frhs [sf]] = 0.0 ;
    for (int r = 0 ; r < e->n_rails ; r++)
        my_rhs [e->rail_node [r]] = 0.0 ;
}

void
SMPkluSubAccumTls (SMPmatrix *Matrix, double * restrict ax_main, double * restrict rhs_main,
                   const double * restrict ax_tls_base, const double * restrict rhs_tls_base,
                   size_t ax_stride, size_t rhs_stride, int eff_tls)
{
    KLUmatrix *km = Matrix ? Matrix->SMPkluMatrix : NULL ;
    KLUsubCache *sc = km ? km->KLUmatrixSubCache : NULL ;
    KLUsubEntry *e = sc ? sc->active : NULL ;
    if (!e || eff_tls <= 0) return ;
    const int * restrict smap = e->SubAxMap ;
    const int * restrict bmap = e->BndAxMap ;
    const int * restrict rmap = e->RailFAxMap ;
    const int * restrict frhs = e->SubToRhs ;
    int snz = e->sub_nz ;
    int bnz = e->bnd_nz ;
    int nF  = e->nF ;
    int rtot = (e->n_rails > 0) ? e->rail_f_ptr [e->n_rails] : 0 ;

    #pragma omp for schedule(static) nowait
    for (int k = 0 ; k < snz ; k++) {
        int p = smap [k] ;
        double sum = ax_main [p] ;
        for (int t = 0 ; t < eff_tls ; t++)
            sum += ax_tls_base [(size_t) t * ax_stride + (size_t) p] ;
        ax_main [p] = sum ;
    }
    #pragma omp for schedule(static) nowait
    for (int k = 0 ; k < bnz ; k++) {
        int p = bmap [k] ;
        double sum = ax_main [p] ;
        for (int t = 0 ; t < eff_tls ; t++)
            sum += ax_tls_base [(size_t) t * ax_stride + (size_t) p] ;
        ax_main [p] = sum ;
    }
    #pragma omp for schedule(static) nowait
    for (int k = 0 ; k < rtot ; k++) {
        int p = rmap [k] ;
        double sum = ax_main [p] ;
        for (int t = 0 ; t < eff_tls ; t++)
            sum += ax_tls_base [(size_t) t * ax_stride + (size_t) p] ;
        ax_main [p] = sum ;
    }
    #pragma omp for schedule(static)
    for (int sf = 0 ; sf < nF ; sf++) {
        int f = frhs [sf] ;
        double sum = rhs_main [f] ;
        for (int t = 0 ; t < eff_tls ; t++)
            sum += rhs_tls_base [(size_t) t * rhs_stride + (size_t) f] ;
        rhs_main [f] = sum ;
    }
    #pragma omp single nowait
    {
        for (int r = 0 ; r < e->n_rails ; r++) {
            int u = e->rail_node [r] ;
            double sum = rhs_main [u] ;
            for (int t = 0 ; t < eff_tls ; t++)
                sum += rhs_tls_base [(size_t) t * rhs_stride + (size_t) u] ;
            rhs_main [u] = sum ;
        }
    }
}
#endif /* USE_OMP */

#if NGSPICE_OPT_LATENCY_PERIODIC
int
SMPkluSubSetPeriodicReplay (SMPmatrix *Matrix,
                            int enable,
                            const double *v_replay,
                            const double *v_replay_prev,
                            const unsigned char *is_replayed,
                            int n_rhs)
{
    if (!Matrix || !Matrix->CKTkluMODE || !Matrix->SMPkluMatrix)
        return 0 ;
    KLUmatrix *km = Matrix->SMPkluMatrix ;
    KLUsubCache *sc = klu_sub_ensure_cache (km) ;
    if (!sc)
        return 0 ;
    if (enable) {
        if (!v_replay || !is_replayed || n_rhs <= 0) {
            sc->per_enable = 0 ;
            sc->per_n_rhs = 0 ;
            sc->per_v_replay = NULL ;
            sc->per_v_replay_prev = NULL ;
            sc->per_is_replayed = NULL ;
            return 0 ;
        }
        sc->per_enable        = 1 ;
        sc->per_n_rhs         = n_rhs ;
        sc->per_v_replay      = v_replay ;
        sc->per_v_replay_prev = v_replay_prev ;
        sc->per_is_replayed   = is_replayed ;
        return 1 ;
    }
    sc->per_enable        = 0 ;
    sc->per_n_rhs         = 0 ;
    sc->per_v_replay      = NULL ;
    sc->per_v_replay_prev = NULL ;
    sc->per_is_replayed   = NULL ;
    return 1 ;
}

int
SMPkluSubPreparePeriodic (SMPmatrix *Matrix,
                          const unsigned char *is_active,
                          const unsigned char *is_replayed,
                          int n_rhs,
                          const unsigned char *is_rail,
                          const int *rail_nodes,
                          int n_rails,
                          int max_nA,
                          int *n_active_out,
                          const int **active_rhs_out,
                          int *same_as_prev_out,
                          unsigned long long *cache_hits_out,
                          unsigned long long *cache_misses_out)
{
    int ok = klu_sub_prepare_impl (Matrix, is_active, is_replayed, 1, n_rhs,
                                   is_rail, rail_nodes, n_rails, max_nA,
                                   n_active_out, active_rhs_out, same_as_prev_out,
                                   cache_hits_out, cache_misses_out) ;
    if (ok && Matrix && Matrix->CKTkluMODE && Matrix->SMPkluMatrix &&
        Matrix->SMPkluMatrix->KLUmatrixSubCache && is_replayed != NULL && n_rhs > 0)
    {
        KLUsubCache *sc = Matrix->SMPkluMatrix->KLUmatrixSubCache ;
        sc->per_is_replayed = is_replayed ;
        sc->per_n_rhs       = n_rhs ;
    }
    return ok ;
}

void
SMPkluSubInitLoadPeriodic (SMPmatrix *Matrix,
                           double *ax_main,
                           double *rhs_main,
                           const double *v_replay,
                           const double *v_replay_prev,
                           const double *res_base,
                           const double *cap_unit,
                           const double *cap_rhs,
                           const double *lat_dc,
                           const double *lat_cap,
                           const double *lat_rhs_dc,
                           const double *lat_rhs_cap,
                           double ag0)
{
    if (Matrix && Matrix->CKTkluMODE && Matrix->SMPkluMatrix &&
        Matrix->SMPkluMatrix->KLUmatrixSubCache)
    {
        KLUsubCache *sc = Matrix->SMPkluMatrix->KLUmatrixSubCache ;
        if (v_replay != NULL)
            sc->per_v_replay = v_replay ;
        if (v_replay_prev != NULL)
            sc->per_v_replay_prev = v_replay_prev ;
    }
    /* Note: cap_rhs already incorporates exact historical charge q(t_{n-1}) = C * (x_A - W_P(phi_{n-1}))
     * because CAPaccept / CAPloadKluPar runs with live replayed CKTrhsOld[P] = W_P(phi) at every step,
     * and SMPkluSubSolvePeriodic subtracts A_AP * W_P(phi_n) = (-ag0*C) * W_P(phi_n) so boundary
     * capacitor displacement current C * dW_P/dt is exact for Gear 1/2/3 & Trap 2 without double-counting. */
    SMPkluSubInitLoad (Matrix, ax_main, rhs_main,
                       res_base, cap_unit, cap_rhs,
                       lat_dc, lat_cap, lat_rhs_dc, lat_rhs_cap, ag0) ;
}

int
SMPkluSubSolvePeriodic (SMPmatrix *Matrix,
                        double RHS[],
                        const double Xold[],
                        const double Vreplay[],
                        int rhs_len,
                        double Gmin,
                        double ag0,
                        int iterno,
                        double prev_dx_norm,
                        int chord_disabled,
                        double (*sec_fn)(void),
                        int *used_chord_out,
                        double *dx_norm_out,
                        double *decomp_time_out,
                        double *solve_time_out,
                        int *lu_valid_io,
                        double *lu_ag0_io,
                        double *lu_gmin_io,
                        int *chord_cnt_io)
{
    KLUmatrix *km = Matrix ? Matrix->SMPkluMatrix : NULL ;
    KLUsubCache *sc = km ? km->KLUmatrixSubCache : NULL ;
    const double *per_vr = Vreplay ? Vreplay : (sc ? sc->per_v_replay : NULL) ;
    const unsigned char *per_rep = sc ? sc->per_is_replayed : NULL ;
    int per_n = (sc && sc->per_n_rhs > 0) ? sc->per_n_rhs : rhs_len ;
    return klu_sub_solve_impl (Matrix, RHS, Xold, per_vr, per_rep, per_n,
                               rhs_len, Gmin, ag0, iterno, prev_dx_norm,
                               chord_disabled, sec_fn, used_chord_out,
                               dx_norm_out, decomp_time_out, solve_time_out,
                               lu_valid_io, lu_ag0_io, lu_gmin_io, chord_cnt_io) ;
}

static inline double
klu_sub_per_wake_dist (double v_now, double v_ref, double v_prev)
{
    double dv = fabs (v_ref - v_prev) ;
    if (dv <= 1.0e-6)
        return fabs (v_now - v_ref) ;
    double v_lo = (v_ref < v_prev) ? v_ref : v_prev ;
    double v_hi = (v_ref > v_prev) ? v_ref : v_prev ;
    /* Edge-tube slope pad: tolerates sub-step phase jitter on steep CMOS/VCO edges
     * while keeping flat/quiet nodes (dv <= 1 uV) on exact vertical tolerance. */
    double pad = 0.50 * dv ;
    v_lo -= pad ;
    v_hi += pad ;
    if (v_now < v_lo) return v_lo - v_now ;
    if (v_now > v_hi) return v_now - v_hi ;
    return 0.0 ;
}

static inline double
klu_sub_per_wake_eff_dist (int u, const double * restrict rhs_now,
                           const double * restrict v_replay,
                           const double * restrict vprev,
                           const double * restrict v_macro)
{
    double vnow = rhs_now [u] ;
    /* Use min(distance from burst-start v_macro, distance from periodic waveform W(phi)):
     * - Prevents false step-1 wakes in sparse mode (where v_replay[u] for active u is stale/0)
     *   and for aperiodic active nodes with a pre-existing offset from W(phi) at burst entry.
     * - Still wakes immediately if u departs from BOTH v_macro (DC boundary) AND W(phi) (periodic)! */
    double d_macro = (v_macro != NULL) ? fabs (vnow - v_macro [u]) : 1.0e30 ;
    double d_rep = 1.0e30 ;
    if (v_replay != NULL) {
        d_rep = (vprev != NULL)
            ? klu_sub_per_wake_dist (vnow, v_replay [u], vprev [u])
            : fabs (vnow - v_replay [u]) ;
    }
    return (d_macro < d_rep) ? d_macro : d_rep ;
}

int
SMPkluSubCheckPeriodicWake (SMPmatrix *Matrix,
                            const double * restrict rhs_now,
                            const double * restrict v_replay,
                            const double * restrict v_macro,
                            const unsigned char * restrict is_replayed,
                            double v_per_wake,
                            double v_dc_wake,
                            int *first_wake_node_out)
{
    if (first_wake_node_out)
        *first_wake_node_out = 0 ;
    KLUmatrix *km = Matrix ? Matrix->SMPkluMatrix : NULL ;
    KLUsubCache *sc = km ? km->KLUmatrixSubCache : NULL ;
    KLUsubEntry *e = sc ? sc->active : NULL ;
    if (!e || !rhs_now)
        return 1 ;
    (void) is_replayed ;

    if (!v_replay && !v_macro)
        return 1 ;
    const double * restrict vprev = (v_replay != NULL && sc->per_v_replay_prev != NULL)
                                  ? sc->per_v_replay_prev : NULL ;
    double thr = (v_replay != NULL) ? ((v_per_wake > 0.0) ? v_per_wake : v_dc_wake) : v_dc_wake ;

    const int * restrict wr = e->WakeRhs ;
    const double * restrict ws = e->WakeScale ;
    int nw = e->n_wake ;
#ifdef USE_OMP
    if (klu_sub_use_par (sc, nw)) {
        int nt = klu_sub_par_threads (nw, 4096) ;
        if (nt > 1) {
            int first_hit = nw ;
            if (ws) {
                #pragma omp parallel for schedule(static) num_threads(nt) reduction(min:first_hit)
                for (int i = 0 ; i < nw ; i++) {
                    int u = wr [i] ;
                    if (ws [i] * klu_sub_per_wake_eff_dist (u, rhs_now, v_replay, vprev, v_macro) > thr) {
                        if (i < first_hit) first_hit = i ;
                    }
                }
            } else {
                #pragma omp parallel for schedule(static) num_threads(nt) reduction(min:first_hit)
                for (int i = 0 ; i < nw ; i++) {
                    int u = wr [i] ;
                    if (klu_sub_per_wake_eff_dist (u, rhs_now, v_replay, vprev, v_macro) > thr) {
                        if (i < first_hit) first_hit = i ;
                    }
                }
            }
            if (first_hit < nw) {
                if (first_wake_node_out)
                    *first_wake_node_out = wr [first_hit] ;
                return 1 ;
            }
            return 0 ;
        }
    }
#endif
    if (ws) {
        for (int i = 0 ; i < nw ; i++) {
            int u = wr [i] ;
            if (ws [i] * klu_sub_per_wake_eff_dist (u, rhs_now, v_replay, vprev, v_macro) > thr) {
                if (first_wake_node_out) *first_wake_node_out = u ;
                return 1 ;
            }
        }
    } else {
        for (int i = 0 ; i < nw ; i++) {
            int u = wr [i] ;
            if (klu_sub_per_wake_eff_dist (u, rhs_now, v_replay, vprev, v_macro) > thr) {
                if (first_wake_node_out) *first_wake_node_out = u ;
                return 1 ;
            }
        }
    }
    return 0 ;
}
#endif /* NGSPICE_OPT_LATENCY_PERIODIC */

int
SMPkluSubGetRailNodes (SMPmatrix *Matrix, int *rails_out, int max_rails)
{
    if (!Matrix || !Matrix->CKTkluMODE || !Matrix->SMPkluMatrix || !rails_out || max_rails <= 0)
        return 0 ;
    KLUmatrix *km = Matrix->SMPkluMatrix ;
    KLUsubCache *sc = km->KLUmatrixSubCache ;
    KLUsubEntry *e = sc ? sc->active : NULL ;
    if (!e || e->n_rails <= 0)
        return 0 ;
    int nr = (e->n_rails < max_rails) ? e->n_rails : max_rails ;
    for (int r = 0 ; r < nr ; r++)
        rails_out [r] = e->rail_node [r] ;
    return nr ;
}

#if NGSPICE_OPT_LATENCY_PERIODIC
int
SMPkluPerLuConfig (SMPmatrix *Matrix, int enable, int n_buckets)
{
    if (!Matrix || !Matrix->CKTkluMODE || !Matrix->SMPkluMatrix)
        return 0 ;
    KLUmatrix *km = Matrix->SMPkluMatrix ;
    KLUsubCache *sc = klu_sub_ensure_cache (km) ;
    if (!sc)
        return 0 ;
    int nb = (n_buckets > 0) ? n_buckets : 16 ;
    if (nb > KLU_PER_LU_MAX_BUCKETS)
        nb = KLU_PER_LU_MAX_BUCKETS ;
    if (!enable || (sc->per_lu_enable && sc->per_lu_nbuckets != nb))
        SMPkluPerLuInvalidate (Matrix) ;
    sc->per_lu_enable   = enable ? 1 : 0 ;
    sc->per_lu_nbuckets = nb ;
    sc->per_lu_bucket   = -1 ;
    return 1 ;
}

void
SMPkluPerLuSetBucket (SMPmatrix *Matrix, int phase_bucket)
{
    if (!Matrix || !Matrix->CKTkluMODE || !Matrix->SMPkluMatrix)
        return ;
    KLUmatrix *km = Matrix->SMPkluMatrix ;
    KLUsubCache *sc = km->KLUmatrixSubCache ;
    if (!sc || !sc->per_lu_enable)
        return ;
    sc->per_lu_bucket = (phase_bucket >= 0) ? phase_bucket : -1 ;
    if (phase_bucket < 0 || sc->per_lu_nbuckets <= 0)
        return ;
    /* Full-circuit phase-bucket swap (opt-in via NGSPICE_PER_LU_FULL=1) */
    if (sc->per_lu_full_enable &&
        km->KLUmatrixN <= 100000u && km->KLUmatrixIsComplex == KLUmatrixReal &&
        km->KLUmatrixSymbolic != NULL && km->KLUmatrixNumeric != NULL &&
        sc->full_per_lu != NULL && sc->full_per_lu_cap > 0 &&
        sc->full_per_lu_sym == km->KLUmatrixSymbolic &&
        sc->full_cur_bucket >= 0 && sc->full_cur_bucket < sc->full_per_lu_cap)
    {
#if NGSPICE_OPT_KLU_DD
        if (klu_dd_is_active (km))
            return ;
#endif
        int pb = klu_per_lu_map_bucket (phase_bucket, sc->per_lu_nbuckets, sc->full_per_lu_cap) ;
        if (pb >= 0 && pb < sc->full_per_lu_cap && pb != sc->full_cur_bucket &&
            sc->full_per_lu [pb].valid && sc->full_per_lu [pb].Numeric != NULL &&
            sc->full_per_lu [pb].lu_gmin == sc->full_cur_gmin)
        {
            int old_b = sc->full_cur_bucket ;
            if (sc->full_per_lu [old_b].Numeric)
                klu_free_numeric (&sc->full_per_lu [old_b].Numeric, km->KLUmatrixCommon) ;
            sc->full_per_lu [old_b].Numeric = km->KLUmatrixNumeric ;
            sc->full_per_lu [old_b].lu_gmin = sc->full_cur_gmin ;
            sc->full_per_lu [old_b].valid   = 1 ;
            km->KLUmatrixNumeric = sc->full_per_lu [pb].Numeric ;
            sc->full_per_lu [pb].Numeric = NULL ;
            sc->full_per_lu [pb].valid   = 0 ;
            sc->full_cur_bucket  = pb ;
            sc->full_per_lu_swapped = 1 ;
        }
    }
}

void
SMPkluPerLuInvalidate (SMPmatrix *Matrix)
{
    if (!Matrix || !Matrix->CKTkluMODE || !Matrix->SMPkluMatrix)
        return ;
    KLUmatrix *km = Matrix->SMPkluMatrix ;
    KLUsubCache *sc = km->KLUmatrixSubCache ;
    if (!sc)
        return ;
    for (int s = 0 ; s < KLU_SUB_CACHE_SIZE ; s++) {
        KLUsubEntry *e = &sc->entries [s] ;
        if (e->valid && e->PerLu) {
            for (int b = 0 ; b < e->per_lu_cap ; b++) {
                if (e->PerLu [b].Numeric)
                    klu_free_numeric (&e->PerLu [b].Numeric, &e->Common) ;
                e->PerLu [b].valid = 0 ;
            }
            free (e->PerLu) ;
            e->PerLu = NULL ;
            e->per_lu_cap = 0 ;
            e->cur_per_bucket = -1 ;
        }
    }
    klu_per_lu_free_full_slots (km, sc) ;
    free (sc->full_per_lu) ;
    sc->full_per_lu = NULL ;
    sc->full_per_lu_cap = 0 ;
    sc->per_lu_bucket = -1 ;
}

int
SMPkluPerLuGetStats (SMPmatrix *Matrix,
                     unsigned long long *hits_out,
                     unsigned long long *misses_out)
{
    if (hits_out)   *hits_out   = 0ULL ;
    if (misses_out) *misses_out = 0ULL ;
    if (!Matrix || !Matrix->CKTkluMODE || !Matrix->SMPkluMatrix)
        return 0 ;
    KLUsubCache *sc = Matrix->SMPkluMatrix->KLUmatrixSubCache ;
    if (!sc)
        return 0 ;
    if (hits_out)   *hits_out   = sc->per_lu_hits ;
    if (misses_out) *misses_out = sc->per_lu_misses ;
    return sc->per_lu_enable ? 1 : 0 ;
}
#endif /* NGSPICE_OPT_LATENCY_PERIODIC */
#endif

#ifdef CIDER
void
SMPsolveKLUforCIDER (SMPmatrix *Matrix, double RHS[], double RHSsolution[], double iRHS[], double iRHSsolution[])
{
    int ret ;
    unsigned int i ;
    double *KLUmatrixIntermediate ;

    if (Matrix->CKTkluMODE)
    {
        if (Matrix->SMPkluMatrix->KLUmatrixIsComplex) {
            for (i = 0 ; i < Matrix->SMPkluMatrix->KLUmatrixN ; i++)
            {
                Matrix->SMPkluMatrix->KLUmatrixIntermediateComplex [2 * i] = RHS [i + 1] ;
                Matrix->SMPkluMatrix->KLUmatrixIntermediateComplex [2 * i + 1] = iRHS [i + 1] ;
            }

            ret = klu_z_solve (Matrix->SMPkluMatrix->KLUmatrixSymbolic, Matrix->SMPkluMatrix->KLUmatrixNumericComplex, (int)Matrix->SMPkluMatrix->KLUmatrixN, 1,
                               Matrix->SMPkluMatrix->KLUmatrixIntermediateComplex, Matrix->SMPkluMatrix->KLUmatrixCommon) ;

            for (i = 0 ; i < Matrix->SMPkluMatrix->KLUmatrixN ; i++)
            {
                RHSsolution [i + 1] = Matrix->SMPkluMatrix->KLUmatrixIntermediateComplex [2 * i] ;
                iRHSsolution [i + 1] = Matrix->SMPkluMatrix->KLUmatrixIntermediateComplex [2 * i + 1] ;
            }
        } else {
            /* Allocate the Intermediate Vector */
            KLUmatrixIntermediate = (double *) malloc (Matrix->SMPkluMatrix->KLUmatrixN * sizeof(double)) ;

            for (i = 0 ; i < Matrix->SMPkluMatrix->KLUmatrixN ; i++) {
                KLUmatrixIntermediate [i] = RHS [i + 1] ;
            }

            ret = klu_solve (Matrix->SMPkluMatrix->KLUmatrixSymbolic, Matrix->SMPkluMatrix->KLUmatrixNumeric, (int)Matrix->SMPkluMatrix->KLUmatrixN, 1,
                             KLUmatrixIntermediate, Matrix->SMPkluMatrix->KLUmatrixCommon) ;

            for (i = 0 ; i < Matrix->SMPkluMatrix->KLUmatrixN ; i++) {
                RHSsolution [i + 1] = KLUmatrixIntermediate [i] ;
            }

            /* Free the Intermediate Vector */
            free (KLUmatrixIntermediate) ;
        }

    } else {

        spSolve (Matrix->SPmatrix, RHS, RHSsolution, iRHS, iRHSsolution) ;
    }
}
#endif

int
SMPkluEnsureTls (KLUmatrix *km, int nthreads, int rhs_len)
{
    size_t ax_need, rhs_need ;

    if (!km || nthreads <= 0)
        return 0 ;

    ax_need = ((size_t)km->KLUmatrixNZ + 1 + 7) & ~(size_t)7 ;
    rhs_need = ((size_t)rhs_len + 1 + 7) & ~(size_t)7 ;

    if (km->KLUmatrixTlsThreads >= nthreads &&
        km->KLUmatrixAxTlsStride >= ax_need &&
        km->KLUmatrixRhsTlsStride >= rhs_need &&
        km->KLUmatrixAxTls != NULL &&
        km->KLUmatrixRhsTls != NULL)
    {
        return 1 ;
    }

    free (km->KLUmatrixAxTls) ;
    free (km->KLUmatrixRhsTls) ;
    km->KLUmatrixAxTls = NULL ;
    km->KLUmatrixRhsTls = NULL ;
    km->KLUmatrixTlsThreads = 0 ;

    if (posix_memalign ((void **)&km->KLUmatrixAxTls, 64,
                        (size_t)nthreads * ax_need * sizeof (double)) != 0)
        km->KLUmatrixAxTls = NULL ;
    if (posix_memalign ((void **)&km->KLUmatrixRhsTls, 64,
                        (size_t)nthreads * rhs_need * sizeof (double)) != 0)
        km->KLUmatrixRhsTls = NULL ;

    if (!km->KLUmatrixAxTls || !km->KLUmatrixRhsTls) {
        free (km->KLUmatrixAxTls) ;
        free (km->KLUmatrixRhsTls) ;
        km->KLUmatrixAxTls = NULL ;
        km->KLUmatrixRhsTls = NULL ;
        return 0 ;
    }

    km->KLUmatrixAxTlsStride = ax_need ;
    km->KLUmatrixRhsTlsStride = rhs_need ;
    km->KLUmatrixTlsThreads = nthreads ;
    return 1 ;
}

/*
 * SMPmatSize()
 */
int
SMPmatSize (SMPmatrix *Matrix)
{
    if (Matrix->CKTkluMODE) {
        return (int)Matrix->SMPkluMatrix->KLUmatrixN ;
    } else {
        return spGetSize (Matrix->SPmatrix, 1) ;
    }
}

/*
 * SMPnewMatrix()
 */
int
SMPnewMatrix (SMPmatrix *Matrix, int size)
{
    int Error ;

    if (Matrix->CKTkluMODE) {
        /* Allocate the KLU Matrix Data Structure */
        Matrix->SMPkluMatrix = (KLUmatrix *) calloc (1, sizeof (KLUmatrix)) ;
        Matrix->SMPkluMatrix->KLUmatrixLinkedListNZ = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixLinkedListCOO = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixFlatCOO = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixFlatCap = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixFlatMaxCol = 0 ;

        /* Initialize the KLU Matrix Internal Pointers */
        Matrix->SMPkluMatrix->KLUmatrixCommon = (klu_common *) malloc (sizeof (klu_common)) ; ;
        Matrix->SMPkluMatrix->KLUmatrixSymbolic = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixNumeric = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixNumericComplex = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixAp = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixAi = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixAx = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixAxComplex = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixIsComplex = KLUmatrixReal ;
        Matrix->SMPkluMatrix->KLUmatrixIntermediate = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixIntermediateComplex = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixNZ = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixBindStructCOO = NULL ;
//        Matrix->SMPkluMatrix->KLUmatrixNodeCollapsingOldToNew = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixNodeCollapsingNewToOld = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixDiag = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixAxTls = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsTls = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixAxTlsStride = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixRhsTlsStride = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixTlsThreads = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixAxResConst = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixResConstValid = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixResVersion = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixAxCapUnit = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixCapUnitValid = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixCapVersion = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixAxResCapBase = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixResCapAg0 = 0.0 ;
        Matrix->SMPkluMatrix->KLUmatrixResCapValid = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixResCapHasRes = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixRhsCapCache = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsCapLen = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixRhsCapValid = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixIdentityMap = -1 ;
        Matrix->SMPkluMatrix->KLUmatrixAxLatentDC = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixAxLatentCap = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsLatentDC = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsLatentCap = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsLatentLen = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixLatentCount = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixLatentOps = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixResCapHasLatent = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixAxStep0 = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsStep0 = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsStep0Len = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixStep0Valid = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixStep0HasAx = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixStep0JobEpoch = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixStep0Time = -1.0 ;
        Matrix->SMPkluMatrix->KLUmatrixStep0Ag0 = 0.0 ;
        Matrix->SMPkluMatrix->KLUmatrixStep0Ag1 = 0.0 ;
        Matrix->SMPkluMatrix->KLUmatrixStep0Gmin = 0.0 ;
        Matrix->SMPkluMatrix->KLUmatrixSubCache = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixExpFast = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixResCapGen = 0ULL ;
        Matrix->SMPkluMatrix->KLUmatrixLatentEpoch = 0ULL ;
        Matrix->SMPkluMatrix->KLUmatrixLatentLastOps = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixRhsIncLax = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsIncCap = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixRhsIncXprev = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsIncAxprev = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsIncChg = NULL ;

        /* Initialize the KLU Common Data Structure */
        klu_defaults (Matrix->SMPkluMatrix->KLUmatrixCommon) ;
        Matrix->SMPkluMatrix->KLUmatrixCommon->memgrow = Matrix->CKTkluMemGrowFactor ;

        /* Allocate KLU data structures */
        Matrix->SMPkluMatrix->KLUmatrixN = (unsigned int)size ;
        Matrix->SMPkluMatrix->KLUmatrixTrashCOO = (double *) malloc (2 * sizeof (double)) ;

        return spOKAY ;
    } else {
        Matrix->SPmatrix = spCreate (size, 1, &Error) ;
        return Error ;
    }
}

#ifdef CIDER
int
SMPnewMatrixKLUforCIDER (SMPmatrix *Matrix, int size, unsigned int KLUmatrixIsComplex)
{
    int Error ;
    unsigned int i ;

    if (Matrix->CKTkluMODE) {
        /* Allocate the KLU Matrix Data Structure */
        Matrix->SMPkluMatrix = (KLUmatrix *) calloc (1, sizeof (KLUmatrix)) ;

        /* Initialize the KLU Matrix Internal Pointers */
        Matrix->SMPkluMatrix->KLUmatrixCommon = (klu_common *) malloc (sizeof (klu_common)) ; ;
        Matrix->SMPkluMatrix->KLUmatrixSymbolic = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixNumeric = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixNumericComplex = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixAp = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixAi = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixAxComplex = NULL ;
        if (KLUmatrixIsComplex) {
            Matrix->SMPkluMatrix->KLUmatrixIsComplex = KLUMatrixComplex ;
        } else {
            Matrix->SMPkluMatrix->KLUmatrixIsComplex = KLUmatrixReal ;
        }
        Matrix->SMPkluMatrix->KLUmatrixIntermediateComplex = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixNZ = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixBindStructForCIDER = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixValueComplexCOOforCIDER = NULL ;

        Matrix->SMPkluMatrix->KLUmatrixDiag = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixAxTls = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsTls = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixAxTlsStride = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixRhsTlsStride = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixTlsThreads = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixAxResConst = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixResConstValid = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixResVersion = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixAxCapUnit = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixCapUnitValid = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixCapVersion = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixAxResCapBase = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixResCapAg0 = 0.0 ;
        Matrix->SMPkluMatrix->KLUmatrixResCapValid = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixResCapHasRes = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixRhsCapCache = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsCapLen = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixRhsCapValid = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixIdentityMap = -1 ;
        Matrix->SMPkluMatrix->KLUmatrixAxLatentDC = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixAxLatentCap = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsLatentDC = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsLatentCap = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsLatentLen = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixLatentCount = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixLatentOps = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixResCapHasLatent = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixAxStep0 = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsStep0 = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsStep0Len = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixStep0Valid = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixStep0HasAx = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixStep0JobEpoch = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixStep0Time = -1.0 ;
        Matrix->SMPkluMatrix->KLUmatrixStep0Ag0 = 0.0 ;
        Matrix->SMPkluMatrix->KLUmatrixStep0Ag1 = 0.0 ;
        Matrix->SMPkluMatrix->KLUmatrixStep0Gmin = 0.0 ;
        Matrix->SMPkluMatrix->KLUmatrixSubCache = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixExpFast = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixResCapGen = 0ULL ;
        Matrix->SMPkluMatrix->KLUmatrixLatentEpoch = 0ULL ;
        Matrix->SMPkluMatrix->KLUmatrixLatentLastOps = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixRhsIncLax = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsIncCap = 0 ;
        Matrix->SMPkluMatrix->KLUmatrixRhsIncXprev = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsIncAxprev = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRhsIncChg = NULL ;

        /* Initialize the KLU Common Data Structure */
        klu_defaults (Matrix->SMPkluMatrix->KLUmatrixCommon) ;

        /* Allocate KLU data structures */
        Matrix->SMPkluMatrix->KLUmatrixN = (unsigned int)size ;
        Matrix->SMPkluMatrix->KLUmatrixColCOOforCIDER = (int *) malloc (Matrix->SMPkluMatrix->KLUmatrixN * Matrix->SMPkluMatrix->KLUmatrixN * sizeof(int)) ;
        Matrix->SMPkluMatrix->KLUmatrixRowCOOforCIDER = (int *) malloc (Matrix->SMPkluMatrix->KLUmatrixN * Matrix->SMPkluMatrix->KLUmatrixN * sizeof(int)) ;
        Matrix->SMPkluMatrix->KLUmatrixTrashCOO = (double *) malloc (2 * sizeof(double)) ;
        Matrix->SMPkluMatrix->KLUmatrixValueComplexCOOforCIDER = (double *) malloc (2 * Matrix->SMPkluMatrix->KLUmatrixN * Matrix->SMPkluMatrix->KLUmatrixN * sizeof(double)) ;

        /* Pre-set the values of Row and Col */
        for (i = 0 ; i < Matrix->SMPkluMatrix->KLUmatrixN * Matrix->SMPkluMatrix->KLUmatrixN ; i++) {
            Matrix->SMPkluMatrix->KLUmatrixRowCOOforCIDER [i] = -1 ;
            Matrix->SMPkluMatrix->KLUmatrixColCOOforCIDER [i] = -1 ;
        }

        return spOKAY ;
    } else {
        Matrix->SPmatrix = spCreate (size, (int)KLUmatrixIsComplex, &Error) ;
        return Error ;
    }
}
#endif

/*
 * SMPdestroy()
 */

void
SMPdestroy (SMPmatrix *Matrix)
{
    if (Matrix->CKTkluMODE)
    {
        klu_free_numeric (&(Matrix->SMPkluMatrix->KLUmatrixNumeric), Matrix->SMPkluMatrix->KLUmatrixCommon) ;
        klu_z_free_numeric (&(Matrix->SMPkluMatrix->KLUmatrixNumericComplex), Matrix->SMPkluMatrix->KLUmatrixCommon) ;
        klu_free_symbolic (&(Matrix->SMPkluMatrix->KLUmatrixSymbolic), Matrix->SMPkluMatrix->KLUmatrixCommon) ;
        free (Matrix->SMPkluMatrix->KLUmatrixAp) ;
        free (Matrix->SMPkluMatrix->KLUmatrixAi) ;
        free (Matrix->SMPkluMatrix->KLUmatrixAx) ;
        free (Matrix->SMPkluMatrix->KLUmatrixAxComplex) ;
        free (Matrix->SMPkluMatrix->KLUmatrixIntermediate) ;
        free (Matrix->SMPkluMatrix->KLUmatrixIntermediateComplex) ;
        free (Matrix->SMPkluMatrix->KLUmatrixBindStructCOO) ;
        free (Matrix->SMPkluMatrix->KLUmatrixFlatCOO) ;
        Matrix->SMPkluMatrix->KLUmatrixFlatCOO = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixFlatCap = 0 ;
//        free (Matrix->SMPkluMatrix->KLUmatrixNodeCollapsingOldToNew) ;
        free (Matrix->SMPkluMatrix->KLUmatrixNodeCollapsingNewToOld) ;
        free (Matrix->SMPkluMatrix->KLUmatrixTrashCOO) ;
        Matrix->SMPkluMatrix->KLUmatrixAp = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixAi = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixAx = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixAxComplex = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixIntermediate = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixIntermediateComplex = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixBindStructCOO = NULL ;
//        Matrix->SMPkluMatrix->KLUmatrixNodeCollapsingOldToNew = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixNodeCollapsingNewToOld = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixTrashCOO = NULL ;
        free (Matrix->SMPkluMatrix->KLUmatrixDiag) ;
        free (Matrix->SMPkluMatrix->KLUmatrixAxTls) ;
        free (Matrix->SMPkluMatrix->KLUmatrixRhsTls) ;
        free (Matrix->SMPkluMatrix->KLUmatrixAxResConst) ;
        free (Matrix->SMPkluMatrix->KLUmatrixAxCapUnit) ;
        free (Matrix->SMPkluMatrix->KLUmatrixAxResCapBase) ;
        free (Matrix->SMPkluMatrix->KLUmatrixRhsCapCache) ;
        free (Matrix->SMPkluMatrix->KLUmatrixAxLatentDC) ;
        free (Matrix->SMPkluMatrix->KLUmatrixAxLatentCap) ;
        free (Matrix->SMPkluMatrix->KLUmatrixRhsLatentDC) ;
        free (Matrix->SMPkluMatrix->KLUmatrixRhsLatentCap) ;
        free (Matrix->SMPkluMatrix->KLUmatrixAxStep0) ;
        free (Matrix->SMPkluMatrix->KLUmatrixRhsStep0) ;
        free (Matrix->SMPkluMatrix->KLUmatrixRhsIncXprev) ;
        free (Matrix->SMPkluMatrix->KLUmatrixRhsIncAxprev) ;
        free (Matrix->SMPkluMatrix->KLUmatrixRhsIncChg) ;
#if NGSPICE_OPT_GENERAL
        SMPkluSubDestroy (Matrix->SMPkluMatrix) ;
        SMPkluChordDestroy (Matrix->SMPkluMatrix) ;
#ifdef USE_OMP
        klu_dd_destroy (Matrix->SMPkluMatrix) ;
#endif
#endif
#if defined(KLU_JIT_X64_AVAILABLE)
        klu_jit_forget_km (Matrix->SMPkluMatrix) ;
#endif
        free (Matrix->SMPkluMatrix->KLUmatrixCommon) ;
        free (Matrix->SMPkluMatrix) ;
    } else {
        spDestroy (Matrix->SPmatrix) ;
    }
}

#ifdef CIDER
void
SMPdestroyKLUforCIDER (SMPmatrix *Matrix)
{
    if (Matrix->CKTkluMODE)
    {
        klu_free_numeric (&(Matrix->SMPkluMatrix->KLUmatrixNumeric), Matrix->SMPkluMatrix->KLUmatrixCommon) ;
        klu_z_free_numeric (&(Matrix->SMPkluMatrix->KLUmatrixNumericComplex), Matrix->SMPkluMatrix->KLUmatrixCommon) ;
        klu_free_symbolic (&(Matrix->SMPkluMatrix->KLUmatrixSymbolic), Matrix->SMPkluMatrix->KLUmatrixCommon) ;
        free (Matrix->SMPkluMatrix->KLUmatrixAp) ;
        free (Matrix->SMPkluMatrix->KLUmatrixAi) ;
        free (Matrix->SMPkluMatrix->KLUmatrixAxComplex) ;
        free (Matrix->SMPkluMatrix->KLUmatrixIntermediateComplex) ;
        free (Matrix->SMPkluMatrix->KLUmatrixBindStructForCIDER) ;
        free (Matrix->SMPkluMatrix->KLUmatrixColCOOforCIDER) ;
        free (Matrix->SMPkluMatrix->KLUmatrixRowCOOforCIDER) ;
        free (Matrix->SMPkluMatrix->KLUmatrixValueComplexCOOforCIDER) ;
        free (Matrix->SMPkluMatrix->KLUmatrixTrashCOO) ;
        Matrix->SMPkluMatrix->KLUmatrixAp = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixAi = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixAxComplex = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixIntermediateComplex = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixBindStructForCIDER = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixColCOOforCIDER = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixRowCOOforCIDER = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixValueComplexCOOforCIDER = NULL ;
        Matrix->SMPkluMatrix->KLUmatrixTrashCOO = NULL ;
        free (Matrix->SMPkluMatrix->KLUmatrixDiag) ;
        free (Matrix->SMPkluMatrix->KLUmatrixAxTls) ;
        free (Matrix->SMPkluMatrix->KLUmatrixRhsTls) ;
        free (Matrix->SMPkluMatrix->KLUmatrixAxResConst) ;
        free (Matrix->SMPkluMatrix->KLUmatrixAxCapUnit) ;
        free (Matrix->SMPkluMatrix->KLUmatrixAxResCapBase) ;
        free (Matrix->SMPkluMatrix->KLUmatrixRhsCapCache) ;
        free (Matrix->SMPkluMatrix->KLUmatrixAxLatentDC) ;
        free (Matrix->SMPkluMatrix->KLUmatrixAxLatentCap) ;
        free (Matrix->SMPkluMatrix->KLUmatrixRhsLatentDC) ;
        free (Matrix->SMPkluMatrix->KLUmatrixRhsLatentCap) ;
        free (Matrix->SMPkluMatrix->KLUmatrixAxStep0) ;
        free (Matrix->SMPkluMatrix->KLUmatrixRhsStep0) ;
        free (Matrix->SMPkluMatrix->KLUmatrixRhsIncXprev) ;
        free (Matrix->SMPkluMatrix->KLUmatrixRhsIncAxprev) ;
        free (Matrix->SMPkluMatrix->KLUmatrixRhsIncChg) ;
#if NGSPICE_OPT_GENERAL
        SMPkluSubDestroy (Matrix->SMPkluMatrix) ;
        SMPkluChordDestroy (Matrix->SMPkluMatrix) ;
#ifdef USE_OMP
        klu_dd_destroy (Matrix->SMPkluMatrix) ;
#endif
#endif
#if defined(KLU_JIT_X64_AVAILABLE)
        klu_jit_forget_km (Matrix->SMPkluMatrix) ;
#endif
        free (Matrix->SMPkluMatrix->KLUmatrixCommon) ;
        free (Matrix->SMPkluMatrix) ;
    } else {
        spDestroy (Matrix->SPmatrix) ;
    }
}
#endif

/*
 * SMPpreOrder()
 */

/*
 * In-memory (4096-slot 4-way set-associative) + persistent /var/tmp binary cache
 * for klu_symbolic (BTF + AMD permutations)
 */
#define KLU_SYMCACHE_ALGO_VER 2ULL
#define KLU_SYMCACHE_MAGIC (0x4B4C53594D303032ULL ^ \
    ((uint64_t)(KLU_MAIN_VERSION * 10000 + KLU_SUB_VERSION * 100 + KLU_SUBSUB_VERSION) << 32) ^ \
    ((uint64_t)(AMD_MAIN_VERSION * 10000 + AMD_SUB_VERSION * 100 + AMD_SUBSUB_VERSION) << 16) ^ \
    KLU_SYMCACHE_ALGO_VER)
#define KLU_SYMCACHE_SETS  1024u
#define KLU_SYMCACHE_WAYS  4u
#define KLU_SYMCACHE_SLOTS (KLU_SYMCACHE_SETS * KLU_SYMCACHE_WAYS)

typedef struct {
    uint64_t h1, h2;
    int n, nz, ordering, do_btf;
    double symmetry, est_flops, lnz, unz;
    int nzoff, nblocks, maxblock, structural_rank;
    int *P, *Q, *R;
    double *Lnz;
} KluSymCacheEntry;

static KluSymCacheEntry s_klu_sym_cache[KLU_SYMCACHE_SLOTS];
static uint8_t s_klu_sym_set_hand[KLU_SYMCACHE_SETS];

static void
klu_hash_csc_pattern(int n, const int *Ap, const int *Ai, const klu_common *Common,
                     uint64_t *out_h1, uint64_t *out_h2)
{
    int nz = Ap[n];
    uint64_t h1 = 0xcbf29ce484222325ULL ^ ((uint64_t)(unsigned int)n * 0x9e3779b97f4a7c15ULL);
    uint64_t h2 = 0x84222325cbf29ce4ULL ^ ((uint64_t)(unsigned int)nz * 0xbf58476d1ce4e5b9ULL);
    h1 ^= (uint64_t)(unsigned int)Common->ordering * 0x94d049bb133111ebULL;
    h2 ^= (uint64_t)(unsigned int)Common->btf * 0x2545f4914f6cdd1dULL;

    const uint64_t *p64 = (const uint64_t *)Ap;
    size_t n_ap64 = ((size_t)(n + 1) * sizeof(int)) / sizeof(uint64_t);
    for (size_t i = 0; i < n_ap64; i++) {
        uint64_t v = p64[i];
        h1 = (h1 ^ v) * 0x100000001b3ULL;
        h2 = (h2 + (v ^ (v >> 29))) * 0x9e3779b97f4a7c15ULL;
    }
    if ((n + 1) & 1) {
        uint64_t v = (uint32_t)Ap[n];
        h1 = (h1 ^ v) * 0x100000001b3ULL;
    }

    const uint64_t *i64 = (const uint64_t *)Ai;
    size_t n_ai64 = ((size_t)nz * sizeof(int)) / sizeof(uint64_t);
    for (size_t i = 0; i < n_ai64; i++) {
        uint64_t v = i64[i];
        h1 = (h1 ^ (v * 0xbf58476d1ce4e5b9ULL));
        h1 = (h1 << 27) | (h1 >> 37);
        h2 = (h2 ^ v) * 0x100000001b3ULL;
    }
    if (nz & 1) {
        uint64_t v = (uint32_t)Ai[nz - 1];
        h2 = (h2 ^ v) * 0x100000001b3ULL;
    }
    h1 ^= h1 >> 33; h1 *= 0xff51afd7ed558ccdULL; h1 ^= h1 >> 33;
    h2 ^= h2 >> 33; h2 *= 0xc4ceb9fe1a85ec53ULL; h2 ^= h2 >> 33;
    *out_h1 = h1;
    *out_h2 = h2;
}

static klu_symbolic *
klu_alloc_symbolic_obj(int n, klu_common *Common)
{
    klu_symbolic *sym = (klu_symbolic *)klu_malloc(1, sizeof(klu_symbolic), Common);
    if (!sym) return NULL;
    sym->P = (int *)klu_malloc((size_t)n, sizeof(int), Common);
    sym->Q = (int *)klu_malloc((size_t)n, sizeof(int), Common);
    sym->R = (int *)klu_malloc((size_t)(n + 1), sizeof(int), Common);
    sym->Lnz = (double *)klu_malloc((size_t)n, sizeof(double), Common);
    if (!sym->P || !sym->Q || !sym->R || !sym->Lnz) {
        klu_free_symbolic(&sym, Common);
        return NULL;
    }
    return sym;
}

static void
klu_sym_mem_store(uint64_t h1, uint64_t h2, const klu_symbolic *sym)
{
    int n = sym->n;
    unsigned int set_idx = (unsigned int)(h1 & (KLU_SYMCACHE_SETS - 1u));
    unsigned int base = set_idx * KLU_SYMCACHE_WAYS;
    unsigned int way = KLU_SYMCACHE_WAYS;
    for (unsigned int w = 0; w < KLU_SYMCACHE_WAYS; w++) {
        if (!s_klu_sym_cache[base + w].P) {
            way = w;
            break;
        }
    }
    if (way >= KLU_SYMCACHE_WAYS)
        way = (unsigned int)(s_klu_sym_set_hand[set_idx]++ & (KLU_SYMCACHE_WAYS - 1u));
    unsigned int slot = base + way;
    KluSymCacheEntry *e = &s_klu_sym_cache[slot];
    free(e->P); free(e->Q); free(e->R); free(e->Lnz);
    memset(e, 0, sizeof(*e));
    e->P = (int *)malloc((size_t)n * sizeof(int));
    e->Q = (int *)malloc((size_t)n * sizeof(int));
    e->R = (int *)malloc((size_t)(n + 1) * sizeof(int));
    e->Lnz = (double *)malloc((size_t)n * sizeof(double));
    if (!e->P || !e->Q || !e->R || !e->Lnz) {
        free(e->P); free(e->Q); free(e->R); free(e->Lnz);
        memset(e, 0, sizeof(*e));
        return;
    }
    e->h1 = h1; e->h2 = h2;
    e->n = n; e->nz = sym->nz;
    e->ordering = sym->ordering; e->do_btf = sym->do_btf;
    e->symmetry = sym->symmetry; e->est_flops = sym->est_flops;
    e->lnz = sym->lnz; e->unz = sym->unz;
    e->nzoff = sym->nzoff; e->nblocks = sym->nblocks;
    e->maxblock = sym->maxblock; e->structural_rank = sym->structural_rank;
    memcpy(e->P, sym->P, (size_t)n * sizeof(int));
    memcpy(e->Q, sym->Q, (size_t)n * sizeof(int));
    memcpy(e->R, sym->R, (size_t)(n + 1) * sizeof(int));
    memcpy(e->Lnz, sym->Lnz, (size_t)n * sizeof(double));
}

typedef struct {
    uint64_t magic, build_sig, h1, h2;
    int n, nz, ordering, do_btf;
    double symmetry, est_flops, lnz, unz;
    int nzoff, nblocks, maxblock, structural_rank;
} KluSymDiskHdr;

static uint64_t
klu_sym_build_signature(void)
{
    uint64_t sig = KLU_SYMCACHE_MAGIC ^ ((uint64_t)sizeof(KluSymDiskHdr) * 0x9e3779b97f4a7c15ULL);
#ifdef PACKAGE_STRING
    for (const unsigned char *p = (const unsigned char *)PACKAGE_STRING; *p; p++)
        sig = (sig ^ (uint64_t)(*p)) * 0x100000001b3ULL;
#endif
    return sig ^ (sig >> 33);
}

#ifndef _WIN32
static int
klu_sym_ensure_secure_dir(char *dir_buf, size_t dir_cap)
{
    uid_t uid = getuid();
    int nw = snprintf(dir_buf, dir_cap, "/var/tmp/ngspice_klusym_v2_%lu", (unsigned long)uid);
    if (nw <= 0 || (size_t)nw >= dir_cap)
        return 0;
    (void)mkdir(dir_buf, 0700);
    struct stat st;
    if (lstat(dir_buf, &st) != 0)
        return 0;
    if (!S_ISDIR(st.st_mode) || S_ISLNK(st.st_mode) || st.st_uid != uid)
        return 0;
    if ((st.st_mode & 0077) != 0) {
        if (chmod(dir_buf, 0700) != 0)
            return 0;
        if (lstat(dir_buf, &st) != 0 || !S_ISDIR(st.st_mode) ||
            st.st_uid != uid || (st.st_mode & 0077) != 0)
            return 0;
    }
    return 1;
}

static int
klu_sym_validate_loaded(int n, const KluSymDiskHdr *hdr, const klu_symbolic *sym)
{
    if (!hdr || !sym || !sym->P || !sym->Q || !sym->R || !sym->Lnz || n <= 0)
        return 0;
    if (hdr->nblocks < 1 || hdr->nblocks > n)
        return 0;
    if (hdr->maxblock < 1 || hdr->maxblock > n)
        return 0;
    if (hdr->structural_rank < 0 || hdr->structural_rank > n || hdr->nzoff < 0)
        return 0;
    if (!isfinite(hdr->symmetry) || !isfinite(hdr->est_flops) ||
        !isfinite(hdr->lnz) || !isfinite(hdr->unz) ||
        hdr->lnz < 0.0 || hdr->unz < 0.0)
        return 0;
    if (sym->R[0] != 0 || sym->R[hdr->nblocks] != n)
        return 0;

    int calc_maxblock = 0;
    for (int b = 0; b < hdr->nblocks; b++) {
        int r0 = sym->R[b], r1 = sym->R[b + 1];
        if (r0 < 0 || r1 < r0 || r1 == r0 || r1 > n)
            return 0;
        int bsz = r1 - r0;
        if (bsz > calc_maxblock)
            calc_maxblock = bsz;
        double lnz_b = sym->Lnz[b];
        if (!isfinite(lnz_b) || (lnz_b < 0.0 && lnz_b != -1.0))
            return 0;
    }
    if (calc_maxblock != hdr->maxblock || calc_maxblock > n)
        return 0;

    uint8_t *seen = (uint8_t *)calloc((size_t)n, 1);
    if (!seen)
        return 0;
    for (int k = 0; k < n; k++) {
        int pk = sym->P[k];
        if (pk < 0 || pk >= n || seen[pk] != 0) {
            free(seen);
            return 0;
        }
        seen[pk] = 1;
    }
    memset(seen, 0, (size_t)n);
    for (int k = 0; k < n; k++) {
        int qk = sym->Q[k];
        if (qk < 0 || qk >= n || seen[qk] != 0) {
            free(seen);
            return 0;
        }
        seen[qk] = 1;
    }
    free(seen);
    return 1;
}
#endif

static klu_symbolic *
klu_analyze_cached(int n, int *Ap, int *Ai, klu_common *Common)
{
    if (n <= 0 || !Ap || !Ai || !Common)
        return klu_analyze(n, Ap, Ai, Common);

    int nz = Ap[n];
    uint64_t h1 = 0, h2 = 0;
    klu_hash_csc_pattern(n, Ap, Ai, Common, &h1, &h2);

    /* 1. Check 4096-slot O(1) 4-way set-associative in-process cache */
    unsigned int set_base = (unsigned int)(h1 & (KLU_SYMCACHE_SETS - 1u)) * KLU_SYMCACHE_WAYS;
    for (unsigned int w = 0; w < KLU_SYMCACHE_WAYS; w++) {
        const KluSymCacheEntry *e = &s_klu_sym_cache[set_base + w];
        if (e->P && e->h1 == h1 && e->h2 == h2 && e->n == n && e->nz == nz &&
            e->ordering == Common->ordering && e->do_btf == Common->btf) {
            klu_symbolic *sym = klu_alloc_symbolic_obj(n, Common);
            if (!sym) break;
            sym->n = n; sym->nz = nz;
            sym->ordering = e->ordering; sym->do_btf = e->do_btf;
            sym->symmetry = e->symmetry; sym->est_flops = e->est_flops;
            sym->lnz = e->lnz; sym->unz = e->unz;
            sym->nzoff = e->nzoff; sym->nblocks = e->nblocks;
            sym->maxblock = e->maxblock; sym->structural_rank = e->structural_rank;
            memcpy(sym->P, e->P, (size_t)n * sizeof(int));
            memcpy(sym->Q, e->Q, (size_t)n * sizeof(int));
            memcpy(sym->R, e->R, (size_t)(n + 1) * sizeof(int));
            memcpy(sym->Lnz, e->Lnz, (size_t)n * sizeof(double));
            Common->status = KLU_OK;
            Common->structural_rank = e->structural_rank;
            return sym;
        }
    }

#ifndef _WIN32
    /* 2. Check persistent per-UID 0700 /var/tmp disk binary cache for medium/large matrices */
    uint64_t build_sig = klu_sym_build_signature();
    char dir_path[128];
    char path[320];
    dir_path[0] = '\0';
    path[0] = '\0';
    int dir_ok = 0;
    if (n >= 256) {
        dir_ok = klu_sym_ensure_secure_dir(dir_path, sizeof(dir_path));
        if (dir_ok) {
            snprintf(path, sizeof(path), "%s/%016llx_%016llx_%d.ksym",
                     dir_path, (unsigned long long)h1, (unsigned long long)h2, n);
            int open_flags = O_RDONLY;
#ifdef O_NOFOLLOW
            open_flags |= O_NOFOLLOW;
#endif
            int fd = open(path, open_flags);
            if (fd >= 0) {
                struct stat st_f;
                FILE *fp = NULL;
                if (fstat(fd, &st_f) == 0 && S_ISREG(st_f.st_mode) && st_f.st_uid == getuid())
                    fp = fdopen(fd, "rb");
                else
                    close(fd);
                if (fp) {
                    KluSymDiskHdr hdr;
                    if (fread(&hdr, sizeof(hdr), 1, fp) == 1 &&
                        hdr.magic == KLU_SYMCACHE_MAGIC && hdr.build_sig == build_sig &&
                        hdr.h1 == h1 && hdr.h2 == h2 &&
                        hdr.n == n && hdr.nz == nz &&
                        hdr.ordering == Common->ordering && hdr.do_btf == Common->btf) {
                        klu_symbolic *sym = klu_alloc_symbolic_obj(n, Common);
                        if (sym) {
                            memset(sym->R, 0, (size_t)(n + 1) * sizeof(int));
                            memset(sym->Lnz, 0, (size_t)n * sizeof(double));
                            size_t ok = 1;
                            ok &= (fread(sym->P, sizeof(int), (size_t)n, fp) == (size_t)n);
                            ok &= (fread(sym->Q, sizeof(int), (size_t)n, fp) == (size_t)n);
                            ok &= (fread(sym->R, sizeof(int), (size_t)(n + 1), fp) == (size_t)(n + 1));
                            ok &= (fread(sym->Lnz, sizeof(double), (size_t)n, fp) == (size_t)n);
                            fclose(fp);
                            if (ok && klu_sym_validate_loaded(n, &hdr, sym)) {
                                sym->n = n; sym->nz = nz;
                                sym->ordering = hdr.ordering; sym->do_btf = hdr.do_btf;
                                sym->symmetry = hdr.symmetry; sym->est_flops = hdr.est_flops;
                                sym->lnz = hdr.lnz; sym->unz = hdr.unz;
                                sym->nzoff = hdr.nzoff; sym->nblocks = hdr.nblocks;
                                sym->maxblock = hdr.maxblock; sym->structural_rank = hdr.structural_rank;
                                Common->status = KLU_OK;
                                Common->structural_rank = hdr.structural_rank;
                                klu_sym_mem_store(h1, h2, sym);
                                return sym;
                            }
                            klu_free_symbolic(&sym, Common);
                            (void)unlink(path);
                        } else {
                            fclose(fp);
                        }
                    } else {
                        fclose(fp);
                        (void)unlink(path);
                    }
                }
            }
        }
    }
#endif

    /* 3. Cache miss: run klu_analyze and populate caches */
    klu_symbolic *sym = klu_analyze(n, Ap, Ai, Common);
    if (sym) {
        klu_sym_mem_store(h1, h2, sym);
#ifndef _WIN32
        if (n >= 256 && dir_ok && path[0] != '\0') {
            char tmp_path[360];
            snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d", path, (int)getpid());
            int create_flags = O_WRONLY | O_CREAT | O_TRUNC | O_EXCL;
#ifdef O_NOFOLLOW
            create_flags |= O_NOFOLLOW;
#endif
            int wfd = open(tmp_path, create_flags, 0600);
            FILE *fp = (wfd >= 0) ? fdopen(wfd, "wb") : NULL;
            if (wfd >= 0 && !fp)
                close(wfd);
            if (fp) {
                KluSymDiskHdr hdr;
                memset(&hdr, 0, sizeof(hdr));
                hdr.magic = KLU_SYMCACHE_MAGIC; hdr.build_sig = build_sig;
                hdr.h1 = h1; hdr.h2 = h2;
                hdr.n = n; hdr.nz = nz;
                hdr.ordering = sym->ordering; hdr.do_btf = sym->do_btf;
                hdr.symmetry = sym->symmetry; hdr.est_flops = sym->est_flops;
                hdr.lnz = sym->lnz; hdr.unz = sym->unz;
                hdr.nzoff = sym->nzoff; hdr.nblocks = sym->nblocks;
                hdr.maxblock = sym->maxblock; hdr.structural_rank = sym->structural_rank;
                size_t ok = 1;
                ok &= (fwrite(&hdr, sizeof(hdr), 1, fp) == 1);
                ok &= (fwrite(sym->P, sizeof(int), (size_t)n, fp) == (size_t)n);
                ok &= (fwrite(sym->Q, sizeof(int), (size_t)n, fp) == (size_t)n);
                ok &= (fwrite(sym->R, sizeof(int), (size_t)(n + 1), fp) == (size_t)(n + 1));
                ok &= (fwrite(sym->Lnz, sizeof(double), (size_t)n, fp) == (size_t)n);
                fclose(fp);
                if (ok)
                    rename(tmp_path, path);
                else
                    unlink(tmp_path);
            }
        }
#endif
    }
    return sym;
}

int
SMPpreOrder (SMPmatrix *Matrix)
{
    if (Matrix->CKTkluMODE)
    {
        if (CircuitIsDigital() && Matrix->SMPkluMatrix->KLUmatrixN == 0) {
          // XSPICE pure digital circuits produce empty KLU matrix
          return 0 ;
        }

#if defined(KLU_JIT_X64_AVAILABLE)
        klu_jit_forget_km (Matrix->SMPkluMatrix) ;
#endif
        extern double seconds(void);
        double t_ka0 = seconds();
        Matrix->SMPkluMatrix->KLUmatrixSymbolic = klu_analyze_cached ((int)Matrix->SMPkluMatrix->KLUmatrixN, Matrix->SMPkluMatrix->KLUmatrixAp,
                                                                      Matrix->SMPkluMatrix->KLUmatrixAi, Matrix->SMPkluMatrix->KLUmatrixCommon) ;
        double t_ka1 = seconds();
        if (getenv("NGSPICE_SETUP_PROF"))
            fprintf(stderr, "[SETUP_PROF] klu_analyze=%.4fs (N=%u NZ=%u)\n",
                    t_ka1 - t_ka0, Matrix->SMPkluMatrix->KLUmatrixN, Matrix->SMPkluMatrix->KLUmatrixNZ);

        if (Matrix->SMPkluMatrix->KLUmatrixSymbolic == NULL)
        {
            if (Matrix->SMPkluMatrix->KLUmatrixCommon->status == KLU_EMPTY_MATRIX)
            {
                fprintf (stderr, "Error (PreOrder): KLU Matrix is empty\n") ;
                return 0 ;
            } else {
                fprintf (stderr, "Error (PreOrder): KLUsymbolic object is NULL. A problem occurred\n") ;
                return 1 ;
            }
        } else {
            return 0 ;
        }
    } else {
        spMNA_Preorder (Matrix->SPmatrix) ;
        return spError (Matrix->SPmatrix) ;
    }
}

/*
 * SMPprintRHS()
 */

void
SMPprintRHS (SMPmatrix *Matrix, char *Filename, RealVector RHS, RealVector iRHS)
{
    if (!Matrix->CKTkluMODE)
        spFileVector (Matrix->SPmatrix, Filename, RHS, iRHS) ;
}

/*
 * SMPprint()
 */

void
SMPprint (SMPmatrix *Matrix, char *Filename)
{
    if (Matrix->CKTkluMODE)
    {
        if (Matrix->SMPkluMatrix->KLUmatrixIsComplex)
        {
            klu_z_print (Matrix->SMPkluMatrix->KLUmatrixAp, Matrix->SMPkluMatrix->KLUmatrixAi, Matrix->SMPkluMatrix->KLUmatrixAxComplex,
                         (int)Matrix->SMPkluMatrix->KLUmatrixN, NULL, NULL) ;
        } else {
            klu_print (Matrix->SMPkluMatrix->KLUmatrixAp, Matrix->SMPkluMatrix->KLUmatrixAi, Matrix->SMPkluMatrix->KLUmatrixAx,
                       (int)Matrix->SMPkluMatrix->KLUmatrixN, NULL, NULL) ;
        }
    } else {
        if (Filename)
            spFileMatrix (Matrix->SPmatrix, Filename, "Circuit Matrix", 0, 1, 1) ;
        else
            spPrint (Matrix->SPmatrix, 0, 1, 1) ;
    }
}

#ifdef CIDER
void
SMPprintKLUforCIDER (SMPmatrix *Matrix, char *Filename)
{
    unsigned int i ;
    double *KLUmatrixAx ;

    if (Matrix->CKTkluMODE)
    {
        if (Matrix->SMPkluMatrix->KLUmatrixIsComplex)
        {
            klu_z_print (Matrix->SMPkluMatrix->KLUmatrixAp, Matrix->SMPkluMatrix->KLUmatrixAi, Matrix->SMPkluMatrix->KLUmatrixAxComplex,
                         (int)Matrix->SMPkluMatrix->KLUmatrixN, NULL, NULL) ;
        } else {
            /* Allocate the Real Matrix */
            KLUmatrixAx = (double *) malloc (Matrix->SMPkluMatrix->KLUmatrixNZ * sizeof(double)) ;

            /* Copy the Complex Matrix into the Real Matrix */
            for (i = 0 ; i < Matrix->SMPkluMatrix->KLUmatrixNZ ; i++) {
                KLUmatrixAx [i] = Matrix->SMPkluMatrix->KLUmatrixAxComplex [2 * i] ;
            }

            /* Print the Real Matrix */
            klu_print (Matrix->SMPkluMatrix->KLUmatrixAp, Matrix->SMPkluMatrix->KLUmatrixAi, KLUmatrixAx, (int)Matrix->SMPkluMatrix->KLUmatrixN, NULL, NULL) ;

            /* Free the Real Matrix Storage */
            free (KLUmatrixAx) ;
        }
    } else {
        if (Filename)
            spFileMatrix (Matrix->SPmatrix, Filename, "Circuit Matrix", 0, 1, 1) ;
        else
            spPrint (Matrix->SPmatrix, 0, 1, 1) ;
    }
}
#endif

/*
 * SMPgetError()
 */
void
SMPgetError (SMPmatrix *Matrix, int *Col, int *Row)
{
    if (Matrix->CKTkluMODE)
    {
        if (Matrix->SMPkluMatrix->KLUmatrixNZ == 0) {
            *Row = 0 ;
            *Col = 0 ;
        } else {
            *Row = Matrix->SMPkluMatrix->KLUmatrixCommon->singular_col + 1 ;
            *Col = Matrix->SMPkluMatrix->KLUmatrixCommon->singular_col + 1 ;
        }
    } else {
        spWhereSingular (Matrix->SPmatrix, Row, Col) ;
    }
}

void
spDeterminant_KLU (SMPmatrix *Matrix, int *pExponent, RealNumber *pDeterminant, RealNumber *piDeterminant)
{
    int I, Size ;
    RealNumber Norm, nr, ni ;
    ComplexNumber Pivot, cDeterminant, Udiag ;

    int *P, *Q ;
    double *Rs, *Ux, *Uz ;
    unsigned int nSwap, nSwapP, nSwapQ ;

#define  NORM(a)     (nr = ABS((a).Real), ni = ABS((a).Imag), MAX (nr,ni))

    *pExponent = 0 ;

    if (Matrix->SMPkluMatrix->KLUmatrixCommon->status == KLU_SINGULAR)
    {
	*pDeterminant = 0.0 ;
        if (Matrix->SMPkluMatrix->KLUmatrixIsComplex == KLUMatrixComplex)
        {
            *piDeterminant = 0.0 ;
        }
        return ;
    }

    Size = (int)Matrix->SMPkluMatrix->KLUmatrixN ;
    I = 0 ;

    P = (int *) malloc ((size_t)Matrix->SMPkluMatrix->KLUmatrixN * sizeof (int)) ;
    Q = (int *) malloc ((size_t)Matrix->SMPkluMatrix->KLUmatrixN * sizeof (int)) ;

    Ux = (double *) malloc ((size_t)Matrix->SMPkluMatrix->KLUmatrixN * sizeof (double)) ;

    Rs = (double *) malloc ((size_t)Matrix->SMPkluMatrix->KLUmatrixN * sizeof (double)) ;

    if (Matrix->SMPkluMatrix->KLUmatrixIsComplex == KLUMatrixComplex)        /* Complex Case. */
    {
	cDeterminant.Real = 1.0 ;
        cDeterminant.Imag = 0.0 ;

        Uz = (double *) malloc ((size_t)Matrix->SMPkluMatrix->KLUmatrixN * sizeof (double)) ;
/*
        int *Lp, *Li, *Up, *Ui, *Fp, *Fi, *P, *Q ;
        double *Lx, *Lz, *Ux, *Uz, *Fx, *Fz, *Rs ;
        Lp = (int *) malloc (((size_t)Matrix->CKTkluN + 1) * sizeof (int)) ;
        Li = (int *) malloc ((size_t)Matrix->CKTkluNumeric->lnz * sizeof (int)) ;
        Lx = (double *) malloc ((size_t)Matrix->CKTkluNumeric->lnz * sizeof (double)) ;
        Lz = (double *) malloc ((size_t)Matrix->CKTkluNumeric->lnz * sizeof (double)) ;
        Up = (int *) malloc (((size_t)Matrix->CKTkluN + 1) * sizeof (int)) ;
        Ui = (int *) malloc ((size_t)Matrix->CKTkluNumeric->unz * sizeof (int)) ;
        Ux = (double *) malloc ((size_t)Matrix->CKTkluNumeric->unz * sizeof (double)) ;
        Uz = (double *) malloc ((size_t)Matrix->CKTkluNumeric->unz * sizeof (double)) ;
        Fp = (int *) malloc (((size_t)Matrix->CKTkluN + 1) * sizeof (int)) ;
        Fi = (int *) malloc ((size_t)Matrix->CKTkluNumeric->Offp [Matrix->CKTkluN] * sizeof (int)) ;
        Fx = (double *) malloc ((size_t)Matrix->CKTkluNumeric->Offp [Matrix->CKTkluN] * sizeof (double)) ;
        Fz = (double *) malloc ((size_t)Matrix->CKTkluNumeric->Offp [Matrix->CKTkluN] * sizeof (double)) ;
        klu_z_extract (Matrix->CKTkluNumeric, Matrix->CKTkluSymbolic,
                       Lp, Li, Lx, Lz,
                       Up, Ui, Ux, Uz,
                       Fp, Fi, Fx, Fz,
                       P, Q, Rs, NULL,
                       Matrix->CKTkluCommon) ;
*/
        klu_z_extract_Udiag (Matrix->SMPkluMatrix->KLUmatrixNumericComplex, Matrix->SMPkluMatrix->KLUmatrixSymbolic, Ux, Uz, P, Q, Rs, Matrix->SMPkluMatrix->KLUmatrixCommon) ;
/*
        for (I = 0 ; I < Matrix->CKTkluNumeric->lnz ; I++)
        {
            printf ("L - Value: %-.9g\t%-.9g\n", Lx [I], Lz [I]) ;
        }
        for (I = 0 ; I < Matrix->CKTkluNumeric->unz ; I++)
        {
            printf ("U - Value: %-.9g\t%-.9g\n", Ux [I], Uz [I]) ;
        }
        for (I = 0 ; I < Matrix->CKTkluNumeric->Offp [Matrix->CKTkluN] ; I++)
        {
            printf ("F - Value: %-.9g\t%-.9g\n", Fx [I], Fz [I]) ;
        }

        for (I = 0 ; I < Matrix->CKTkluN ; I++)
        {
            printf ("U - Value: %-.9g\t%-.9g\n", Ux [I], Uz [I]) ;
        }
*/
        nSwapP = 0 ;
        for (I = 0 ; I < (int)Matrix->SMPkluMatrix->KLUmatrixN ; I++)
        {
            if (P [I] != I)
            {
                nSwapP++ ;
            }
        }
        nSwapP /= 2 ;

        nSwapQ = 0 ;
        for (I = 0 ; I < (int)Matrix->SMPkluMatrix->KLUmatrixN ; I++)
        {
            if (Q [I] != I)
            {
                nSwapQ++ ;
            }
        }
        nSwapQ /= 2 ;

        nSwap = nSwapP + nSwapQ ;
/*
        free (Lp) ;
        free (Li) ;
        free (Lx) ;
        free (Lz) ;
        free (Up) ;
        free (Ui) ;
        free (Fp) ;
        free (Fi) ;
        free (Fx) ;
        free (Fz) ;
*/
        I = 0 ;
        while (I < Size)
        {
            Udiag.Real = 1 / (Ux [I] * Rs [I]) ;
            Udiag.Imag = Uz [I] * Rs [I] ;

//            printf ("Udiag.Real: %-.9g\tUdiag.Imag %-.9g\n", Udiag.Real, Udiag.Imag) ;

            CMPLX_RECIPROCAL (Pivot, Udiag) ;
            CMPLX_MULT_ASSIGN (cDeterminant, Pivot) ;

//            printf ("cDeterminant.Real: %-.9g\tcDeterminant.Imag %-.9g\n", cDeterminant.Real, cDeterminant.Imag) ;

	    /* Scale Determinant. */
            Norm = NORM (cDeterminant) ;
            if (Norm != 0.0)
            {
		while (Norm >= 1.0e12)
                {
		    cDeterminant.Real *= 1.0e-12 ;
                    cDeterminant.Imag *= 1.0e-12 ;
                    *pExponent += 12 ;
                    Norm = NORM (cDeterminant) ;
                }
                while (Norm < 1.0e-12)
                {
		    cDeterminant.Real *= 1.0e12 ;
                    cDeterminant.Imag *= 1.0e12 ;
                    *pExponent -= 12 ;
                    Norm = NORM (cDeterminant) ;
                }
            }
            I++ ;
        }

	/* Scale Determinant again, this time to be between 1.0 <= x < 10.0. */
        Norm = NORM (cDeterminant) ;
        if (Norm != 0.0)
        {
	    while (Norm >= 10.0)
            {
		cDeterminant.Real *= 0.1 ;
                cDeterminant.Imag *= 0.1 ;
                (*pExponent)++ ;
                Norm = NORM (cDeterminant) ;
            }
            while (Norm < 1.0)
            {
		cDeterminant.Real *= 10.0 ;
                cDeterminant.Imag *= 10.0 ;
                (*pExponent)-- ;
                Norm = NORM (cDeterminant) ;
            }
        }
        if (nSwap % 2 != 0)
        {
            CMPLX_NEGATE (cDeterminant) ;
        }

        *pDeterminant = cDeterminant.Real ;
        *piDeterminant = cDeterminant.Imag ;

        free (Uz) ;
    }
    else
    {
	/* Real Case. */
        *pDeterminant = 1.0 ;

        klu_extract_Udiag (Matrix->SMPkluMatrix->KLUmatrixNumeric, Matrix->SMPkluMatrix->KLUmatrixSymbolic, Ux, P, Q, Rs, Matrix->SMPkluMatrix->KLUmatrixCommon) ;

        nSwapP = 0 ;
        for (I = 0 ; I < (int)Matrix->SMPkluMatrix->KLUmatrixN ; I++)
        {
            if (P [I] != I)
            {
                nSwapP++ ;
            }
        }
        nSwapP /= 2 ;

        nSwapQ = 0 ;
        for (I = 0 ; I < (int)Matrix->SMPkluMatrix->KLUmatrixN ; I++)
        {
            if (Q [I] != I)
            {
                nSwapQ++ ;
            }
        }
        nSwapQ /= 2 ;

        nSwap = nSwapP + nSwapQ ;

        while (I < Size)
        {
            *pDeterminant /= (Ux [I] * Rs [I]) ;

	    /* Scale Determinant. */
            if (*pDeterminant != 0.0)
            {
		while (ABS(*pDeterminant) >= 1.0e12)
                {
		    *pDeterminant *= 1.0e-12 ;
                    *pExponent += 12 ;
                }
                while (ABS(*pDeterminant) < 1.0e-12)
                {
		    *pDeterminant *= 1.0e12 ;
                    *pExponent -= 12 ;
                }
            }
            I++ ;
        }

	/* Scale Determinant again, this time to be between 1.0 <= x <
           10.0. */
        if (*pDeterminant != 0.0)
        {
	    while (ABS(*pDeterminant) >= 10.0)
            {
		*pDeterminant *= 0.1 ;
                (*pExponent)++ ;
            }
            while (ABS(*pDeterminant) < 1.0)
            {
		*pDeterminant *= 10.0 ;
                (*pExponent)-- ;
            }
        }
        if (nSwap % 2 != 0)
        {
            *pDeterminant = -*pDeterminant ;
        }
    }

    free (P) ;
    free (Q) ;
    free (Ux) ;
    free (Rs) ;
}

/*
 * SMPcProdDiag()
 *    note: obsolete for Spice3d2 and later
 */
int
SMPcProdDiag (SMPmatrix *Matrix, SPcomplex *pMantissa, int *pExponent)
{
    if (Matrix->CKTkluMODE)
    {
        spDeterminant_KLU (Matrix, pExponent, &(pMantissa->real), &(pMantissa->imag)) ;
    } else {
        spDeterminant (Matrix->SPmatrix, pExponent, &(pMantissa->real), &(pMantissa->imag)) ;
    }
    return spError (Matrix->SPmatrix) ;
}

/*
 * SMPcDProd()
 */
int
SMPcDProd (SMPmatrix *Matrix, SPcomplex *pMantissa, int *pExponent)
{
    double	re, im, x, y, z;
    int		p;

    if (Matrix->CKTkluMODE)
    {
        spDeterminant_KLU (Matrix, &p, &re, &im) ;
    } else {
        spDeterminant (Matrix->SPmatrix, &p, &re, &im) ;
    }

#ifndef M_LN2
#define M_LN2   0.69314718055994530942
#endif
#ifndef M_LN10
#define M_LN10  2.30258509299404568402
#endif

#ifdef debug_print
    printf ("Determinant 10: (%20g,%20g)^%d\n", re, im, p) ;
#endif

    /* Convert base 10 numbers to base 2 numbers, for comparison */
    y = p * M_LN10 / M_LN2;
    x = (int) y;
    y -= x;

    /* ASSERT
     *	x = integral part of exponent, y = fraction part of exponent
     */

    /* Fold in the fractional part */
#ifdef debug_print
    printf (" ** base10 -> base2 int =  %g, frac = %20g\n", x, y) ;
#endif
    z = pow (2.0, y) ;
    re *= z ;
    im *= z ;
#ifdef debug_print
    printf (" ** multiplier = %20g\n", z) ;
#endif

    /* Re-normalize (re or im may be > 2.0 or both < 1.0 */
    if (re != 0.0)
    {
	y = logb (re) ;
	if (im != 0.0)
	    z = logb (im) ;
	else
	    z = 0 ;
    } else if (im != 0.0) {
	z = logb (im) ;
	y = 0 ;
    } else {
	/* Singular */
	/*printf("10 -> singular\n");*/
	y = 0 ;
	z = 0 ;
    }

#ifdef debug_print
    printf (" ** renormalize changes = %g,%g\n", y, z) ;
#endif
    if (y < z)
	y = z ;

    *pExponent = (int)(x + y) ;
    x = scalbn (re, (int) -y) ;
    z = scalbn (im, (int) -y) ;
#ifdef debug_print
    printf (" ** values are: re %g, im %g, y %g, re' %g, im' %g\n", re, im, y, x, z) ;
#endif
    pMantissa->real = scalbn (re, (int) -y) ;
    pMantissa->imag = scalbn (im, (int) -y) ;

#ifdef debug_print
    printf ("Determinant 10->2: (%20g,%20g)^%d\n", pMantissa->real, pMantissa->imag, *pExponent) ;
#endif

    if (Matrix->CKTkluMODE)
    {
        return 0 ;
    } else {
        return spError (Matrix->SPmatrix) ;
    }
}



/*
 *  The following routines need internal knowledge of the Sparse data
 *  structures.
 */

/*
 *  LOAD GMIN
 *
 *  This routine adds Gmin to each diagonal element.  Because Gmin is
 *  added to the current diagonal, which may bear little relation to
 *  what the outside world thinks is a diagonal, and because the
 *  elements that are diagonals may change after calling spOrderAndFactor,
 *  use of this routine is not recommended.  It is included here simply
 *  for compatibility with Spice3.
 */


static void
LoadGmin_CSC (double **diag, unsigned int n, double Gmin)
{
    unsigned int i ;

    if (Gmin != 0.0) {
#ifdef USE_OMP
        int gmin_t = omp_get_max_threads () ;
        int gmin_cap = (n >= 100000u) ? 64 : 16 ;
        if (gmin_t > gmin_cap) gmin_t = gmin_cap ;
        gmin_t = klu_topo_clamp_threads (gmin_t, 0) ;
        if (n >= 16384 && gmin_t > 1)
        {
            int use_guided_gm = ngspice_topo_is_hybrid () ;
            #pragma omp parallel num_threads(gmin_t)
            {
                KLU_SMP_HEAL_AFFINITY () ;
                if (use_guided_gm)
                {
                    #pragma omp for schedule(guided, 2048)
                    for (i = 0 ; i < n ; i++) {
                        if (diag [i] != NULL) *(diag [i]) += Gmin ;
                    }
                }
                else
                {
                    #pragma omp for schedule(static)
                    for (i = 0 ; i < n ; i++) {
                        if (diag [i] != NULL) *(diag [i]) += Gmin ;
                    }
                }
            }
        }
        else
        {
            for (i = 0 ; i < n ; i++) {
                if (diag [i] != NULL) *(diag [i]) += Gmin ;
            }
        }
#else
        for (i = 0 ; i < n ; i++) {
            if (diag [i] != NULL) {
                *(diag [i]) += Gmin ;
            }
        }
#endif
    }
}

static void
LoadGmin (SMPmatrix *eMatrix, double Gmin)
{
    MatrixPtr Matrix = eMatrix->SPmatrix ;
    int I ;
    ArrayOfElementPtrs Diag ;
    ElementPtr diag ;

    /* Begin `LoadGmin'. */
    assert (IS_SPARSE (Matrix)) ;

    if (Gmin != 0.0) {
	Diag = Matrix->Diag ;
	for (I = Matrix->Size ; I > 0 ; I--)
        {
	    if ((diag = Diag [I]) != NULL)
		diag->Real += Gmin ;
	}
    }
    return ;
}




/*
 *  FIND ELEMENT
 *
 *  This routine finds an element in the matrix by row and column number.
 *  If the element exists, a pointer to it is returned.  If not, then NULL
 *  is returned unless the CreateIfMissing flag is TRUE, in which case a
 *  pointer to the new element is returned.
 */

SMPelement *
SMPfindElt (SMPmatrix *eMatrix, int Row, int Col, int CreateIfMissing)
{
    MatrixPtr Matrix = eMatrix->SPmatrix ;

    if (eMatrix->CKTkluMODE)
    {
        int i ;

        Row = Row - 1 ;
        Col = Col - 1 ;
        if (Col < 0) {
//            printf ("Information: Cannot find an element with row '%d' and column '%d' in the KLU matrix\n", Row, Col) ;
            return NULL ;
        }
        for (i = eMatrix->SMPkluMatrix->KLUmatrixAp [Col] ; i < eMatrix->SMPkluMatrix->KLUmatrixAp [Col + 1] ; i++) {
            if (eMatrix->SMPkluMatrix->KLUmatrixAi [i] == Row) {
                if (eMatrix->SMPkluMatrix->KLUmatrixIsComplex == KLUmatrixReal) {
                    return (SMPelement *) &(eMatrix->SMPkluMatrix->KLUmatrixAx [i]) ;
                } else if (eMatrix->SMPkluMatrix->KLUmatrixIsComplex == KLUMatrixComplex) {
                    return (SMPelement *) &(eMatrix->SMPkluMatrix->KLUmatrixAxComplex [2 * i]) ;
                } else {
                    printf ("Information: Cannot find an element with row '%d' and column '%d' in the KLU matrix\n", Row, Col) ;
                    return NULL ;
                }
            }
        }
        return NULL ;
    } else {
        ElementPtr Element ;

        /* Begin `SMPfindElt'. */
        assert (IS_SPARSE (Matrix)) ;
        Row = Matrix->ExtToIntRowMap [Row] ;
        Col = Matrix->ExtToIntColMap [Col] ;
        Element = Matrix->FirstInCol [Col] ;
        Element = spcFindElementInCol (Matrix, &Element, Row, Col, CreateIfMissing) ;
        return (SMPelement *)Element ;
    }
}

/* XXX The following should probably be implemented in spUtils */

/*
 * SMPcZeroCol()
 */
int
SMPcZeroCol (SMPmatrix *eMatrix, int Col)
{
    MatrixPtr Matrix = eMatrix->SPmatrix ;
    ElementPtr	Element ;

    if (eMatrix->CKTkluMODE)
    {
        int i ;
        for (i = eMatrix->SMPkluMatrix->KLUmatrixAp [Col - 1] ; i < eMatrix->SMPkluMatrix->KLUmatrixAp [Col] ; i++)
        {
            eMatrix->SMPkluMatrix->KLUmatrixAxComplex [2 * i] = 0 ;
            eMatrix->SMPkluMatrix->KLUmatrixAxComplex [2 * i + 1] = 0 ;
        }
        return 0 ;
    } else {
        Col = Matrix->ExtToIntColMap [Col] ;
        for (Element = Matrix->FirstInCol [Col] ; Element != NULL ; Element = Element->NextInCol)
        {
            Element->Real = 0.0 ;
            Element->Imag = 0.0 ;
        }
        return spError (Matrix) ;
    }
}

/*
 * SMPcAddCol()
 */
int
SMPcAddCol (SMPmatrix *eMatrix, int Accum_Col, int Addend_Col)
{
    MatrixPtr Matrix = eMatrix->SPmatrix ;
    ElementPtr	Accum, Addend, *Prev ;

    Accum_Col = Matrix->ExtToIntColMap [Accum_Col] ;
    Addend_Col = Matrix->ExtToIntColMap [Addend_Col] ;

    Addend = Matrix->FirstInCol [Addend_Col] ;
    Prev = &Matrix->FirstInCol [Accum_Col] ;
    Accum = *Prev;

    while (Addend != NULL)
    {
	while (Accum && Accum->Row < Addend->Row)
        {
	    Prev = &Accum->NextInCol ;
	    Accum = *Prev ;
	}
	if (!Accum || Accum->Row > Addend->Row)
        {
	    Accum = spcCreateElement (Matrix, Addend->Row, Accum_Col, Prev, 0) ;
	}
	Accum->Real += Addend->Real ;
	Accum->Imag += Addend->Imag ;
	Addend = Addend->NextInCol ;
    }

    return spError (Matrix) ;
}

/*
 * SMPzeroRow()
 */
int
SMPzeroRow (SMPmatrix *eMatrix, int Row)
{
    MatrixPtr Matrix = eMatrix->SPmatrix ;
    ElementPtr	Element ;

    Row = Matrix->ExtToIntColMap [Row] ;

    if (Matrix->RowsLinked == NO)
	spcLinkRows (Matrix) ;

    if (Matrix->PreviousMatrixWasComplex || Matrix->Complex)
    {
	for (Element = Matrix->FirstInRow[Row] ; Element != NULL; Element = Element->NextInRow)
	{
	    Element->Real = 0.0 ;
	    Element->Imag = 0.0 ;
	}
    } else {
	for (Element = Matrix->FirstInRow [Row] ; Element != NULL ; Element = Element->NextInRow)
	{
	    Element->Real = 0.0 ;
	}
    }

    return spError (Matrix) ;
}

/*
 * SMPconstMult()
 */
void
SMPconstMult (SMPmatrix *Matrix, double constant)
{
    if (Matrix->CKTkluMODE)
    {
        if (Matrix->SMPkluMatrix->KLUmatrixIsComplex)
        {
            klu_z_constant_multiply (Matrix->SMPkluMatrix->KLUmatrixAp, Matrix->SMPkluMatrix->KLUmatrixAxComplex,
                                     (int)Matrix->SMPkluMatrix->KLUmatrixN, Matrix->SMPkluMatrix->KLUmatrixCommon, constant) ;
        } else {
            klu_constant_multiply (Matrix->SMPkluMatrix->KLUmatrixAp, Matrix->SMPkluMatrix->KLUmatrixAx,
                                   (int)Matrix->SMPkluMatrix->KLUmatrixN, Matrix->SMPkluMatrix->KLUmatrixCommon, constant) ;
        }
    } else {
        spConstMult (Matrix->SPmatrix, constant) ;
    }
}

/*
 * SMPmultiply()
 */
void
SMPmultiply (SMPmatrix *Matrix, double *RHS, double *Solution, double *iRHS, double *iSolution)
{
    if (Matrix->CKTkluMODE)
    {
        int *Ap_CSR, *Ai_CSR ;
        double *Ax_CSR ;

        Ap_CSR = (int *) malloc ((size_t)(Matrix->SMPkluMatrix->KLUmatrixN + 1) * sizeof (int)) ;
        Ai_CSR = (int *) malloc ((size_t)Matrix->SMPkluMatrix->KLUmatrixNZ * sizeof (int)) ;

        if (Matrix->SMPkluMatrix->KLUmatrixIsComplex)
        {
            Ax_CSR = (double *) malloc ((size_t)(2 * Matrix->SMPkluMatrix->KLUmatrixNZ) * sizeof (double)) ;
            klu_z_convert_matrix_in_CSR (Matrix->SMPkluMatrix->KLUmatrixAp, Matrix->SMPkluMatrix->KLUmatrixAi, Matrix->SMPkluMatrix->KLUmatrixAxComplex, Ap_CSR,
                                         Ai_CSR, Ax_CSR, (int)Matrix->SMPkluMatrix->KLUmatrixN, (int)Matrix->SMPkluMatrix->KLUmatrixNZ, Matrix->SMPkluMatrix->KLUmatrixCommon) ;
            klu_z_matrix_vector_multiply (Ap_CSR, Ai_CSR, Ax_CSR, RHS, Solution, iRHS, iSolution, NULL, NULL,
                                          (int)Matrix->SMPkluMatrix->KLUmatrixN, Matrix->SMPkluMatrix->KLUmatrixCommon) ;
        } else {
            Ax_CSR = (double *) malloc ((size_t)Matrix->SMPkluMatrix->KLUmatrixNZ * sizeof (double)) ;
            klu_convert_matrix_in_CSR (Matrix->SMPkluMatrix->KLUmatrixAp, Matrix->SMPkluMatrix->KLUmatrixAi, Matrix->SMPkluMatrix->KLUmatrixAx, Ap_CSR, Ai_CSR,
                                       Ax_CSR, (int)Matrix->SMPkluMatrix->KLUmatrixN, (int)Matrix->SMPkluMatrix->KLUmatrixNZ, Matrix->SMPkluMatrix->KLUmatrixCommon) ;
            klu_matrix_vector_multiply (Ap_CSR, Ai_CSR, Ax_CSR, RHS, Solution, NULL, NULL,
                                        (int)Matrix->SMPkluMatrix->KLUmatrixN, Matrix->SMPkluMatrix->KLUmatrixCommon) ;
            iSolution = iRHS ;
        }

        free (Ap_CSR) ;
        free (Ai_CSR) ;
        free (Ax_CSR) ;
    } else {
        spMultiply (Matrix->SPmatrix, RHS, Solution, iRHS, iSolution) ;
    }
}

