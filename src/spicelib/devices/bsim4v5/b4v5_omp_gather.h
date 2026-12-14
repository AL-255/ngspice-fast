/* Conflict-free parallel CSR/slot gather & work-size OpenMP clamping for BSIM4v5/v6.
 * Parameterized via B4P(x) -> BSIM4v5##x or BSIM4v6##x.
 */
#ifdef USE_OMP

#include <stdlib.h>
#include <stdint.h>
#include <string.h>

extern void ngspice_note_circuit_work(const void *ckt, int work, int nz);
extern int  ngspice_get_circuit_omp_threads(const void *ckt, int local_work, int min_par_work);

#ifndef B4_GATHER_TYPES_DEFINED
#define B4_GATHER_TYPES_DEFINED

#define B4_HEAVY_THRESH 4096u

typedef struct {
    int slotStart;
    int slotEnd;
} B4GatherBlock;

typedef struct {
    uint32_t pStart;
    uint32_t pEnd;
} B4HeavyChunk;

typedef struct {
    double *targetPtr;
    int     targetNode;
    int     chunkStart;
    int     chunkEnd;
} B4HeavySlot;

typedef struct {
    uintptr_t ptrAddr;
    uint32_t  valIdx;
} B4PtrValPair;

static int
b4_cmp_ptr_val_pair(const void *a, const void *b)
{
    const B4PtrValPair *pa = (const B4PtrValPair *)a;
    const B4PtrValPair *pb = (const B4PtrValPair *)b;
    if (pa->ptrAddr < pb->ptrAddr) return -1;
    if (pa->ptrAddr > pb->ptrAddr) return 1;
    if (pa->valIdx < pb->valIdx) return -1;
    if (pa->valIdx > pb->valIdx) return 1;
    return 0;
}

typedef struct {
    int          valid;
    int          instCount;
    void        *instArray;
    SMPmatrix   *cktMatrix;
    double      *kluAx;
    unsigned int kluNz;
    double      *firstPtr;
    double      *lastPtr;

    uint32_t    *instValBase;       /* [instCount + 1] */
    uint32_t     totalVals;
    double      *stampBuf;          /* 64B-aligned [totalVals] */

    /* Normal + Heavy Matrix CSR gather */
    int             nMatSlots;
    double        **matSlotPtr;     /* [nMatSlots] */
    uint32_t       *matRowPtr;      /* [nMatSlots + 1] */
    uint32_t       *matColIdx;      /* [totalMatTerms] */
    int             nMatBlocks;
    B4GatherBlock  *matBlocks;
    int             nMatHeavySlots;
    B4HeavySlot    *matHeavySlots;
    int             nMatHeavyChunks;
    B4HeavyChunk   *matHeavyChunks;
    double         *matHeavyPartials;

    /* Normal + Heavy RHS CSR gather */
    int             nRhsSlots;
    int            *rhsSlotNode;    /* [nRhsSlots] */
    uint32_t       *rhsRowPtr;      /* [nRhsSlots + 1] */
    uint32_t       *rhsColIdx;      /* [totalRhsTerms] */
    int             nRhsBlocks;
    B4GatherBlock  *rhsBlocks;
    int             nRhsHeavySlots;
    B4HeavySlot    *rhsHeavySlots;
    int             nRhsHeavyChunks;
    B4HeavyChunk   *rhsHeavyChunks;
    double         *rhsHeavyPartials;
} B4GatherSched;

static void
b4_free_gather_sched(B4GatherSched *gs)
{
    if (!gs)
        return;
    free(gs->instValBase);
    free(gs->stampBuf);
    free(gs->matSlotPtr);
    free(gs->matRowPtr);
    free(gs->matColIdx);
    free(gs->matBlocks);
    free(gs->matHeavySlots);
    free(gs->matHeavyChunks);
    free(gs->matHeavyPartials);
    free(gs->rhsSlotNode);
    free(gs->rhsRowPtr);
    free(gs->rhsColIdx);
    free(gs->rhsBlocks);
    free(gs->rhsHeavySlots);
    free(gs->rhsHeavyChunks);
    free(gs->rhsHeavyPartials);
    free(gs);
}

static B4GatherBlock *
b4_build_mat_blocks(int nSlots, double **slotPtr, const uint32_t *rowPtr,
                    uint32_t nNormTerms, int *outNBlocks)
{
    *outNBlocks = 0;
    if (nSlots <= 0)
        return NULL;
    uint32_t target = nNormTerms / 256u;
    if (target < 256u) target = 256u;
    if (target > 2048u) target = 2048u;

    int cap = (int)(nNormTerms / target) + 64;
    if (cap > nSlots) cap = nSlots;
    if (cap < 8) cap = 8;
    B4GatherBlock *blks = (B4GatherBlock *)malloc((size_t)cap * sizeof(B4GatherBlock));
    if (!blks)
        return NULL;

    int nb = 0;
    int bStart = 0;
    uint32_t acc = 0;
    for (int s = 0; s < nSlots; s++) {
        if (s > bStart && acc >= target) {
            uintptr_t prevLine = ((uintptr_t)slotPtr[s - 1]) >> 6;
            uintptr_t curLine  = ((uintptr_t)slotPtr[s]) >> 6;
            if (curLine != prevLine) {
                if (nb >= cap) {
                    cap *= 2;
                    B4GatherBlock *tmp = (B4GatherBlock *)realloc(blks, (size_t)cap * sizeof(B4GatherBlock));
                    if (!tmp) { free(blks); return NULL; }
                    blks = tmp;
                }
                blks[nb].slotStart = bStart;
                blks[nb].slotEnd   = s;
                nb++;
                bStart = s;
                acc = 0;
            }
        }
        acc += rowPtr[s + 1] - rowPtr[s];
    }
    if (bStart < nSlots) {
        if (nb >= cap) {
            cap += 4;
            B4GatherBlock *tmp = (B4GatherBlock *)realloc(blks, (size_t)cap * sizeof(B4GatherBlock));
            if (!tmp) { free(blks); return NULL; }
            blks = tmp;
        }
        blks[nb].slotStart = bStart;
        blks[nb].slotEnd   = nSlots;
        nb++;
    }
    *outNBlocks = nb;
    return blks;
}

static B4GatherBlock *
b4_build_rhs_blocks(int nSlots, const int *slotNode, const uint32_t *rowPtr,
                    uint32_t nNormTerms, int *outNBlocks)
{
    *outNBlocks = 0;
    if (nSlots <= 0)
        return NULL;
    uint32_t target = nNormTerms / 256u;
    if (target < 256u) target = 256u;
    if (target > 2048u) target = 2048u;

    int cap = (int)(nNormTerms / target) + 64;
    if (cap > nSlots) cap = nSlots;
    if (cap < 8) cap = 8;
    B4GatherBlock *blks = (B4GatherBlock *)malloc((size_t)cap * sizeof(B4GatherBlock));
    if (!blks)
        return NULL;

    int nb = 0;
    int bStart = 0;
    uint32_t acc = 0;
    for (int s = 0; s < nSlots; s++) {
        if (s > bStart && acc >= target) {
            int prevLine = slotNode[s - 1] >> 4;
            int curLine  = slotNode[s] >> 4;
            if (curLine != prevLine) {
                if (nb >= cap) {
                    cap *= 2;
                    B4GatherBlock *tmp = (B4GatherBlock *)realloc(blks, (size_t)cap * sizeof(B4GatherBlock));
                    if (!tmp) { free(blks); return NULL; }
                    blks = tmp;
                }
                blks[nb].slotStart = bStart;
                blks[nb].slotEnd   = s;
                nb++;
                bStart = s;
                acc = 0;
            }
        }
        acc += rowPtr[s + 1] - rowPtr[s];
    }
    if (bStart < nSlots) {
        if (nb >= cap) {
            cap += 4;
            B4GatherBlock *tmp = (B4GatherBlock *)realloc(blks, (size_t)cap * sizeof(B4GatherBlock));
            if (!tmp) { free(blks); return NULL; }
            blks = tmp;
        }
        blks[nb].slotStart = bStart;
        blks[nb].slotEnd   = nSlots;
        nb++;
    }
    *outNBlocks = nb;
    return blks;
}

static inline double
b4_sum_heavy_chunk(const double * restrict stampBuf, const uint32_t * restrict colIdx,
                   uint32_t p, uint32_t pEnd)
{
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    uint32_t p4 = p + ((pEnd - p) & ~3u);
    for (; p < p4; p += 4) {
        s0 += stampBuf[colIdx[p]];
        s1 += stampBuf[colIdx[p + 1]];
        s2 += stampBuf[colIdx[p + 2]];
        s3 += stampBuf[colIdx[p + 3]];
    }
    double sum = (s0 + s1) + (s2 + s3);
    for (; p < pEnd; p++)
        sum += stampBuf[colIdx[p]];
    return sum;
}

/* Execute conflict-free parallel Matrix + RHS gather inside an active #pragma omp parallel region */
static inline void
b4_exec_gather_in_parallel(const B4GatherSched * restrict gs, double * restrict rhs)
{
#if defined(__aarch64__) && defined(__linux__)
    {
        extern void ngspice_arm64_heal_thread_affinity(void) __attribute__((weak));
        if (ngspice_arm64_heal_thread_affinity)
            ngspice_arm64_heal_thread_affinity();
    }
#endif
    const double * restrict stampBuf = gs->stampBuf;

    if (gs->nMatHeavyChunks > 0) {
        const B4HeavyChunk * restrict hChunks = gs->matHeavyChunks;
        const uint32_t * restrict colIdx = gs->matColIdx;
        double * restrict partials = gs->matHeavyPartials;
        int nhc = gs->nMatHeavyChunks;
#if NGSPICE_OPT_APPLE
        #pragma omp for schedule(guided, 4) nowait
#else
        #pragma omp for schedule(static) nowait
#endif
        for (int hc = 0; hc < nhc; hc++) {
            partials[hc] = b4_sum_heavy_chunk(stampBuf, colIdx, hChunks[hc].pStart, hChunks[hc].pEnd);
        }
    }

    if (gs->nRhsHeavyChunks > 0) {
        const B4HeavyChunk * restrict hChunks = gs->rhsHeavyChunks;
        const uint32_t * restrict colIdx = gs->rhsColIdx;
        double * restrict partials = gs->rhsHeavyPartials;
        int nhc = gs->nRhsHeavyChunks;
#if NGSPICE_OPT_APPLE
        #pragma omp for schedule(guided, 4) nowait
#else
        #pragma omp for schedule(static) nowait
#endif
        for (int hc = 0; hc < nhc; hc++) {
            partials[hc] = b4_sum_heavy_chunk(stampBuf, colIdx, hChunks[hc].pStart, hChunks[hc].pEnd);
        }
    }

    if (gs->nMatBlocks > 0) {
        const B4GatherBlock * restrict blks = gs->matBlocks;
        double * const * restrict slotPtr = gs->matSlotPtr;
        const uint32_t * restrict rowPtr = gs->matRowPtr;
        const uint32_t * restrict colIdx = gs->matColIdx;
        int nb = gs->nMatBlocks;
#if NGSPICE_OPT_APPLE
        #pragma omp for schedule(guided, 4) nowait
#else
        #pragma omp for schedule(static) nowait
#endif
        for (int b = 0; b < nb; b++) {
            int sEnd = blks[b].slotEnd;
            for (int s = blks[b].slotStart; s < sEnd; s++) {
                double acc = *slotPtr[s];
                uint32_t p = rowPtr[s];
                uint32_t pEnd = rowPtr[s + 1];
                for (; p < pEnd; p++)
                    acc += stampBuf[colIdx[p]];
                *slotPtr[s] = acc;
            }
        }
    }

    /* Final parallel loop carries the single synchronization barrier before heavy-slot tail */
    {
        const B4GatherBlock * restrict blks = gs->rhsBlocks;
        const int * restrict slotNode = gs->rhsSlotNode;
        const uint32_t * restrict rowPtr = gs->rhsRowPtr;
        const uint32_t * restrict colIdx = gs->rhsColIdx;
        int nb = gs->nRhsBlocks;
#if NGSPICE_OPT_APPLE
        #pragma omp for schedule(guided, 4)
#else
        #pragma omp for schedule(static)
#endif
        for (int b = 0; b < nb; b++) {
            int sEnd = blks[b].slotEnd;
            for (int s = blks[b].slotStart; s < sEnd; s++) {
                int nd = slotNode[s];
                double acc = rhs[nd];
                uint32_t p = rowPtr[s];
                uint32_t pEnd = rowPtr[s + 1];
                for (; p < pEnd; p++)
                    acc += stampBuf[colIdx[p]];
                rhs[nd] = acc;
            }
        }
    }

    if (gs->nMatHeavySlots > 0 || gs->nRhsHeavySlots > 0) {
        #pragma omp single nowait
        {
            for (int h = 0; h < gs->nMatHeavySlots; h++) {
                double acc = *(gs->matHeavySlots[h].targetPtr);
                int cEnd = gs->matHeavySlots[h].chunkEnd;
                for (int c = gs->matHeavySlots[h].chunkStart; c < cEnd; c++)
                    acc += gs->matHeavyPartials[c];
                *(gs->matHeavySlots[h].targetPtr) = acc;
            }
            for (int h = 0; h < gs->nRhsHeavySlots; h++) {
                int nd = gs->rhsHeavySlots[h].targetNode;
                double acc = rhs[nd];
                int cEnd = gs->rhsHeavySlots[h].chunkEnd;
                for (int c = gs->rhsHeavySlots[h].chunkStart; c < cEnd; c++)
                    acc += gs->rhsHeavyPartials[c];
                rhs[nd] = acc;
            }
        }
    }
}

#endif /* B4_GATHER_TYPES_DEFINED */

static inline int
B4P(clampThreads)(int work, int max_threads)
{
    if (max_threads <= 1 || work < 128)
        return 1;
    int cap;
    if (work < 1500)
        cap = 4;
    else if (work < 32000)
        cap = 8;
    else if (work < 120000)
        cap = 16;
    else
        cap = max_threads;
    return (max_threads < cap) ? max_threads : cap;
}

void
B4P(freeGather)(B4P(model) *model)
{
    if (model && model->B4P(Gather)) {
        b4_free_gather_sched((B4GatherSched *)model->B4P(Gather));
        model->B4P(Gather) = NULL;
    }
}

/* General-instance stamp visitor (rgateMod != 0 || rbodyMod != 0 || rdsMod != 0 || trnqsMod != 0) */
#define B4_VISIT_GENERAL_STAMPS(here, mptr, ON_RHS, ON_MAT)                                  \
    do {                                                                                     \
        const int _dp = (here)->B4P(dNodePrime);                                             \
        const int _gp = (here)->B4P(gNodePrime);                                             \
        const int _bp = (here)->B4P(bNodePrime);                                             \
        const int _sp = (here)->B4P(sNodePrime);                                             \
        const int _d  = (here)->B4P(dNode);                                                  \
        const int _s  = (here)->B4P(sNode);                                                  \
        const int _rg = (here)->B4P(rgateMod);                                               \
        ON_RHS(_dp,  (here)->B4P(rhsdPrime));                                                \
        ON_RHS(_gp, -(here)->B4P(rhsgPrime));                                                \
        if (_rg == 2)                                                                        \
            ON_RHS((here)->B4P(gNodeExt), -(here)->B4P(rhsgExt));                            \
        else if (_rg == 3)                                                                   \
            ON_RHS((here)->B4P(gNodeMid), -(here)->B4P(grhsMid));                            \
        if (!(here)->B4P(rbodyMod)) {                                                        \
            ON_RHS(_bp, (here)->B4P(rhsbPrime));                                             \
            ON_RHS(_sp, (here)->B4P(rhssPrime));                                             \
        } else {                                                                             \
            ON_RHS((here)->B4P(dbNode), -(here)->B4P(rhsdb));                                \
            ON_RHS(_bp, (here)->B4P(rhsbPrime));                                             \
            ON_RHS((here)->B4P(sbNode), -(here)->B4P(rhssb));                                \
            ON_RHS(_sp, (here)->B4P(rhssPrime));                                             \
        }                                                                                    \
        if ((mptr)->B4P(rdsMod)) {                                                           \
            ON_RHS(_d, -(here)->B4P(rhsd));                                                  \
            ON_RHS(_s,  (here)->B4P(rhss));                                                  \
        }                                                                                    \
        if ((here)->B4P(trnqsMod))                                                           \
            ON_RHS((here)->B4P(qNode), (here)->B4P(rhsq));                                   \
                                                                                             \
        if (_rg == 1) {                                                                      \
            const int _ge = (here)->B4P(gNodeExt);                                           \
            ON_MAT(_ge, _ge, (here)->B4P(GEgePtr),  (here)->B4P(_1));                        \
            ON_MAT(_gp, _ge, (here)->B4P(GPgePtr), -(here)->B4P(_2));                        \
            ON_MAT(_ge, _gp, (here)->B4P(GEgpPtr), -(here)->B4P(_3));                        \
            ON_MAT(_gp, _gp, (here)->B4P(GPgpPtr),  (here)->B4P(_4));                        \
            ON_MAT(_gp, _dp, (here)->B4P(GPdpPtr),  (here)->B4P(_5));                        \
            ON_MAT(_gp, _sp, (here)->B4P(GPspPtr),  (here)->B4P(_6));                        \
            ON_MAT(_gp, _bp, (here)->B4P(GPbpPtr),  (here)->B4P(_7));                        \
        } else if (_rg == 2) {                                                               \
            const int _ge = (here)->B4P(gNodeExt);                                           \
            ON_MAT(_ge, _ge, (here)->B4P(GEgePtr),  (here)->B4P(_8));                        \
            ON_MAT(_ge, _gp, (here)->B4P(GEgpPtr),  (here)->B4P(_9));                        \
            ON_MAT(_ge, _dp, (here)->B4P(GEdpPtr),  (here)->B4P(_10));                       \
            ON_MAT(_ge, _sp, (here)->B4P(GEspPtr),  (here)->B4P(_11));                       \
            ON_MAT(_ge, _bp, (here)->B4P(GEbpPtr),  (here)->B4P(_12));                       \
            ON_MAT(_gp, _ge, (here)->B4P(GPgePtr), -(here)->B4P(_13));                       \
            ON_MAT(_gp, _gp, (here)->B4P(GPgpPtr),  (here)->B4P(_14));                       \
            ON_MAT(_gp, _dp, (here)->B4P(GPdpPtr),  (here)->B4P(_15));                       \
            ON_MAT(_gp, _sp, (here)->B4P(GPspPtr),  (here)->B4P(_16));                       \
            ON_MAT(_gp, _bp, (here)->B4P(GPbpPtr),  (here)->B4P(_17));                       \
        } else if (_rg == 3) {                                                               \
            const int _ge = (here)->B4P(gNodeExt);                                           \
            const int _gm = (here)->B4P(gNodeMid);                                           \
            ON_MAT(_ge, _ge, (here)->B4P(GEgePtr),  (here)->B4P(_18));                       \
            ON_MAT(_ge, _gm, (here)->B4P(GEgmPtr), -(here)->B4P(_19));                       \
            ON_MAT(_gm, _ge, (here)->B4P(GMgePtr), -(here)->B4P(_20));                       \
            ON_MAT(_gm, _gm, (here)->B4P(GMgmPtr),  (here)->B4P(_21));                       \
            ON_MAT(_gm, _dp, (here)->B4P(GMdpPtr),  (here)->B4P(_22));                       \
            ON_MAT(_gm, _gp, (here)->B4P(GMgpPtr),  (here)->B4P(_23));                       \
            ON_MAT(_gm, _sp, (here)->B4P(GMspPtr),  (here)->B4P(_24));                       \
            ON_MAT(_gm, _bp, (here)->B4P(GMbpPtr),  (here)->B4P(_25));                       \
            ON_MAT(_dp, _gm, (here)->B4P(DPgmPtr),  (here)->B4P(_26));                       \
            ON_MAT(_gp, _gm, (here)->B4P(GPgmPtr), -(here)->B4P(_27));                       \
            ON_MAT(_sp, _gm, (here)->B4P(SPgmPtr),  (here)->B4P(_28));                       \
            ON_MAT(_bp, _gm, (here)->B4P(BPgmPtr),  (here)->B4P(_29));                       \
            ON_MAT(_gp, _gp, (here)->B4P(GPgpPtr),  (here)->B4P(_30));                       \
            ON_MAT(_gp, _dp, (here)->B4P(GPdpPtr),  (here)->B4P(_31));                       \
            ON_MAT(_gp, _sp, (here)->B4P(GPspPtr),  (here)->B4P(_32));                       \
            ON_MAT(_gp, _bp, (here)->B4P(GPbpPtr),  (here)->B4P(_33));                       \
        } else {                                                                             \
            ON_MAT(_gp, _gp, (here)->B4P(GPgpPtr),  (here)->B4P(_34));                       \
            ON_MAT(_gp, _dp, (here)->B4P(GPdpPtr),  (here)->B4P(_35));                       \
            ON_MAT(_gp, _sp, (here)->B4P(GPspPtr),  (here)->B4P(_36));                       \
            ON_MAT(_gp, _bp, (here)->B4P(GPbpPtr),  (here)->B4P(_37));                       \
        }                                                                                    \
        if ((mptr)->B4P(rdsMod)) {                                                           \
            ON_MAT(_d, _gp, (here)->B4P(DgpPtr), (here)->B4P(_38));                          \
            ON_MAT(_d, _sp, (here)->B4P(DspPtr), (here)->B4P(_39));                          \
            ON_MAT(_d, _bp, (here)->B4P(DbpPtr), (here)->B4P(_40));                          \
            ON_MAT(_s, _dp, (here)->B4P(SdpPtr), (here)->B4P(_41));                          \
            ON_MAT(_s, _gp, (here)->B4P(SgpPtr), (here)->B4P(_42));                          \
            ON_MAT(_s, _bp, (here)->B4P(SbpPtr), (here)->B4P(_43));                          \
        }                                                                                    \
        ON_MAT(_dp, _dp, (here)->B4P(DPdpPtr),  (here)->B4P(_44));                           \
        ON_MAT(_dp, _d,  (here)->B4P(DPdPtr),  -(here)->B4P(_45));                           \
        ON_MAT(_dp, _gp, (here)->B4P(DPgpPtr),  (here)->B4P(_46));                           \
        ON_MAT(_dp, _sp, (here)->B4P(DPspPtr), -(here)->B4P(_47));                           \
        ON_MAT(_dp, _bp, (here)->B4P(DPbpPtr), -(here)->B4P(_48));                           \
        ON_MAT(_d,  _dp, (here)->B4P(DdpPtr),  -(here)->B4P(_49));                           \
        ON_MAT(_d,  _d,  (here)->B4P(DdPtr),    (here)->B4P(_50));                           \
        ON_MAT(_sp, _dp, (here)->B4P(SPdpPtr), -(here)->B4P(_51));                           \
        ON_MAT(_sp, _gp, (here)->B4P(SPgpPtr),  (here)->B4P(_52));                           \
        ON_MAT(_sp, _sp, (here)->B4P(SPspPtr),  (here)->B4P(_53));                           \
        ON_MAT(_sp, _s,  (here)->B4P(SPsPtr),  -(here)->B4P(_54));                           \
        ON_MAT(_sp, _bp, (here)->B4P(SPbpPtr), -(here)->B4P(_55));                           \
        ON_MAT(_s,  _sp, (here)->B4P(SspPtr),  -(here)->B4P(_56));                           \
        ON_MAT(_s,  _s,  (here)->B4P(SsPtr),    (here)->B4P(_57));                           \
        ON_MAT(_bp, _dp, (here)->B4P(BPdpPtr),  (here)->B4P(_58));                           \
        ON_MAT(_bp, _gp, (here)->B4P(BPgpPtr),  (here)->B4P(_59));                           \
        ON_MAT(_bp, _sp, (here)->B4P(BPspPtr),  (here)->B4P(_60));                           \
        ON_MAT(_bp, _bp, (here)->B4P(BPbpPtr),  (here)->B4P(_61));                           \
        if ((here)->B4P(rbodyMod)) {                                                         \
            const int _db = (here)->B4P(dbNode);                                             \
            const int _sb = (here)->B4P(sbNode);                                             \
            const int _b  = (here)->B4P(bNode);                                              \
            ON_MAT(_dp, _db, (here)->B4P(DPdbPtr),  (here)->B4P(_78));                       \
            ON_MAT(_sp, _sb, (here)->B4P(SPsbPtr), -(here)->B4P(_79));                       \
            ON_MAT(_db, _dp, (here)->B4P(DBdpPtr),  (here)->B4P(_80));                       \
            ON_MAT(_db, _db, (here)->B4P(DBdbPtr),  (here)->B4P(_81));                       \
            ON_MAT(_db, _bp, (here)->B4P(DBbpPtr), -(here)->B4P(_82));                       \
            ON_MAT(_db, _b,  (here)->B4P(DBbPtr),  -(here)->B4P(_83));                       \
            ON_MAT(_bp, _db, (here)->B4P(BPdbPtr), -(here)->B4P(_84));                       \
            ON_MAT(_bp, _b,  (here)->B4P(BPbPtr),  -(here)->B4P(_85));                       \
            ON_MAT(_bp, _sb, (here)->B4P(BPsbPtr), -(here)->B4P(_86));                       \
            ON_MAT(_bp, _bp, (here)->B4P(BPbpPtr),  (here)->B4P(_87));                       \
            ON_MAT(_sb, _sp, (here)->B4P(SBspPtr),  (here)->B4P(_88));                       \
            ON_MAT(_sb, _bp, (here)->B4P(SBbpPtr), -(here)->B4P(_89));                       \
            ON_MAT(_sb, _b,  (here)->B4P(SBbPtr),  -(here)->B4P(_90));                       \
            ON_MAT(_sb, _sb, (here)->B4P(SBsbPtr),  (here)->B4P(_91));                       \
            ON_MAT(_b,  _db, (here)->B4P(BdbPtr),  -(here)->B4P(_92));                       \
            ON_MAT(_b,  _bp, (here)->B4P(BbpPtr),  -(here)->B4P(_93));                       \
            ON_MAT(_b,  _sb, (here)->B4P(BsbPtr),  -(here)->B4P(_94));                       \
            ON_MAT(_b,  _b,  (here)->B4P(BbPtr),    (here)->B4P(_95));                       \
        }                                                                                    \
        if ((here)->B4P(trnqsMod)) {                                                         \
            const int _q = (here)->B4P(qNode);                                               \
            ON_MAT(_q,  _q,  (here)->B4P(QqPtr),    (here)->B4P(_96));                       \
            ON_MAT(_q,  _gp, (here)->B4P(QgpPtr),   (here)->B4P(_97));                       \
            ON_MAT(_q,  _dp, (here)->B4P(QdpPtr),   (here)->B4P(_98));                       \
            ON_MAT(_q,  _sp, (here)->B4P(QspPtr),   (here)->B4P(_99));                       \
            ON_MAT(_q,  _bp, (here)->B4P(QbpPtr),   (here)->B4P(_100));                      \
            ON_MAT(_dp, _q,  (here)->B4P(DPqPtr),   (here)->B4P(_101));                      \
            ON_MAT(_sp, _q,  (here)->B4P(SPqPtr),   (here)->B4P(_102));                      \
            ON_MAT(_gp, _q,  (here)->B4P(GPqPtr),  -(here)->B4P(_103));                      \
        }                                                                                    \
    } while (0)

/* Full topology layout visitor matching branchless 12-double (sp==bp) / 20..26-double (4term) / general */
#define B4_VISIT_LAYOUT(here, mptr, SLOT_RHS, SLOT_MAT, GEN_RHS, GEN_MAT)                    \
    do {                                                                                     \
        if ((here)->B4P(rgateMod) == 0 && !(here)->B4P(rbodyMod) &&                          \
            !(mptr)->B4P(rdsMod) && !(here)->B4P(trnqsMod))                                  \
        {                                                                                    \
            const int _dp = (here)->B4P(dNodePrime);                                         \
            const int _gp = (here)->B4P(gNodePrime);                                         \
            const int _bp = (here)->B4P(bNodePrime);                                         \
            const int _sp = (here)->B4P(sNodePrime);                                         \
            const int _d  = (here)->B4P(dNode);                                              \
            const int _s  = (here)->B4P(sNode);                                              \
            if (_sp == _bp && _d == _dp && _s == _sp) {                                      \
                SLOT_RHS(_dp);                                                               \
                SLOT_RHS(_gp);                                                               \
                SLOT_RHS(_sp);                                                               \
                SLOT_MAT(_gp, _gp, (here)->B4P(GPgpPtr));                                    \
                SLOT_MAT(_gp, _dp, (here)->B4P(GPdpPtr));                                    \
                SLOT_MAT(_gp, _sp, (here)->B4P(GPspPtr));                                    \
                SLOT_MAT(_dp, _dp, (here)->B4P(DPdpPtr));                                    \
                SLOT_MAT(_dp, _gp, (here)->B4P(DPgpPtr));                                    \
                SLOT_MAT(_dp, _sp, (here)->B4P(DPspPtr));                                    \
                SLOT_MAT(_sp, _dp, (here)->B4P(SPdpPtr));                                    \
                SLOT_MAT(_sp, _gp, (here)->B4P(SPgpPtr));                                    \
                SLOT_MAT(_sp, _sp, (here)->B4P(SPspPtr));                                    \
            } else {                                                                         \
                SLOT_RHS(_dp);                                                               \
                SLOT_RHS(_gp);                                                               \
                SLOT_RHS(_bp);                                                               \
                SLOT_RHS(_sp);                                                               \
                SLOT_MAT(_gp, _gp, (here)->B4P(GPgpPtr));                                    \
                SLOT_MAT(_gp, _dp, (here)->B4P(GPdpPtr));                                    \
                SLOT_MAT(_gp, _sp, (here)->B4P(GPspPtr));                                    \
                SLOT_MAT(_gp, _bp, (here)->B4P(GPbpPtr));                                    \
                SLOT_MAT(_dp, _dp, (here)->B4P(DPdpPtr));                                    \
                SLOT_MAT(_dp, _gp, (here)->B4P(DPgpPtr));                                    \
                SLOT_MAT(_dp, _sp, (here)->B4P(DPspPtr));                                    \
                SLOT_MAT(_dp, _bp, (here)->B4P(DPbpPtr));                                    \
                SLOT_MAT(_sp, _dp, (here)->B4P(SPdpPtr));                                    \
                SLOT_MAT(_sp, _gp, (here)->B4P(SPgpPtr));                                    \
                SLOT_MAT(_sp, _sp, (here)->B4P(SPspPtr));                                    \
                SLOT_MAT(_sp, _bp, (here)->B4P(SPbpPtr));                                    \
                SLOT_MAT(_bp, _dp, (here)->B4P(BPdpPtr));                                    \
                SLOT_MAT(_bp, _gp, (here)->B4P(BPgpPtr));                                    \
                SLOT_MAT(_bp, _sp, (here)->B4P(BPspPtr));                                    \
                SLOT_MAT(_bp, _bp, (here)->B4P(BPbpPtr));                                    \
                if (_d != _dp) {                                                             \
                    SLOT_MAT(_dp, _d,  (here)->B4P(DPdPtr));                                 \
                    SLOT_MAT(_d,  _dp, (here)->B4P(DdpPtr));                                 \
                    SLOT_MAT(_d,  _d,  (here)->B4P(DdPtr));                                  \
                }                                                                            \
                if (_s != _sp) {                                                             \
                    SLOT_MAT(_sp, _s,  (here)->B4P(SPsPtr));                                 \
                    SLOT_MAT(_s,  _sp, (here)->B4P(SspPtr));                                 \
                    SLOT_MAT(_s,  _s,  (here)->B4P(SsPtr));                                  \
                }                                                                            \
            }                                                                                \
        } else {                                                                             \
            B4_VISIT_GENERAL_STAMPS(here, mptr, GEN_RHS, GEN_MAT);                           \
        }                                                                                    \
    } while (0)

static void
B4P(packGeneralInstStamps)(const B4P(instance) *here, const B4GatherSched * restrict gs, int idx)
{
    const B4P(model) *mptr = B4P(modPtr)(here);
    double * restrict dst = gs->stampBuf + gs->instValBase[idx];
    uint32_t k = 0;

    #define B4_PACK_GEN_RHS(nd, expr) \
        do { if ((nd) > 0) dst[k++] = (expr); } while (0)
    #define B4_PACK_GEN_MAT(rn, cn, ptr, expr) \
        do { if ((rn) > 0 && (cn) > 0 && (ptr) != NULL) dst[k++] = (expr); } while (0)

    B4_VISIT_GENERAL_STAMPS(here, mptr, B4_PACK_GEN_RHS, B4_PACK_GEN_MAT);

    #undef B4_PACK_GEN_RHS
    #undef B4_PACK_GEN_MAT
}

/* Pack from here->* fields (used after AVX-512 mode=2 block evaluation) */
static inline void
B4P(packInstStampsFromHere)(const B4P(instance) *here, const B4GatherSched * restrict gs, int idx)
{
    const B4P(model) *mptr = B4P(modPtr)(here);
    if (here->B4P(rgateMod) == 0 && !here->B4P(rbodyMod) &&
        !mptr->B4P(rdsMod) && !here->B4P(trnqsMod))
    {
        double * restrict dst = gs->stampBuf + gs->instValBase[idx];
        const int dp = here->B4P(dNodePrime);
        const int sp = here->B4P(sNodePrime);
        if (sp == here->B4P(bNodePrime) && here->B4P(dNode) == dp && here->B4P(sNode) == sp) {
            dst[0]  =  here->B4P(rhsdPrime);
            dst[1]  = -here->B4P(rhsgPrime);
            dst[2]  =  here->B4P(rhssPrime) + here->B4P(rhsbPrime);
            dst[3]  =  here->B4P(_34);
            dst[4]  =  here->B4P(_35);
            dst[5]  =  here->B4P(_36) + here->B4P(_37);
            dst[6]  =  here->B4P(_44);
            dst[7]  =  here->B4P(_46);
            dst[8]  = -(here->B4P(_47) + here->B4P(_48));
            dst[9]  =  here->B4P(_58) - here->B4P(_51);
            dst[10] =  here->B4P(_52) + here->B4P(_59);
            dst[11] = (here->B4P(_53) - here->B4P(_55)) + (here->B4P(_60) + here->B4P(_61));
            return;
        }
        dst[0]  =  here->B4P(rhsdPrime);
        dst[1]  = -here->B4P(rhsgPrime);
        dst[2]  =  here->B4P(rhsbPrime);
        dst[3]  =  here->B4P(rhssPrime);
        dst[4]  =  here->B4P(_34);
        dst[5]  =  here->B4P(_35);
        dst[6]  =  here->B4P(_36);
        dst[7]  =  here->B4P(_37);
        dst[8]  =  here->B4P(_44);
        dst[9]  =  here->B4P(_46);
        dst[10] = -here->B4P(_47);
        dst[11] = -here->B4P(_48);
        dst[12] = -here->B4P(_51);
        dst[13] =  here->B4P(_52);
        dst[14] =  here->B4P(_53);
        dst[15] = -here->B4P(_55);
        dst[16] =  here->B4P(_58);
        dst[17] =  here->B4P(_59);
        dst[18] =  here->B4P(_60);
        dst[19] =  here->B4P(_61);
        int k = 20;
        if (here->B4P(dNode) != dp) {
            dst[k]     = -here->B4P(_45);
            dst[k + 1] = -here->B4P(_49);
            dst[k + 2] =  here->B4P(_50);
            k += 3;
        }
        if (here->B4P(sNode) != sp) {
            dst[k]     = -here->B4P(_54);
            dst[k + 1] = -here->B4P(_56);
            dst[k + 2] =  here->B4P(_57);
        }
        return;
    }
    B4P(packGeneralInstStamps)(here, gs, idx);
}

static B4GatherSched *
B4P(ensureGather)(B4P(model) *head, CKTcircuit *ckt)
{
    int count = head->B4P(InstCount);
    B4P(instance) **InstArray = head->B4P(InstanceArray);
    if (count <= 0 || !InstArray || !ckt || !ckt->CKTmatrix)
        return NULL;

    double *klu_ax = NULL;
    unsigned int klu_nz = 0;
#ifdef KLU
    if (ckt->CKTmatrix->CKTkluMODE && ckt->CKTmatrix->SMPkluMatrix) {
        klu_ax = ckt->CKTmatrix->SMPkluMatrix->KLUmatrixAx;
        klu_nz = ckt->CKTmatrix->SMPkluMatrix->KLUmatrixNZ;
    }
#endif
    double *firstPtr = InstArray[0]->B4P(GPgpPtr);
    double *lastPtr  = InstArray[count - 1]->B4P(DPdpPtr);

    B4GatherSched *gs = (B4GatherSched *)head->B4P(Gather);
    if (gs && gs->valid &&
        gs->instCount == count &&
        gs->instArray == (void *)InstArray &&
        gs->cktMatrix == ckt->CKTmatrix &&
        gs->kluAx == klu_ax &&
        gs->kluNz == klu_nz &&
        gs->firstPtr == firstPtr &&
        gs->lastPtr == lastPtr)
    {
        return gs;
    }

    if (gs) {
        b4_free_gather_sched(gs);
        head->B4P(Gather) = NULL;
    }

    gs = (B4GatherSched *)calloc(1, sizeof(B4GatherSched));
    if (!gs)
        return NULL;

    gs->instValBase = (uint32_t *)malloc(((size_t)count + 1) * sizeof(uint32_t));
    if (!gs->instValBase) {
        b4_free_gather_sched(gs);
        return NULL;
    }

    /* Pass 0: compute instValBase, maxRhsNode, totalRhsTerms, totalMatTerms */
    int maxRhsNode = ckt->CKTmaxEqNum;
    if (maxRhsNode < 0) maxRhsNode = 0;
    uint32_t totalRhsTerms = 0;
    uint32_t totalMatTerms = 0;
    uint32_t runningVals = 0;
    int allMatInKluAx = (klu_ax != NULL && klu_nz > 0) ? 1 : 0;
    uintptr_t axBaseAddr = (uintptr_t)klu_ax;
    size_t axBytes = (size_t)klu_nz * sizeof(double);

    for (int idx = 0; idx < count; idx++) {
        const B4P(instance) *here = InstArray[idx];
        const B4P(model) *mptr = B4P(modPtr)(here);
        gs->instValBase[idx] = runningVals;

        #define B4_CNT_SLOT_RHS(nd) \
            do { \
                int _n = (nd); \
                runningVals++; \
                if (_n > 0) { \
                    if (_n > maxRhsNode) maxRhsNode = _n; \
                    totalRhsTerms++; \
                } \
            } while (0)
        #define B4_CNT_SLOT_MAT(rn, cn, ptr) \
            do { \
                double *_p = (ptr); \
                runningVals++; \
                if ((rn) > 0 && (cn) > 0 && _p != NULL) { \
                    if (allMatInKluAx) { \
                        uintptr_t _d = (uintptr_t)_p - axBaseAddr; \
                        if (_d >= axBytes || (_d & (sizeof(double) - 1u)) != 0) \
                            allMatInKluAx = 0; \
                    } \
                    totalMatTerms++; \
                } \
            } while (0)
        #define B4_CNT_GEN_RHS(nd, expr) \
            do { \
                int _n = (nd); \
                if (_n > 0) { \
                    if (_n > maxRhsNode) maxRhsNode = _n; \
                    totalRhsTerms++; \
                    runningVals++; \
                } \
            } while (0)
        #define B4_CNT_GEN_MAT(rn, cn, ptr, expr) \
            do { \
                double *_p = (ptr); \
                if ((rn) > 0 && (cn) > 0 && _p != NULL) { \
                    if (allMatInKluAx) { \
                        uintptr_t _d = (uintptr_t)_p - axBaseAddr; \
                        if (_d >= axBytes || (_d & (sizeof(double) - 1u)) != 0) \
                            allMatInKluAx = 0; \
                    } \
                    totalMatTerms++; \
                    runningVals++; \
                } \
            } while (0)

        B4_VISIT_LAYOUT(here, mptr, B4_CNT_SLOT_RHS, B4_CNT_SLOT_MAT, B4_CNT_GEN_RHS, B4_CNT_GEN_MAT);

        #undef B4_CNT_SLOT_RHS
        #undef B4_CNT_SLOT_MAT
        #undef B4_CNT_GEN_RHS
        #undef B4_CNT_GEN_MAT
    }
    gs->instValBase[count] = runningVals;
    gs->totalVals = runningVals;

    if (runningVals > 0) {
        size_t allocBytes = ((size_t)runningVals * sizeof(double) + 63u) & ~(size_t)63u;
        if (posix_memalign((void **)&gs->stampBuf, 64, allocBytes) != 0) {
            gs->stampBuf = NULL;
            b4_free_gather_sched(gs);
            return NULL;
        }
    }

    uint32_t *rhsCounts = NULL;
    if (totalRhsTerms > 0) {
        rhsCounts = (uint32_t *)calloc((size_t)maxRhsNode + 1, sizeof(uint32_t));
        if (!rhsCounts) {
            b4_free_gather_sched(gs);
            return NULL;
        }
    }

    uint32_t *axCounts = NULL;
    B4PtrValPair *sparsePairs = NULL;
    if (totalMatTerms > 0) {
        if (allMatInKluAx) {
            axCounts = (uint32_t *)calloc((size_t)klu_nz, sizeof(uint32_t));
            if (!axCounts) {
                free(rhsCounts);
                b4_free_gather_sched(gs);
                return NULL;
            }
        } else {
            sparsePairs = (B4PtrValPair *)malloc((size_t)totalMatTerms * sizeof(B4PtrValPair));
            if (!sparsePairs) {
                free(rhsCounts);
                b4_free_gather_sched(gs);
                return NULL;
            }
        }
    }

    /* Pass 1: histogram counts for RHS nodes (and KLU Ax slots if allMatInKluAx) */
    if (totalRhsTerms > 0 || allMatInKluAx) {
        for (int idx = 0; idx < count; idx++) {
            const B4P(instance) *here = InstArray[idx];
            const B4P(model) *mptr = B4P(modPtr)(here);

            #define B4_HIST_SLOT_RHS(nd) \
                do { int _n = (nd); if (_n > 0) rhsCounts[_n]++; } while (0)
            #define B4_HIST_SLOT_MAT(rn, cn, ptr) \
                do { \
                    if (allMatInKluAx && (rn) > 0 && (cn) > 0 && (ptr) != NULL) \
                        axCounts[(size_t)((ptr) - klu_ax)]++; \
                } while (0)
            #define B4_HIST_GEN_RHS(nd, expr) B4_HIST_SLOT_RHS(nd)
            #define B4_HIST_GEN_MAT(rn, cn, ptr, expr) B4_HIST_SLOT_MAT(rn, cn, ptr)

            B4_VISIT_LAYOUT(here, mptr, B4_HIST_SLOT_RHS, B4_HIST_SLOT_MAT, B4_HIST_GEN_RHS, B4_HIST_GEN_MAT);

            #undef B4_HIST_SLOT_RHS
            #undef B4_HIST_SLOT_MAT
            #undef B4_HIST_GEN_RHS
            #undef B4_HIST_GEN_MAT
        }
    }

    uint32_t nNormRhsTerms = 0;
    if (totalRhsTerms > 0) {
        int nNorm = 0, nHeavy = 0, nHeavyChunks = 0;
        for (int n = 1; n <= maxRhsNode; n++) {
            uint32_t deg = rhsCounts[n];
            if (deg == 0) continue;
            if (deg <= B4_HEAVY_THRESH) {
                nNorm++;
                nNormRhsTerms += deg;
            } else {
                nHeavy++;
                nHeavyChunks += (int)((deg + B4_HEAVY_THRESH - 1u) / B4_HEAVY_THRESH);
            }
        }
        gs->nRhsSlots = nNorm;
        gs->nRhsHeavySlots = nHeavy;
        gs->nRhsHeavyChunks = nHeavyChunks;
        gs->rhsColIdx = (uint32_t *)malloc((size_t)totalRhsTerms * sizeof(uint32_t));
        if (nNorm > 0) {
            gs->rhsSlotNode = (int *)malloc((size_t)nNorm * sizeof(int));
            gs->rhsRowPtr   = (uint32_t *)malloc(((size_t)nNorm + 1) * sizeof(uint32_t));
        }
        if (nHeavy > 0) {
            gs->rhsHeavySlots    = (B4HeavySlot *)malloc((size_t)nHeavy * sizeof(B4HeavySlot));
            gs->rhsHeavyChunks   = (B4HeavyChunk *)malloc((size_t)nHeavyChunks * sizeof(B4HeavyChunk));
            gs->rhsHeavyPartials = (double *)malloc((size_t)nHeavyChunks * sizeof(double));
        }
        if (!gs->rhsColIdx ||
            (nNorm > 0 && (!gs->rhsSlotNode || !gs->rhsRowPtr)) ||
            (nHeavy > 0 && (!gs->rhsHeavySlots || !gs->rhsHeavyChunks || !gs->rhsHeavyPartials)))
        {
            free(rhsCounts);
            free(axCounts);
            free(sparsePairs);
            b4_free_gather_sched(gs);
            return NULL;
        }

        uint32_t normCur = 0;
        uint32_t heavyCur = nNormRhsTerms;
        int sIdx = 0, hIdx = 0, cIdx = 0;
        for (int n = 1; n <= maxRhsNode; n++) {
            uint32_t deg = rhsCounts[n];
            if (deg == 0) continue;
            if (deg <= B4_HEAVY_THRESH) {
                gs->rhsSlotNode[sIdx] = n;
                gs->rhsRowPtr[sIdx]   = normCur;
                rhsCounts[n]          = normCur;
                normCur += deg;
                sIdx++;
            } else {
                gs->rhsHeavySlots[hIdx].targetPtr  = NULL;
                gs->rhsHeavySlots[hIdx].targetNode = n;
                gs->rhsHeavySlots[hIdx].chunkStart = cIdx;
                for (uint32_t off = 0; off < deg; off += B4_HEAVY_THRESH) {
                    uint32_t len = (deg - off < B4_HEAVY_THRESH) ? (deg - off) : B4_HEAVY_THRESH;
                    gs->rhsHeavyChunks[cIdx].pStart = heavyCur + off;
                    gs->rhsHeavyChunks[cIdx].pEnd   = heavyCur + off + len;
                    cIdx++;
                }
                gs->rhsHeavySlots[hIdx].chunkEnd = cIdx;
                rhsCounts[n] = heavyCur;
                heavyCur += deg;
                hIdx++;
            }
        }
        if (nNorm > 0)
            gs->rhsRowPtr[nNorm] = normCur;
    }

    uint32_t nNormMatTerms = 0;
    if (totalMatTerms > 0 && allMatInKluAx) {
        int nNorm = 0, nHeavy = 0, nHeavyChunks = 0;
        for (unsigned int k = 0; k < klu_nz; k++) {
            uint32_t deg = axCounts[k];
            if (deg == 0) continue;
            if (deg <= B4_HEAVY_THRESH) {
                nNorm++;
                nNormMatTerms += deg;
            } else {
                nHeavy++;
                nHeavyChunks += (int)((deg + B4_HEAVY_THRESH - 1u) / B4_HEAVY_THRESH);
            }
        }
        gs->nMatSlots = nNorm;
        gs->nMatHeavySlots = nHeavy;
        gs->nMatHeavyChunks = nHeavyChunks;
        gs->matColIdx = (uint32_t *)malloc((size_t)totalMatTerms * sizeof(uint32_t));
        if (nNorm > 0) {
            gs->matSlotPtr = (double **)malloc((size_t)nNorm * sizeof(double *));
            gs->matRowPtr  = (uint32_t *)malloc(((size_t)nNorm + 1) * sizeof(uint32_t));
        }
        if (nHeavy > 0) {
            gs->matHeavySlots    = (B4HeavySlot *)malloc((size_t)nHeavy * sizeof(B4HeavySlot));
            gs->matHeavyChunks   = (B4HeavyChunk *)malloc((size_t)nHeavyChunks * sizeof(B4HeavyChunk));
            gs->matHeavyPartials = (double *)malloc((size_t)nHeavyChunks * sizeof(double));
        }
        if (!gs->matColIdx ||
            (nNorm > 0 && (!gs->matSlotPtr || !gs->matRowPtr)) ||
            (nHeavy > 0 && (!gs->matHeavySlots || !gs->matHeavyChunks || !gs->matHeavyPartials)))
        {
            free(rhsCounts);
            free(axCounts);
            free(sparsePairs);
            b4_free_gather_sched(gs);
            return NULL;
        }

        uint32_t normCur = 0;
        uint32_t heavyCur = nNormMatTerms;
        int sIdx = 0, hIdx = 0, cIdx = 0;
        for (unsigned int k = 0; k < klu_nz; k++) {
            uint32_t deg = axCounts[k];
            if (deg == 0) continue;
            if (deg <= B4_HEAVY_THRESH) {
                gs->matSlotPtr[sIdx] = &klu_ax[k];
                gs->matRowPtr[sIdx]  = normCur;
                axCounts[k]          = normCur;
                normCur += deg;
                sIdx++;
            } else {
                gs->matHeavySlots[hIdx].targetPtr  = &klu_ax[k];
                gs->matHeavySlots[hIdx].targetNode = 0;
                gs->matHeavySlots[hIdx].chunkStart = cIdx;
                for (uint32_t off = 0; off < deg; off += B4_HEAVY_THRESH) {
                    uint32_t len = (deg - off < B4_HEAVY_THRESH) ? (deg - off) : B4_HEAVY_THRESH;
                    gs->matHeavyChunks[cIdx].pStart = heavyCur + off;
                    gs->matHeavyChunks[cIdx].pEnd   = heavyCur + off + len;
                    cIdx++;
                }
                gs->matHeavySlots[hIdx].chunkEnd = cIdx;
                axCounts[k] = heavyCur;
                heavyCur += deg;
                hIdx++;
            }
        }
        if (nNorm > 0)
            gs->matRowPtr[nNorm] = normCur;
    }

    /* Pass 2: scatter valIdx into rhsColIdx / matColIdx (or sparsePairs) in deterministic idx order */
    uint32_t sparsePos = 0;
    for (int idx = 0; idx < count; idx++) {
        const B4P(instance) *here = InstArray[idx];
        const B4P(model) *mptr = B4P(modPtr)(here);
        uint32_t vIdx = gs->instValBase[idx];

        #define B4_FILL_SLOT_RHS(nd) \
            do { \
                int _n = (nd); \
                uint32_t _sv = vIdx++; \
                if (_n > 0) \
                    gs->rhsColIdx[rhsCounts[_n]++] = _sv; \
            } while (0)
        #define B4_FILL_SLOT_MAT(rn, cn, ptr) \
            do { \
                double *_p = (ptr); \
                uint32_t _sv = vIdx++; \
                if ((rn) > 0 && (cn) > 0 && _p != NULL) { \
                    if (allMatInKluAx) { \
                        gs->matColIdx[axCounts[(size_t)(_p - klu_ax)]++] = _sv; \
                    } else { \
                        sparsePairs[sparsePos].ptrAddr = (uintptr_t)_p; \
                        sparsePairs[sparsePos].valIdx  = _sv; \
                        sparsePos++; \
                    } \
                } \
            } while (0)
        #define B4_FILL_GEN_RHS(nd, expr) \
            do { \
                int _n = (nd); \
                if (_n > 0) \
                    gs->rhsColIdx[rhsCounts[_n]++] = vIdx++; \
            } while (0)
        #define B4_FILL_GEN_MAT(rn, cn, ptr, expr) \
            do { \
                double *_p = (ptr); \
                if ((rn) > 0 && (cn) > 0 && _p != NULL) { \
                    if (allMatInKluAx) { \
                        gs->matColIdx[axCounts[(size_t)(_p - klu_ax)]++] = vIdx++; \
                    } else { \
                        sparsePairs[sparsePos].ptrAddr = (uintptr_t)_p; \
                        sparsePairs[sparsePos].valIdx  = vIdx++; \
                        sparsePos++; \
                    } \
                } \
            } while (0)

        B4_VISIT_LAYOUT(here, mptr, B4_FILL_SLOT_RHS, B4_FILL_SLOT_MAT, B4_FILL_GEN_RHS, B4_FILL_GEN_MAT);

        #undef B4_FILL_SLOT_RHS
        #undef B4_FILL_SLOT_MAT
        #undef B4_FILL_GEN_RHS
        #undef B4_FILL_GEN_MAT
    }

    free(rhsCounts);
    free(axCounts);

    if (totalMatTerms > 0 && !allMatInKluAx) {
        qsort(sparsePairs, (size_t)totalMatTerms, sizeof(B4PtrValPair), b4_cmp_ptr_val_pair);
        int nNorm = 0, nHeavy = 0, nHeavyChunks = 0;
        uint32_t i = 0;
        while (i < totalMatTerms) {
            uint32_t j = i + 1;
            uintptr_t addr = sparsePairs[i].ptrAddr;
            while (j < totalMatTerms && sparsePairs[j].ptrAddr == addr)
                j++;
            uint32_t deg = j - i;
            if (deg <= B4_HEAVY_THRESH) {
                nNorm++;
                nNormMatTerms += deg;
            } else {
                nHeavy++;
                nHeavyChunks += (int)((deg + B4_HEAVY_THRESH - 1u) / B4_HEAVY_THRESH);
            }
            i = j;
        }
        gs->nMatSlots = nNorm;
        gs->nMatHeavySlots = nHeavy;
        gs->nMatHeavyChunks = nHeavyChunks;
        gs->matColIdx = (uint32_t *)malloc((size_t)totalMatTerms * sizeof(uint32_t));
        if (nNorm > 0) {
            gs->matSlotPtr = (double **)malloc((size_t)nNorm * sizeof(double *));
            gs->matRowPtr  = (uint32_t *)malloc(((size_t)nNorm + 1) * sizeof(uint32_t));
        }
        if (nHeavy > 0) {
            gs->matHeavySlots    = (B4HeavySlot *)malloc((size_t)nHeavy * sizeof(B4HeavySlot));
            gs->matHeavyChunks   = (B4HeavyChunk *)malloc((size_t)nHeavyChunks * sizeof(B4HeavyChunk));
            gs->matHeavyPartials = (double *)malloc((size_t)nHeavyChunks * sizeof(double));
        }
        if (!gs->matColIdx ||
            (nNorm > 0 && (!gs->matSlotPtr || !gs->matRowPtr)) ||
            (nHeavy > 0 && (!gs->matHeavySlots || !gs->matHeavyChunks || !gs->matHeavyPartials)))
        {
            free(sparsePairs);
            b4_free_gather_sched(gs);
            return NULL;
        }

        uint32_t normCur = 0;
        uint32_t heavyCur = nNormMatTerms;
        int sIdx = 0, hIdx = 0, cIdx = 0;
        i = 0;
        while (i < totalMatTerms) {
            uint32_t j = i + 1;
            uintptr_t addr = sparsePairs[i].ptrAddr;
            while (j < totalMatTerms && sparsePairs[j].ptrAddr == addr)
                j++;
            uint32_t deg = j - i;
            if (deg <= B4_HEAVY_THRESH) {
                gs->matSlotPtr[sIdx] = (double *)addr;
                gs->matRowPtr[sIdx]  = normCur;
                for (uint32_t p = i; p < j; p++)
                    gs->matColIdx[normCur++] = sparsePairs[p].valIdx;
                sIdx++;
            } else {
                gs->matHeavySlots[hIdx].targetPtr  = (double *)addr;
                gs->matHeavySlots[hIdx].targetNode = 0;
                gs->matHeavySlots[hIdx].chunkStart = cIdx;
                for (uint32_t off = 0; off < deg; off += B4_HEAVY_THRESH) {
                    uint32_t len = (deg - off < B4_HEAVY_THRESH) ? (deg - off) : B4_HEAVY_THRESH;
                    gs->matHeavyChunks[cIdx].pStart = heavyCur + off;
                    gs->matHeavyChunks[cIdx].pEnd   = heavyCur + off + len;
                    cIdx++;
                }
                gs->matHeavySlots[hIdx].chunkEnd = cIdx;
                for (uint32_t p = i; p < j; p++)
                    gs->matColIdx[heavyCur++] = sparsePairs[p].valIdx;
                hIdx++;
            }
            i = j;
        }
        if (nNorm > 0)
            gs->matRowPtr[nNorm] = normCur;
        free(sparsePairs);
    }

    if (gs->nMatSlots > 0) {
        gs->matBlocks = b4_build_mat_blocks(gs->nMatSlots, gs->matSlotPtr, gs->matRowPtr,
                                            nNormMatTerms, &gs->nMatBlocks);
        if (!gs->matBlocks) {
            b4_free_gather_sched(gs);
            return NULL;
        }
    }
    if (gs->nRhsSlots > 0) {
        gs->rhsBlocks = b4_build_rhs_blocks(gs->nRhsSlots, gs->rhsSlotNode, gs->rhsRowPtr,
                                            nNormRhsTerms, &gs->nRhsBlocks);
        if (!gs->rhsBlocks) {
            b4_free_gather_sched(gs);
            return NULL;
        }
    }

    gs->instCount = count;
    gs->instArray = (void *)InstArray;
    gs->cktMatrix = ckt->CKTmatrix;
    gs->kluAx     = klu_ax;
    gs->kluNz     = klu_nz;
    gs->firstPtr  = firstPtr;
    gs->lastPtr   = lastPtr;
    gs->valid     = 1;
    head->B4P(Gather) = gs;
    return gs;
}

#undef B4_VISIT_LAYOUT
#undef B4_VISIT_GENERAL_STAMPS

#endif /* USE_OMP */
