/**********
Copyright 1990 Regents of the University of California.  All rights reserved.
Author: 1985 Thomas L. Quarles
Modified: 2000 AlansFixes
**********/
/*
 */

/* CKTload(ckt)
 * this is a driver program to iterate through all the various
 * load functions provided for the circuit elements in the
 * given circuit
 */

#if defined(__aarch64__) && defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "ngspice/ngspice.h"
#include "ngspice/smpdefs.h"
#include "ngspice/cktdefs.h"
#include "ngspice/devdefs.h"
#include "ngspice/sperror.h"
#include <string.h>
#ifdef USE_OMP
#include <omp.h>
#if defined(__aarch64__) && defined(__linux__)
#include <sched.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#endif
#endif

#ifdef XSPICE
#include "ngspice/enh.h"
#include "ngspice/evt.h"
/* gtri - add - wbk - 11/26/90 - add include for MIF global data */
#include "ngspice/mif.h"
/* gtri - end - wbk - 11/26/90 */
#endif

static int ZeroNoncurRow(SMPmatrix *matrix, CKTnode *nodes, int rownum);

#if defined(__aarch64__) && defined(__linux__) && defined(USE_OMP)
/* Automatic heterogeneous ARM64 big-core + largest-L3-first OpenMP placement
 * and small/medium circuit cluster clamp (e.g. NVIDIA N1X: 5x X925 16MiB L3 +
 * 5x X925 8MiB L3 + 5x A725 16MiB L3 + 5x A725 8MiB L3). */
static int s_arm64_topo_init = 0;
static int s_arm64_hetero = 0;
static int s_arm64_ncpus = 0;
static int s_arm64_top_cluster = 5;
static int s_arm64_n_big = 10;
static int s_arm64_ranked[256];
static int s_arm64_rebound_nt = 0;

static long
ckt_arm64_read_sys_long(const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f)
        return 0;
    long v = 0;
    char buf[64];
    if (fgets(buf, sizeof(buf), f)) {
        v = strtol(buf, NULL, 10);
        if (strchr(buf, 'K') || strchr(buf, 'k'))
            v *= 1024L;
        else if (strchr(buf, 'M') || strchr(buf, 'm'))
            v *= 1024L * 1024L;
    }
    fclose(f);
    return v;
}

static void
ckt_arm64_init_topo(void)
{
    if (s_arm64_topo_init)
        return;
    s_arm64_topo_init = 1;

    if (getenv("NGSPICE_NO_ARM64_REBIND") != NULL)
        return;

    /* Respect any explicit user OMP_PLACES CPU list (only reorder default/generic places) */
    const char *pl = getenv("OMP_PLACES");
    if (pl && pl[0] &&
        strcmp(pl, "cores") != 0 && strcmp(pl, "threads") != 0 && strcmp(pl, "sockets") != 0)
        return;

    int cpus[256];
    int ncpus = 0;
    int np = omp_get_num_places();
    if (np > 1) {
        for (int p = 0; p < np && ncpus < 256; p++) {
            int n = omp_get_place_num_procs(p);
            if (n > 0 && n <= 64) {
                int ids[64];
                omp_get_place_proc_ids(p, ids);
                for (int k = 0; k < n && ncpus < 256; k++)
                    cpus[ncpus++] = ids[k];
            }
        }
    }
    if (ncpus <= 1) {
        ncpus = 0;
        cpu_set_t mask;
        CPU_ZERO(&mask);
        if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
            for (int c = 0; c < CPU_SETSIZE && ncpus < 256; c++) {
                if (CPU_ISSET(c, &mask))
                    cpus[ncpus++] = c;
            }
        }
    }
    if (ncpus <= 1)
        return;

    long freq[256], l3[256];
    long max_f = 0, min_f = 0x7fffffffL, max_l3 = 0, min_l3 = 0x7fffffffL;
    for (int i = 0; i < ncpus; i++) {
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cpus[i]);
        freq[i] = ckt_arm64_read_sys_long(path);
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index3/size", cpus[i]);
        l3[i] = ckt_arm64_read_sys_long(path);
        if (freq[i] > max_f) max_f = freq[i];
        if (freq[i] < min_f) min_f = freq[i];
        if (l3[i] > max_l3)  max_l3 = l3[i];
        if (l3[i] < min_l3)  min_l3 = l3[i];
    }

    if (max_f <= min_f && max_l3 <= min_l3)
        return; /* homogeneous CPU set */

    /* Sort descending by (max_freq, L3_size), ascending cpu_id on tie */
    for (int i = 0; i < ncpus; i++) {
        for (int j = i + 1; j < ncpus; j++) {
            if (freq[j] > freq[i] ||
                (freq[j] == freq[i] && l3[j] > l3[i]) ||
                (freq[j] == freq[i] && l3[j] == l3[i] && cpus[j] < cpus[i])) {
                int tc = cpus[i]; cpus[i] = cpus[j]; cpus[j] = tc;
                long tf = freq[i]; freq[i] = freq[j]; freq[j] = tf;
                long tl = l3[i]; l3[i] = l3[j]; l3[j] = tl;
            }
        }
    }

    int n_big = 0, n_top = 0;
    for (int i = 0; i < ncpus; i++) {
        s_arm64_ranked[i] = cpus[i];
        if (freq[i] == max_f) {
            n_big++;
            if (l3[i] == max_l3)
                n_top++;
        }
    }
    s_arm64_ncpus = ncpus;
    s_arm64_n_big = (n_big > 0) ? n_big : ncpus;
    s_arm64_top_cluster = (n_top > 0) ? n_top : s_arm64_n_big;
    s_arm64_hetero = 1;
}

/* Move ONLY the single main thread onto the #1 big+largest-L3 core at startup
 * when libgomp already pinned it to cpu 0 (0 worker threads spawned -> 100% fork-safe!). */
__attribute__((constructor))
static void
ckt_arm64_pin_main_ctor(void)
{
    ckt_arm64_init_topo();
    if (!s_arm64_hetero || s_arm64_ncpus <= 1)
        return;
    if (omp_get_num_places() > 1) {
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET(s_arm64_ranked[0], &one);
        (void)sched_setaffinity(0, sizeof(one), &one);
    }
}

void
ngspice_arm64_heal_thread_affinity(void)
{
    if (!s_arm64_hetero)
        return;
    int tid = omp_get_thread_num();
    if (tid < s_arm64_ncpus) {
        int want = s_arm64_ranked[tid];
        if (__builtin_expect(sched_getcpu() != want, 0)) {
            cpu_set_t one;
            CPU_ZERO(&one);
            CPU_SET(want, &one);
            (void)pthread_setaffinity_np(pthread_self(), sizeof(one), &one);
        }
    }
}

void
ngspice_arm64_ensure_big_first(void)
{
    if (!s_arm64_topo_init)
        ckt_arm64_init_topo();
    if (!s_arm64_hetero || s_arm64_ncpus <= 1 || omp_in_parallel())
        return;
    int max_t = omp_get_max_threads();
    if (max_t <= 1 || max_t == s_arm64_rebound_nt)
        return;
    int n_bind = (max_t < s_arm64_ncpus) ? max_t : s_arm64_ncpus;
    #pragma omp parallel num_threads(max_t)
    {
        int tid = omp_get_thread_num();
        if (tid < n_bind) {
            cpu_set_t one;
            CPU_ZERO(&one);
            CPU_SET(s_arm64_ranked[tid], &one);
            (void)pthread_setaffinity_np(pthread_self(), sizeof(one), &one);
        }
    }
    s_arm64_rebound_nt = max_t;
}

int
ngspice_arm64_big_core_count(void)
{
    if (!s_arm64_topo_init)
        ckt_arm64_init_topo();
    return s_arm64_hetero ? s_arm64_n_big : 10;
}

int
ngspice_arm64_clamp_load_threads(int nt, int n_eqns)
{
    static int s_env_init = 0, s_env_cap = 0;
    if (!s_env_init) {
        const char *e = getenv("NGSPICE_LOAD_MAX_THREADS");
        if (e && e[0])
            s_env_cap = atoi(e);
        s_env_init = 1;
    }
    if (s_env_cap > 0)
        return (nt > s_env_cap) ? s_env_cap : nt;
    if (!s_arm64_topo_init)
        ckt_arm64_init_topo();
    int small_cap = s_arm64_hetero ? s_arm64_top_cluster : 5;
    if (small_cap < 1) small_cap = 1;
    if (n_eqns <= 8192 && nt > small_cap)
        return small_cap;
    return nt;
}
#endif

#if NGSPICE_OPT_GENERAL && defined(KLU) && defined(USE_OMP)
extern void ngspice_note_circuit_work(const void *ckt, int work, int nz);
extern int  ngspice_get_circuit_omp_threads(const void *ckt, int local_work, int min_par_work);

/* Lightweight CSR view of KLU CSC pattern for lock-free parallel SpMV in CKTloadRhsOnly */
typedef struct {
    const KLUmatrix *km;
    const int *ap;
    const int *ai;
    unsigned int n;
    int nz;
    int *rp;
    int *cj;
    int *csc_pos;
} CktLinCsrCache;

static CktLinCsrCache s_lin_csr = {0};

static int
ckt_ensure_lin_csr(const KLUmatrix *km, unsigned int n, int nz)
{
    if (s_lin_csr.km == km && s_lin_csr.ap == km->KLUmatrixAp &&
        s_lin_csr.ai == km->KLUmatrixAi && s_lin_csr.n == n && s_lin_csr.nz == nz &&
        s_lin_csr.rp != NULL)
        return 1;
    free(s_lin_csr.rp); free(s_lin_csr.cj); free(s_lin_csr.csc_pos);
    memset(&s_lin_csr, 0, sizeof(s_lin_csr));
    int *rp = (int *)calloc((size_t)(n + 1u), sizeof(int));
    int *cj = (int *)malloc((size_t)(nz > 0 ? nz : 1) * sizeof(int));
    int *cp = (int *)malloc((size_t)(nz > 0 ? nz : 1) * sizeof(int));
    if (!rp || !cj || !cp) {
        free(rp); free(cj); free(cp);
        return 0;
    }
    const int *Ap = km->KLUmatrixAp;
    const int *Ai = km->KLUmatrixAi;
    for (unsigned int j = 0; j < n; j++) {
        for (int p = Ap[j]; p < Ap[j + 1]; p++)
            rp[Ai[p] + 1]++;
    }
    for (unsigned int r = 0; r < n; r++)
        rp[r + 1] += rp[r];
    int *cur = (int *)malloc((size_t)n * sizeof(int));
    if (!cur) {
        free(rp); free(cj); free(cp);
        return 0;
    }
    memcpy(cur, rp, (size_t)n * sizeof(int));
    for (unsigned int j = 0; j < n; j++) {
        for (int p = Ap[j]; p < Ap[j + 1]; p++) {
            int r = Ai[p];
            int dst = cur[r]++;
            cj[dst] = (int)j;
            cp[dst] = p;
        }
    }
    free(cur);
    s_lin_csr.km = km;
    s_lin_csr.ap = Ap;
    s_lin_csr.ai = Ai;
    s_lin_csr.n = n;
    s_lin_csr.nz = nz;
    s_lin_csr.rp = rp;
    s_lin_csr.cj = cj;
    s_lin_csr.csc_pos = cp;
    return 1;
}

#if NGSPICE_OPT_BSIM4_SIMD
extern int  BSIM4v5canStep0Delta(GENmodel *, CKTcircuit *);
extern int  BSIM4v5loadKluParStep0Delta(GENmodel *, CKTcircuit *, double *, double *, int *);
extern void BSIM4v5restampAvxStep0(GENmodel *, CKTcircuit *, double *, double *);
extern int  BSIM4v5canDirectStamp(GENmodel *, CKTcircuit *);
extern int  BSIM4v6canStep0Delta(GENmodel *, CKTcircuit *);
extern int  BSIM4v6loadKluParStep0Delta(GENmodel *, CKTcircuit *, double *, double *, int *);
extern void BSIM4v6restampAvxStep0(GENmodel *, CKTcircuit *, double *, double *);
extern int  BSIM4v6canDirectStamp(GENmodel *, CKTcircuit *);

static int
ckt_can_direct_stamp_dev(CKTcircuit *ckt, int di)
{
    static int s_init = 0, s_b4v5 = -1, s_b4v6 = -1;
    if (!s_init) {
        for (int k = 0; k < DEVmaxnum; k++) {
            if (!DEVices[k] || !DEVices[k]->DEVpublic.name) continue;
            if (strcmp(DEVices[k]->DEVpublic.name, "BSIM4v5") == 0) s_b4v5 = k;
            else if (strcmp(DEVices[k]->DEVpublic.name, "BSIM4v6") == 0) s_b4v6 = k;
        }
        s_init = 1;
    }
    if (di == s_b4v5) return BSIM4v5canDirectStamp(ckt->CKThead[di], ckt);
    if (di == s_b4v6) return BSIM4v6canDirectStamp(ckt->CKThead[di], ckt);
    return 0;
}
extern int  ASRCcollectAxIndices(GENmodel *, const double *, int, const double *, int *, int *, int);
extern int  DIOcollectAxIndices(GENmodel *, const double *, int, const double *, int *, int *, int);

#define STEP0_MAX_PATCH 512
typedef struct {
    const KLUmatrix *km;
    const double *ax_ptr;
    int nz;
    unsigned int job_epoch;
    unsigned long long rem_sig;
    int idx_ready; /* 0=unbuilt, 1=valid, -1=overflow/unsupported */
    int cnt;
    int persist_steps;
    int idx[STEP0_MAX_PATCH];
    double val[STEP0_MAX_PATCH];
} Step0PatchSlot;

static Step0PatchSlot s_step0_patch[4];

static Step0PatchSlot *
step0_get_patch_slot(const KLUmatrix *km, const double *ax_ptr, int nz,
                     unsigned int job_epoch, unsigned long long rem_sig)
{
    int victim = 0;
    for (int s = 0; s < 4; s++) {
        if (s_step0_patch[s].km == km &&
            s_step0_patch[s].ax_ptr == ax_ptr &&
            s_step0_patch[s].nz == nz &&
            s_step0_patch[s].job_epoch == job_epoch &&
            s_step0_patch[s].rem_sig == rem_sig)
            return &s_step0_patch[s];
        if (s_step0_patch[s].km == NULL)
            victim = s;
    }
    if (s_step0_patch[victim].km != NULL) {
        static unsigned int rr = 0;
        victim = (int)((rr++) & 3u);
    }
    Step0PatchSlot *ps = &s_step0_patch[victim];
    ps->km = km;
    ps->ax_ptr = ax_ptr;
    ps->nz = nz;
    ps->job_epoch = job_epoch;
    ps->rem_sig = rem_sig;
    ps->idx_ready = 0;
    ps->cnt = 0;
    ps->persist_steps = 0;
    return ps;
}
#endif
#endif

#if NGSPICE_OPT_GENERAL && defined(KLU)
static inline void
ckt_sync_km_latent_epoch(KLUmatrix *km)
{
    int cur_ops = km->KLUmatrixLatentOps;
    if (cur_ops != km->KLUmatrixLatentLastOps) {
        if (cur_ops > km->KLUmatrixLatentLastOps)
            km->KLUmatrixLatentEpoch += (unsigned long long)(cur_ops - km->KLUmatrixLatentLastOps);
        else
            km->KLUmatrixLatentEpoch += (unsigned long long)(cur_ops > 0 ? cur_ops : 0) + 1ULL;
        km->KLUmatrixLatentLastOps = cur_ops;
    }
}
#endif

// #define PER_DEVICE_STATS
int
CKTload(CKTcircuit *ckt)
{
    int i;
    int size;
    double startTime;
#ifdef PER_DEVICE_STATS
    double td0;
#endif
    CKTnode *node;
    int error;
#ifdef STEPDEBUG
    int noncon;
#endif /* STEPDEBUG */

#ifdef XSPICE
    /* gtri - begin - Put resistors to ground at all nodes */
    /*   SMPmatrix  *matrix; maschmann : deleted , because unused */

    double gshunt;
    int num_nodes;
    int rshunt_done = 0;

    /* gtri - begin - Put resistors to ground at all nodes */
#endif

#ifdef PER_DEVICE_STATS
    td0 = SPfrontEnd->IFseconds();
    ckt->CKTstat->devTimes[DEVmaxnum] += SPfrontEnd->IFseconds() - td0;
    ckt->CKTstat->devCounts[DEVmaxnum]++;
#endif

#if NGSPICE_OPT_GENERAL
    startTime = (ckt->CKTfromStash || ckt->CKTprobeOnlyMode) ? 0.0 : SPfrontEnd->IFseconds();
#else
    startTime = SPfrontEnd->IFseconds();
#endif
    size = SMPmatSize(ckt->CKTmatrix);
#ifdef STEPDEBUG
    noncon = ckt->CKTnoncon;
#endif /* STEPDEBUG */

#if NGSPICE_OPT_GENERAL
    if (!ckt->CKTactiveDevsValid && DEVmaxnum <= 256) {
        int na = 0;
        for (i = 0; i < DEVmaxnum; i++) {
            if (DEVices[i] && ckt->CKThead[i])
                ckt->CKTactiveDevs[na++] = (short)i;
        }
        ckt->CKTnumActiveDevs = na;
        ckt->CKTactiveDevsValid = 1;
    }
#endif

#if NGSPICE_OPT_GENERAL && defined(KLU) && defined(USE_OMP)
    if (ckt->CKTmatrix->CKTkluMODE &&
        ckt->CKTmatrix->SMPkluMatrix &&
        ckt->CKTmatrix->SMPkluMatrix->KLUmatrixIsComplex == KLUmatrixReal &&
        ckt->CKTmatrix->SMPkluMatrix->KLUmatrixAx != NULL &&
        ckt->CKTmatrix->SMPkluMatrix->KLUmatrixNZ > 0 &&
        !(ckt->CKTmode & MODEINITSMSIG))
    {
        KLUmatrix *km = ckt->CKTmatrix->SMPkluMatrix;
        int nz = (int)km->KLUmatrixNZ;
        int rhs_len = (int)km->KLUmatrixNrhs + 1;
        if (rhs_len < size + 1)
            rhs_len = size + 1;
        double * restrict ax_main = km->KLUmatrixAx;
        double * restrict rhs_main = ckt->CKTrhs;

        int tls_devs[16];
        int tls_count = 0;
        long long tls_work = 0;
        int state_devs[16];
        int state_count = 0;
        long long state_work = 0;
        int skip_mask_res = -1;
        int has_res_base = 0;
#if NGSPICE_OPT_GENERAL
        int has_cap_base = 0;
#endif
        unsigned char handled[256];
        int use_handled = (DEVmaxnum <= 256);
        int use_active = ckt->CKTactiveDevsValid;
        int n_active = ckt->CKTnumActiveDevs;
        const short * restrict active_devs = ckt->CKTactiveDevs;
        if (use_handled) {
            if (use_active) {
                for (int ai = 0; ai < n_active; ai++)
                    handled[active_devs[ai]] = 0;
            } else {
                memset(handled, 0, (size_t)DEVmaxnum);
            }
        }

        if (use_active) {
            for (int ai = 0; ai < n_active; ai++) {
                i = active_devs[ai];
                if (DEVices[i]->DEVkluPrep) {
                    int prep = DEVices[i]->DEVkluPrep(ckt->CKThead[i], ckt);
                    int pmode = prep & 0x7;
                    int pwork = (int)((unsigned int)prep >> 3);
                    if (pmode == 2) {
                        has_res_base = 1;
                        skip_mask_res = i;
                        if (use_handled) handled[i] = 1;
                    }
#if NGSPICE_OPT_GENERAL
                    else if (pmode == 4) {
                        has_cap_base = 1;
                        if (use_handled) handled[i] = 1;
                    }
                    else if (pmode == 5) {
                        if (use_handled) handled[i] = 1;
                    }
                    else if (pmode == 3 && DEVices[i]->DEVkluLoadPar && state_count < 16) {
                        has_cap_base = 1;
                        state_devs[state_count++] = i;
                        state_work += (pwork > 0) ? pwork : size;
                        if (use_handled) handled[i] = 1;
                    }
#endif
                    else if (pmode == 1 && DEVices[i]->DEVkluLoadPar && tls_count < 16) {
                        tls_devs[tls_count++] = i;
                        tls_work += (pwork > 0) ? pwork : size;
                        if (use_handled) handled[i] = 1;
                    }
                }
            }
        } else {
            for (i = 0; i < DEVmaxnum; i++) {
                if (DEVices[i] && DEVices[i]->DEVkluPrep && ckt->CKThead[i]) {
                    int prep = DEVices[i]->DEVkluPrep(ckt->CKThead[i], ckt);
                    int pmode = prep & 0x7;
                    int pwork = (int)((unsigned int)prep >> 3);
                    if (pmode == 2) {
                        has_res_base = 1;
                        skip_mask_res = i;
                        if (use_handled) handled[i] = 1;
                    }
#if NGSPICE_OPT_GENERAL
                    else if (pmode == 4) {
                        has_cap_base = 1;
                        if (use_handled) handled[i] = 1;
                    }
                    else if (pmode == 5) {
                        if (use_handled) handled[i] = 1;
                    }
                    else if (pmode == 3 && DEVices[i]->DEVkluLoadPar && state_count < 16) {
                        has_cap_base = 1;
                        state_devs[state_count++] = i;
                        state_work += (pwork > 0) ? pwork : size;
                        if (use_handled) handled[i] = 1;
                    }
#endif
                    else if (pmode == 1 && DEVices[i]->DEVkluLoadPar && tls_count < 16) {
                        tls_devs[tls_count++] = i;
                        tls_work += (pwork > 0) ? pwork : size;
                        if (use_handled) handled[i] = 1;
                    }
                }
            }
        }

        const double * restrict res_base = has_res_base ? km->KLUmatrixAxResConst : NULL;
#if NGSPICE_OPT_GENERAL
        const double * restrict cap_unit = has_cap_base ? km->KLUmatrixAxCapUnit : NULL;
        const double * restrict cap_rhs  = has_cap_base ? km->KLUmatrixRhsCapCache : NULL;
        const double cap_ag0 = ckt->CKTag[0];
#endif
        int clamped_tls = (tls_work > 0x7FFFFFFFLL) ? 0x7FFFFFFF : (int)tls_work;
        int eff_tls = 1;
        if (tls_count > 0) {
#if defined(__aarch64__) && defined(__linux__) && defined(USE_OMP)
            ngspice_arm64_ensure_big_first();
#endif
            ngspice_note_circuit_work(ckt, clamped_tls, nz);
            eff_tls = ngspice_get_circuit_omp_threads(ckt, clamped_tls, 128);
#if defined(__aarch64__) && defined(__linux__) && defined(USE_OMP)
            eff_tls = ngspice_arm64_clamp_load_threads(eff_tls, size);
#endif
        }
        int par_error = 0;

#if NGSPICE_OPT_BSIM4_SIMD
        int direct_b4_cnt = 0;
        if (tls_count > 0 && eff_tls > 1 &&
            (long long)eff_tls * (long long)nz > 4000000LL)
        {
            for (int k = 0; k < tls_count; k++) {
                if (ckt_can_direct_stamp_dev(ckt, tls_devs[k]))
                    direct_b4_cnt++;
            }
        }
        if (direct_b4_cnt > 0)
        {
            static int s_diag_printed = 0;
            if (!s_diag_printed && getenv("NGSPICE_MT_DIAG")) {
                fprintf(stderr, "[MT-DIRECT CKTload] active! eff_tls=%d nz=%d rhs=%d tls_count=%d direct_b4=%d\n",
                        eff_tls, nz, rhs_len, tls_count, direct_b4_cnt);
                s_diag_printed = 1;
            }
            km->KLUmatrixStep0Valid = 0;
            int want_latent = (km->KLUmatrixLatentCount > 0 &&
                               km->KLUmatrixAxLatentDC != NULL &&
                               km->KLUmatrixAxLatentCap != NULL) ? 1 : 0;
            const double * restrict lat_dc  = want_latent ? km->KLUmatrixAxLatentDC : NULL;
            const double * restrict lat_cap = want_latent ? km->KLUmatrixAxLatentCap : NULL;
            const double * restrict lat_rhs_dc  = (want_latent && km->KLUmatrixRhsLatentLen >= rhs_len) ? km->KLUmatrixRhsLatentDC : NULL;
            const double * restrict lat_rhs_cap = (want_latent && km->KLUmatrixRhsLatentLen >= rhs_len) ? km->KLUmatrixRhsLatentCap : NULL;

            #pragma omp parallel num_threads(eff_tls) reduction(|:par_error)
            {
#if defined(__aarch64__) && defined(__linux__) && defined(USE_OMP)
                ngspice_arm64_heal_thread_affinity();
#endif
                if (want_latent) {
                    if (res_base != NULL && cap_unit != NULL) {
#if defined(__aarch64__)
                        #pragma omp for schedule(guided, 4096) nowait
#else
                        #pragma omp for schedule(static) nowait
#endif
                        for (int j = 0; j < nz; j++)
                            ax_main[j] = (res_base[j] + lat_dc[j]) + cap_ag0 * (cap_unit[j] + lat_cap[j]);
                    } else if (cap_unit != NULL) {
#if defined(__aarch64__)
                        #pragma omp for schedule(guided, 4096) nowait
#else
                        #pragma omp for schedule(static) nowait
#endif
                        for (int j = 0; j < nz; j++)
                            ax_main[j] = lat_dc[j] + cap_ag0 * (cap_unit[j] + lat_cap[j]);
                    } else if (res_base != NULL) {
#if defined(__aarch64__)
                        #pragma omp for schedule(guided, 4096) nowait
#else
                        #pragma omp for schedule(static) nowait
#endif
                        for (int j = 0; j < nz; j++)
                            ax_main[j] = (res_base[j] + lat_dc[j]) + cap_ag0 * lat_cap[j];
                    } else {
#if defined(__aarch64__)
                        #pragma omp for schedule(guided, 4096) nowait
#else
                        #pragma omp for schedule(static) nowait
#endif
                        for (int j = 0; j < nz; j++)
                            ax_main[j] = lat_dc[j] + cap_ag0 * lat_cap[j];
                    }
                } else if (res_base != NULL && cap_unit != NULL) {
#if defined(__aarch64__)
                    #pragma omp for schedule(guided, 4096) nowait
#else
                    #pragma omp for schedule(static) nowait
#endif
                    for (int j = 0; j < nz; j++)
                        ax_main[j] = res_base[j] + cap_ag0 * cap_unit[j];
                } else if (cap_unit != NULL) {
#if defined(__aarch64__)
                    #pragma omp for schedule(guided, 4096) nowait
#else
                    #pragma omp for schedule(static) nowait
#endif
                    for (int j = 0; j < nz; j++)
                        ax_main[j] = cap_ag0 * cap_unit[j];
                } else if (res_base != NULL) {
#if defined(__aarch64__)
                    #pragma omp for schedule(guided, 4096) nowait
#else
                    #pragma omp for schedule(static) nowait
#endif
                    for (int j = 0; j < nz; j++)
                        ax_main[j] = res_base[j];
                } else {
#if defined(__aarch64__)
                    #pragma omp for schedule(guided, 4096) nowait
#else
                    #pragma omp for schedule(static) nowait
#endif
                    for (int j = 0; j < nz; j++)
                        ax_main[j] = 0.0;
                }

                if (lat_rhs_dc != NULL) {
                    if (cap_rhs != NULL) {
#if defined(__aarch64__)
                        #pragma omp for schedule(guided, 2048)
#else
                        #pragma omp for schedule(static)
#endif
                        for (int j = 0; j < rhs_len; j++)
                            rhs_main[j] = cap_rhs[j] + lat_rhs_dc[j] + cap_ag0 * lat_rhs_cap[j];
                    } else {
#if defined(__aarch64__)
                        #pragma omp for schedule(guided, 2048)
#else
                        #pragma omp for schedule(static)
#endif
                        for (int j = 0; j < rhs_len; j++)
                            rhs_main[j] = lat_rhs_dc[j] + cap_ag0 * lat_rhs_cap[j];
                    }
                } else if (cap_rhs != NULL) {
#if defined(__aarch64__)
                    #pragma omp for schedule(guided, 2048)
#else
                    #pragma omp for schedule(static)
#endif
                    for (int j = 0; j < rhs_len; j++)
                        rhs_main[j] = cap_rhs[j];
                } else {
#if defined(__aarch64__)
                    #pragma omp for schedule(guided, 2048)
#else
                    #pragma omp for schedule(static)
#endif
                    for (int j = 0; j < rhs_len; j++)
                        rhs_main[j] = 0.0;
                }

                for (int k = 0; k < tls_count; k++) {
                    int di = tls_devs[k];
                    if (ckt_can_direct_stamp_dev(ckt, di)) {
                        int e = DEVices[di]->DEVkluLoadPar(ckt->CKThead[di], ckt, ax_main, rhs_main);
                        if (e) par_error |= e;
                    }
                }

                for (int k = 0; k < state_count; k++) {
                    int sdi = state_devs[k];
                    int se = DEVices[sdi]->DEVkluLoadPar(ckt->CKThead[sdi], ckt, NULL, NULL);
                    if (se) par_error |= se;
                }
            }
            for (int k = 0; k < tls_count; k++) {
                int di = tls_devs[k];
                if (!ckt_can_direct_stamp_dev(ckt, di)) {
                    int e = DEVices[di]->DEVkluLoadPar(ckt->CKThead[di], ckt, ax_main, rhs_main);
                    if (e) par_error |= e;
                }
            }
            ax_main[nz] = 0.0;
            if (ckt->CKTnoncon)
                ckt->CKTtroubleNode = 0;
            if (par_error) return(par_error);
        } else
#endif
        if (tls_count > 0 && eff_tls > 1 && SMPkluEnsureTls(km, eff_tls, rhs_len)) {
            km->KLUmatrixStep0Valid = 0;
            double * restrict ax_tls_base = km->KLUmatrixAxTls;
            double * restrict rhs_tls_base = km->KLUmatrixRhsTls;
            size_t ax_stride = km->KLUmatrixAxTlsStride;
            size_t rhs_stride = km->KLUmatrixRhsTlsStride;
            size_t ax_zero_bytes = ((size_t)nz + 1) * sizeof(double);
            size_t rhs_zero_bytes = (size_t)rhs_len * sizeof(double);
#if NGSPICE_OPT_GENERAL
            int want_latent = (km->KLUmatrixLatentCount > 0 &&
                               km->KLUmatrixAxLatentDC != NULL &&
                               km->KLUmatrixAxLatentCap != NULL) ? 1 : 0;
            const double * restrict lat_dc  = want_latent ? km->KLUmatrixAxLatentDC : NULL;
            const double * restrict lat_cap = want_latent ? km->KLUmatrixAxLatentCap : NULL;
            const double * restrict lat_rhs_dc  = (want_latent && km->KLUmatrixRhsLatentLen >= rhs_len) ? km->KLUmatrixRhsLatentDC : NULL;
            const double * restrict lat_rhs_cap = (want_latent && km->KLUmatrixRhsLatentLen >= rhs_len) ? km->KLUmatrixRhsLatentCap : NULL;
#endif

            #pragma omp parallel num_threads(eff_tls) reduction(|:par_error)
            {
#if defined(__aarch64__) && defined(__linux__) && defined(USE_OMP)
                ngspice_arm64_heal_thread_affinity();
#endif
                int tid = omp_get_thread_num();
                double * restrict my_ax  = ax_tls_base  + (size_t)tid * ax_stride;
                double * restrict my_rhs = rhs_tls_base + (size_t)tid * rhs_stride;
                memset(my_ax,  0, ax_zero_bytes);
                memset(my_rhs, 0, rhs_zero_bytes);

                for (int k = 0; k < tls_count; k++) {
                    int di = tls_devs[k];
                    int e = DEVices[di]->DEVkluLoadPar(ckt->CKThead[di], ckt, my_ax, my_rhs);
                    if (e) par_error |= e;
                }
                for (int k = 0; k < state_count; k++) {
                    int di = state_devs[k];
                    int e = DEVices[di]->DEVkluLoadPar(ckt->CKThead[di], ckt, my_ax, my_rhs);
                    if (e) par_error |= e;
                }

                #pragma omp barrier

                /* Cache-tiled deterministic parallel reduction (t = 0 .. eff_tls-1) */
#if defined(__aarch64__)
                #pragma omp for schedule(guided, 16) nowait
#else
                #pragma omp for schedule(static) nowait
#endif
                for (int jb = 0; jb < nz; jb += 256) {
                    int jend = jb + 256;
                    if (jend > nz) jend = nz;
#if NGSPICE_OPT_GENERAL
                    if (want_latent) {
                        if (res_base != NULL && cap_unit != NULL) {
                            for (int j = jb; j < jend; j++)
                                ax_main[j] = (res_base[j] + lat_dc[j] + cap_ag0 * (cap_unit[j] + lat_cap[j])) + ax_tls_base[j];
                        } else if (cap_unit != NULL) {
                            for (int j = jb; j < jend; j++)
                                ax_main[j] = (lat_dc[j] + cap_ag0 * (cap_unit[j] + lat_cap[j])) + ax_tls_base[j];
                        } else if (res_base != NULL) {
                            for (int j = jb; j < jend; j++)
                                ax_main[j] = (res_base[j] + lat_dc[j] + cap_ag0 * lat_cap[j]) + ax_tls_base[j];
                        } else {
                            for (int j = jb; j < jend; j++)
                                ax_main[j] = (lat_dc[j] + cap_ag0 * lat_cap[j]) + ax_tls_base[j];
                        }
                    } else if (res_base != NULL && cap_unit != NULL) {
                        for (int j = jb; j < jend; j++)
                            ax_main[j] = (res_base[j] + cap_ag0 * cap_unit[j]) + ax_tls_base[j];
                    } else if (cap_unit != NULL) {
                        for (int j = jb; j < jend; j++)
                            ax_main[j] = cap_ag0 * cap_unit[j] + ax_tls_base[j];
                    } else
#endif
                    if (res_base != NULL) {
                        for (int j = jb; j < jend; j++)
                            ax_main[j] = res_base[j] + ax_tls_base[j];
                    } else {
                        for (int j = jb; j < jend; j++)
                            ax_main[j] = ax_tls_base[j];
                    }
                    for (int t = 1; t < eff_tls; t++) {
                        const double * restrict src = ax_tls_base + (size_t)t * ax_stride;
                        for (int j = jb; j < jend; j++)
                            ax_main[j] += src[j];
                    }
                }
#if defined(__aarch64__)
                #pragma omp for schedule(guided, 16)
#else
                #pragma omp for schedule(static)
#endif
                for (int jb = 0; jb < rhs_len; jb += 256) {
                    int jend = jb + 256;
                    if (jend > rhs_len) jend = rhs_len;
#if NGSPICE_OPT_GENERAL
                    if (lat_rhs_dc != NULL) {
                        if (cap_rhs != NULL) {
                            for (int j = jb; j < jend; j++)
                                rhs_main[j] = (cap_rhs[j] + lat_rhs_dc[j] + cap_ag0 * lat_rhs_cap[j]) + rhs_tls_base[j];
                        } else {
                            for (int j = jb; j < jend; j++)
                                rhs_main[j] = (lat_rhs_dc[j] + cap_ag0 * lat_rhs_cap[j]) + rhs_tls_base[j];
                        }
                    } else if (cap_rhs != NULL) {
                        for (int j = jb; j < jend; j++)
                            rhs_main[j] = cap_rhs[j] + rhs_tls_base[j];
                    } else
#endif
                    {
                        for (int j = jb; j < jend; j++)
                            rhs_main[j] = rhs_tls_base[j];
                    }
                    for (int t = 1; t < eff_tls; t++) {
                        const double * restrict src = rhs_tls_base + (size_t)t * rhs_stride;
                        for (int j = jb; j < jend; j++)
                            rhs_main[j] += src[j];
                    }
                }
            }
            ax_main[nz] = 0.0;
            if (ckt->CKTnoncon)
                ckt->CKTtroubleNode = 0;
            if (par_error) return(par_error);
        }
#if NGSPICE_OPT_GENERAL
        else if (tls_count == 0 &&
                 !ckt->CKTmrSubActive && km->KLUmatrixLatentCount == 0 &&
                 (nz >= 65536 || state_work >= 4096) &&
                 omp_get_max_threads() > 1)
        {
            km->KLUmatrixStep0Valid = 0;
            /* Match circuit team size so pool->last_team never thrashes between cktload and DEVload! */
            int init_work = (nz / 16 > (int)state_work) ? (nz / 16) : (int)state_work;
#if defined(__aarch64__) && defined(__linux__) && defined(USE_OMP)
            ngspice_arm64_ensure_big_first();
#endif
            ngspice_note_circuit_work(ckt, init_work, nz);
            int eff_init = ngspice_get_circuit_omp_threads(ckt, init_work, 4096);
#if defined(__aarch64__) && defined(__linux__) && defined(USE_OMP)
            eff_init = ngspice_arm64_clamp_load_threads(eff_init, size);
#endif
            if (eff_init <= 1) eff_init = 2;

            #pragma omp parallel num_threads(eff_init) reduction(|:par_error)
            {
#if defined(__aarch64__) && defined(__linux__) && defined(USE_OMP)
                ngspice_arm64_heal_thread_affinity();
#endif
                for (int k = 0; k < state_count; k++) {
                    int di = state_devs[k];
                    int e = DEVices[di]->DEVkluLoadPar(ckt->CKThead[di], ckt, NULL, NULL);
                    if (e) par_error |= e;
                }
                if (res_base != NULL && cap_unit != NULL) {
#if defined(__aarch64__)
                    #pragma omp for schedule(guided, 4096) nowait
#else
                    #pragma omp for schedule(static) nowait
#endif
                    for (int j = 0; j < nz; j++)
                        ax_main[j] = res_base[j] + cap_ag0 * cap_unit[j];
                } else if (cap_unit != NULL) {
#if defined(__aarch64__)
                    #pragma omp for schedule(guided, 4096) nowait
#else
                    #pragma omp for schedule(static) nowait
#endif
                    for (int j = 0; j < nz; j++)
                        ax_main[j] = cap_ag0 * cap_unit[j];
                } else if (res_base != NULL) {
#if defined(__aarch64__)
                    #pragma omp for schedule(guided, 4096) nowait
#else
                    #pragma omp for schedule(static) nowait
#endif
                    for (int j = 0; j < nz; j++)
                        ax_main[j] = res_base[j];
                } else {
#if defined(__aarch64__)
                    #pragma omp for schedule(guided, 4096) nowait
#else
                    #pragma omp for schedule(static) nowait
#endif
                    for (int j = 0; j < nz; j++)
                        ax_main[j] = 0.0;
                }
                if (cap_rhs != NULL) {
#if defined(__aarch64__)
                    #pragma omp for schedule(guided, 2048)
#else
                    #pragma omp for schedule(static)
#endif
                    for (int j = 0; j < rhs_len; j++)
                        rhs_main[j] = cap_rhs[j];
                } else {
#if defined(__aarch64__)
                    #pragma omp for schedule(guided, 2048)
#else
                    #pragma omp for schedule(static)
#endif
                    for (int j = 0; j < rhs_len; j++)
                        rhs_main[j] = 0.0;
                }
            }
            ax_main[nz] = 0.0;
            if (ckt->CKTnoncon)
                ckt->CKTtroubleNode = 0;
            if (par_error) return(par_error);
        }
#endif
        else {
            /* Single-thread (or no parallel devices): stamp directly into main KLU Ax & CKTrhs */
#if NGSPICE_OPT_GENERAL
            int want_latent = (km->KLUmatrixLatentCount > 0 &&
                               km->KLUmatrixAxLatentDC != NULL &&
                               km->KLUmatrixAxLatentCap != NULL) ? 1 : 0;
            const double * restrict lat_dc  = want_latent ? km->KLUmatrixAxLatentDC : NULL;
            const double * restrict lat_cap = want_latent ? km->KLUmatrixAxLatentCap : NULL;
            const double * restrict lat_rhs_dc  = (want_latent && km->KLUmatrixRhsLatentLen >= rhs_len) ? km->KLUmatrixRhsLatentDC : NULL;
            const double * restrict lat_rhs_cap = (want_latent && km->KLUmatrixRhsLatentLen >= rhs_len) ? km->KLUmatrixRhsLatentCap : NULL;

#if NGSPICE_OPT_BSIM4_SIMD
            static int s_dev_init = 0;
            static int s_step0_dis = 0;
            static int s_step0_pred_dis = 0;
            static int s_idx_b4v5 = -2;
            static int s_idx_b4v6 = -2;
            static int s_idx_vsrc = -2;
            static int s_idx_isrc = -2;
            static int s_idx_vcvs = -2;
            static int s_idx_vccs = -2;
            static int s_idx_cccs = -2;
            static int s_idx_ccvs = -2;
            static int s_idx_asrc = -2;
            static int s_idx_dio  = -2;
            if (!s_dev_init) {
                s_step0_dis = (getenv("NGSPICE_NO_STEP0") != NULL) ? 1 : 0;
                s_step0_pred_dis = (getenv("NGSPICE_NO_STEP0_PRED") != NULL) ? 1 : 0;
                for (int k = 0; k < DEVmaxnum; k++) {
                    if (!DEVices[k] || !DEVices[k]->DEVpublic.name)
                        continue;
                    const char *nm = DEVices[k]->DEVpublic.name;
                    if (strcmp(nm, "BSIM4v5") == 0) s_idx_b4v5 = k;
                    else if (strcmp(nm, "BSIM4v6") == 0) s_idx_b4v6 = k;
                    else if (strcmp(nm, "Vsource") == 0) s_idx_vsrc = k;
                    else if (strcmp(nm, "Isource") == 0) s_idx_isrc = k;
                    else if (strcmp(nm, "VCVS") == 0)    s_idx_vcvs = k;
                    else if (strcmp(nm, "VCCS") == 0)    s_idx_vccs = k;
                    else if (strcmp(nm, "CCCS") == 0)    s_idx_cccs = k;
                    else if (strcmp(nm, "CCVS") == 0)    s_idx_ccvs = k;
                    else if (strcmp(nm, "ASRC") == 0)    s_idx_asrc = k;
                    else if (strcmp(nm, "Diode") == 0)   s_idx_dio  = k;
                }
                s_dev_init = 1;
            }
            int step0_elig = (!s_step0_dis &&
                              use_active && use_handled &&
                              tls_count > 0 &&
                              (ckt->CKTexpFast || size < 2500) &&
                              (ckt->CKTmode & MODETRAN) &&
                              !(ckt->CKTmode & (MODEDC | MODEINITTRAN | MODEINITSMSIG | MODEINITJCT | MODEINITFIX)) &&
                              !ckt->CKTmrSubActive &&
                              !ckt->CKTsenInfo &&
                              !ckt->CKTbypass &&
                              ckt->CKTdiagGmin == 0.0);
#ifdef XSPICE
            if (step0_elig && ((!ckt->CKTexpFast && ckt->CKTadevFlag) ||
                               g_mif_info.circuit.init || g_mif_info.circuit.anal_init))
                step0_elig = 0;
#endif
            if (step0_elig) {
                for (int k = 0; k < tls_count; k++) {
                    int di = tls_devs[k];
                    int ok_d = 0;
                    if (di == s_idx_b4v5)
                        ok_d = BSIM4v5canStep0Delta(ckt->CKThead[di], ckt);
                    else if (di == s_idx_b4v6)
                        ok_d = BSIM4v6canStep0Delta(ckt->CKThead[di], ckt);
                    if (!ok_d) { step0_elig = 0; break; }
                }
            }
            int lin_src_devs[16], lin_src_count = 0;
            int rem_nl_devs[64], rem_nl_count = 0;
            int did_delta_eval = 0;
            Step0PatchSlot *patch_slot = NULL;
            if (step0_elig) {
                for (int ai = 0; ai < n_active; ai++) {
                    int di = active_devs[ai];
                    if (handled[di] || !DEVices[di]->DEVload) continue;
                    if ((di == s_idx_vsrc || di == s_idx_isrc ||
                         di == s_idx_vcvs || di == s_idx_vccs ||
                         di == s_idx_cccs || di == s_idx_ccvs) && lin_src_count < 16)
                        lin_src_devs[lin_src_count++] = di;
                    else if (rem_nl_count < 64)
                        rem_nl_devs[rem_nl_count++] = di;
                    else {
                        step0_elig = 0;
                        break;
                    }
                }
            }
            if (step0_elig && state_count == 0) {
                unsigned long long rsig = 1469598103934665603ULL;
                int all_patchable = 1;
                for (int k = 0; k < rem_nl_count; k++) {
                    int di = rem_nl_devs[k];
                    rsig = (rsig ^ (unsigned long long)(unsigned int)(di + 1)) * 1099511628211ULL;
                    if (di != s_idx_asrc && di != s_idx_dio)
                        all_patchable = 0;
                }
                if (rem_nl_count == 0) {
                    patch_slot = step0_get_patch_slot(km, ax_main, nz, ckt->CKTjobEpoch, 0ULL);
                    patch_slot->idx_ready = 1;
                    patch_slot->cnt = 0;
                } else if (all_patchable) {
                    patch_slot = step0_get_patch_slot(km, ax_main, nz, ckt->CKTjobEpoch, rsig);
                    if (patch_slot->idx_ready == 0) {
                        int cnt = 0;
                        int ok_p = 1;
                        for (int k = 0; k < rem_nl_count && ok_p; k++) {
                            int di = rem_nl_devs[k];
                            if (di == s_idx_asrc)
                                ok_p = ASRCcollectAxIndices(ckt->CKThead[di], ax_main, nz,
                                                            km->KLUmatrixTrashCOO, patch_slot->idx,
                                                            &cnt, STEP0_MAX_PATCH);
                            else
                                ok_p = DIOcollectAxIndices(ckt->CKThead[di], ax_main, nz,
                                                           km->KLUmatrixTrashCOO, patch_slot->idx,
                                                           &cnt, STEP0_MAX_PATCH);
                        }
                        if (ok_p) {
                            patch_slot->cnt = cnt;
                            patch_slot->idx_ready = 1;
                        } else {
                            patch_slot->idx_ready = -1;
                        }
                    }
                    if (patch_slot->idx_ready != 1)
                        patch_slot = NULL;
                }
            }
            int want_has_ax = (rem_nl_count == 0) ? 0 : (patch_slot != NULL ? 2 : 1);

            /* 1. Intra-timestep (MODEINITFLOAT, iter >= 1) delta bypass */
            if (step0_elig && !(ckt->CKTmode & MODEINITPRED) &&
                km->KLUmatrixStep0Valid &&
                km->KLUmatrixStep0JobEpoch == ckt->CKTjobEpoch &&
                km->KLUmatrixStep0Time == ckt->CKTtime &&
                km->KLUmatrixStep0Ag0 == cap_ag0 &&
                km->KLUmatrixStep0Ag1 == ckt->CKTag[1] &&
                km->KLUmatrixStep0Gmin == ckt->CKTgmin &&
                km->KLUmatrixStep0HasAx == want_has_ax &&
                km->KLUmatrixRhsStep0 != NULL && km->KLUmatrixRhsStep0Len >= rhs_len &&
                (want_has_ax != 1 || km->KLUmatrixAxStep0 != NULL) &&
                (!(cap_unit != NULL || want_latent) || km->KLUmatrixResCapValid))
            {
                if (want_has_ax == 2) {
                    const int pcnt = patch_slot->cnt;
                    const int * restrict pidx = patch_slot->idx;
                    const double * restrict pval = patch_slot->val;
                    for (int p = 0; p < pcnt; p++)
                        ax_main[pidx[p]] = pval[p];
                }
                double * restrict ax_s0 = (want_has_ax == 1) ? km->KLUmatrixAxStep0 : ax_main;
                double * restrict rhs_s0 = km->KLUmatrixRhsStep0;
                int cancel_risk = 0;
                for (int k = 0; k < tls_count; k++) {
                    int di = tls_devs[k];
                    if (di == s_idx_b4v5)
                        error = BSIM4v5loadKluParStep0Delta(ckt->CKThead[di], ckt, ax_s0, rhs_s0, &cancel_risk);
                    else
                        error = BSIM4v6loadKluParStep0Delta(ckt->CKThead[di], ckt, ax_s0, rhs_s0, &cancel_risk);
                    if (ckt->CKTnoncon)
                        ckt->CKTtroubleNode = 0;
                    if (error) return(error);
                }
                if (__builtin_expect(!cancel_risk, 1)) {
                    if (want_has_ax == 1) {
                        memcpy(ax_main, ax_s0, (size_t)nz * sizeof(double));
                        ax_main[nz] = 0.0;
                    } else {
                        if (want_has_ax == 2) {
                            const int pcnt = patch_slot->cnt;
                            const int * restrict pidx = patch_slot->idx;
                            double * restrict pval = patch_slot->val;
                            for (int p = 0; p < pcnt; p++)
                                pval[p] = ax_main[pidx[p]];
                        }
                        ax_main[nz] = 0.0;
                    }
                    memcpy(rhs_main, rhs_s0, (size_t)rhs_len * sizeof(double));
                    for (int k = 0; k < state_count; k++) {
                        int di = state_devs[k];
                        error = DEVices[di]->DEVkluLoadPar(ckt->CKThead[di], ckt, ax_main, rhs_main);
                        if (ckt->CKTnoncon)
                            ckt->CKTtroubleNode = 0;
                        if (error) return(error);
                    }
                    for (int k = 0; k < rem_nl_count; k++) {
                        int di = rem_nl_devs[k];
                        error = DEVices[di]->DEVload(ckt->CKThead[di], ckt);
                        if (ckt->CKTnoncon)
                            ckt->CKTtroubleNode = 0;
                        if (error) return(error);
                    }
#ifdef XSPICE
                    g_mif_info.circuit.init = MIF_FALSE;
                    g_mif_info.circuit.anal_init = MIF_FALSE;
#endif
                    if (!ckt->CKTfromStash)
                        ckt->CKTstat->STATloadTime += SPfrontEnd->IFseconds() - startTime;
                    return(OK);
                }
                /* Clean refresh of Step0 without re-evaluating BSIM4 blocks */
                km->KLUmatrixStep0Valid = 0;
                did_delta_eval = 1;
            }
            if (!step0_elig)
                km->KLUmatrixStep0Valid = 0;
#endif

            ckt_sync_km_latent_epoch(km);
            if (ckt->CKTmrSubActive) {
                km->KLUmatrixStep0Valid = 0;
                SMPkluSubInitLoad(ckt->CKTmatrix, ax_main, rhs_main,
                                  res_base, cap_unit, cap_rhs,
                                  lat_dc, lat_cap, lat_rhs_dc, lat_rhs_cap,
                                  cap_ag0);
            } else {
            if (cap_unit != NULL || want_latent) {
                int want_res = (res_base != NULL) ? 1 : 0;
                int want_cap = (cap_unit != NULL) ? 1 : 0;
                if (!km->KLUmatrixAxResCapBase) {
                    if (posix_memalign((void **)&km->KLUmatrixAxResCapBase, 128,
                                       ((size_t)nz + 1) * sizeof(double)) != 0)
                        km->KLUmatrixAxResCapBase = NULL;
                }
                if (km->KLUmatrixAxResCapBase) {
                    if (!km->KLUmatrixResCapValid ||
                        km->KLUmatrixResCapAg0 != cap_ag0 ||
                        km->KLUmatrixResCapHasRes != (want_res | (want_cap << 1)) ||
                        km->KLUmatrixResCapHasLatent != want_latent)
                    {
                        double * restrict rcb = km->KLUmatrixAxResCapBase;
                        if (want_latent) {
                            if (res_base != NULL && cap_unit != NULL) {
                                for (int j = 0; j < nz; j++)
                                    rcb[j] = (res_base[j] + lat_dc[j]) + cap_ag0 * (cap_unit[j] + lat_cap[j]);
                            } else if (res_base != NULL) {
                                for (int j = 0; j < nz; j++)
                                    rcb[j] = (res_base[j] + lat_dc[j]) + cap_ag0 * lat_cap[j];
                            } else if (cap_unit != NULL) {
                                for (int j = 0; j < nz; j++)
                                    rcb[j] = lat_dc[j] + cap_ag0 * (cap_unit[j] + lat_cap[j]);
                            } else {
                                for (int j = 0; j < nz; j++)
                                    rcb[j] = lat_dc[j] + cap_ag0 * lat_cap[j];
                            }
                        } else if (res_base != NULL) {
                            for (int j = 0; j < nz; j++)
                                rcb[j] = res_base[j] + cap_ag0 * cap_unit[j];
                        } else {
                            for (int j = 0; j < nz; j++)
                                rcb[j] = cap_ag0 * cap_unit[j];
                        }
                        rcb[nz] = 0.0;
                        km->KLUmatrixResCapAg0 = cap_ag0;
                        km->KLUmatrixResCapHasRes = want_res | (want_cap << 1);
                        km->KLUmatrixResCapHasLatent = want_latent;
                        km->KLUmatrixResCapValid = 1;
                        km->KLUmatrixResCapGen++;
                    }
                    memcpy(ax_main, km->KLUmatrixAxResCapBase, (size_t)nz * sizeof(double));
                } else if (res_base != NULL) {
                    for (int j = 0; j < nz; j++)
                        ax_main[j] = res_base[j] + (cap_unit ? cap_ag0 * cap_unit[j] : 0.0)
                                   + (want_latent ? (lat_dc[j] + cap_ag0 * lat_cap[j]) : 0.0);
                } else {
                    for (int j = 0; j < nz; j++)
                        ax_main[j] = (cap_unit ? cap_ag0 * cap_unit[j] : 0.0)
                                   + (want_latent ? (lat_dc[j] + cap_ag0 * lat_cap[j]) : 0.0);
                }
            } else
#endif
            if (res_base != NULL)
                memcpy(ax_main, res_base, (size_t)nz * sizeof(double));
            else
                memset(ax_main, 0, (size_t)nz * sizeof(double));
            ax_main[nz] = 0.0;
#if NGSPICE_OPT_GENERAL
            if (lat_rhs_dc != NULL) {
                if (cap_rhs != NULL) {
                    for (int j = 0; j < rhs_len; j++)
                        rhs_main[j] = cap_rhs[j] + lat_rhs_dc[j] + cap_ag0 * lat_rhs_cap[j];
                } else {
                    for (int j = 0; j < rhs_len; j++)
                        rhs_main[j] = lat_rhs_dc[j] + cap_ag0 * lat_rhs_cap[j];
                }
            } else if (cap_rhs != NULL)
                memcpy(rhs_main, cap_rhs, (size_t)rhs_len * sizeof(double));
            else
                memset(rhs_main, 0, (size_t)rhs_len * sizeof(double));
            } /* !ckt->CKTmrSubActive */
#else
            memset(rhs_main, 0, (size_t)rhs_len * sizeof(double));
#endif

#if NGSPICE_OPT_GENERAL && NGSPICE_OPT_BSIM4_SIMD
            if (step0_elig) {
                if (did_delta_eval) {
                    for (int k = 0; k < tls_count; k++) {
                        int di = tls_devs[k];
                        if (di == s_idx_b4v5)
                            BSIM4v5restampAvxStep0(ckt->CKThead[di], ckt, ax_main, rhs_main);
                        else
                            BSIM4v6restampAvxStep0(ckt->CKThead[di], ckt, ax_main, rhs_main);
                    }
                } else {
                    for (int k = 0; k < tls_count; k++) {
                        int di = tls_devs[k];
                        error = DEVices[di]->DEVkluLoadPar(ckt->CKThead[di], ckt, ax_main, rhs_main);
                        if (ckt->CKTnoncon)
                            ckt->CKTtroubleNode = 0;
                        if (error) return(error);
                    }
                }
                for (int k = 0; k < state_count; k++) {
                    int di = state_devs[k];
                    error = DEVices[di]->DEVkluLoadPar(ckt->CKThead[di], ckt, ax_main, rhs_main);
                    if (ckt->CKTnoncon)
                        ckt->CKTtroubleNode = 0;
                    if (error) return(error);
                }
                for (int k = 0; k < lin_src_count; k++) {
                    int di = lin_src_devs[k];
                    error = DEVices[di]->DEVload(ckt->CKThead[di], ckt);
                    if (ckt->CKTnoncon)
                        ckt->CKTtroubleNode = 0;
                    if (error) return(error);
                }
#ifdef XSPICE
                if (ckt->enh->rshunt_data.enabled) {
                    gshunt = ckt->enh->rshunt_data.gshunt;
                    num_nodes = ckt->enh->rshunt_data.num_nodes;
                    for (i = 0; i < num_nodes; i++)
                        *(ckt->enh->rshunt_data.diag[i]) += gshunt;
                    rshunt_done = 1;
                }
#endif
                if (!km->KLUmatrixRhsStep0 || km->KLUmatrixRhsStep0Len < rhs_len) {
                    free(km->KLUmatrixRhsStep0);
                    km->KLUmatrixRhsStep0 = NULL;
                    km->KLUmatrixRhsStep0Len = 0;
                    if (posix_memalign((void **)&km->KLUmatrixRhsStep0, 128, (size_t)rhs_len * sizeof(double)) == 0)
                        km->KLUmatrixRhsStep0Len = rhs_len;
                }
                if (want_has_ax == 1 && !km->KLUmatrixAxStep0) {
                    if (posix_memalign((void **)&km->KLUmatrixAxStep0, 128, ((size_t)nz + 1) * sizeof(double)) != 0)
                        km->KLUmatrixAxStep0 = NULL;
                }
                if (km->KLUmatrixRhsStep0 && (want_has_ax != 1 || km->KLUmatrixAxStep0)) {
                    memcpy(km->KLUmatrixRhsStep0, rhs_main, (size_t)rhs_len * sizeof(double));
                    if (want_has_ax == 1) {
                        memcpy(km->KLUmatrixAxStep0, ax_main, (size_t)nz * sizeof(double));
                        km->KLUmatrixAxStep0[nz] = 0.0;
                    } else if (want_has_ax == 2) {
                        const int pcnt = patch_slot->cnt;
                        const int * restrict pidx = patch_slot->idx;
                        double * restrict pval = patch_slot->val;
                        for (int p = 0; p < pcnt; p++)
                            pval[p] = ax_main[pidx[p]];
                    }
                    if (patch_slot)
                        patch_slot->persist_steps = 0;
                    km->KLUmatrixStep0Valid = 1;
                    km->KLUmatrixStep0HasAx = want_has_ax;
                    km->KLUmatrixStep0JobEpoch = ckt->CKTjobEpoch;
                    km->KLUmatrixStep0Time  = ckt->CKTtime;
                    km->KLUmatrixStep0Ag0   = cap_ag0;
                    km->KLUmatrixStep0Ag1   = ckt->CKTag[1];
                    km->KLUmatrixStep0Gmin  = ckt->CKTgmin;
                } else {
                    km->KLUmatrixStep0Valid = 0;
                }
                for (int k = 0; k < rem_nl_count; k++) {
                    int di = rem_nl_devs[k];
                    error = DEVices[di]->DEVload(ckt->CKThead[di], ckt);
                    if (ckt->CKTnoncon)
                        ckt->CKTtroubleNode = 0;
                    if (error) return(error);
                }
                goto after_device_loads;
            }
#endif
            for (int k = 0; k < tls_count; k++) {
                int di = tls_devs[k];
                error = DEVices[di]->DEVkluLoadPar(ckt->CKThead[di], ckt, ax_main, rhs_main);
                if (ckt->CKTnoncon)
                    ckt->CKTtroubleNode = 0;
                if (error) return(error);
            }
            for (int k = 0; k < state_count; k++) {
                int di = state_devs[k];
                error = DEVices[di]->DEVkluLoadPar(ckt->CKThead[di], ckt, ax_main, rhs_main);
                if (ckt->CKTnoncon)
                    ckt->CKTtroubleNode = 0;
                if (error) return(error);
            }
        }

        /* Load all remaining devices (VSRC, ISRC, ASRC, DIO, etc.) */
        if (use_active) {
            for (int ai = 0; ai < n_active; ai++) {
                i = active_devs[ai];
                if (handled[i]) continue;
                if (DEVices[i]->DEVload) {
                    error = DEVices[i]->DEVload(ckt->CKThead[i], ckt);
                    if (ckt->CKTnoncon)
                        ckt->CKTtroubleNode = 0;
                    if (error) return(error);
                }
            }
        } else {
            for (i = 0; i < DEVmaxnum; i++) {
                if (use_handled) {
                    if (handled[i]) continue;
                } else {
                    int skip = (i == skip_mask_res);
                    for (int k = 0; k < tls_count && !skip; k++)
                        if (tls_devs[k] == i) skip = 1;
                    for (int k = 0; k < state_count && !skip; k++)
                        if (state_devs[k] == i) skip = 1;
                    if (skip) continue;
                }
                if (DEVices[i] && DEVices[i]->DEVload && ckt->CKThead[i]) {
                    error = DEVices[i]->DEVload(ckt->CKThead[i], ckt);
                    if (ckt->CKTnoncon)
                        ckt->CKTtroubleNode = 0;
                    if (error) return(error);
                }
            }
        }
        goto after_device_loads;
    }
#endif

    memset(ckt->CKTrhs, 0, (size_t)(size + 1) * sizeof(double));
    SMPclear(ckt->CKTmatrix);

#if NGSPICE_OPT_GENERAL
    if (ckt->CKTactiveDevsValid) {
        int n_active = ckt->CKTnumActiveDevs;
        const short * restrict active_devs = ckt->CKTactiveDevs;
        for (int ai = 0; ai < n_active; ai++) {
            i = active_devs[ai];
            if (DEVices[i]->DEVload) {
#ifdef PER_DEVICE_STATS
                td0 = SPfrontEnd->IFseconds();
#endif
                error = DEVices[i]->DEVload (ckt->CKThead[i], ckt);
#ifdef PER_DEVICE_STATS
                ckt->CKTstat->devTimes[i] += SPfrontEnd->IFseconds() - td0;
                ckt->CKTstat->devCounts[i]++;
#endif
                if (ckt->CKTnoncon)
                    ckt->CKTtroubleNode = 0;
#ifdef STEPDEBUG
                if (noncon != ckt->CKTnoncon) {
                    printf("device type %s nonconvergence\n",
                           DEVices[i]->DEVpublic.name);
                    noncon = ckt->CKTnoncon;
                }
#endif /* STEPDEBUG */
                if (error) return(error);
            }
        }
    } else
#endif
    for (i = 0; i < DEVmaxnum; i++) {
        if (DEVices[i] && DEVices[i]->DEVload && ckt->CKThead[i]) {
#ifdef PER_DEVICE_STATS
            td0 = SPfrontEnd->IFseconds();
#endif
            error = DEVices[i]->DEVload (ckt->CKThead[i], ckt);
#ifdef PER_DEVICE_STATS
            ckt->CKTstat->devTimes[i] += SPfrontEnd->IFseconds() - td0;
            ckt->CKTstat->devCounts[i]++;
#endif
            if (ckt->CKTnoncon)
                ckt->CKTtroubleNode = 0;
#ifdef STEPDEBUG
            if (noncon != ckt->CKTnoncon) {
                printf("device type %s nonconvergence\n",
                       DEVices[i]->DEVpublic.name);
                noncon = ckt->CKTnoncon;
            }
#endif /* STEPDEBUG */
            if (error) return(error);
        }
    }

#if NGSPICE_OPT_GENERAL && defined(KLU) && defined(USE_OMP)
after_device_loads:
#endif


#ifdef XSPICE
    /* gtri - add - wbk - 11/26/90 - reset the MIF init flags */

    /* init is set by CKTinit and should be true only for first load call */
    g_mif_info.circuit.init = MIF_FALSE;

    /* anal_init is set by CKTdoJob and is true for first call */
    /* of a particular analysis type */
    g_mif_info.circuit.anal_init = MIF_FALSE;

    /* gtri - end - wbk - 11/26/90 */

    /* gtri - begin - Put resistors to ground at all nodes. */
    /* Value of resistor is set by new "rshunt" option.     */

    if (!rshunt_done && ckt->enh->rshunt_data.enabled) {
        gshunt = ckt->enh->rshunt_data.gshunt;
        num_nodes = ckt->enh->rshunt_data.num_nodes;
        for (i = 0; i < num_nodes; i++) {
            *(ckt->enh->rshunt_data.diag[i]) += gshunt;
        }
    }

    /* gtri - end - Put resistors to ground at all nodes */
#endif

    if (ckt->CKTmode & MODEDC) {
        /* consider doing nodeset & ic assignments */
        if (ckt->CKTmode & (MODEINITJCT | MODEINITFIX)) {
            /* do nodesets */
            for (node = ckt->CKTnodes; node; node = node->next) {
                if (node->nsGiven) {
                    if (ZeroNoncurRow(ckt->CKTmatrix, ckt->CKTnodes,
                                      node->number)) {
                        ckt->CKTrhs[node->number] = 1.0e10 * node->nodeset *
                                                      ckt->CKTsrcFact;
                        *(node->ptr) = 1e10;
                    } else {
                        ckt->CKTrhs[node->number] = node->nodeset *
                                                      ckt->CKTsrcFact;
                        *(node->ptr) = 1;
                    }
                    /* DAG: Original CIDER fix. If above fix doesn't work,
                     * revert to this.
                     */
                    /*
                     *  ckt->CKTrhs[node->number] += 1.0e10 * node->nodeset;
                     *  *(node->ptr) += 1.0e10;
                     */
                }
            }
        }
        if ((ckt->CKTmode & MODETRANOP) && (!(ckt->CKTmode & MODEUIC))) {
            for (node = ckt->CKTnodes; node; node = node->next) {
                if (node->icGiven) {
                    if (ZeroNoncurRow(ckt->CKTmatrix, ckt->CKTnodes,
                                      node->number)) {
                        /* Original code:
                         ckt->CKTrhs[node->number] += 1.0e10 * node->ic;
                        */
                        ckt->CKTrhs[node->number] = 1.0e10 * node->ic *
                                                      ckt->CKTsrcFact;
                        *(node->ptr) += 1.0e10;
                    } else {
                        /* Original code:
                          ckt->CKTrhs[node->number] = node->ic;
                        */
                        ckt->CKTrhs[node->number] = node->ic*ckt->CKTsrcFact; /* AlansFixes */
                        *(node->ptr) = 1;
                    }
                    /* DAG: Original CIDER fix. If above fix doesn't work,
                     * revert to this.
                     */
                    /*
                     *  ckt->CKTrhs[node->number] += 1.0e10 * node->ic;
                     *  *(node->ptr) += 1.0e10;
                     */
                }
            }
        }
    }
    /* SMPprint(ckt->CKTmatrix, stdout); if you want to debug, this is a
    good place to start ... */

#if NGSPICE_OPT_GENERAL
    if (!ckt->CKTfromStash && !ckt->CKTprobeOnlyMode)
        ckt->CKTstat->STATloadTime += SPfrontEnd->IFseconds() - startTime;
#else
    ckt->CKTstat->STATloadTime += SPfrontEnd->IFseconds()-startTime;
#endif
    return(OK);
}

#if NGSPICE_OPT_GENERAL && defined(KLU) && defined(USE_OMP)
int
CKTcanLoadRhsOnly(CKTcircuit *ckt)
{
    if (!ckt || !ckt->CKTkluMODE || !ckt->CKTmatrix || !ckt->CKTmatrix->CKTkluMODE ||
        !ckt->CKTmatrix->SMPkluMatrix ||
        ckt->CKTmatrix->SMPkluMatrix->KLUmatrixIsComplex != KLUmatrixReal ||
        ckt->CKTmatrix->SMPkluMatrix->KLUmatrixAx == NULL ||
        ckt->CKTmatrix->SMPkluMatrix->KLUmatrixNZ == 0)
        return 0;
    if (!(ckt->CKTmode & MODETRAN) ||
        (ckt->CKTmode & (MODEINITTRAN | MODEINITJCT | MODEINITFIX | MODEINITSMSIG | MODEDC)))
        return 0;
    if (ckt->CKTsenInfo != NULL)
        return 0;
#ifdef XSPICE
    if (ckt->evt && ckt->evt->counts.num_insts > 0)
        return 0;
#endif
    if (!ckt->CKTactiveDevsValid && DEVmaxnum <= 256) {
        int na = 0;
        for (int i = 0; i < DEVmaxnum; i++) {
            if (DEVices[i] && ckt->CKThead[i])
                ckt->CKTactiveDevs[na++] = (short)i;
        }
        ckt->CKTnumActiveDevs = na;
        ckt->CKTactiveDevsValid = 1;
    }
    if (!ckt->CKTactiveDevsValid)
        return 0;
    if (!ckt->CKTrhsOnlyChecked) {
        int ok = 1;
        for (int ai = 0; ai < ckt->CKTnumActiveDevs; ai++) {
            int di = ckt->CKTactiveDevs[ai];
            if (!DEVices[di]->DEVkluPrep && !DEVices[di]->DEVkluLoadPar) {
                ok = 0;
                break;
            }
        }
        ckt->CKTrhsOnlyEligible = ok;
        ckt->CKTrhsOnlyChecked = 1;
    }
    return ckt->CKTrhsOnlyEligible;
}

/*
 * True Delta-Form Residual Evaluator: accumulates exact nodal KCL/KVL residual
 *     CKTrhs[1..size] = -F(CKTrhsOld)
 * directly in O(nnz_linear + N_active_mos) WITHOUT writing KLUmatrixAx or computing
 * any BSIM4 partial derivatives. Returns 0 (OK) on success, <0 if any device
 * requested fallback to standard CKTload.
 */
int
CKTloadRhsOnly(CKTcircuit *ckt)
{
    if (!CKTcanLoadRhsOnly(ckt))
        return (-1);

    double startTime = ckt->CKTfromStash ? 0.0 : SPfrontEnd->IFseconds();
    int size = SMPmatSize(ckt->CKTmatrix);
    KLUmatrix *km = ckt->CKTmatrix->SMPkluMatrix;
    km->KLUmatrixStep0Valid = 0;
    int nz = (int)km->KLUmatrixNZ;
    int rhs_len = (int)km->KLUmatrixNrhs + 1;
    if (rhs_len < size + 1)
        rhs_len = size + 1;
    double * restrict rhs_main = ckt->CKTrhs;
    const double * restrict xold = ckt->CKTrhsOld;

    int tls_devs[16];
    int tls_count = 0;
    long long tls_work = 0;
    int state_devs[16];
    int state_count = 0;
    int has_res_base = 0;
    int has_cap_base = 0;
    unsigned char handled[256];
    int n_active = ckt->CKTnumActiveDevs;
    const short * restrict active_devs = ckt->CKTactiveDevs;

    for (int ai = 0; ai < n_active; ai++)
        handled[active_devs[ai]] = 0;

    for (int ai = 0; ai < n_active; ai++) {
        int i = active_devs[ai];
        if (DEVices[i]->DEVkluPrep) {
            int prep = DEVices[i]->DEVkluPrep(ckt->CKThead[i], ckt);
            int pmode = prep & 0x7;
            int pwork = (int)((unsigned int)prep >> 3);
            if (pmode == 0) {
                ckt->CKTstat->STATloadTime += SPfrontEnd->IFseconds() - startTime;
                return (-1);
            }
            if (pmode == 2) {
                has_res_base = 1;
                handled[i] = 1;
            } else if (pmode == 4) {
                has_cap_base = 1;
                handled[i] = 1;
            } else if (pmode == 5) {
                handled[i] = 1;
            } else if (pmode == 3 && DEVices[i]->DEVkluLoadPar && state_count < 16) {
                has_cap_base = 1;
                state_devs[state_count++] = i;
                handled[i] = 1;
            } else if (pmode == 1 && DEVices[i]->DEVkluLoadPar && tls_count < 16) {
                tls_devs[tls_count++] = i;
                tls_work += (pwork > 0) ? pwork : size;
                handled[i] = 1;
            } else {
                ckt->CKTstat->STATloadTime += SPfrontEnd->IFseconds() - startTime;
                return (-1);
            }
        }
    }

    const double * restrict res_base = has_res_base ? km->KLUmatrixAxResConst : NULL;
    const double * restrict cap_unit = has_cap_base ? km->KLUmatrixAxCapUnit : NULL;
    const double * restrict cap_rhs  = has_cap_base ? km->KLUmatrixRhsCapCache : NULL;
    const double cap_ag0 = ckt->CKTag[0];
    int want_latent = (km->KLUmatrixLatentCount > 0 &&
                       km->KLUmatrixAxLatentDC != NULL &&
                       km->KLUmatrixAxLatentCap != NULL) ? 1 : 0;
    const double * restrict lat_dc  = want_latent ? km->KLUmatrixAxLatentDC : NULL;
    const double * restrict lat_cap = want_latent ? km->KLUmatrixAxLatentCap : NULL;
    const double * restrict lat_rhs_dc  = (want_latent && km->KLUmatrixRhsLatentLen >= rhs_len) ? km->KLUmatrixRhsLatentDC : NULL;
    const double * restrict lat_rhs_cap = (want_latent && km->KLUmatrixRhsLatentLen >= rhs_len) ? km->KLUmatrixRhsLatentCap : NULL;

    ckt_sync_km_latent_epoch(km);
    if (ckt->CKTmrSubActive) {
        SMPkluSubInitLoadRhsOnly(ckt->CKTmatrix, rhs_main, xold, ckt->CKTdiagGmin,
                                 res_base, cap_unit, cap_rhs,
                                 lat_dc, lat_cap, lat_rhs_dc, lat_rhs_cap, cap_ag0);
    } else {
        const double * restrict lin_ax = NULL;
        if (cap_unit != NULL || want_latent) {
            int want_res = (res_base != NULL) ? 1 : 0;
            int want_cap = (cap_unit != NULL) ? 1 : 0;
            if (!km->KLUmatrixAxResCapBase) {
                if (posix_memalign((void **)&km->KLUmatrixAxResCapBase, 128,
                                   ((size_t)nz + 1) * sizeof(double)) != 0)
                    km->KLUmatrixAxResCapBase = NULL;
            }
            if (!km->KLUmatrixAxResCapBase) {
                ckt->CKTstat->STATloadTime += SPfrontEnd->IFseconds() - startTime;
                return (-1);
            }
            if (!km->KLUmatrixResCapValid ||
                km->KLUmatrixResCapAg0 != cap_ag0 ||
                km->KLUmatrixResCapHasRes != (want_res | (want_cap << 1)) ||
                km->KLUmatrixResCapHasLatent != want_latent)
            {
                double * restrict rcb = km->KLUmatrixAxResCapBase;
                #pragma omp parallel if(nz >= 65536)
                {
#if defined(__aarch64__) && defined(__linux__) && defined(USE_OMP)
                    ngspice_arm64_heal_thread_affinity();
#endif
                    if (want_latent) {
                        if (res_base != NULL && cap_unit != NULL) {
                            #pragma omp for schedule(guided, 4096)
                            for (int j = 0; j < nz; j++)
                                rcb[j] = (res_base[j] + lat_dc[j]) + cap_ag0 * (cap_unit[j] + lat_cap[j]);
                        } else if (res_base != NULL) {
                            #pragma omp for schedule(guided, 4096)
                            for (int j = 0; j < nz; j++)
                                rcb[j] = (res_base[j] + lat_dc[j]) + cap_ag0 * lat_cap[j];
                        } else if (cap_unit != NULL) {
                            #pragma omp for schedule(guided, 4096)
                            for (int j = 0; j < nz; j++)
                                rcb[j] = lat_dc[j] + cap_ag0 * (cap_unit[j] + lat_cap[j]);
                        } else {
                            #pragma omp for schedule(guided, 4096)
                            for (int j = 0; j < nz; j++)
                                rcb[j] = lat_dc[j] + cap_ag0 * lat_cap[j];
                        }
                    } else if (res_base != NULL) {
                        #pragma omp for schedule(guided, 4096)
                        for (int j = 0; j < nz; j++)
                            rcb[j] = res_base[j] + cap_ag0 * cap_unit[j];
                    } else {
                        #pragma omp for schedule(guided, 4096)
                        for (int j = 0; j < nz; j++)
                            rcb[j] = cap_ag0 * cap_unit[j];
                    }
                }
                rcb[nz] = 0.0;
                km->KLUmatrixResCapAg0 = cap_ag0;
                km->KLUmatrixResCapHasRes = want_res | (want_cap << 1);
                km->KLUmatrixResCapHasLatent = want_latent;
                km->KLUmatrixResCapValid = 1;
                km->KLUmatrixResCapGen++;
            }
            lin_ax = km->KLUmatrixAxResCapBase;
        } else if (res_base != NULL) {
            lin_ax = res_base;
        }

        if (lat_rhs_dc != NULL) {
            #pragma omp parallel if(rhs_len >= 65536)
            {
#if defined(__aarch64__) && defined(__linux__) && defined(USE_OMP)
                ngspice_arm64_heal_thread_affinity();
#endif
                if (cap_rhs != NULL) {
                    #pragma omp for schedule(guided, 2048)
                    for (int j = 0; j < rhs_len; j++)
                        rhs_main[j] = cap_rhs[j] + lat_rhs_dc[j] + cap_ag0 * lat_rhs_cap[j];
                } else {
                    #pragma omp for schedule(guided, 2048)
                    for (int j = 0; j < rhs_len; j++)
                        rhs_main[j] = lat_rhs_dc[j] + cap_ag0 * lat_rhs_cap[j];
                }
            }
        } else if (cap_rhs != NULL) {
            memcpy(rhs_main, cap_rhs, (size_t)rhs_len * sizeof(double));
        } else {
            memset(rhs_main, 0, (size_t)rhs_len * sizeof(double));
        }

        unsigned int n = km->KLUmatrixN;
        const unsigned int * restrict map = km->KLUmatrixNodeCollapsingNewToOld;
        if (km->KLUmatrixIdentityMap < 0) {
            int is_id = 1;
            for (unsigned int k = 0; k < n; k++) {
                if (map[k + 1] != k + 1) { is_id = 0; break; }
            }
            km->KLUmatrixIdentityMap = is_id;
        }

        double gmin = ckt->CKTdiagGmin;
        if (lin_ax != NULL) {
            const int * restrict Ap = km->KLUmatrixAp;
            const int * restrict Ai = km->KLUmatrixAi;
            if (km->KLUmatrixIdentityMap == 1 && n < 10000u) {
                for (unsigned int j = 0; j < n; j++) {
                    double xj = xold[j + 1];
                    if (xj == 0.0) continue;
                    if (gmin != 0.0)
                        rhs_main[j + 1] -= gmin * xj;
                    int p = Ap[j], pend = Ap[j + 1];
                    for (; p + 3 < pend; p += 4) {
                        rhs_main[Ai[p]     + 1] -= lin_ax[p]     * xj;
                        rhs_main[Ai[p + 1] + 1] -= lin_ax[p + 1] * xj;
                        rhs_main[Ai[p + 2] + 1] -= lin_ax[p + 2] * xj;
                        rhs_main[Ai[p + 3] + 1] -= lin_ax[p + 3] * xj;
                    }
                    for (; p < pend; p++)
                        rhs_main[Ai[p] + 1] -= lin_ax[p] * xj;
                }
            } else if (km->KLUmatrixIdentityMap == 1) {
                int cur_hasres = km->KLUmatrixResCapHasRes;
                int cur_lcnt = want_latent ? km->KLUmatrixLatentCount : 0;
                unsigned long long cur_lepoch = want_latent ? km->KLUmatrixLatentEpoch : 0ULL;

                if (km->KLUmatrixRhsIncCap < (unsigned int)rhs_len) {
                    unsigned int ncap = (unsigned int)rhs_len + 256u;
                    free(km->KLUmatrixRhsIncXprev);
                    free(km->KLUmatrixRhsIncAxprev);
                    free(km->KLUmatrixRhsIncChg);
                    km->KLUmatrixRhsIncXprev  = (double *)malloc((size_t)ncap * sizeof(double));
                    km->KLUmatrixRhsIncAxprev = (double *)malloc((size_t)ncap * sizeof(double));
                    km->KLUmatrixRhsIncChg    = (unsigned int *)malloc((size_t)ncap * sizeof(unsigned int));
                    km->KLUmatrixRhsIncCap    = (km->KLUmatrixRhsIncXprev &&
                                                 km->KLUmatrixRhsIncAxprev &&
                                                 km->KLUmatrixRhsIncChg) ? ncap : 0u;
                    km->KLUmatrixRhsIncLax    = NULL;
                }

                int can_inc = (km->KLUmatrixRhsIncCap >= (unsigned int)rhs_len &&
                               km->KLUmatrixRhsIncJobEpoch == ckt->CKTjobEpoch &&
                               km->KLUmatrixRhsIncLax == lin_ax &&
                               km->KLUmatrixRhsIncBaseGen == km->KLUmatrixResCapGen &&
                               km->KLUmatrixRhsIncResVer == km->KLUmatrixResVersion &&
                               km->KLUmatrixRhsIncCapVer == km->KLUmatrixCapVersion &&
                               km->KLUmatrixRhsIncAg0 == cap_ag0 &&
                               km->KLUmatrixRhsIncGmin == gmin &&
                               km->KLUmatrixRhsIncHasRes == cur_hasres &&
                               km->KLUmatrixRhsIncHasLatent == want_latent &&
                               km->KLUmatrixRhsIncLatEpoch == cur_lepoch &&
                               km->KLUmatrixRhsIncLatCnt == cur_lcnt &&
                               km->KLUmatrixRhsIncStreak < 16);
                unsigned int n_chg = 0;
                unsigned int chg_lim = (n * 9u) >> 4; /* 56.25% threshold */
                if (can_inc) {
                    const double * restrict xpr_c = km->KLUmatrixRhsIncXprev;
                    unsigned int * restrict chg_c = km->KLUmatrixRhsIncChg;
                    for (unsigned int j = 0; j < n; j++) {
                        if (xold[j + 1] != xpr_c[j + 1]) {
                            chg_c[n_chg++] = j;
                            if (n_chg > chg_lim) {
                                can_inc = 0;
                                break;
                            }
                        }
                    }
                }

                if (can_inc) {
                    double * restrict axp = km->KLUmatrixRhsIncAxprev;
                    double * restrict xpr = km->KLUmatrixRhsIncXprev;
                    const unsigned int * restrict chg_c = km->KLUmatrixRhsIncChg;
                    for (unsigned int ci = 0; ci < n_chg; ci++) {
                        unsigned int j = chg_c[ci];
                        double xnew = xold[j + 1];
                        double dxj  = xnew - xpr[j + 1];
                        xpr[j + 1]  = xnew;
                        if (gmin != 0.0)
                            axp[j + 1] += gmin * dxj;
                        int p = Ap[j], pend = Ap[j + 1];
                        for (; p + 3 < pend; p += 4) {
                            axp[Ai[p]     + 1] += lin_ax[p]     * dxj;
                            axp[Ai[p + 1] + 1] += lin_ax[p + 1] * dxj;
                            axp[Ai[p + 2] + 1] += lin_ax[p + 2] * dxj;
                            axp[Ai[p + 3] + 1] += lin_ax[p + 3] * dxj;
                        }
                        for (; p < pend; p++)
                            axp[Ai[p] + 1] += lin_ax[p] * dxj;
                    }
                    #pragma omp parallel if(n >= 32768)
                    {
#if defined(__aarch64__) && defined(__linux__) && defined(USE_OMP)
                        ngspice_arm64_heal_thread_affinity();
#endif
#if defined(__aarch64__)
                        #pragma omp for schedule(guided, 2048)
#else
                        #pragma omp for schedule(static)
#endif
                        for (unsigned int j = 1; j <= n; j++)
                            rhs_main[j] -= axp[j];
                    }
                    km->KLUmatrixRhsIncStreak++;
                } else if (km->KLUmatrixRhsIncCap >= (unsigned int)rhs_len) {
                    double * restrict axp = km->KLUmatrixRhsIncAxprev;
#if NGSPICE_OPT_GENERAL
                    if (n >= 32768u && omp_get_max_threads() > 1 && ckt_ensure_lin_csr(km, n, (int)nz)) {
                        const int * restrict rp = s_lin_csr.rp;
                        const int * restrict cj = s_lin_csr.cj;
                        const int * restrict cp = s_lin_csr.csc_pos;
                        double * restrict xpr = km->KLUmatrixRhsIncXprev;
                        #pragma omp parallel
                        {
#if defined(__aarch64__) && defined(__linux__) && defined(USE_OMP)
                            ngspice_arm64_heal_thread_affinity();
#endif
#if defined(__aarch64__)
                            #pragma omp for schedule(guided, 256)
#else
                            #pragma omp for schedule(static)
#endif
                            for (unsigned int r = 0; r < n; r++) {
                                double xr = xold[r + 1];
                                xpr[r + 1] = xr;
                                double sum = (gmin != 0.0) ? (gmin * xr) : 0.0;
                                int p0 = rp[r], p1 = rp[r + 1];
                                for (int p = p0; p < p1; p++) {
                                    double xc = xold[cj[p] + 1];
                                    if (xc != 0.0)
                                        sum += lin_ax[cp[p]] * xc;
                                }
                                axp[r + 1] = sum;
                                rhs_main[r + 1] -= sum;
                            }
                        }
                    } else
#endif
                    {
                        memset(axp, 0, (size_t)(n + 1u) * sizeof(double));
                        memcpy(km->KLUmatrixRhsIncXprev + 1, xold + 1, (size_t)n * sizeof(double));
                        for (unsigned int j = 0; j < n; j++) {
                            double xj = xold[j + 1];
                            if (xj == 0.0) continue;
                            if (gmin != 0.0)
                                axp[j + 1] += gmin * xj;
                            int p = Ap[j], pend = Ap[j + 1];
                            for (; p + 3 < pend; p += 4) {
                                axp[Ai[p]     + 1] += lin_ax[p]     * xj;
                                axp[Ai[p + 1] + 1] += lin_ax[p + 1] * xj;
                                axp[Ai[p + 2] + 1] += lin_ax[p + 2] * xj;
                                axp[Ai[p + 3] + 1] += lin_ax[p + 3] * xj;
                            }
                            for (; p < pend; p++)
                                axp[Ai[p] + 1] += lin_ax[p] * xj;
                        }
                        for (unsigned int j = 1; j <= n; j++)
                            rhs_main[j] -= axp[j];
                    }
                    km->KLUmatrixRhsIncJobEpoch  = ckt->CKTjobEpoch;
                    km->KLUmatrixRhsIncLax       = lin_ax;
                    km->KLUmatrixRhsIncBaseGen   = km->KLUmatrixResCapGen;
                    km->KLUmatrixRhsIncResVer    = km->KLUmatrixResVersion;
                    km->KLUmatrixRhsIncCapVer    = km->KLUmatrixCapVersion;
                    km->KLUmatrixRhsIncAg0       = cap_ag0;
                    km->KLUmatrixRhsIncGmin      = gmin;
                    km->KLUmatrixRhsIncHasRes    = cur_hasres;
                    km->KLUmatrixRhsIncHasLatent = want_latent;
                    km->KLUmatrixRhsIncLatEpoch  = cur_lepoch;
                    km->KLUmatrixRhsIncLatCnt    = cur_lcnt;
                    km->KLUmatrixRhsIncStreak    = 0;
                } else {
                    for (unsigned int j = 0; j < n; j++) {
                        double xj = xold[j + 1];
                        if (xj == 0.0) continue;
                        if (gmin != 0.0)
                            rhs_main[j + 1] -= gmin * xj;
                        int p = Ap[j], pend = Ap[j + 1];
                        for (; p + 3 < pend; p += 4) {
                            rhs_main[Ai[p]     + 1] -= lin_ax[p]     * xj;
                            rhs_main[Ai[p + 1] + 1] -= lin_ax[p + 1] * xj;
                            rhs_main[Ai[p + 2] + 1] -= lin_ax[p + 2] * xj;
                            rhs_main[Ai[p + 3] + 1] -= lin_ax[p + 3] * xj;
                        }
                        for (; p < pend; p++)
                            rhs_main[Ai[p] + 1] -= lin_ax[p] * xj;
                    }
                }
            } else {
                for (unsigned int j = 0; j < n; j++) {
                    unsigned int cidx = map[j + 1];
                    double xj = cidx ? xold[cidx] : 0.0;
                    if (xj == 0.0) continue;
                    if (gmin != 0.0)
                        rhs_main[cidx] -= gmin * xj;
                    int p = Ap[j], pend = Ap[j + 1];
                    for (; p < pend; p++) {
                        unsigned int ridx = map[Ai[p] + 1];
                        if (ridx)
                            rhs_main[ridx] -= lin_ax[p] * xj;
                    }
                }
            }
        } else if (gmin != 0.0) {
            for (unsigned int j = 0; j < n; j++) {
                unsigned int cidx = map[j + 1];
                if (cidx)
                    rhs_main[cidx] -= gmin * xold[cidx];
            }
        }
    }

    int clamped_tls = (tls_work > 0x7FFFFFFFLL) ? 0x7FFFFFFF : (int)tls_work;
    int eff_tls = 1;
    if (tls_count > 0) {
#if defined(__aarch64__) && defined(__linux__) && defined(USE_OMP)
        ngspice_arm64_ensure_big_first();
#endif
        ngspice_note_circuit_work(ckt, clamped_tls, (int)nz);
        eff_tls = ngspice_get_circuit_omp_threads(ckt, clamped_tls, 512);
#if defined(__aarch64__) && defined(__linux__) && defined(USE_OMP)
        eff_tls = ngspice_arm64_clamp_load_threads(eff_tls, size);
#endif
    }

#if NGSPICE_OPT_BSIM4_SIMD
    int direct_ro_cnt = 0;
    if (tls_count > 0 && eff_tls > 1 &&
        (long long)eff_tls * (long long)rhs_len > 2000000LL)
    {
        for (int k = 0; k < tls_count; k++) {
            if (ckt_can_direct_stamp_dev(ckt, tls_devs[k]))
                direct_ro_cnt++;
        }
    }
    if (direct_ro_cnt > 0)
    {
        static int s_ro_diag = 0;
        if (!s_ro_diag && getenv("NGSPICE_MT_DIAG")) {
            fprintf(stderr, "[MT-DIRECT RhsOnly] active! eff_tls=%d rhs=%d tls_count=%d direct_b4=%d\n",
                    eff_tls, rhs_len, tls_count, direct_ro_cnt);
            s_ro_diag = 1;
        }
        int par_error = 0;
        #pragma omp parallel num_threads(eff_tls) reduction(|:par_error)
        {
#if defined(__aarch64__) && defined(__linux__) && defined(USE_OMP)
            ngspice_arm64_heal_thread_affinity();
#endif
            for (int k = 0; k < tls_count; k++) {
                int di = tls_devs[k];
                if (ckt_can_direct_stamp_dev(ckt, di)) {
                    int e = DEVices[di]->DEVkluLoadPar(ckt->CKThead[di], ckt, NULL, rhs_main);
                    if (e) par_error |= e;
                }
            }
            for (int k = 0; k < state_count; k++) {
                int sdi = state_devs[k];
                int se = DEVices[sdi]->DEVkluLoadPar(ckt->CKThead[sdi], ckt, NULL, NULL);
                if (se) par_error |= se;
            }
        }
        for (int k = 0; k < tls_count; k++) {
            int di = tls_devs[k];
            if (!ckt_can_direct_stamp_dev(ckt, di)) {
                int e = DEVices[di]->DEVkluLoadPar(ckt->CKThead[di], ckt, NULL, rhs_main);
                if (e) par_error |= e;
            }
        }
        if (ckt->CKTnoncon)
            ckt->CKTtroubleNode = 0;
        if (par_error) {
            ckt->CKTstat->STATloadTime += SPfrontEnd->IFseconds() - startTime;
            return par_error;
        }
    } else
#endif
    if (tls_count > 0 && eff_tls > 1 && SMPkluEnsureTls(km, eff_tls, rhs_len)) {
        double * restrict rhs_tls_base = km->KLUmatrixRhsTls;
        size_t rhs_stride = km->KLUmatrixRhsTlsStride;
        size_t rhs_zero_bytes = (size_t)rhs_len * sizeof(double);
        int par_error = 0;
        #pragma omp parallel num_threads(eff_tls) reduction(|:par_error)
        {
#if defined(__aarch64__) && defined(__linux__) && defined(USE_OMP)
            ngspice_arm64_heal_thread_affinity();
#endif
            int tid = omp_get_thread_num();
            double * restrict my_rhs = rhs_tls_base + (size_t)tid * rhs_stride;
            memset(my_rhs, 0, rhs_zero_bytes);
            for (int k = 0; k < tls_count; k++) {
                int di = tls_devs[k];
                int e = DEVices[di]->DEVkluLoadPar(ckt->CKThead[di], ckt, NULL, my_rhs);
                if (e) par_error |= e;
            }
            for (int k = 0; k < state_count; k++) {
                int di = state_devs[k];
                int e = DEVices[di]->DEVkluLoadPar(ckt->CKThead[di], ckt, NULL, my_rhs);
                if (e) par_error |= e;
            }
            #pragma omp barrier
#if defined(__aarch64__)
            #pragma omp for schedule(guided, 16)
#else
            #pragma omp for schedule(static)
#endif
            for (int jb = 0; jb < rhs_len; jb += 256) {
                int jend = jb + 256;
                if (jend > rhs_len) jend = rhs_len;
                for (int t = 0; t < eff_tls; t++) {
                    const double * restrict src = rhs_tls_base + (size_t)t * rhs_stride;
                    for (int j = jb; j < jend; j++)
                        rhs_main[j] += src[j];
                }
            }
        }
        if (ckt->CKTnoncon)
            ckt->CKTtroubleNode = 0;
        if (par_error) {
            ckt->CKTstat->STATloadTime += SPfrontEnd->IFseconds() - startTime;
            return par_error;
        }
    } else {
        for (int k = 0; k < tls_count; k++) {
            int di = tls_devs[k];
            int error = DEVices[di]->DEVkluLoadPar(ckt->CKThead[di], ckt, NULL, rhs_main);
            if (ckt->CKTnoncon)
                ckt->CKTtroubleNode = 0;
            if (error) {
                ckt->CKTstat->STATloadTime += SPfrontEnd->IFseconds() - startTime;
                return error;
            }
        }
        for (int k = 0; k < state_count; k++) {
            int di = state_devs[k];
            int error = DEVices[di]->DEVkluLoadPar(ckt->CKThead[di], ckt, NULL, rhs_main);
            if (ckt->CKTnoncon)
                ckt->CKTtroubleNode = 0;
            if (error) {
                ckt->CKTstat->STATloadTime += SPfrontEnd->IFseconds() - startTime;
                return error;
            }
        }
    }

    for (int ai = 0; ai < n_active; ai++) {
        int i = active_devs[ai];
        if (handled[i]) continue;
        if (!DEVices[i]->DEVkluLoadPar) {
            ckt->CKTstat->STATloadTime += SPfrontEnd->IFseconds() - startTime;
            return (-1);
        }
        int error = DEVices[i]->DEVkluLoadPar(ckt->CKThead[i], ckt, NULL, rhs_main);
        if (ckt->CKTnoncon)
            ckt->CKTtroubleNode = 0;
        if (error) {
            ckt->CKTstat->STATloadTime += SPfrontEnd->IFseconds() - startTime;
            return error;
        }
    }

    rhs_main[0] = 0.0;
#ifdef XSPICE
    if (ckt->enh && ckt->enh->rshunt_data.enabled) {
        double gsh = ckt->enh->rshunt_data.gshunt;
        if (gsh != 0.0) {
            if (!ckt->CKTnodeIsVolt || ckt->CKTnodeIsVoltSize != size) {
                FREE(ckt->CKTnodeIsVolt);
                ckt->CKTnodeIsVolt = TMALLOC(unsigned char, size + 1);
                ckt->CKTnodeIsVoltSize = size;
                ckt->CKTnodeIsVolt[0] = 0;
                CKTnode *nd = ckt->CKTnodes;
                for (int k = 1; k <= size && nd && nd->next; k++) {
                    nd = nd->next;
                    ckt->CKTnodeIsVolt[k] = (nd->type == SP_VOLTAGE) ? 1 : 0;
                }
            }
            const unsigned char * restrict isVolt = ckt->CKTnodeIsVolt;
            for (int k = 1; k <= size; k++) {
                if (isVolt[k])
                    rhs_main[k] -= gsh * xold[k];
            }
        }
    }
#endif
    if (!ckt->CKTfromStash)
        ckt->CKTstat->STATloadTime += SPfrontEnd->IFseconds() - startTime;
    return OK;
}
#elif NGSPICE_OPT_GENERAL
int CKTcanLoadRhsOnly(CKTcircuit *ckt) { NG_IGNORE(ckt); return 0; }
int CKTloadRhsOnly(CKTcircuit *ckt) { NG_IGNORE(ckt); return (-1); }
#endif

static int
ZeroNoncurRow(SMPmatrix *matrix, CKTnode *nodes, int rownum)
{
    CKTnode     *n;
    double      *x;
    int         currents;

    currents = 0;
    for (n = nodes; n; n = n->next) {
        x = (double *) SMPfindElt(matrix, rownum, n->number, 0);
        if (x) {
            if (n->type == SP_CURRENT)
                currents = 1;
            else
                *x = 0.0;
        }
    }

    return currents;
}
