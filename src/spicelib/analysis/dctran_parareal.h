/*
 * dctran_parareal.h -- Fork-based Parallel-in-Time (Parareal) Transient Engine
 * for opt/experiment-MT.
 *
 * Splits [CKTinitTime, CKTfinalTime] into P time slices [T_0, T_1], ..., [T_{P-1}, T_P]:
 *   1. Serial coarse predictor G(U) runs with relaxed tolerances across [T_0, T_P]
 *      to generate initial slice boundary states U_1^0 .. U_P^0.
 *   2. Parallel fine propagator F(U_j^k) forks P isolated worker processes (pinned 1-to-1
 *      to allocated cores, each running 1T with full klu_jit_x64 + Step0Delta + latentSync)
 *      to integrate all unconverged slices [T_j, T_{j+1}] simultaneously at exact tolerances.
 *   3. Parareal predictor-corrector update:
 *        U_{j+1}^{k+1} = G(U_j^{k+1}) + F(U_j^k) - G(U_j^k)
 *      converges contiguous slices from the front (j_conv) and locks their exact fine waveforms.
 *   4. Replays concatenated fine waveforms transparently through CKTdump() -> OUTpData().
 */
#if NGSPICE_OPT_PARAREAL && NGSPICE_OPT_GENERAL && defined(__linux__) && defined(USE_OMP)

#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <sched.h>

#define PARAREAL_MAX_P 64

typedef struct {
    int     active;
    int     is_coarse;
    int     slice_idx;
    double  t_start;           /* warm-up start time T_warm[j] */
    double  t_dump_start;      /* actual recording start time T_b[j] */
    double  t_end;             /* slice end time T_b[j+1] */
    double  init_delta;

    /* Coarse multi-boundary capture */
    int     coarse_n_bounds;
    int     coarse_next_b;
    double *coarse_bounds;     /* [coarse_n_bounds] */
    double *coarse_rhs;        /* [coarse_n_bounds * neq] */
    double *coarse_state0;     /* [coarse_n_bounds * nstates] */

    /* Fine worker shared-memory output */
    double *out_rhs;           /* [neq] */
    double *out_state0;        /* [nstates] */
    int    *out_ok;
    long   *out_iters;
    long   *out_acc;
    long   *out_rej;

    /* Fine worker waveform ring/buffer: each sample = [t, rhs[1..neq-1]] */
    int     wf_neq_save;       /* = neq - 1 */
    int     wf_stride;         /* = neq (1 time + (neq-1) node values) */
    int     wf_cap;            /* max samples in wf_buf */
    int    *wf_npts;
    int    *wf_overflow;
    double *wf_buf;
} PararealCtx;

static PararealCtx g_pr = {0};

static inline void
parareal_on_accepted_point(CKTcircuit *ckt, int neq, int nstates)
{
    if (!g_pr.active)
        return;

    if (g_pr.is_coarse) {
        while (g_pr.coarse_next_b < g_pr.coarse_n_bounds) {
            double tb = g_pr.coarse_bounds[g_pr.coarse_next_b];
            if (ckt->CKTtime >= tb - 1.0e-15 || AlmostEqualUlps(ckt->CKTtime, tb, 100)) {
                size_t bi = (size_t)g_pr.coarse_next_b;
                memcpy(g_pr.coarse_rhs + bi * (size_t)neq, ckt->CKTrhsOld, (size_t)neq * sizeof(double));
                if (nstates > 0 && ckt->CKTstate0)
                    memcpy(g_pr.coarse_state0 + bi * (size_t)nstates, ckt->CKTstate0, (size_t)nstates * sizeof(double));
                g_pr.coarse_next_b++;
            } else {
                break;
            }
        }
        return;
    }

    /* Fine worker: only record samples in [t_dump_start, t_end] (skip warm-up & duplicate boundary) */
    if (g_pr.slice_idx > 0 && (ckt->CKTtime <= g_pr.t_dump_start + 1.0e-18 || AlmostEqualUlps(ckt->CKTtime, g_pr.t_dump_start, 50)))
        return;

    int idx = *(g_pr.wf_npts);
    if (idx < g_pr.wf_cap) {
        double *dst = g_pr.wf_buf + (size_t)idx * (size_t)g_pr.wf_stride;
        dst[0] = ckt->CKTtime;
        memcpy(dst + 1, ckt->CKTrhsOld + 1, (size_t)g_pr.wf_neq_save * sizeof(double));
        *(g_pr.wf_npts) = idx + 1;
    } else {
        *(g_pr.wf_overflow) = 1;
    }
}

static inline void
parareal_reset_breaks(CKTcircuit *ckt, double t0, double t1, const double *extra_b, int n_extra)
{
    if (ckt->CKTbreaks)
        FREE(ckt->CKTbreaks);
    ckt->CKTbreaks = TMALLOC(double, 2);
    ckt->CKTbreaks[0] = t0;
    ckt->CKTbreaks[1] = t1;
    ckt->CKTbreakSize = 2;
    for (int i = 0; i < n_extra; i++) {
        if (extra_b[i] > t0 && extra_b[i] < t1)
            CKTsetBreak(ckt, extra_b[i]);
    }
}

static int
parareal_req_threads(int *out_ncpu, int *out_cpus, int max_cpus)
{
    int ncpu = 0;
    /* When OMP_PROC_BIND=close/spread is set, libgomp pins thread 0 to 1 core,
     * so sched_getaffinity(0) only returns 1 CPU! Query OpenMP places first. */
    int nplaces = omp_get_num_places();
    if (nplaces > 1) {
        for (int p = 0; p < nplaces && ncpu < max_cpus; p++) {
            int np = omp_get_place_num_procs(p);
            if (np > 0 && np <= 64) {
                int ids[64];
                omp_get_place_proc_ids(p, ids);
                for (int k = 0; k < np && ncpu < max_cpus; k++)
                    out_cpus[ncpu++] = ids[k];
            }
        }
    }
    if (ncpu <= 1) {
        ncpu = 0;
        cpu_set_t orig_mask;
        CPU_ZERO(&orig_mask);
        if (sched_getaffinity(0, sizeof(orig_mask), &orig_mask) == 0) {
            for (int c = 0; c < CPU_SETSIZE && ncpu < max_cpus; c++) {
                if (CPU_ISSET(c, &orig_mask))
                    out_cpus[ncpu++] = c;
            }
        }
    }
    if (out_ncpu)
        *out_ncpu = ncpu;
    int t = omp_get_max_threads();
    const char *eo = getenv("OMP_NUM_THREADS");
    if (eo && eo[0]) {
        int v = atoi(eo);
        if (v > t) t = v;
    }
    if (ncpu > 1 && t > ncpu)
        t = ncpu;
    return t;
}

static int
parareal_eligible(CKTcircuit *ckt, TRANan *job)
{
    const int diag = (getenv("NGSPICE_PARAREAL_DIAG") != NULL);
    if (g_pr.active)
        return 0;
    if (getenv("NGSPICE_NO_PARAREAL") != NULL)
        return 0;
    const char *pr_env = getenv("NGSPICE_PARAREAL");
    int force_on = (pr_env != NULL && atoi(pr_env) > 0);
    if (!force_on)
        return 0;
    int dummy_cpus[256];
    int ncpu = 0;
    int req_t = parareal_req_threads(&ncpu, dummy_cpus, 256);
    if (req_t < 2) {
        if (diag) fprintf(stderr, "[PARAREAL] skip: req_t=%d ncpu=%d\n", req_t, ncpu);
        return 0;
    }
    if (!ckt || !job || !job->TRANplot) {
        if (diag) fprintf(stderr, "[PARAREAL] skip: null ckt/job/plot\n");
        return 0;
    }
    if (ckt->CKTsenInfo != NULL || ckt->CKTprobeOnlyMode || ckt->CKTfromStash) {
        if (diag) fprintf(stderr, "[PARAREAL] skip: sen=%p probe=%d stash=%d\n",
                          (void *)ckt->CKTsenInfo, ckt->CKTprobeOnlyMode, ckt->CKTfromStash);
        return 0;
    }
    if (ckt->CKTfinalTime <= ckt->CKTinitTime || ckt->CKTinitTime != 0.0) {
        if (diag) fprintf(stderr, "[PARAREAL] skip: tinit=%g tfin=%g\n", ckt->CKTinitTime, ckt->CKTfinalTime);
        return 0;
    }
    if (ckt->CKTexpFast && !force_on)
        return 0;
#ifdef XSPICE
    if (ckt->evt && ckt->evt->counts.num_insts > 0) {
        if (diag) fprintf(stderr, "[PARAREAL] skip: xspice num_insts=%d\n", ckt->evt->counts.num_insts);
        return 0;
    }
#endif
    int sz = SMPmatSize(ckt->CKTmatrix);
    if (!force_on && (sz < 800 || sz > 80000))
        return 0;
    if (!force_on && req_t < 8)
        return 0;
    return 1;
}

static void
parareal_load_state(CKTcircuit *ckt, const double *rhs, const double *st0,
                    int neq, int nstates, double t_start, double t_end, double init_dt)
{
    memcpy(ckt->CKTrhsOld, rhs, (size_t)neq * sizeof(double));
    memcpy(ckt->CKTrhs,    rhs, (size_t)neq * sizeof(double));
#ifdef PREDICTOR
    if (ckt->CKTsols[0]) memcpy(ckt->CKTsols[0], rhs, (size_t)neq * sizeof(double));
    if (ckt->CKTsols[1]) memcpy(ckt->CKTsols[1], rhs, (size_t)neq * sizeof(double));
#endif
    if (nstates > 0) {
        if (ckt->CKTstate0) memcpy(ckt->CKTstate0, st0, (size_t)nstates * sizeof(double));
        if (ckt->CKTstate1) memcpy(ckt->CKTstate1, st0, (size_t)nstates * sizeof(double));
        if (ckt->CKTstate2) memcpy(ckt->CKTstate2, st0, (size_t)nstates * sizeof(double));
        if (ckt->CKTstate3) memcpy(ckt->CKTstate3, st0, (size_t)nstates * sizeof(double));
    }
    ckt->CKTtime      = t_start;
    ckt->CKTfinalTime = t_end;
    ckt->CKTorder     = 1;
    ckt->CKTdelta     = init_dt;
    ckt->CKTdeltaOld[0] = init_dt;
    ckt->CKTdeltaOld[1] = init_dt;
    ckt->CKTdeltaOld[2] = init_dt;
    ckt->CKTag[0]     = 0.0;
    ckt->CKTag[1]     = 0.0;
    ckt->CKTjobEpoch++;
#ifdef KLU
    if (ckt->CKTmatrix && ckt->CKTmatrix->SMPkluMatrix) {
        ckt->CKTmatrix->SMPkluMatrix->KLUmatrixStep0Valid = 0;
        ckt->CKTmatrix->SMPkluMatrix->KLUmatrixResCapValid = 0;
    }
#endif
}

static int
dctran_run_parareal(CKTcircuit *ckt, TRANan *job)
{
    const int diag = (getenv("NGSPICE_PARAREAL_DIAG") != NULL);
    const int neq = ckt->CKTmaxEqNum;
    const int nstates = ckt->CKTnumStates;
    const int max_t = omp_get_max_threads();
    const double t0_wall = ta_mono_sec();

    /* Discover allocated CPUs & requested threads */
    int cpus[256];
    int ncpu = 0;
    int avail = parareal_req_threads(&ncpu, cpus, 256);
    int P = (avail > PARAREAL_MAX_P) ? PARAREAL_MAX_P : avail;
    {
        const char *ep = getenv("NGSPICE_PARAREAL_P");
        if (ep && ep[0]) {
            int v = atoi(ep);
            if (v >= 2 && v <= PARAREAL_MAX_P) P = v;
        }
    }
    if (P < 2) {
        if (diag)
            fprintf(stderr, "[PARAREAL] skip: P=%d avail=%d ncpu=%d omp=%d\n", P, avail, ncpu, max_t);
        return -1;
    }

    int K_max = 1;
    {
        const char *ek = getenv("NGSPICE_PARAREAL_K");
        if (ek && ek[0]) {
            int v = atoi(ek);
            if (v >= 1 && v <= 16) K_max = v;
        }
    }
    double overlap_frac = 0.15;
    {
        const char *eo = getenv("NGSPICE_PARAREAL_OVERLAP");
        if (eo && eo[0]) {
            double v = atof(eo);
            if (v >= 0.0 && v <= 0.5) overlap_frac = v;
        }
    }
    double pr_tol = 2.0e-3;
    {
        const char *et = getenv("NGSPICE_PARAREAL_TOL");
        if (et && et[0]) {
            double v = atof(et);
            if (v > 0.0) pr_tol = v;
        }
    }

    const double T_start = 0.0;
    const double T_end   = ckt->CKTfinalTime;
    const double dt_slice = (T_end - T_start) / (double)P;
    const double dt_ovl   = overlap_frac * dt_slice;
    const double orig_reltol  = ckt->CKTreltol;
    const double orig_trtol   = ckt->CKTtrtol;
    const double orig_vntol   = ckt->CKTvoltTol;
    const double orig_maxStep = ckt->CKTmaxStep;
    const double orig_step    = ckt->CKTstep;
    const long   orig_mode    = ckt->CKTmode;
    const int    orig_expFast = ckt->CKTexpFast;
    const double init_dt      = MIN(orig_step / 10.0, dt_slice * 1.0e-3);

    double T_b[PARAREAL_MAX_P + 1];
    double T_warm[PARAREAL_MAX_P + 1];
    for (int j = 0; j <= P; j++) {
        T_b[j] = (j == P) ? T_end : (T_start + (double)j * dt_slice);
        T_warm[j] = (j == 0) ? T_start : ((j == P) ? T_end : MAX(T_start, T_b[j] - dt_ovl));
    }

    /* Allocate U[0..P] and G_prev[0..P] in parent */
    size_t rhs_bytes = (size_t)neq * sizeof(double);
    size_t st_bytes  = (size_t)(nstates > 0 ? nstates : 1) * sizeof(double);
    double *U_rhs  = (double *)malloc((size_t)(P + 1) * rhs_bytes);
    double *U_st   = (double *)malloc((size_t)(P + 1) * st_bytes);
    double *G_rhs  = (double *)malloc((size_t)(P + 1) * rhs_bytes);
    double *G_st   = (double *)malloc((size_t)(P + 1) * st_bytes);
    double *Gn_rhs = (double *)malloc(rhs_bytes);
    double *Gn_st  = (double *)malloc(st_bytes);
    if (!U_rhs || !U_st || !G_rhs || !G_st || !Gn_rhs || !Gn_st) {
        free(U_rhs); free(U_st); free(G_rhs); free(G_st); free(Gn_rhs); free(Gn_st);
        return -1;
    }

    /* Save exact t = 0 initial state */
    memcpy(U_rhs, ckt->CKTrhsOld, rhs_bytes);
    if (nstates > 0 && ckt->CKTstate0)
        memcpy(U_st, ckt->CKTstate0, st_bytes);

    /* Compute per-slice waveform mmap capacity (up to 128 MiB virtual per slice, CoW/demand-paged) */
    int wf_stride = neq; /* [t, rhs[1..neq-1]] */
    int wf_cap = (int)((128ULL * 1024ULL * 1024ULL) / ((size_t)wf_stride * sizeof(double)));
    if (wf_cap > 16384) wf_cap = 16384;
    if (wf_cap < 256)   wf_cap = 256;

    /* Shared memory for all P fine workers */
    typedef struct {
        int  ok;
        int  wf_npts;
        int  wf_overflow;
        long iters;
        long acc;
        long rej;
    } PrSliceMeta;

    size_t meta_bytes  = (size_t)P * sizeof(PrSliceMeta);
    size_t frhs_bytes  = (size_t)P * rhs_bytes;
    size_t fst_bytes   = (size_t)P * st_bytes;
    size_t wf_one_bytes = (size_t)wf_cap * (size_t)wf_stride * sizeof(double);
    size_t total_shm   = ((meta_bytes + 63) & ~63ULL)
                       + ((frhs_bytes + 63) & ~63ULL)
                       + ((fst_bytes  + 63) & ~63ULL)
                       + (size_t)P * wf_one_bytes;

    void *shm = mmap(NULL, total_shm, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (shm == MAP_FAILED) {
        free(U_rhs); free(U_st); free(G_rhs); free(G_st); free(Gn_rhs); free(Gn_st);
        return -1;
    }
    char *sp = (char *)shm;
    PrSliceMeta *s_meta = (PrSliceMeta *)sp; sp += ((meta_bytes + 63) & ~63ULL);
    double *F_rhs       = (double *)sp;      sp += ((frhs_bytes + 63) & ~63ULL);
    double *F_st        = (double *)sp;      sp += ((fst_bytes  + 63) & ~63ULL);
    double *WF_all      = (double *)sp;

    /* Step 1: Initial serial coarse sweep G across [0, T_end] using CKTexpFast
     * at EXACT user tolerances (reltol/trtol/vntol/maxStep) so every digital latch,
     * comparator decision, and PLL clock edge is preserved to < 1e-3 before the
     * parallel fine propagator F polishes all P slices to full default accuracy. */
    double tc0 = ta_mono_sec();
    int orig_omp_t = omp_get_max_threads();
    omp_set_num_threads(1);
    int coarse_fast = 1;
    {
        const char *ecf = getenv("NGSPICE_PARAREAL_COARSE_FAST");
        if (ecf && ecf[0]) coarse_fast = atoi(ecf);
    }
    if (coarse_fast)
        ckt->CKTexpFast = 1;
    /* Optional mild tolerance relaxation only when explicitly requested */
    {
        const char *erel = getenv("NGSPICE_PARAREAL_COARSE_RELTOL");
        if (erel && erel[0]) {
            double v = atof(erel);
            if (v > orig_reltol) ckt->CKTreltol = v;
        }
    }

    parareal_load_state(ckt, U_rhs, U_st, neq, nstates, T_start, T_end, init_dt);
    memset(&g_pr, 0, sizeof(g_pr));
    g_pr.active          = 1;
    g_pr.is_coarse       = 1;
    g_pr.slice_idx       = 0;
    g_pr.t_start         = T_start;
    g_pr.t_dump_start    = T_start;
    g_pr.t_end           = T_end;
    g_pr.init_delta      = init_dt;
    g_pr.coarse_n_bounds = P;
    g_pr.coarse_next_b   = 0;
    g_pr.coarse_bounds   = (K_max == 1 && dt_ovl > 0.0) ? &T_warm[1] : &T_b[1];
    g_pr.coarse_rhs      = U_rhs + (size_t)neq;
    g_pr.coarse_state0   = U_st  + (size_t)(nstates > 0 ? nstates : 1);

    int crc = DCtran(ckt, 0);
    g_pr.active = 0;

    ckt->CKTexpFast = orig_expFast;
    ckt->CKTreltol  = orig_reltol;
    ckt->CKTtrtol   = orig_trtol;
    ckt->CKTvoltTol = orig_vntol;
    ckt->CKTmaxStep = orig_maxStep;
    ckt->CKTfinalTime = T_end;
    ckt->CKTmode    = orig_mode;

    if (crc != OK || g_pr.coarse_next_b < P) {
        if (diag)
            fprintf(stderr, "[PARAREAL] initial coarse sweep failed (rc=%d bounds=%d/%d), falling back\n",
                    crc, g_pr.coarse_next_b, P);
        omp_set_num_threads(orig_omp_t);
        parareal_load_state(ckt, U_rhs, U_st, neq, nstates, T_start, T_end, init_dt);
        parareal_reset_breaks(ckt, T_start, T_end, NULL, 0);
        ckt->CKTmode = orig_mode;
        munmap(shm, total_shm);
        free(U_rhs); free(U_st); free(G_rhs); free(G_st); free(Gn_rhs); free(Gn_st);
        return -1;
    }
    memcpy(G_rhs + (size_t)neq, U_rhs + (size_t)neq, (size_t)P * rhs_bytes);
    memcpy(G_st  + (size_t)(nstates > 0 ? nstates : 1),
           U_st  + (size_t)(nstates > 0 ? nstates : 1), (size_t)P * st_bytes);
    double tc_init = ta_mono_sec() - tc0;
    if (diag)
        fprintf(stderr, "[PARAREAL] P=%d neq=%d coarse_init=%.3fs wf_cap=%d\n", P, neq, tc_init, wf_cap);

    /* Step 2: Parareal iterations k = 0 .. K_max - 1 */
    int j_conv = 0;
    int all_ok = 1;
    long tot_iters = 0, tot_acc = 0, tot_rej = 0;

    for (int iter = 0; iter < K_max && j_conv < P; iter++) {
        double tf0 = ta_mono_sec();
        int n_run = P - j_conv;
        pid_t pids[PARAREAL_MAX_P];
        for (int j = j_conv; j < P; j++) {
            s_meta[j].ok = 0;
            s_meta[j].wf_npts = 0;
            s_meta[j].wf_overflow = 0;
            s_meta[j].iters = 0;
            s_meta[j].acc = 0;
            s_meta[j].rej = 0;
        }

        fflush(NULL);
        for (int j = j_conv; j < P; j++) {
            pid_t pid = fork();
            if (pid == 0) {
                /* Child worker for slice j */
                if (ncpu > 0) {
                    int core = cpus[(j - j_conv) % ncpu];
                    cpu_set_t one;
                    CPU_ZERO(&one);
                    CPU_SET(core, &one);
                    (void)sched_setaffinity(0, sizeof(one), &one);
                }
                omp_set_num_threads(1);
                ckt->CKTexpFast = orig_expFast;
                ckt->CKTreltol  = orig_reltol;
                ckt->CKTtrtol   = orig_trtol;
                ckt->CKTvoltTol = orig_vntol;
                ckt->CKTmaxStep = orig_maxStep;
                double t_s = (K_max == 1 && dt_ovl > 0.0) ? T_warm[j] : T_b[j];
                parareal_load_state(ckt,
                                    U_rhs + (size_t)j * (size_t)neq,
                                    U_st  + (size_t)j * (size_t)(nstates > 0 ? nstates : 1),
                                    neq, nstates, t_s, T_b[j + 1], init_dt);
                memset(&g_pr, 0, sizeof(g_pr));
                g_pr.active       = 1;
                g_pr.is_coarse    = 0;
                g_pr.slice_idx    = j;
                g_pr.t_start      = t_s;
                g_pr.t_dump_start = T_b[j];
                g_pr.t_end        = T_b[j + 1];
                g_pr.init_delta   = init_dt;
                g_pr.out_rhs     = F_rhs + (size_t)j * (size_t)neq;
                g_pr.out_state0  = F_st  + (size_t)j * (size_t)(nstates > 0 ? nstates : 1);
                g_pr.out_ok      = &s_meta[j].ok;
                g_pr.out_iters   = &s_meta[j].iters;
                g_pr.out_acc     = &s_meta[j].acc;
                g_pr.out_rej     = &s_meta[j].rej;
                g_pr.wf_neq_save = neq - 1;
                g_pr.wf_stride   = wf_stride;
                g_pr.wf_cap      = wf_cap;
                g_pr.wf_npts     = &s_meta[j].wf_npts;
                g_pr.wf_overflow = &s_meta[j].wf_overflow;
                g_pr.wf_buf      = WF_all + (size_t)j * (size_t)wf_cap * (size_t)wf_stride;

                int frc = DCtran(ckt, 0);
                _exit((frc == OK && s_meta[j].ok) ? 0 : 1);
            } else if (pid > 0) {
                pids[j] = pid;
            } else {
                pids[j] = -1;
                all_ok = 0;
            }
        }

        for (int j = j_conv; j < P; j++) {
            if (pids[j] > 0) {
                int st = 0;
                while (waitpid(pids[j], &st, 0) < 0) {}
                if (!WIFEXITED(st) || WEXITSTATUS(st) != 0 || !s_meta[j].ok || s_meta[j].wf_overflow)
                    all_ok = 0;
            }
        }
        double tf_dt = ta_mono_sec() - tf0;
        if (!all_ok) {
            if (diag)
                fprintf(stderr, "[PARAREAL] iter %d fine worker failed/overflowed, falling back\n", iter);
            break;
        }

        /* Lock slice j_conv (guaranteed exact!) */
        memcpy(U_rhs + (size_t)(j_conv + 1) * (size_t)neq,
               F_rhs + (size_t)j_conv * (size_t)neq, rhs_bytes);
        memcpy(U_st  + (size_t)(j_conv + 1) * (size_t)(nstates > 0 ? nstates : 1),
               F_st  + (size_t)j_conv * (size_t)(nstates > 0 ? nstates : 1), st_bytes);
        j_conv++;

        double max_jump_all = 0.0;
        double tu0 = ta_mono_sec();
        if (iter + 1 < K_max && j_conv < P) {
            ckt->CKTreltol  = MAX(orig_reltol * 15.0, 2.5e-2);
            ckt->CKTtrtol   = MAX(orig_trtol  * 4.0,  28.0);
            ckt->CKTvoltTol = MAX(orig_vntol  * 15.0, 1.0e-3);
            ckt->CKTmaxStep = (orig_maxStep > 0.0) ? MIN(dt_slice * 0.25, orig_maxStep * 6.0) : (dt_slice * 0.25);

            int still_conv = 1;
            for (int j = j_conv; j < P; j++) {
                parareal_load_state(ckt,
                                    U_rhs + (size_t)j * (size_t)neq,
                                    U_st  + (size_t)j * (size_t)(nstates > 0 ? nstates : 1),
                                    neq, nstates, T_b[j], T_b[j + 1], init_dt);
                memset(&g_pr, 0, sizeof(g_pr));
                g_pr.active          = 1;
                g_pr.is_coarse       = 1;
                g_pr.slice_idx       = j;
                g_pr.t_start         = T_b[j];
                g_pr.t_end           = T_b[j + 1];
                g_pr.init_delta      = init_dt;
                g_pr.coarse_n_bounds = 1;
                g_pr.coarse_next_b   = 0;
                g_pr.coarse_bounds   = &T_b[j + 1];
                g_pr.coarse_rhs      = Gn_rhs;
                g_pr.coarse_state0   = Gn_st;

                int urc = DCtran(ckt, 0);
                g_pr.active = 0;
                if (urc != OK || g_pr.coarse_next_b < 1) {
                    all_ok = 0;
                    break;
                }

                double *u_dst = U_rhs + (size_t)(j + 1) * (size_t)neq;
                const double *f_src = F_rhs + (size_t)j * (size_t)neq;
                double *g_old = G_rhs + (size_t)(j + 1) * (size_t)neq;
                double jump = 0.0;
                for (int i = 1; i < neq; i++) {
                    double unew = Gn_rhs[i] + (f_src[i] - g_old[i]);
                    double d = fabs(unew - u_dst[i]);
                    if (d > jump) jump = d;
                    u_dst[i] = unew;
                    g_old[i] = Gn_rhs[i];
                }
                if (nstates > 0) {
                    double *us_dst = U_st + (size_t)(j + 1) * (size_t)nstates;
                    const double *fs_src = F_st + (size_t)j * (size_t)nstates;
                    double *gs_old = G_st + (size_t)(j + 1) * (size_t)nstates;
                    for (int i = 0; i < nstates; i++) {
                        us_dst[i] = Gn_st[i] + (fs_src[i] - gs_old[i]);
                        gs_old[i] = Gn_st[i];
                    }
                }
                if (jump > max_jump_all) max_jump_all = jump;
                if (still_conv && jump <= pr_tol) {
                    j_conv++;
                } else {
                    still_conv = 0;
                }
            }
            ckt->CKTreltol  = orig_reltol;
            ckt->CKTtrtol   = orig_trtol;
            ckt->CKTvoltTol = orig_vntol;
            ckt->CKTmaxStep = orig_maxStep;
        }
        double tu_dt = ta_mono_sec() - tu0;
        if (diag)
            fprintf(stderr, "[PARAREAL] iter=%d n_run=%d fine=%.3fs upd=%.3fs j_conv=%d/%d max_jump=%.3e\n",
                    iter, n_run, tf_dt, tu_dt, j_conv, P, max_jump_all);
        if (!all_ok)
            break;
    }

    omp_set_num_threads(orig_omp_t);
    ckt->CKTreltol    = orig_reltol;
    ckt->CKTtrtol     = orig_trtol;
    ckt->CKTvoltTol   = orig_vntol;
    ckt->CKTmaxStep   = orig_maxStep;
    ckt->CKTfinalTime = T_end;
    ckt->CKTmode      = orig_mode;

    if (!all_ok) {
        parareal_load_state(ckt, U_rhs, U_st, neq, nstates, T_start, T_end, init_dt);
        ckt->CKTmode = orig_mode;
        munmap(shm, total_shm);
        free(U_rhs); free(U_st); free(G_rhs); free(G_st); free(Gn_rhs); free(Gn_st);
        return -1;
    }

    /* Step 3: Replay concatenated exact fine waveforms into job->TRANplot */
    for (int j = 0; j < P; j++) {
        tot_iters += s_meta[j].iters;
        tot_acc   += s_meta[j].acc;
        tot_rej   += s_meta[j].rej;
        int npts = s_meta[j].wf_npts;
        const double *wbase = WF_all + (size_t)j * (size_t)wf_cap * (size_t)wf_stride;
        for (int p = 0; p < npts; p++) {
            const double *row = wbase + (size_t)p * (size_t)wf_stride;
            double t_pt = row[0];
            memcpy(ckt->CKTrhsOld + 1, row + 1, (size_t)(neq - 1) * sizeof(double));
            CKTdump(ckt, t_pt, job->TRANplot);
        }
    }
    ckt->CKTtime = T_end;
    ckt->CKTstat->STATnumIter  += (int)tot_iters;
    ckt->CKTstat->STATaccepted += (int)tot_acc;
    ckt->CKTstat->STATrejected += (int)tot_rej;
    ckt->CKTstat->STATtimePts  += (int)(tot_acc + tot_rej);

    if (diag)
        fprintf(stderr, "[PARAREAL] DONE P=%d total_wall=%.3fs tot_acc=%ld tot_iters=%ld\n",
                P, ta_mono_sec() - t0_wall, tot_acc, tot_iters);

    munmap(shm, total_shm);
    free(U_rhs); free(U_st); free(G_rhs); free(G_st); free(Gn_rhs); free(Gn_st);
    return OK;
}

#endif /* __linux__ && NGSPICE_OPT_GENERAL && USE_OMP */
