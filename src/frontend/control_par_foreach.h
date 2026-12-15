/*
 * control_par_foreach.h -- Fork-based Parallel PVT Foreach Engine
 * for opt/experiment-MT.
 *
 * Detects nested `foreach` PVT sweeps whose innermost body consists of N
 * independent `source ... remcirc; let <k_idx> = <k_idx> + 1` design blocks
 * writing into pre-allocated permanent vectors of `plot_cur`, and executes
 * them in parallel across P = min(req_threads, N, 64) isolated 1T forked
 * workers sharded by design chunk (outer loop = design, inner loop = PVT
 * corner) for 100% warm-stash locality and bit-exact results.
 */
#if NGSPICE_OPT_PAR_FOREACH && NGSPICE_OPT_GENERAL && defined(__linux__) && defined(USE_OMP)

#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <sched.h>
#include <omp.h>

#define PAR_FOREACH_MAX_DEPTH 8
#define PAR_FOREACH_MAX_P     64

static int s_par_foreach_active = 0;

static int
par_foreach_req_threads(int *out_ncpu, int *out_cpus, int max_cpus)
{
    int ncpu = 0;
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
        cpu_set_t mask;
        CPU_ZERO(&mask);
        if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
            for (int c = 0; c < CPU_SETSIZE && ncpu < max_cpus; c++) {
                if (CPU_ISSET(c, &mask))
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

static bool
par_foreach_is_inc_let(struct control *st, const char *expect_lhs, char *lhs_out, size_t lhs_sz)
{
    if (!st || st->co_type != CO_STATEMENT || !st->co_text || !st->co_text->wl_word)
        return FALSE;
    if (!eq(st->co_text->wl_word, "let"))
        return FALSE;
    wordlist *w1 = st->co_text->wl_next;
    wordlist *w2 = w1 ? w1->wl_next : NULL;
    wordlist *w3 = w2 ? w2->wl_next : NULL;
    wordlist *w4 = w3 ? w3->wl_next : NULL;
    wordlist *w5 = w4 ? w4->wl_next : NULL;
    if (!w1 || !w2 || !w3 || !w4 || !w5 || w5->wl_next != NULL)
        return FALSE;
    if (!w1->wl_word || !w2->wl_word || !w3->wl_word || !w4->wl_word || !w5->wl_word)
        return FALSE;
    if (!eq(w2->wl_word, "=") || !eq(w4->wl_word, "+") || !eq(w5->wl_word, "1"))
        return FALSE;
    if (!eq(w1->wl_word, w3->wl_word))
        return FALSE;
    if (expect_lhs && !eq(w1->wl_word, expect_lhs))
        return FALSE;
    if (lhs_out && lhs_sz > 0) {
        strncpy(lhs_out, w1->wl_word, lhs_sz - 1);
        lhs_out[lhs_sz - 1] = '\0';
    }
    return TRUE;
}

static bool
control_try_parallel_foreach(struct control *bl)
{
    if (s_par_foreach_active || !bl || bl->co_type != CO_FOREACH)
        return FALSE;
    if (getenv("NGSPICE_NO_PVT_PAR") != NULL)
        return FALSE;
    if (!plot_cur)
        return FALSE;

    int cpus[256];
    int ncpu = 0;
    int req_t = par_foreach_req_threads(&ncpu, cpus, 256);
    if (req_t < 2)
        return FALSE;

    /* Walk pure nested CO_FOREACH chain */
    struct control *levels[PAR_FOREACH_MAX_DEPTH];
    int depth = 0;
    struct control *cur = bl;
    while (cur && cur->co_type == CO_FOREACH && depth < PAR_FOREACH_MAX_DEPTH) {
        levels[depth++] = cur;
        if (cur->co_children && cur->co_children->co_type == CO_FOREACH &&
            cur->co_children->co_next == NULL) {
            cur = cur->co_children;
        } else {
            break;
        }
    }
    struct control *inner = levels[depth - 1];
    struct control *body = inner->co_children;
    if (!body)
        return FALSE;

    /* Partition body into independent `source ... remcirc; let <k> = <k> + 1` chunks */
    int cap_chunks = 64;
    int n_chunks = 0;
    struct control **ch_start = TMALLOC(struct control *, cap_chunks);
    struct control **ch_end   = TMALLOC(struct control *, cap_chunks);
    char k_lhs_raw[256];
    k_lhs_raw[0] = '\0';

    struct control *st = body;
    bool valid_body = TRUE;
    while (st) {
        if (st->co_type != CO_STATEMENT || !st->co_text || !st->co_text->wl_word ||
            !eq(st->co_text->wl_word, "source")) {
            valid_body = FALSE;
            break;
        }
        struct control *c_begin = st;
        bool saw_remcirc = FALSE;
        struct control *c_last = NULL;
        while (st) {
            if (st->co_type != CO_STATEMENT || !st->co_text || !st->co_text->wl_word) {
                valid_body = FALSE;
                break;
            }
            if (eq(st->co_text->wl_word, "remcirc"))
                saw_remcirc = TRUE;
            if (par_foreach_is_inc_let(st, k_lhs_raw[0] ? k_lhs_raw : NULL,
                                       k_lhs_raw[0] ? NULL : k_lhs_raw, sizeof(k_lhs_raw))) {
                c_last = st;
                st = st->co_next;
                break;
            }
            st = st->co_next;
        }
        if (!valid_body || !saw_remcirc || !c_last) {
            valid_body = FALSE;
            break;
        }
        if (n_chunks >= cap_chunks) {
            cap_chunks *= 2;
            ch_start = TREALLOC(struct control *, ch_start, cap_chunks);
            ch_end   = TREALLOC(struct control *, ch_end,   cap_chunks);
        }
        ch_start[n_chunks] = c_begin;
        ch_end[n_chunks]   = c_last;
        n_chunks++;
    }

    if (!valid_body || n_chunks < 4 || !k_lhs_raw[0]) {
        tfree(ch_start);
        tfree(ch_end);
        return FALSE;
    }

    /* Resolve index scalar vector k_vec using control_expand_word_fast (handles {$sp}.k_i) */
    char k_exp[256];
    size_t k_elen = 0;
    struct dvec *k_vec = control_expand_word_fast(k_lhs_raw, k_exp, sizeof(k_exp), &k_elen)
                       ? vec_get(k_exp) : NULL;
    if (!k_vec || !isreal(k_vec) || k_vec->v_length != 1 || !k_vec->v_realdata) {
        if (getenv("NGSPICE_PVT_PAR_DIAG"))
            fprintf(stderr, "[PVT_PAR] skip: k_vec NULL for raw='%s' exp='%s'\n", k_lhs_raw, k_exp);
        tfree(ch_start);
        tfree(ch_end);
        return FALSE;
    }
    int k0 = (int)(k_vec->v_realdata[0] + 0.5);
    if (k0 < 0) {
        tfree(ch_start);
        tfree(ch_end);
        return FALSE;
    }

    /* Expand all foreach value lists */
    wordlist *wlists[PAR_FOREACH_MAX_DEPTH];
    char **vals[PAR_FOREACH_MAX_DEPTH];
    int nvals[PAR_FOREACH_MAX_DEPTH];
    int total_corners = 1;
    for (int d = 0; d < depth; d++) {
        wlists[d] = cp_variablesubst(cp_bquote(cp_doglob(wl_copy(levels[d]->co_text))));
        int nv = 0;
        for (wordlist *w = wlists[d]; w; w = w->wl_next) nv++;
        if (nv <= 0 || total_corners > 4096 / nv) {
            for (int j = 0; j <= d; j++) wl_free(wlists[j]);
            for (int j = 0; j < d; j++) tfree(vals[j]);
            tfree(ch_start);
            tfree(ch_end);
            return FALSE;
        }
        nvals[d] = nv;
        vals[d] = TMALLOC(char *, nv);
        int idx = 0;
        for (wordlist *w = wlists[d]; w; w = w->wl_next)
            vals[d][idx++] = w->wl_word;
        total_corners *= nv;
    }

    int total_tasks = total_corners * n_chunks;
    if (total_tasks < 16) {
        for (int d = 0; d < depth; d++) { wl_free(wlists[d]); tfree(vals[d]); }
        tfree(ch_start);
        tfree(ch_end);
        return FALSE;
    }

    /* Collect permanent real vectors in plot_cur with length >= k0 + total_tasks */
    struct dvec *vecs[64];
    int nvecs = 0;
    for (struct dvec *v = plot_cur->pl_dvecs; v; v = v->v_next) {
        if (v == k_vec)
            continue;
        if ((v->v_flags & VF_PERMANENT) && isreal(v) && v->v_realdata &&
            v->v_length >= k0 + total_tasks && nvecs < 64) {
            vecs[nvecs++] = v;
        }
    }
    if (nvecs == 0) {
        for (int d = 0; d < depth; d++) { wl_free(wlists[d]); tfree(vals[d]); }
        tfree(ch_start);
        tfree(ch_end);
        return FALSE;
    }

    int P = req_t;
    if (P > PAR_FOREACH_MAX_P) P = PAR_FOREACH_MAX_P;
    if (P > n_chunks)          P = n_chunks;
    if (P < 2) {
        for (int d = 0; d < depth; d++) { wl_free(wlists[d]); tfree(vals[d]); }
        tfree(ch_start);
        tfree(ch_end);
        return FALSE;
    }

    size_t vec_bytes = (size_t)nvecs * (size_t)total_tasks * sizeof(double);
    size_t ok_bytes  = ((size_t)P * sizeof(int) + 63ULL) & ~63ULL;
    size_t shm_bytes = ok_bytes + vec_bytes;
    void *shm = mmap(NULL, shm_bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (shm == MAP_FAILED) {
        for (int d = 0; d < depth; d++) { wl_free(wlists[d]); tfree(vals[d]); }
        tfree(ch_start);
        tfree(ch_end);
        return FALSE;
    }

    int *shm_ok = (int *)shm;
    double *shm_data = (double *)((char *)shm + ok_bytes);
    for (int w = 0; w < P; w++) shm_ok[w] = 0;
    for (int vi = 0; vi < nvecs; vi++) {
        memcpy(shm_data + (size_t)vi * (size_t)total_tasks,
               vecs[vi]->v_realdata + k0,
               (size_t)total_tasks * sizeof(double));
    }

    /* Precompute corner tuples */
    int corner_idx[4096][PAR_FOREACH_MAX_DEPTH];
    for (int ci = 0; ci < total_corners; ci++) {
        int rem = ci;
        for (int d = depth - 1; d >= 0; d--) {
            corner_idx[ci][d] = rem % nvals[d];
            rem /= nvals[d];
        }
    }

    fflush(NULL);
    pid_t pids[PAR_FOREACH_MAX_P];
    int all_ok = 1;
    for (int w = 0; w < P; w++) {
        int c_lo = (int)(((long long)w * n_chunks) / P);
        int c_hi = (int)(((long long)(w + 1) * n_chunks) / P);
        pid_t pid = fork();
        if (pid == 0) {
            if (ncpu > 0) {
                int core = cpus[w % ncpu];
                cpu_set_t one;
                CPU_ZERO(&one);
                CPU_SET(core, &one);
                (void)sched_setaffinity(0, sizeof(one), &one);
            }
            omp_set_num_threads(1);
            s_par_foreach_active = 1;

            /* Outer loop = design chunk (100% warm-stash + L1/L2 locality), inner = PVT corners */
            for (int c = c_lo; c < c_hi; c++) {
                struct control *c_begin = ch_start[c];
                struct control *c_stop  = ch_end[c]->co_next;
                for (int ci = 0; ci < total_corners; ci++) {
                    for (int d = 0; d < depth; d++)
                        cp_vset(levels[d]->co_foreachvar, CP_STRING, vals[d][corner_idx[ci][d]]);
                    k_vec->v_realdata[0] = (double)(k0 + ci * n_chunks + c);
                    struct control *ch, *cn;
                    int nn = 0;
                    for (ch = c_begin; ch && ch != c_stop; ch = cn) {
                        cn = ch->co_next;
                        if (control_try_peephole_probe(ch, &cn))
                            continue;
                        (void)doblock(ch, &nn);
                    }
                }
            }

            /* Write only our disjoint [c_lo, c_hi) slice per corner into shared memory */
            int cnt = c_hi - c_lo;
            for (int vi = 0; vi < nvecs; vi++) {
                double *dst_v = shm_data + (size_t)vi * (size_t)total_tasks;
                const double *src_v = vecs[vi]->v_realdata + k0;
                for (int ci = 0; ci < total_corners; ci++) {
                    size_t off = (size_t)ci * (size_t)n_chunks + (size_t)c_lo;
                    memcpy(dst_v + off, src_v + off, (size_t)cnt * sizeof(double));
                }
            }
            shm_ok[w] = 1;
            _exit(0);
        } else if (pid > 0) {
            pids[w] = pid;
        } else {
            pids[w] = -1;
            all_ok = 0;
        }
    }

    for (int w = 0; w < P; w++) {
        if (pids[w] > 0) {
            int status = 0;
            while (waitpid(pids[w], &status, 0) < 0) {}
            if (!WIFEXITED(status) || WEXITSTATUS(status) != 0 || !shm_ok[w])
                all_ok = 0;
        }
    }

    if (all_ok) {
        for (int vi = 0; vi < nvecs; vi++) {
            memcpy(vecs[vi]->v_realdata + k0,
                   shm_data + (size_t)vi * (size_t)total_tasks,
                   (size_t)total_tasks * sizeof(double));
        }
        k_vec->v_realdata[0] = (double)(k0 + total_tasks);
        for (int d = 0; d < depth; d++)
            cp_vset(levels[d]->co_foreachvar, CP_STRING, vals[d][nvals[d] - 1]);
    }

    munmap(shm, shm_bytes);
    for (int d = 0; d < depth; d++) { wl_free(wlists[d]); tfree(vals[d]); }
    tfree(ch_start);
    tfree(ch_end);
    return all_ok ? TRUE : FALSE;
}

#endif /* NGSPICE_OPT_PAR_FOREACH && NGSPICE_OPT_GENERAL && __linux__ && USE_OMP */
