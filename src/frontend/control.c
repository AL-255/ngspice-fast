/**********
Copyright 1990 Regents of the University of California.  All rights reserved.
Author: 1985 Wayne A. Christopher, U. C. Berkeley CAD Group
**********/

/* The front-end command loop.  */

#include "ngspice/ngspice.h"
#include "ngspice/opt_config.h"
#include "ngspice/cpdefs.h"

#include "control.h"
#include "com_cdump.h"
#include "variable.h"
#include "ngspice/fteext.h"
#if NGSPICE_OPT_GENERAL
#include "ngspice/const.h"
#include "ngspice/sperror.h"
#include "ngspice/cktdefs.h"
#include "ngspice/acdefs.h"
#include "ngspice/trandefs.h"
#include "ngspice/tskdefs.h"
#include "ngspice/inpdefs.h"
#include "ngspice/ftedebug.h"
#include "spiceif.h"
#ifdef XSPICE
#include "ngspice/evt.h"
#endif
extern struct dbcomm *dbs;
extern void NIresetwarnmsg(void);
extern int ft_find_analysis(char *name);
extern int ng_source_skip_deck_copies;

#if NGSPICE_OPT_GENERAL
#include <time.h>
static int s_pvt_prof_en = -1;
static double s_pvt_src_cold_s = 0.0, s_pvt_src_stash_s = 0.0;
static double s_pvt_op_cold_s = 0.0, s_pvt_op_warm_s = 0.0;
static double s_pvt_ac_s = 0.0, s_pvt_tran_s = 0.0;
static long s_pvt_src_cold_n = 0, s_pvt_src_stash_n = 0;
static long s_pvt_op_cold_n = 0, s_pvt_op_warm_n = 0;
static long s_pvt_ac_n = 0, s_pvt_tran_n = 0;
static long s_pvt_op_cold_iters = 0, s_pvt_op_warm_iters = 0;
static double pvt_prof_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
static void pvt_prof_dump(void) {
    fprintf(stderr,
            "[PVT_PROF] src_cold=%.3fs(%ld) src_stash=%.3fs(%ld) op_cold=%.3fs(%ld,it=%ld) "
            "op_warm=%.3fs(%ld,it=%ld) ac=%.3fs(%ld) tran=%.3fs(%ld) sum=%.3fs\n",
            s_pvt_src_cold_s, s_pvt_src_cold_n,
            s_pvt_src_stash_s, s_pvt_src_stash_n,
            s_pvt_op_cold_s, s_pvt_op_cold_n, s_pvt_op_cold_iters,
            s_pvt_op_warm_s, s_pvt_op_warm_n, s_pvt_op_warm_iters,
            s_pvt_ac_s, s_pvt_ac_n,
            s_pvt_tran_s, s_pvt_tran_n,
            s_pvt_src_cold_s + s_pvt_src_stash_s + s_pvt_op_cold_s +
            s_pvt_op_warm_s + s_pvt_ac_s + s_pvt_tran_s);
}
static inline int pvt_prof_active(void) {
    if (s_pvt_prof_en < 0) {
        s_pvt_prof_en = (getenv("NGSPICE_PVT_PROF") != NULL) ? 1 : 0;
        if (s_pvt_prof_en)
            atexit(pvt_prof_dump);
    }
    return s_pvt_prof_en;
}
#endif

static bool
control_ast_needs_deck_copy(const struct control *root)
{
    for (const struct control *c = root; c; c = c->co_next) {
        if (c->co_text && c->co_text->wl_word) {
            const char *w = c->co_text->wl_word;
            if (strcasecmp(w, "mc_source") == 0 || strcasecmp(w, "reset") == 0 ||
                strcasecmp(w, "rset") == 0 || strcasecmp(w, "alterparam") == 0 ||
                strcasecmp(w, "listing") == 0 || strcasecmp(w, "edit") == 0)
                return TRUE;
        }
        if (c->co_children && control_ast_needs_deck_copy(c->co_children))
            return TRUE;
        if (c->co_elseblock && control_ast_needs_deck_copy(c->co_elseblock))
            return TRUE;
    }
    return FALSE;
}
extern bool com_let_resolve_fast_lhs(char *lhs, struct dvec **out_vec, bool *out_has_idx, int *out_idx);
extern bool com_let_fast_line(char *line);

/* ========================================================================== */
/* FE-C6: Monotonic uint64_t Generation-ID Registry (ABA-Immune Object Keys)  */
/* ========================================================================== */

#define NG_FE_TOMB ((const void *)(uintptr_t)1)

typedef struct {
    const void **keys;
    uint64_t    *ids;
    uint64_t    *aux; /* optional secondary key (e.g. parent ckt_id for GENinstance*) */
    size_t       cap;
    size_t       cnt;
    size_t       tombs;
    const void  *mru_key;
    uint64_t     mru_aux;
    uint64_t     mru_id;
} NgFeObjIdMap;

static uint64_t s_fe_next_gen_id = 1;
size_t ng_fe_tracked_dvec_cnt = 0;

static NgFeObjIdMap s_fe_ckt_map;
static NgFeObjIdMap s_fe_plot_map;
static NgFeObjIdMap s_fe_dvec_map;
static NgFeObjIdMap s_fe_inst_map;

static inline size_t
ng_fe_ptr_hash(const void *p, uint64_t aux)
{
    uint64_t x = ((uint64_t)(uintptr_t)p) ^ (aux * 0x9e3779b97f4a7c15ULL);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (size_t)x;
}

static void
ng_fe_map_grow(NgFeObjIdMap *m, size_t min_cap)
{
    size_t ncap = m->cap ? (m->cap * 2) : 256;
    if (m->cap && m->cnt * 4 < m->cap)
        ncap = m->cap; /* compact tombstones in-place at same capacity */
    while (ncap < min_cap)
        ncap <<= 1;
    const void **nk = TMALLOC(const void *, ncap);
    uint64_t *ni = TMALLOC(uint64_t, ncap);
    uint64_t *na = TMALLOC(uint64_t, ncap);
    memset(nk, 0, ncap * sizeof(const void *));
    memset(ni, 0, ncap * sizeof(uint64_t));
    memset(na, 0, ncap * sizeof(uint64_t));
    size_t mask = ncap - 1;
    for (size_t i = 0; i < m->cap; i++) {
        const void *k = m->keys[i];
        if (!k || k == NG_FE_TOMB)
            continue;
        size_t idx = ng_fe_ptr_hash(k, m->aux[i]) & mask;
        while (nk[idx])
            idx = (idx + 1) & mask;
        nk[idx] = k;
        ni[idx] = m->ids[i];
        na[idx] = m->aux[i];
    }
    FREE(m->keys);
    FREE(m->ids);
    FREE(m->aux);
    m->keys = nk;
    m->ids = ni;
    m->aux = na;
    m->cap = ncap;
    m->tombs = 0;
}

static uint64_t
ng_fe_map_put(NgFeObjIdMap *m, const void *ptr, uint64_t aux, int overwrite_new_id)
{
    if (!ptr || ptr == NG_FE_TOMB)
        return 0;
    if (!m->cap || (m->cnt + m->tombs + 1) * 2 >= m->cap)
        ng_fe_map_grow(m, 256);
    size_t mask = m->cap - 1;
    size_t idx = ng_fe_ptr_hash(ptr, aux) & mask;
    size_t first_tomb = (size_t)-1;
    while (m->keys[idx]) {
        if (m->keys[idx] == ptr && m->aux[idx] == aux) {
            if (overwrite_new_id)
                m->ids[idx] = ++s_fe_next_gen_id;
            m->mru_key = ptr;
            m->mru_aux = aux;
            m->mru_id  = m->ids[idx];
            return m->ids[idx];
        }
        if (m->keys[idx] == NG_FE_TOMB && first_tomb == (size_t)-1)
            first_tomb = idx;
        idx = (idx + 1) & mask;
    }
    if (first_tomb != (size_t)-1) {
        idx = first_tomb;
        m->tombs--;
    }
    uint64_t nid = ++s_fe_next_gen_id;
    m->keys[idx] = ptr;
    m->ids[idx]  = nid;
    m->aux[idx]  = aux;
    m->cnt++;
    m->mru_key = ptr;
    m->mru_aux = aux;
    m->mru_id  = nid;
    return nid;
}

static inline uint64_t
ng_fe_map_get(NgFeObjIdMap *m, const void *ptr, uint64_t aux)
{
    if (!ptr || ptr == NG_FE_TOMB || m->cnt == 0)
        return 0;
    if (m->mru_key == ptr && m->mru_aux == aux && m->mru_id != 0)
        return m->mru_id;
    size_t mask = m->cap - 1;
    size_t idx = ng_fe_ptr_hash(ptr, aux) & mask;
    while (m->keys[idx]) {
        if (m->keys[idx] == ptr && m->aux[idx] == aux) {
            m->mru_key = ptr;
            m->mru_aux = aux;
            m->mru_id  = m->ids[idx];
            return m->ids[idx];
        }
        idx = (idx + 1) & mask;
    }
    return 0;
}

static int
ng_fe_map_del(NgFeObjIdMap *m, const void *ptr, uint64_t aux)
{
    ++s_fe_next_gen_id;
    if (!ptr || ptr == NG_FE_TOMB || m->cnt == 0)
        return 0;
    if (m->mru_key == ptr) {
        m->mru_key = NULL;
        m->mru_id = 0;
    }
    size_t mask = m->cap - 1;
    size_t idx = ng_fe_ptr_hash(ptr, aux) & mask;
    while (m->keys[idx]) {
        if (m->keys[idx] == ptr && m->aux[idx] == aux) {
            m->keys[idx] = NG_FE_TOMB;
            m->ids[idx]  = 0;
            m->aux[idx]  = 0;
            m->cnt--;
            m->tombs++;
            return 1;
        }
        idx = (idx + 1) & mask;
    }
    return 0;
}

static void
ng_fe_purge_insts_for_ckt_id(uint64_t old_ckt_id)
{
    if (!old_ckt_id || s_fe_inst_map.cnt == 0)
        return;
    for (size_t i = 0; i < s_fe_inst_map.cap; i++) {
        const void *k = s_fe_inst_map.keys[i];
        if (k && k != NG_FE_TOMB && s_fe_inst_map.aux[i] == old_ckt_id) {
            s_fe_inst_map.keys[i] = NG_FE_TOMB;
            s_fe_inst_map.ids[i]  = 0;
            s_fe_inst_map.aux[i]  = 0;
            s_fe_inst_map.cnt--;
            s_fe_inst_map.tombs++;
        }
    }
    s_fe_inst_map.mru_key = NULL;
    s_fe_inst_map.mru_id  = 0;
}

uint64_t
ng_fe_obj_register_ckt(const void *ckt)
{
    return ng_fe_map_put(&s_fe_ckt_map, ckt, 0, 1);
}

void
ng_fe_obj_bump_ckt_topo(const void *ckt)
{
    uint64_t old_id = ng_fe_map_get(&s_fe_ckt_map, ckt, 0);
    if (old_id)
        ng_fe_purge_insts_for_ckt_id(old_id);
    (void)ng_fe_map_put(&s_fe_ckt_map, ckt, 0, 1);
}

void
ng_fe_obj_unregister_ckt(const void *ckt)
{
    uint64_t old_id = ng_fe_map_get(&s_fe_ckt_map, ckt, 0);
    if (old_id)
        ng_fe_purge_insts_for_ckt_id(old_id);
    (void)ng_fe_map_del(&s_fe_ckt_map, ckt, 0);
}

uint64_t
ng_fe_obj_get_ckt_id(const void *ckt)
{
    return ng_fe_map_get(&s_fe_ckt_map, ckt, 0);
}

uint64_t
ng_fe_obj_register_plot(const void *pl)
{
    return ng_fe_map_put(&s_fe_plot_map, pl, 0, 1);
}

uint64_t
ng_fe_obj_ensure_plot_id(const void *pl)
{
    return ng_fe_map_put(&s_fe_plot_map, pl, 0, 0);
}

void
ng_fe_obj_unregister_plot(const void *pl)
{
    (void)ng_fe_map_del(&s_fe_plot_map, pl, 0);
}

uint64_t
ng_fe_obj_get_plot_id(const void *pl)
{
    return ng_fe_map_get(&s_fe_plot_map, pl, 0);
}

uint64_t
ng_fe_obj_track_dvec(const void *dv)
{
    size_t before = s_fe_dvec_map.cnt;
    uint64_t id = ng_fe_map_put(&s_fe_dvec_map, dv, 0, 0);
    if (s_fe_dvec_map.cnt > before)
        ng_fe_tracked_dvec_cnt = s_fe_dvec_map.cnt;
    return id;
}

void
ng_fe_obj_unregister_dvec(const void *dv)
{
    if (ng_fe_tracked_dvec_cnt == 0) {
        ++s_fe_next_gen_id;
        return;
    }
    if (ng_fe_map_del(&s_fe_dvec_map, dv, 0))
        ng_fe_tracked_dvec_cnt = s_fe_dvec_map.cnt;
}

uint64_t
ng_fe_obj_get_dvec_id(const void *dv)
{
    return ng_fe_map_get(&s_fe_dvec_map, dv, 0);
}

uint64_t
ng_fe_obj_track_inst(uint64_t ckt_id, const void *inst)
{
    if (!ckt_id || !inst)
        return 0;
    return ng_fe_map_put(&s_fe_inst_map, inst, ckt_id, 0);
}

uint64_t
ng_fe_obj_get_inst_id(uint64_t ckt_id, const void *inst)
{
    if (!ckt_id || !inst)
        return 0;
    return ng_fe_map_get(&s_fe_inst_map, inst, ckt_id);
}
extern bool com_alter_try_fast_wl(wordlist *wl);
extern bool if_resolve_fast_inst_param(CKTcircuit *ckt, const char *dev_in, const char *param_in,
                                       int want_vec, void **out_inst, int *out_pid, unsigned char *out_is_src);
extern void if_exec_fast_inst_real(CKTcircuit *ckt, void *inst, int pid, unsigned char is_src, double val);
extern void if_exec_fast_inst_rvec(CKTcircuit *ckt, void *inst, int pid, unsigned char is_src, double *vals, int n);
#endif


/* Return values from doblock().  I am assuming that nobody will use
 * these characters in a string.  */
#ifdef NORMAL
#undef NORMAL
#endif
#define NORMAL      '\001'
#define BROKEN      '\002'
#define CONTINUED   '\003'
#define NORMAL_STR  "\001"
#define BROKEN_STR  "\002"
#define CONTINUED_STR   "\003"

static void cp_free_control(void); /* needed by resetcontrol */

/* Are we waiting for a command? This lets signal handling be
 * more clever. */

bool cp_cwait = FALSE;
char *cp_csep = ";"; /* character that separates commands */

bool cp_dounixcom = FALSE;

/* We have to keep the control structures in a stack, so that when we
 * do a 'source', we can push a fresh set onto the top...  Actually
 * there has to be two stacks -- one for the pointer to the list of
 * control structs, and one for the 'current command' pointer...  */
struct control *control[CONTROLSTACKSIZE];
struct control *cend[CONTROLSTACKSIZE];
int stackp = 0;


/* If there is an argument, give this to cshpar to use instead of
 * stdin. In a few places, we call cp_evloop again if it returns 1 and
 * exit (or close a file) if it returns 0... Because of the way
 * sources are done, we can't allow the control structures to get
 * blown away every time we return -- probably every time we type
 * source at the keyboard and every time a source returns to keyboard
 * input is ok though -- use ft_controlreset.  */

/* Notes by CDHW:
 * This routine leaked like a sieve because each getcommand() created a
 * wordlist that was never freed because it might have been added into
 * the control structure. I've tackled this by making sure that everything
 * put into the cend[stackp] is a copy. This means that wlist can be
 * destroyed safely
 */

/* no redirection after the following commands (we may need more to add here!) */
static char *noredirect[] = { "if", "let", "stop", "define", "circbyline", NULL};


/* This function returns the (first) structure wit the label s */
static struct control *findlabel(const char *s, struct control *ct)
{
    while (ct) {
        if ((ct->co_type == CO_LABEL) && eq(s, ct->co_text->wl_word)) {
            break;
        }
        ct = ct->co_next;
    }
    return (ct);
}


/* This is also in cshpar.c ... */
static void
pwlist(wordlist *wlist, char *name)
{
    wordlist *wl;

    if (!cp_debug)
        return;
    fprintf(cp_err, "%s : [ ", name);
    for (wl = wlist; wl; wl = wl->wl_next)
        fprintf(cp_err, "%s ", wl->wl_word);
    fprintf(cp_err, "]\n");
}


/* CDHW defined functions */

static void
pwlist_echo(wordlist *wlist, char *name)   /*CDHW used to perform function of set echo */
{
    wordlist *wl;

    if ((!cp_echo)||cp_debug) /* cpdebug prints the same info */
        return;
    fprintf(cp_err, "%s ", name);
    for (wl = wlist; wl; wl = wl->wl_next)
        fprintf(cp_err, "%s ", wl->wl_word);
    fprintf(cp_err, "\n");
}


/*CDHW Remove control structure and free the memory its hogging CDHW*/

static void
ctl_free(struct control *ctrl)
{
    while (ctrl) {
        struct control *next = ctrl->co_next;
        wl_free(ctrl->co_cond);
        ctrl->co_cond = NULL;
        txfree(ctrl->co_foreachvar);
        ctrl->co_foreachvar = NULL;
        wl_free(ctrl->co_text);
        ctrl->co_text = NULL;
        ctl_free(ctrl->co_children);
        ctrl->co_children = NULL;
        ctl_free(ctrl->co_elseblock);
        ctrl->co_elseblock = NULL;
        ctrl->co_next = NULL;
        txfree(ctrl);
        ctrl = next;
    }
}

#if NGSPICE_OPT_GENERAL
extern int ng_skip_vlink2_gc;
int ng_cmd_fast_clean = 0;

static void
control_prepare_fast_stmt(struct control *bl)
{
    bl->co_fast_checked = 1;
    wordlist *wt = bl->co_text;
    if (!wt || !wt->wl_word || !*wt->wl_word)
        return;

    const char *cmd0 = wt->wl_word;
    if (strchr(cmd0, '$') || strchr(cmd0, '`') || strchr(cmd0, '{') || cmd0[0] == '~')
        return;

    for (wordlist *w = wt; w; w = w->wl_next) {
        const char *s = w->wl_word;
        if (!s)
            return;
        if (eq(s, ";"))
            return;
        if (strchr(s, '$'))
            bl->co_has_dollar = 1;
        if (strchr(s, '`'))
            bl->co_has_bquote = 1;
        if (strchr(s, '{') || s[0] == '~')
            bl->co_has_glob = 1;
    }

    int i;
    for (i = 0; cp_coms[i].co_comname; i++) {
        if (strcasecmp(cp_coms[i].co_comname, cmd0) == 0)
            break;
    }
    struct comm *command = &cp_coms[i];
    if (!command->co_comname || !command->co_func || (ft_nutmeg && command->co_spiceonly))
        return;

    bool is_noredir = FALSE;
    for (i = 0; noredirect[i]; i++) {
        if (strcasecmp(cmd0, noredirect[i]) == 0) {
            is_noredir = TRUE;
            break;
        }
    }
    if (!is_noredir) {
        for (wordlist *w = wt->wl_next; w; w = w->wl_next) {
            const char *s = w->wl_word;
            if (strchr(s, '>') || strchr(s, '<'))
                return;
        }
    }
    bl->co_no_redirect = 1;
    bl->co_fast_com = command;

    if (strcasecmp(cmd0, "source") == 0 ||
        strcasecmp(cmd0, "option") == 0 ||
        strcasecmp(cmd0, "options") == 0 ||
        strcasecmp(cmd0, "op") == 0 ||
        strcasecmp(cmd0, "ac") == 0 ||
        strcasecmp(cmd0, "tran") == 0 ||
        strcasecmp(cmd0, "destroy") == 0 ||
        strcasecmp(cmd0, "remcirc") == 0)
    {
        bl->co_vlink2_clean = 1;
    }

    if (!bl->co_has_dollar && !bl->co_has_bquote && !bl->co_has_glob) {
        if (strcasecmp(cmd0, "op") == 0 && wt->wl_next == NULL) {
            bl->co_peep_kind = 1;
            bl->co_direct_job_ready = 1;
        } else if (strcasecmp(cmd0, "ac") == 0 && wt->wl_next != NULL) {
            bl->co_peep_kind = 2;
            const wordlist *w1 = wt->wl_next;
            const wordlist *w2 = w1 ? w1->wl_next : NULL;
            const wordlist *w3 = w2 ? w2->wl_next : NULL;
            const wordlist *w4 = w3 ? w3->wl_next : NULL;
            if (w1 && w2 && w3 && w4 && w4->wl_next == NULL &&
                w1->wl_word && w2->wl_word && w3->wl_word && w4->wl_word)
            {
                int stype = 0;
                if (strcasecmp(w1->wl_word, "dec") == 0) stype = DECADE;
                else if (strcasecmp(w1->wl_word, "oct") == 0) stype = OCTAVE;
                else if (strcasecmp(w1->wl_word, "lin") == 0) stype = LINEAR;
                if (stype != 0) {
                    int e2 = 0, e3 = 0, e4 = 0;
                    char *p2 = w2->wl_word, *p3 = w3->wl_word, *p4 = w4->wl_word;
                    double ns = INPevaluate(&p2, &e2, 1);
                    double fs = INPevaluate(&p3, &e3, 1);
                    double fe = INPevaluate(&p4, &e4, 1);
                    if (!e2 && !e3 && !e4 && *p2 == '\0' && *p3 == '\0' && *p4 == '\0' &&
                        ns >= 1.0 && fs > 0.0 && fe >= fs)
                    {
                        bl->co_ac_step_type = stype;
                        bl->co_ac_nsteps = (int)(ns + 0.5);
                        bl->co_ac_fstart = fs;
                        bl->co_ac_fstop  = fe;
                        bl->co_direct_job_ready = 1;
                    }
                }
            }
        } else if (strcasecmp(cmd0, "tran") == 0 && wt->wl_next != NULL) {
            bl->co_peep_kind = 3;
            const wordlist *w1 = wt->wl_next;
            const wordlist *w2 = w1 ? w1->wl_next : NULL;
            if (w1 && w2 && w2->wl_next == NULL && w1->wl_word && w2->wl_word) {
                int e1 = 0, e2 = 0;
                char *p1 = w1->wl_word, *p2 = w2->wl_word;
                double ts = INPevaluate(&p1, &e1, 1);
                double te = INPevaluate(&p2, &e2, 1);
                if (!e1 && !e2 && *p1 == '\0' && *p2 == '\0' && ts > 0.0 && te > 0.0) {
                    bl->co_tr_tstep = ts;
                    bl->co_tr_tstop = te;
                    bl->co_direct_job_ready = 1;
                }
            }
        } else {
            bl->co_peep_kind = 255;
        }
    } else {
        bl->co_peep_kind = 255;
    }
}

/*
 * Zero-allocation single-word expander for simple $var, {$var}, $&vec, and $&{$var}.vec
 * tokens. Rejects and falls back cleanly on quotes, wildcards, lists, backquotes,
 * multi-branch braces {a,b}, or complex variable ranges.
 */
static bool
control_expand_word_fast(const char *src, char *dst, size_t cap, size_t *out_len)
{
    if (!src || cap < 2)
        return FALSE;
    size_t pos = 0;
    int brace_depth = 0;

    while (*src) {
        char c = *src;
        if (c == '`' || c == '\'' || c == '"' || c == '\\' || c == '~' ||
            c == '*' || c == '?' || c == ';' || c == '<' || c == '>')
        {
            return FALSE;
        }
        if (c == '$' && src[1] == '&' && src[2] == '{') {
            src += 2;
            continue;
        }
        if (c == '{') {
            const char *q = src + 1;
            int d = 1;
            while (*q && d > 0) {
                if (*q == '{')
                    d++;
                else if (*q == '}')
                    d--;
                else if (*q == ',' && d == 1)
                    return FALSE;
                q++;
            }
            if (d != 0)
                return FALSE;
            brace_depth++;
            src++;
            continue;
        }
        if (c == '}') {
            if (brace_depth <= 0)
                return FALSE;
            brace_depth--;
            src++;
            continue;
        }
        if (c == '$') {
            src++;
            if (*src == '&') {
                src++;
                char vname[96];
                size_t vi = 0;
                while (*src && (isalnum_c(*src) || *src == '_' || *src == '.')) {
                    if (vi + 1 >= sizeof(vname))
                        return FALSE;
                    vname[vi++] = *src++;
                }
                if (vi == 0 || (*src && strchr("$-_<#?@()[&", *src)))
                    return FALSE;
                vname[vi] = '\0';
                struct dvec *dv = vec_get(vname);
                if (!dv || dv->v_link2 || !isreal(dv) || dv->v_length != 1 || !dv->v_realdata)
                    return FALSE;
                int csnump = 0;
                for (struct variable *v = variables; v; v = v->va_next) {
                    if (eq(v->va_name, "csnumprec") && v->va_type == CP_NUM) {
                        csnump = v->va_num;
                        break;
                    }
                }
                int nw = (csnump > 0)
                    ? snprintf(dst + pos, cap - pos, "%.*g", csnump, dv->v_realdata[0])
                    : snprintf(dst + pos, cap - pos, "%G", dv->v_realdata[0]);
                if (nw <= 0 || (size_t)nw >= cap - pos)
                    return FALSE;
                pos += (size_t)nw;
                continue;
            }
            if (isalpha_c(*src) || *src == '_') {
                char vname[96];
                size_t vi = 0;
                while (*src && (isalnum_c(*src) || *src == '_')) {
                    if (vi + 1 >= sizeof(vname))
                        return FALSE;
                    vname[vi++] = *src++;
                }
                if (*src && strchr("$-_<#?@.()[]&", *src))
                    return FALSE;
                vname[vi] = '\0';
                const char *sval = NULL;
                char numbuf[32];
                for (struct variable *v = variables; v; v = v->va_next) {
                    if (eq(v->va_name, vname)) {
                        if (v->va_type == CP_STRING && v->va_string) {
                            for (const char *p = v->va_string; *p; p++) {
                                if (*p == ' ' || *p == '\t' || *p == '"' || *p == '\'')
                                    return FALSE;
                            }
                            sval = v->va_string;
                        } else if (v->va_type == CP_NUM) {
                            snprintf(numbuf, sizeof(numbuf), "%d", v->va_num);
                            sval = numbuf;
                        } else {
                            return FALSE;
                        }
                        break;
                    }
                }
                if (!sval && eq(vname, "curplot") && plot_cur && plot_cur->pl_typename)
                    sval = plot_cur->pl_typename;
                if (!sval)
                    return FALSE;
                size_t slen = strlen(sval);
                if (pos + slen + 1 >= cap)
                    return FALSE;
                memcpy(dst + pos, sval, slen);
                pos += slen;
                continue;
            }
            return FALSE;
        }
        if (pos + 2 >= cap)
            return FALSE;
        dst[pos++] = c;
        src++;
    }
    if (brace_depth != 0)
        return FALSE;
    dst[pos] = '\0';
    if (out_len)
        *out_len = pos;
    return TRUE;
}

static bool
control_parse_pure_dbl(const char *s, double *out)
{
    if (!s || !*s)
        return FALSE;
    char *ep = NULL;
    double v = strtod(s, &ep);
    if (!ep || ep == s || *ep != '\0')
        return FALSE;
    *out = v;
    return TRUE;
}

static bool
control_lookup_var_as_dbl(const char *vname, double *out)
{
    for (struct variable *v = variables; v; v = v->va_next) {
        if (eq(v->va_name, vname)) {
            if (v->va_type == CP_REAL) {
                *out = v->va_real;
                return TRUE;
            }
            if (v->va_type == CP_NUM) {
                *out = (double)v->va_num;
                return TRUE;
            }
            if (v->va_type == CP_STRING && v->va_string)
                return control_parse_pure_dbl(v->va_string, out);
            return FALSE;
        }
    }
    return FALSE;
}

static double
control_round_csnumprec(double x)
{
    /* Match cp_varwl's "%G" formatting (6 significant digits when csnumprec unset) */
    for (struct variable *v = variables; v; v = v->va_next) {
        if (eq(v->va_name, "csnumprec") && v->va_type == CP_NUM && v->va_num > 0) {
            char buf[64];
            snprintf(buf, sizeof(buf), "%.*g", v->va_num, x);
            return strtod(buf, NULL);
        }
    }
    if (x == 0.0 || !isfinite(x))
        return x;
    double ax = fabs(x);
    int e10 = (int)floor(log10(ax));
    double scale = exp(log(10.0) * (double)(5 - e10));
    /* Fast IEEE-exact 6-sig-digit rounding for normal magnitudes [1e-15, 1e15] */
    if (e10 >= -15 && e10 <= 15) {
        static const double p10_pos[22] = {
            1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10,
            1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21
        };
        int sh = 5 - e10;
        if (sh >= 0 && sh <= 20) {
            double p = p10_pos[sh];
            double r = nearbyint(ax * p) / p;
            return (x < 0.0) ? -r : r;
        } else if (sh < 0 && -sh <= 15) {
            double p = p10_pos[-sh];
            double r = nearbyint(ax / p) * p;
            return (x < 0.0) ? -r : r;
        }
    }
    (void)scale;
    char buf[64];
    snprintf(buf, sizeof(buf), "%G", x);
    return strtod(buf, NULL);
}

static bool
control_try_compiled_let(struct control *bl)
{
    if (bl->co_clet_kind == 255 || !plot_cur)
        return FALSE;

    uint64_t cur_plot_id = ng_fe_obj_get_plot_id(plot_cur);
    if (bl->co_clet_kind != 0 && cur_plot_id != 0 && bl->co_clet_plot_id == cur_plot_id &&
        bl->co_clet_dst && bl->co_clet_dst_id != 0 &&
        ng_fe_obj_get_dvec_id(bl->co_clet_dst) == bl->co_clet_dst_id &&
        (bl->co_clet_dst->v_flags & VF_PERMANENT) &&
        !bl->co_clet_dst->v_link2 &&
        isreal(bl->co_clet_dst) && bl->co_clet_dst->v_realdata &&
        bl->co_clet_dst->v_alloc_length >= 1)
    {
        double val = 0.0;
        if (bl->co_clet_kind == 1) {
            double xv = 0.0;
            if (!control_lookup_var_as_dbl(bl->co_clet_varname, &xv))
                return FALSE;
            val = bl->co_clet_c0 * xv + bl->co_clet_c1;
        } else if (bl->co_clet_kind == 2) {
            if (bl->co_clet_dst->v_length != 1)
                return FALSE;
            val = bl->co_clet_dst->v_realdata[0] + bl->co_clet_c1;
        } else {
            return FALSE;
        }
        struct dvec *vd = bl->co_clet_dst;
        vd->v_length = 1;
        vd->v_numdims = 1;
        vd->v_dims[0] = 1;
        vd->v_realdata[0] = val;
        vd->v_minsignal = 0.0;
        vd->v_maxsignal = 0.0;
        vd->v_scale = NULL;
        ng_skip_vlink2_gc = 1;
        return TRUE;
    }

    bl->co_clet_kind = 0;
    bl->co_clet_dst  = NULL;
    bl->co_clet_dst_id = 0;

    /* Attempt 1-time compile for 'let <lhs> = <c0> * $<var> [+- <c1>]' or 'let <lhs> = <lhs> + <c1>' */
    if (cp_getvar("plainlet", CP_BOOL, NULL, 0) || cp_getvar("sanelet", CP_BOOL, NULL, 0)) {
        bl->co_clet_kind = 255;
        return FALSE;
    }
    const wordlist *w1 = bl->co_text->wl_next;
    const wordlist *w2 = w1 ? w1->wl_next : NULL;
    const wordlist *w3 = w2 ? w2->wl_next : NULL;
    const wordlist *w4 = w3 ? w3->wl_next : NULL;
    const wordlist *w5 = w4 ? w4->wl_next : NULL;
    const wordlist *w6 = w5 ? w5->wl_next : NULL;
    const wordlist *w7 = w6 ? w6->wl_next : NULL;
    if (!w1 || !w2 || !w3 || !w4 || !w5 || !w2->wl_word || strcmp(w2->wl_word, "=") != 0) {
        bl->co_clet_kind = 255;
        return FALSE;
    }
    char lhs_exp[128];
    size_t l_len = 0;
    if (!control_expand_word_fast(w1->wl_word, lhs_exp, sizeof(lhs_exp), &l_len) ||
        strchr(lhs_exp, '[') != NULL)
    {
        bl->co_clet_kind = 255;
        return FALSE;
    }

    /* Pattern 2: let <lhs> = <lhs> + <c1> (5 tokens after 'let') */
    if (w6 == NULL && strcmp(w4->wl_word, "+") == 0 && strcmp(w1->wl_word, w3->wl_word) == 0) {
        double c1 = 0.0;
        if (control_parse_pure_dbl(w5->wl_word, &c1)) {
            struct dvec *dv = vec_get(lhs_exp);
            if (dv && (dv->v_flags & VF_PERMANENT) && !dv->v_link2 && isreal(dv) && dv->v_realdata &&
                dv->v_length == 1 && dv->v_alloc_length >= 1)
            {
                uint64_t pl_id = ng_fe_obj_ensure_plot_id(plot_cur);
                uint64_t dv_id = ng_fe_obj_track_dvec(dv);
                if (pl_id && dv_id) {
                    bl->co_clet_kind    = 2;
                    bl->co_clet_plot_id = pl_id;
                    bl->co_clet_dst_id  = dv_id;
                    bl->co_clet_dst     = dv;
                    bl->co_clet_c0      = 1.0;
                    bl->co_clet_c1      = c1;
                    return control_try_compiled_let(bl);
                }
            }
        }
    }

    /* Pattern 1: let <lhs> = <c0> * $<var> [ (+|-) <c1> ] */
    if (strcmp(w4->wl_word, "*") == 0 && w5->wl_word && w5->wl_word[0] == '$' &&
        isalpha_c(w5->wl_word[1]) && strlen(w5->wl_word + 1) < sizeof(bl->co_clet_varname))
    {
        const char *vn = w5->wl_word + 1;
        bool vn_ok = TRUE;
        for (const char *p = vn; *p; p++) {
            if (!(isalnum_c(*p) || *p == '_')) { vn_ok = FALSE; break; }
        }
        double c0 = 0.0, c1 = 0.0;
        if (vn_ok && control_parse_pure_dbl(w3->wl_word, &c0)) {
            bool tail_ok = FALSE;
            if (w6 == NULL) {
                tail_ok = TRUE;
            } else if (w7 != NULL && w7->wl_next == NULL &&
                       (strcmp(w6->wl_word, "+") == 0 || strcmp(w6->wl_word, "-") == 0) &&
                       control_parse_pure_dbl(w7->wl_word, &c1))
            {
                if (w6->wl_word[0] == '-')
                    c1 = -c1;
                tail_ok = TRUE;
            }
            double test_xv = 0.0;
            if (tail_ok && control_lookup_var_as_dbl(vn, &test_xv)) {
                struct dvec *dv = vec_get(lhs_exp);
                if (!dv) {
                    /* Let com_let_fast_line create the 1-element vector on the very first execution */
                    return FALSE;
                }
                if ((dv->v_flags & VF_PERMANENT) && !dv->v_link2 && isreal(dv) && dv->v_realdata && dv->v_alloc_length >= 1) {
                    uint64_t pl_id = ng_fe_obj_ensure_plot_id(plot_cur);
                    uint64_t dv_id = ng_fe_obj_track_dvec(dv);
                    if (pl_id && dv_id) {
                        bl->co_clet_kind    = 1;
                        bl->co_clet_plot_id = pl_id;
                        bl->co_clet_dst_id  = dv_id;
                        bl->co_clet_dst     = dv;
                        strcpy(bl->co_clet_varname, vn);
                        bl->co_clet_c0      = c0;
                        bl->co_clet_c1      = c1;
                        return control_try_compiled_let(bl);
                    }
                }
            }
        }
    }

    bl->co_clet_kind = 255;
    return FALSE;
}

static struct dvec *
control_resolve_dollar_amp_vec(const char *tok, char *out_trailing)
{
    if (!tok || tok[0] != '$' || tok[1] != '&')
        return NULL;
    const char *p = tok + 2;
    char vname[96];
    size_t vi = 0;
    while (*p && (isalnum_c(*p) || *p == '_' || *p == '.')) {
        if (vi + 1 >= sizeof(vname))
            return NULL;
        vname[vi++] = *p++;
    }
    if (vi == 0)
        return NULL;
    vname[vi] = '\0';
    if (out_trailing) {
        if (*p != '\0' && !(*p == ']' && p[1] == '\0'))
            return NULL;
        *out_trailing = *p;
    } else if (*p != '\0') {
        return NULL;
    }
    struct dvec *dv = vec_get(vname);
    if (!dv || !(dv->v_flags & VF_PERMANENT) || dv->v_link2 || !isreal(dv) || dv->v_length != 1 || !dv->v_realdata)
        return NULL;
    return dv;
}

static bool
control_try_compiled_alter(struct control *bl)
{
    if (bl->co_calter_kind == 255 || !ft_curckt || !ft_curckt->ci_ckt || !plot_cur)
        return FALSE;
    CKTcircuit *ckt = ft_curckt->ci_ckt;
    uint64_t cur_ckt_id  = ng_fe_obj_get_ckt_id(ckt);
    uint64_t cur_plot_id = ng_fe_obj_get_plot_id(plot_cur);

    if (bl->co_calter_kind != 0 && cur_ckt_id != 0 && bl->co_calter_ckt_id == cur_ckt_id &&
        cur_plot_id != 0 && bl->co_calter_plot_id == cur_plot_id && !ckt->CKTtopologyDirty &&
        bl->co_calter_inst != NULL && bl->co_calter_inst_id != 0 &&
        ng_fe_obj_get_inst_id(cur_ckt_id, bl->co_calter_inst) == bl->co_calter_inst_id)
    {
        if (bl->co_calter_kind == 1) {
            struct dvec *v0 = bl->co_calter_vec0;
            if (v0 && bl->co_calter_vec0_id != 0 &&
                ng_fe_obj_get_dvec_id(v0) == bl->co_calter_vec0_id &&
                (v0->v_flags & VF_PERMANENT) && !v0->v_link2 &&
                isreal(v0) && v0->v_length == 1 && v0->v_realdata)
            {
                double rv = control_round_csnumprec(v0->v_realdata[0]);
                if_exec_fast_inst_real(ckt, bl->co_calter_inst, bl->co_calter_pid,
                                       bl->co_calter_is_src, rv);
                ng_skip_vlink2_gc = 1;
                return TRUE;
            }
        } else if (bl->co_calter_kind == 2) {
            struct dvec *v0 = bl->co_calter_vec0;
            struct dvec *v1 = bl->co_calter_vec1;
            if (v0 && v1 && bl->co_calter_vec0_id != 0 && bl->co_calter_vec1_id != 0 &&
                ng_fe_obj_get_dvec_id(v0) == bl->co_calter_vec0_id &&
                ng_fe_obj_get_dvec_id(v1) == bl->co_calter_vec1_id &&
                (v0->v_flags & VF_PERMANENT) && (v1->v_flags & VF_PERMANENT) &&
                !v0->v_link2 && !v1->v_link2 &&
                isreal(v0) && isreal(v1) && v0->v_length == 1 && v1->v_length == 1 &&
                v0->v_realdata && v1->v_realdata)
            {
                double r0 = control_round_csnumprec(v0->v_realdata[0]);
                double r1 = control_round_csnumprec(v1->v_realdata[0]);
                double pwl6[6] = { 0.0, r0, bl->co_calter_t1, r0, bl->co_calter_t2, r1 };
                if_exec_fast_inst_rvec(ckt, bl->co_calter_inst, bl->co_calter_pid,
                                       bl->co_calter_is_src, pwl6, 6);
                ng_skip_vlink2_gc = 1;
                return TRUE;
            }
        }
    }

    bl->co_calter_kind    = 0;
    bl->co_calter_inst    = NULL;
    bl->co_calter_inst_id = 0;
    bl->co_calter_vec0    = NULL;
    bl->co_calter_vec1    = NULL;
    bl->co_calter_vec0_id = 0;
    bl->co_calter_vec1_id = 0;
    if (!cur_ckt_id || ckt->CKTtopologyDirty)
        return FALSE;

    /* Compile 1: 'alter <dev|@dev[p]> = $&<vec>' (3 tokens after 'alter') */
    const wordlist *w1 = bl->co_text->wl_next;
    const wordlist *w2 = w1 ? w1->wl_next : NULL;
    const wordlist *w3 = w2 ? w2->wl_next : NULL;
    if (!w1 || !w1->wl_word || strchr(w1->wl_word, '$') != NULL) {
        bl->co_calter_kind = 255;
        return FALSE;
    }

    /* Extract dev_name and optional param_name + inline '=...' */
    char lhs_copy[128];
    const char *eq_in_w1 = strchr(w1->wl_word, '=');
    size_t lhs_len = eq_in_w1 ? (size_t)(eq_in_w1 - w1->wl_word) : strlen(w1->wl_word);
    if (lhs_len == 0 || lhs_len >= sizeof(lhs_copy)) {
        bl->co_calter_kind = 255;
        return FALSE;
    }
    memcpy(lhs_copy, w1->wl_word, lhs_len);
    lhs_copy[lhs_len] = '\0';

    char *dev_s = lhs_copy;
    char *param_s = NULL;
    if (*dev_s == '@' || *dev_s == '#') {
        dev_s++;
        char *lb = strchr(dev_s, '[');
        if (!lb) { bl->co_calter_kind = 255; return FALSE; }
        *lb++ = '\0';
        char *rb = strchr(lb, ']');
        if (!rb || rb[1] != '\0') { bl->co_calter_kind = 255; return FALSE; }
        *rb = '\0';
        param_s = lb;
    }

    if (!eq_in_w1 && w2 && w3 && w3->wl_next == NULL && strcmp(w2->wl_word, "=") == 0) {
        struct dvec *dv0 = control_resolve_dollar_amp_vec(w3->wl_word, NULL);
        void *inst = NULL;
        int pid = 0;
        unsigned char is_src = 0;
        if (dv0 && if_resolve_fast_inst_param(ckt, dev_s, param_s, 0, &inst, &pid, &is_src)) {
            uint64_t pl_id   = ng_fe_obj_ensure_plot_id(plot_cur);
            uint64_t inst_id = ng_fe_obj_track_inst(cur_ckt_id, inst);
            uint64_t v0_id   = ng_fe_obj_track_dvec(dv0);
            if (pl_id && inst_id && v0_id) {
                bl->co_calter_kind    = 1;
                bl->co_calter_is_src  = is_src;
                bl->co_calter_pid     = pid;
                bl->co_calter_ckt_id  = cur_ckt_id;
                bl->co_calter_plot_id = pl_id;
                bl->co_calter_inst_id = inst_id;
                bl->co_calter_vec0_id = v0_id;
                bl->co_calter_inst    = inst;
                bl->co_calter_vec0    = dv0;
                return control_try_compiled_alter(bl);
            }
        }
    }

    /* Compile 2: 6-element step PWL '[ 0 $&v0 t1 $&v0 t2 $&v1 ]' (spaced or inp_remove_excess_ws compacted) */
    const wordlist *p_toks[8];
    int n_pt = 0;
    const wordlist *cur_w = NULL;
    if (eq_in_w1 && eq_in_w1[1] == '[') {
        if (eq_in_w1[2] == '0' && eq_in_w1[3] == '\0') {
            cur_w = w2; /* first '0' already consumed in '=[0' */
            p_toks[n_pt++] = NULL; /* sentinel for 0.0 */
        } else if (eq_in_w1[2] == '\0') {
            cur_w = w2;
        }
    } else if (!eq_in_w1 && w2 && strcmp(w2->wl_word, "=") == 0 && w3 && strcmp(w3->wl_word, "[") == 0) {
        cur_w = w3->wl_next;
    }
    if (cur_w) {
        while (cur_w && n_pt < 8) {
            if (strcmp(cur_w->wl_word, "]") == 0 && cur_w->wl_next == NULL)
                break;
            p_toks[n_pt++] = cur_w;
            cur_w = cur_w->wl_next;
        }
        /* Expect 6 value tokens: (0 | NULL), $&v0, t1, $&v0, t2, $&v1[optional trailing ']'] */
        double z0 = 0.0, t1 = 0.0, t2 = 0.0;
        if (n_pt == 6 &&
            (p_toks[0] == NULL || (control_parse_pure_dbl(p_toks[0]->wl_word, &z0) && z0 == 0.0)) &&
            p_toks[1] && p_toks[2] && p_toks[3] && p_toks[4] && p_toks[5] &&
            control_parse_pure_dbl(p_toks[2]->wl_word, &t1) &&
            control_parse_pure_dbl(p_toks[4]->wl_word, &t2) &&
            strcmp(p_toks[1]->wl_word, p_toks[3]->wl_word) == 0)
        {
            char tr5 = '\0';
            struct dvec *dv0 = control_resolve_dollar_amp_vec(p_toks[1]->wl_word, NULL);
            struct dvec *dv1 = control_resolve_dollar_amp_vec(p_toks[5]->wl_word, &tr5);
            if (dv0 && dv1 && ((tr5 == ']' && cur_w == NULL) || (tr5 == '\0' && cur_w != NULL))) {
                void *inst = NULL;
                int pid = 0;
                unsigned char is_src = 0;
                if (if_resolve_fast_inst_param(ckt, dev_s, param_s, 1, &inst, &pid, &is_src)) {
                    uint64_t pl_id   = ng_fe_obj_ensure_plot_id(plot_cur);
                    uint64_t inst_id = ng_fe_obj_track_inst(cur_ckt_id, inst);
                    uint64_t v0_id   = ng_fe_obj_track_dvec(dv0);
                    uint64_t v1_id   = ng_fe_obj_track_dvec(dv1);
                    if (pl_id && inst_id && v0_id && v1_id) {
                        bl->co_calter_kind    = 2;
                        bl->co_calter_is_src  = is_src;
                        bl->co_calter_pid     = pid;
                        bl->co_calter_ckt_id  = cur_ckt_id;
                        bl->co_calter_plot_id = pl_id;
                        bl->co_calter_inst_id = inst_id;
                        bl->co_calter_vec0_id = v0_id;
                        bl->co_calter_vec1_id = v1_id;
                        bl->co_calter_inst    = inst;
                        bl->co_calter_vec0    = dv0;
                        bl->co_calter_vec1    = dv1;
                        bl->co_calter_t1      = t1;
                        bl->co_calter_t2      = t2;
                        return control_try_compiled_alter(bl);
                    }
                }
            }
        }
    }

    return FALSE;
}

static bool
docommand_try_fast(struct control *bl)
{
    if (cp_debug || cp_echo || !cp_csep || cp_csep[0] != ';' || cp_csep[1] != '\0')
        return FALSE;

    if (!bl->co_fast_checked)
        control_prepare_fast_stmt(bl);

    struct comm *command = bl->co_fast_com;
    if (!command || bl->co_has_bquote || !bl->co_no_redirect)
        return FALSE;

    /* Zero-arg pure commands (e.g. 'op', 'remcirc'): zero wordlist allocation! */
    if (!bl->co_has_dollar && !bl->co_has_glob && bl->co_text->wl_next == NULL) {
        if (0 < command->co_minargs)
            return FALSE;
        ng_cmd_fast_clean = 0;
        command->co_func(NULL);
        if (bl->co_vlink2_clean || ng_cmd_fast_clean)
            ng_skip_vlink2_gc = 1;
        cp_periodic();
        return TRUE;
    }

    /* 1-arg literal 'source <path>' fast-path: zero wl_copy / wl_free allocation! */
    const char *cname = command->co_comname;
    if (!bl->co_has_dollar && !bl->co_has_glob &&
        bl->co_text->wl_next != NULL && bl->co_text->wl_next->wl_next == NULL &&
        (cname[0] == 's' || cname[0] == 'S') && strcasecmp(cname, "source") == 0 &&
        bl->co_text->wl_next->wl_word != NULL && bl->co_text->wl_next->wl_word[0] != ';')
    {
        static const struct control *s_checked_root = NULL;
        static bool s_needs_copy = TRUE;
        const struct control *cur_root = (stackp >= 0 && stackp < CONTROLSTACKSIZE) ? control[stackp] : NULL;
        if (cur_root != NULL && cur_root != s_checked_root) {
            s_checked_root = cur_root;
            s_needs_copy = control_ast_needs_deck_copy(cur_root);
        }
        int prev_skip = ng_source_skip_deck_copies;
        if (cur_root != NULL && !s_needs_copy && !ft_ngdebug)
            ng_source_skip_deck_copies = 1;
        ng_cmd_fast_clean = 0;
#if NGSPICE_OPT_GENERAL
        double t_src0 = pvt_prof_active() ? pvt_prof_now() : 0.0;
#endif
        command->co_func(bl->co_text->wl_next);
#if NGSPICE_OPT_GENERAL
        if (s_pvt_prof_en > 0) {
            double dt = pvt_prof_now() - t_src0;
            if (ft_curckt && ft_curckt->ci_ckt && ft_curckt->ci_ckt->CKTfromStash) {
                s_pvt_src_stash_s += dt;
                s_pvt_src_stash_n++;
            } else {
                s_pvt_src_cold_s += dt;
                s_pvt_src_cold_n++;
            }
        }
#endif
        ng_source_skip_deck_copies = prev_skip;
        if (bl->co_vlink2_clean || ng_cmd_fast_clean)
            ng_skip_vlink2_gc = 1;
        cp_periodic();
        return TRUE;
    }

    /* Zero-heap-allocation stack fast-paths for 'let', 'alter', and 'option temp=...' */
    if ((cname[0] == 'l' || cname[0] == 'L') && strcasecmp(cname, "let") == 0 &&
        bl->co_text->wl_next != NULL)
    {
        if (control_try_compiled_let(bl))
            return TRUE;
        char line_buf[384];
        size_t lpos = 0;
        bool exp_ok = TRUE;
        for (const wordlist *w = bl->co_text->wl_next; w; w = w->wl_next) {
            if (lpos > 0) {
                if (lpos + 2 >= sizeof(line_buf)) { exp_ok = FALSE; break; }
                line_buf[lpos++] = ' ';
            }
            size_t wlen = 0;
            if (!control_expand_word_fast(w->wl_word, line_buf + lpos, sizeof(line_buf) - lpos, &wlen)) {
                exp_ok = FALSE;
                break;
            }
            lpos += wlen;
        }
        if (exp_ok) {
            line_buf[lpos] = '\0';
            ng_cmd_fast_clean = 0;
            if (com_let_fast_line(line_buf)) {
                ng_skip_vlink2_gc = 1;
                cp_periodic();
                return TRUE;
            }
        }
    } else if ((cname[0] == 'a' || cname[0] == 'A') && strcasecmp(cname, "alter") == 0 &&
               bl->co_text->wl_next != NULL)
    {
        if (control_try_compiled_alter(bl))
            return TRUE;
        wordlist stack_wl[16];
        char word_pool[384];
        size_t ppos = 0;
        int nw = 0;
        bool exp_ok = TRUE;
        for (const wordlist *w = bl->co_text->wl_next; w; w = w->wl_next) {
            if (nw >= 16 || ppos + 2 >= sizeof(word_pool)) {
                exp_ok = FALSE;
                break;
            }
            size_t wlen = 0;
            if (!control_expand_word_fast(w->wl_word, word_pool + ppos, sizeof(word_pool) - ppos, &wlen)) {
                exp_ok = FALSE;
                break;
            }
            stack_wl[nw].wl_word = word_pool + ppos;
            stack_wl[nw].wl_prev = (nw > 0) ? &stack_wl[nw - 1] : NULL;
            stack_wl[nw].wl_next = NULL;
            if (nw > 0)
                stack_wl[nw - 1].wl_next = &stack_wl[nw];
            ppos += wlen + 1;
            nw++;
        }
        if (exp_ok && nw >= command->co_minargs && nw <= command->co_maxargs) {
            ng_cmd_fast_clean = 0;
            if (com_alter_try_fast_wl(&stack_wl[0])) {
                ng_skip_vlink2_gc = 1;
                cp_periodic();
                return TRUE;
            }
        }
    } else if ((cname[0] == 'o' || cname[0] == 'O') &&
               (strcasecmp(cname, "option") == 0 || strcasecmp(cname, "options") == 0) &&
               bl->co_text->wl_next != NULL && bl->co_text->wl_next->wl_next == NULL &&
               ft_curckt && ft_curckt->ci_ckt && ft_curckt->ci_defOpt)
    {
        char opt_buf[96];
        size_t olen = 0;
        if (control_expand_word_fast(bl->co_text->wl_next->wl_word, opt_buf, sizeof(opt_buf), &olen) &&
            strncasecmp(opt_buf, "temp=", 5) == 0 && opt_buf[5] != '\0')
        {
            char *endp = NULL;
            double tc = strtod(opt_buf + 5, &endp);
            if (endp != opt_buf + 5 && *endp == '\0') {
                if_option(ft_curckt->ci_ckt, "temp", CP_REAL, &tc);
                ng_skip_vlink2_gc = 1;
                cp_periodic();
                return TRUE;
            }
        }
    }

    wordlist *wlist = wl_copy(bl->co_text);
    if (bl->co_has_dollar) {
        wlist = cp_variablesubst(wlist);
        if (!wlist || !wlist->wl_word) {
            wl_free(wlist);
            return TRUE;
        }
    }

    bool need_bquote = FALSE;
    bool need_glob = (bl->co_has_glob != 0);
    bool has_semi_or_redir = FALSE;
    int nargs = 0;
    for (wordlist *w = wlist->wl_next; w; w = w->wl_next) {
        const char *s = w->wl_word;
        if (!s) {
            has_semi_or_redir = TRUE;
            break;
        }
        if (s[0] == ';' && s[1] == '\0') {
            has_semi_or_redir = TRUE;
            break;
        }
        if (bl->co_has_dollar) {
            if (strchr(s, '`'))
                need_bquote = TRUE;
            if (!need_glob && (strchr(s, '{') || s[0] == '~'))
                need_glob = TRUE;
            if (strcasecmp(command->co_comname, "let") != 0 &&
                (strchr(s, '>') || strchr(s, '<')))
            {
                has_semi_or_redir = TRUE;
                break;
            }
        }
        nargs++;
    }

    if (need_bquote || has_semi_or_redir) {
        wl_free(wlist);
        return FALSE;
    }

    if (need_glob && !eq(wlist->wl_word, "circbyline")) {
        wlist = cp_doglob(wlist);
        if (!wlist || !wlist->wl_word) {
            wl_free(wlist);
            return TRUE;
        }
        nargs = wl_length(wlist->wl_next);
    }

    if (nargs < command->co_minargs || nargs > command->co_maxargs) {
        wl_free(wlist);
        return FALSE;
    }

    ng_cmd_fast_clean = 0;
    command->co_func(wlist->wl_next);
    wl_free(wlist);

    if (bl->co_vlink2_clean || ng_cmd_fast_clean)
        ng_skip_vlink2_gc = 1;
    cp_periodic();
    return TRUE;
}

enum {
    PEEP_OP_VAL = 1,
    PEEP_RES_0  = 2,
    PEEP_RES_1  = 3,
    PEEP_RES_MAX = 4
};

typedef struct {
    struct dvec *vec;
    bool has_idx;
    int idx;
    int kind;
    int eq_num;
    double sign;
    char defer_br[96];
} PeepProbeTarget;

static void
peep_compact_nospace(const wordlist *w_start, char *out, size_t cap)
{
    size_t pos = 0;
    for (const wordlist *w = w_start; w; w = w->wl_next) {
        const char *s = w->wl_word;
        if (!s)
            continue;
        while (*s) {
            if (*s != ' ' && *s != '\t') {
                if (pos + 1 >= cap) {
                    out[0] = '\0';
                    return;
                }
                out[pos++] = (char)tolower_c((unsigned char)*s);
            }
            s++;
        }
    }
    out[pos] = '\0';
}

static int
peep_lookup_ckt_eq(const CKTcircuit *ckt, const char *name, bool is_branch)
{
    if (!ckt || !name || !*name)
        return -1;
    if (!is_branch && name[0] == '0' && name[1] == '\0')
        return 0;
    char target[128];
    if (is_branch) {
        int nw = snprintf(target, sizeof(target), "%s#branch", name);
        if (nw <= 0 || (size_t)nw >= sizeof(target))
            return -1;
    } else {
        size_t nlen = strlen(name);
        if (nlen >= sizeof(target))
            return -1;
        memcpy(target, name, nlen + 1);
    }
    int want_type = is_branch ? SP_CURRENT : SP_VOLTAGE;
    for (const CKTnode *nd = ckt->CKTnodes; nd; nd = nd->next) {
        if (nd->type == want_type && nd->name && strcasecmp(nd->name, target) == 0)
            return nd->number;
    }
    return -1;
}

static bool
peep_has_vsrc_instance(const CKTcircuit *ckt, const char *name)
{
    static int v_init = 0, v_code = -1;
    if (!v_init) {
        v_code = CKTtypelook("Vsource");
        v_init = 1;
    }
    if (v_code < 0 || !ckt->CKThead[v_code])
        return FALSE;
    for (const GENmodel *gm = ckt->CKThead[v_code]; gm; gm = gm->GENnextModel) {
        for (const GENinstance *gi = gm->GENinstances; gi; gi = gi->GENnextInstance) {
            if (gi->GENname && strcasecmp(gi->GENname, name) == 0)
                return TRUE;
        }
    }
    return FALSE;
}

static bool
peep_parse_rhs_probe(int anal_kind, const char *rhs, const CKTcircuit *ckt,
                     int *inout_shared_eq, int *out_kind, int *out_eq, double *out_sign,
                     char *out_defer_br)
{
    out_defer_br[0] = '\0';
    if (!rhs || !*rhs || strchr(rhs, '$') || strchr(rhs, '{') || strstr(rhs, "v(/"))
        return FALSE;

    if (anal_kind == 1) {
        /* OP: [+-]v(node) or [+-]i(vsrc) */
        double sgn = 1.0;
        while (*rhs == '+' || *rhs == '-') {
            if (*rhs == '-')
                sgn = -sgn;
            rhs++;
        }
        bool is_br = FALSE;
        if (rhs[0] == 'v' && rhs[1] == '(') {
            is_br = FALSE;
        } else if (rhs[0] == 'i' && rhs[1] == '(') {
            is_br = TRUE;
        } else {
            return FALSE;
        }
        const char *inner = rhs + 2;
        size_t ilen = strlen(inner);
        if (ilen < 2 || inner[ilen - 1] != ')' || strpbrk(inner, "(),[]+-*/") != inner + ilen - 1)
            return FALSE;
        char nbuf[96];
        if (ilen - 1 >= sizeof(nbuf))
            return FALSE;
        memcpy(nbuf, inner, ilen - 1);
        nbuf[ilen - 1] = '\0';
        int eq = peep_lookup_ckt_eq(ckt, nbuf, is_br);
        if (eq < 0) {
            if (is_br && ckt->CKTmatrix == NULL && peep_has_vsrc_instance(ckt, nbuf)) {
                memcpy(out_defer_br, nbuf, ilen);
                *out_kind = PEEP_OP_VAL;
                *out_eq = -2;
                *out_sign = sgn;
                return TRUE;
            }
            return FALSE;
        }
        *out_kind = PEEP_OP_VAL;
        *out_eq = eq;
        *out_sign = sgn;
        return TRUE;
    }

    if (anal_kind == 2) {
        /* AC: mag(v(X)[0]) or vecmax(mag(v(X))) */
        char nbuf[96];
        int pkind = 0;
        if ((strncmp(rhs, "mag(v(", 6) == 0 || strncmp(rhs, "abs(v(", 6) == 0)) {
            const char *p = rhs + 6;
            const char *rp = strchr(p, ')');
            if (!rp || strcmp(rp, ")[0])") != 0)
                return FALSE;
            size_t nl = (size_t)(rp - p);
            if (nl == 0 || nl >= sizeof(nbuf))
                return FALSE;
            memcpy(nbuf, p, nl);
            nbuf[nl] = '\0';
            pkind = PEEP_RES_0;
        } else if (strncmp(rhs, "vecmax(mag(v(", 13) == 0 || strncmp(rhs, "vecmax(abs(v(", 13) == 0) {
            const char *p = rhs + 13;
            const char *rp = strchr(p, ')');
            if (!rp || strcmp(rp, ")))") != 0)
                return FALSE;
            size_t nl = (size_t)(rp - p);
            if (nl == 0 || nl >= sizeof(nbuf))
                return FALSE;
            memcpy(nbuf, p, nl);
            nbuf[nl] = '\0';
            pkind = PEEP_RES_MAX;
        } else {
            return FALSE;
        }
        int eq = peep_lookup_ckt_eq(ckt, nbuf, FALSE);
        if (eq < 1)
            return FALSE;
        if (*inout_shared_eq > 0 && *inout_shared_eq != eq)
            return FALSE;
        *inout_shared_eq = eq;
        *out_kind = pkind;
        *out_eq = eq;
        *out_sign = 1.0;
        return TRUE;
    }

    if (anal_kind == 3) {
        /* TRAN: v(X)[0], v(X)[length(v(X))-1], vecmax(v(X)) */
        char nbuf[96];
        int pkind = 0;
        if (strncmp(rhs, "vecmax(v(", 9) == 0) {
            const char *p = rhs + 9;
            const char *rp = strchr(p, ')');
            if (!rp || strcmp(rp, "))") != 0)
                return FALSE;
            size_t nl = (size_t)(rp - p);
            if (nl == 0 || nl >= sizeof(nbuf))
                return FALSE;
            memcpy(nbuf, p, nl);
            nbuf[nl] = '\0';
            pkind = PEEP_RES_MAX;
        } else if (strncmp(rhs, "v(", 2) == 0) {
            const char *p = rhs + 2;
            const char *rp = strchr(p, ')');
            if (!rp || rp[1] != '[')
                return FALSE;
            size_t nl = (size_t)(rp - p);
            if (nl == 0 || nl >= sizeof(nbuf))
                return FALSE;
            memcpy(nbuf, p, nl);
            nbuf[nl] = '\0';
            const char * tail = rp + 1;
            if (strcmp(tail, "[0]") == 0) {
                pkind = PEEP_RES_0;
            } else {
                char expected[128];
                snprintf(expected, sizeof(expected), "[length(v(%s))-1]", nbuf);
                if (strcmp(tail, expected) != 0)
                    return FALSE;
                pkind = PEEP_RES_1;
            }
        } else {
            return FALSE;
        }
        int eq = peep_lookup_ckt_eq(ckt, nbuf, FALSE);
        if (eq < 1)
            return FALSE;
        if (*inout_shared_eq > 0 && *inout_shared_eq != eq)
            return FALSE;
        *inout_shared_eq = eq;
        *out_kind = pkind;
        *out_eq = eq;
        *out_sign = 1.0;
        return TRUE;
    }
    return FALSE;
}

static bool
control_try_peephole_probe(struct control *ch, struct control **out_next)
{
    if (!ch || ch->co_type != CO_STATEMENT || ch->co_peep_kind == 255)
        return FALSE;

    static int env_checked = 0, probe_disabled = 0;
    if (!env_checked) {
        probe_disabled = (getenv("NGSPICE_NO_PROBE_FAST") != NULL) ? 1 : 0;
        env_checked = 1;
    }
    if (probe_disabled || cp_debug || cp_echo || ft_nutmeg || dbs != NULL ||
        !cp_csep || cp_csep[0] != ';' || cp_csep[1] != '\0' ||
        !ft_curckt || !ft_curckt->ci_ckt || ft_curckt->ci_meas != NULL)
    {
        return FALSE;
    }

    if (!ch->co_fast_checked)
        control_prepare_fast_stmt(ch);
    int anal_kind = (int)ch->co_peep_kind;
    if (anal_kind < 1 || anal_kind > 3)
        return FALSE;

    struct save_info *saves = NULL;
    if (ft_getSaves(&saves) != 0)
        return FALSE;

    CKTcircuit *ckt = ft_curckt->ci_ckt;
    if (ckt->CKTsenInfo || ckt->CKTkeepOpInfo)
        return FALSE;
#ifdef XSPICE
    if (ckt->evt && ckt->evt->counts.num_insts != 0)
        return FALSE;
#endif
    struct variable *sim_status_var = NULL;
    for (struct variable *v = variables; v; v = v->va_next) {
        if (eq(v->va_name, "plainlet") && v->va_type == CP_BOOL)
            return FALSE;
        if (anal_kind == 3 && eq(v->va_name, "autostop") && v->va_type == CP_BOOL)
            return FALSE;
        if (eq(v->va_name, "sim_status") && v->va_type == CP_NUM)
            sim_status_var = v;
    }

    PeepProbeTarget targets[6];
    int n_lets = 0;
    int shared_eq = 0;
    struct control *cur = ch->co_next;
    struct control *after_destroy = NULL;

    uint64_t cur_ckt_id  = ng_fe_obj_get_ckt_id(ckt);
    uint64_t cur_plot_id = plot_cur ? ng_fe_obj_get_plot_id(plot_cur) : 0;

    bool have_cached_rhs = (cur_ckt_id != 0 && ch->co_peep_ckt_id == cur_ckt_id &&
                            !ckt->CKTtopologyDirty &&
                            ch->co_peep_nlets >= 1 && ch->co_peep_nlets <= 6 &&
                            ch->co_peep_after_destroy != NULL);

    if (have_cached_rhs && plot_cur != NULL && cur_plot_id != 0 && ch->co_peep_plot_id == cur_plot_id) {
        n_lets = (int)ch->co_peep_nlets;
        shared_eq = ch->co_peep_shared_eq;
        after_destroy = ch->co_peep_after_destroy;
        bool fast_lhs_ok = TRUE;
        for (int li = 0; li < n_lets; li++) {
            struct dvec *lv = ch->co_peep_lhs_vec[li];
            struct dvec *iv = ch->co_peep_idx_vec[li];
            uint64_t lv_id  = ch->co_peep_lhs_id[li];
            uint64_t iv_id  = ch->co_peep_idx_id[li];
            if (!lv || !lv_id || ng_fe_obj_get_dvec_id(lv) != lv_id ||
                !(lv->v_flags & VF_PERMANENT) || lv->v_link2 || !isreal(lv) || !lv->v_realdata)
            {
                fast_lhs_ok = FALSE;
                break;
            }
            int idx = ch->co_peep_fixed_idx[li];
            bool has_idx = FALSE;
            if (iv != NULL) {
                if (!iv_id || ng_fe_obj_get_dvec_id(iv) != iv_id ||
                    !(iv->v_flags & VF_PERMANENT) ||
                    iv->v_link2 || !isreal(iv) || iv->v_length != 1 || !iv->v_realdata)
                {
                    fast_lhs_ok = FALSE;
                    break;
                }
                idx = (int)floor(iv->v_realdata[0] + 0.5);
                if (idx < 0 || idx >= lv->v_length) {
                    fast_lhs_ok = FALSE;
                    break;
                }
                has_idx = TRUE;
            } else if (idx >= 0) {
                if (idx >= lv->v_length) {
                    fast_lhs_ok = FALSE;
                    break;
                }
                has_idx = TRUE;
            } else if (lv->v_alloc_length < 1 || lv->v_alloc_length > 2) {
                fast_lhs_ok = FALSE;
                break;
            }
            targets[li].vec     = lv;
            targets[li].has_idx = has_idx;
            targets[li].idx     = (idx >= 0) ? idx : 0;
            targets[li].kind    = (int)ch->co_peep_tkind[li];
            targets[li].eq_num  = ch->co_peep_teq[li];
            targets[li].sign    = ch->co_peep_tsign[li];
            targets[li].defer_br[0] = '\0';
        }
        if (fast_lhs_ok)
            goto peep_run_direct;
    }

    if (have_cached_rhs) {
        n_lets = (int)ch->co_peep_nlets;
        shared_eq = ch->co_peep_shared_eq;
        after_destroy = ch->co_peep_after_destroy;
        for (int li = 0; li < n_lets; li++) {
            if (!cur || cur->co_type != CO_STATEMENT || !cur->co_text || !cur->co_text->wl_next)
                return FALSE;
            char lhs_buf[256];
            size_t lpos = 0;
            bool seen_eq = FALSE;
            for (const wordlist *w = cur->co_text->wl_next; w; w = w->wl_next) {
                const char *sw = w->wl_word;
                if (!sw)
                    return FALSE;
                const char *eqp = strchr(sw, '=');
                if (!eqp) {
                    if (lpos > 0) {
                        if (lpos + 2 >= sizeof(lhs_buf)) return FALSE;
                        lhs_buf[lpos++] = ' ';
                    }
                    size_t wlen = 0;
                    if (!control_expand_word_fast(sw, lhs_buf + lpos, sizeof(lhs_buf) - lpos, &wlen))
                        return FALSE;
                    lpos += wlen;
                } else {
                    if (eqp > sw) {
                        char part[192];
                        size_t plen = (size_t)(eqp - sw);
                        if (plen >= sizeof(part))
                            return FALSE;
                        memcpy(part, sw, plen);
                        part[plen] = '\0';
                        if (lpos > 0) {
                            if (lpos + 2 >= sizeof(lhs_buf)) return FALSE;
                            lhs_buf[lpos++] = ' ';
                        }
                        size_t wlen = 0;
                        if (!control_expand_word_fast(part, lhs_buf + lpos, sizeof(lhs_buf) - lpos, &wlen))
                            return FALSE;
                        lpos += wlen;
                    }
                    lhs_buf[lpos] = '\0';
                    seen_eq = TRUE;
                    break;
                }
            }
            if (!seen_eq || lpos == 0)
                return FALSE;
            if (!com_let_resolve_fast_lhs(lhs_buf, &targets[li].vec,
                                          &targets[li].has_idx, &targets[li].idx))
            {
                return FALSE;
            }
            targets[li].kind   = (int)ch->co_peep_tkind[li];
            targets[li].eq_num = ch->co_peep_teq[li];
            targets[li].sign   = ch->co_peep_tsign[li];
            targets[li].defer_br[0] = '\0';
            cur = cur->co_next;
        }
    } else {
        while (cur && cur->co_type == CO_STATEMENT && cur->co_text && cur->co_text->wl_word) {
            const char *w0 = cur->co_text->wl_word;
            if (strcasecmp(w0, "let") != 0)
                break;
            if (n_lets >= 6 || !cur->co_text->wl_next)
                return FALSE;

            /* Split raw 'let' words into LHS words and RHS words around '=' */
            char lhs_buf[256];
            size_t lpos = 0;
            char rhs_raw[256];
            bool seen_eq = FALSE;
            size_t rpos = 0;

            for (const wordlist *w = cur->co_text->wl_next; w; w = w->wl_next) {
                const char *sw = w->wl_word;
                if (!sw)
                    return FALSE;
                if (!seen_eq) {
                    const char *eqp = strchr(sw, '=');
                    if (!eqp) {
                        if (lpos > 0) {
                            if (lpos + 2 >= sizeof(lhs_buf)) return FALSE;
                            lhs_buf[lpos++] = ' ';
                        }
                        size_t wlen = 0;
                        if (!control_expand_word_fast(sw, lhs_buf + lpos, sizeof(lhs_buf) - lpos, &wlen))
                            return FALSE;
                        lpos += wlen;
                    } else {
                        if (eqp > sw) {
                            char part[192];
                            size_t plen = (size_t)(eqp - sw);
                            if (plen >= sizeof(part))
                                return FALSE;
                            memcpy(part, sw, plen);
                            part[plen] = '\0';
                            if (lpos > 0) {
                                if (lpos + 2 >= sizeof(lhs_buf)) return FALSE;
                                lhs_buf[lpos++] = ' ';
                            }
                            size_t wlen = 0;
                            if (!control_expand_word_fast(part, lhs_buf + lpos, sizeof(lhs_buf) - lpos, &wlen))
                                return FALSE;
                            lpos += wlen;
                        }
                        lhs_buf[lpos] = '\0';
                        seen_eq = TRUE;
                        const char *after = eqp + 1;
                        while (*after) {
                            if (*after != ' ' && *after != '\t') {
                                if (rpos + 1 >= sizeof(rhs_raw)) return FALSE;
                                rhs_raw[rpos++] = (char)tolower_c((unsigned char)*after);
                            }
                            after++;
                        }
                    }
                } else {
                    while (*sw) {
                        if (*sw != ' ' && *sw != '\t') {
                            if (rpos + 1 >= sizeof(rhs_raw)) return FALSE;
                            rhs_raw[rpos++] = (char)tolower_c((unsigned char)*sw);
                        }
                        sw++;
                    }
                }
            }
            if (!seen_eq || lpos == 0 || rpos == 0)
                return FALSE;
            rhs_raw[rpos] = '\0';

            if (!peep_parse_rhs_probe(anal_kind, rhs_raw, ckt, &shared_eq,
                                      &targets[n_lets].kind, &targets[n_lets].eq_num,
                                      &targets[n_lets].sign, targets[n_lets].defer_br))
            {
                return FALSE;
            }
            if (!com_let_resolve_fast_lhs(lhs_buf, &targets[n_lets].vec,
                                          &targets[n_lets].has_idx, &targets[n_lets].idx))
            {
                return FALSE;
            }
            n_lets++;
            cur = cur->co_next;
        }

        if (n_lets < 1 || !cur || cur->co_type != CO_STATEMENT || !cur->co_text || !cur->co_text->wl_word)
            return FALSE;
        if (strcasecmp(cur->co_text->wl_word, "destroy") != 0 ||
            !cur->co_text->wl_next || cur->co_text->wl_next->wl_next != NULL)
        {
            return FALSE;
        }
        char darg[64];
        peep_compact_nospace(cur->co_text->wl_next, darg, sizeof(darg));
        if (strcmp(darg, "$curplot") != 0 && strcmp(darg, "{$curplot}") != 0)
            return FALSE;

        after_destroy = cur->co_next;
        bool any_deferred = FALSE;
        for (int li = 0; li < n_lets; li++) {
            if (targets[li].eq_num < 0)
                any_deferred = TRUE;
        }
        if (!ckt->CKTtopologyDirty && !any_deferred && cur_ckt_id != 0) {
            ch->co_peep_nlets = (unsigned char)n_lets;
            ch->co_peep_shared_eq = shared_eq;
            struct control *lcur = ch->co_next;
            bool all_lhs_cacheable = (plot_cur != NULL);
            for (int li = 0; li < n_lets; li++) {
                ch->co_peep_tkind[li] = (unsigned char)targets[li].kind;
                ch->co_peep_teq[li]   = targets[li].eq_num;
                ch->co_peep_tsign[li] = targets[li].sign;
                ch->co_peep_lhs_vec[li] = targets[li].vec;
                ch->co_peep_lhs_id[li]  = (targets[li].vec && (targets[li].vec->v_flags & VF_PERMANENT))
                                          ? ng_fe_obj_track_dvec(targets[li].vec) : 0;
                if (!ch->co_peep_lhs_id[li])
                    all_lhs_cacheable = FALSE;
                ch->co_peep_idx_vec[li] = NULL;
                ch->co_peep_idx_id[li]  = 0;
                ch->co_peep_fixed_idx[li] = targets[li].has_idx ? targets[li].idx : -1;
                if (all_lhs_cacheable && targets[li].has_idx && lcur && lcur->co_text && lcur->co_text->wl_next) {
                    const char *raw_lhs = lcur->co_text->wl_next->wl_word;
                    const char *lb = raw_lhs ? strchr(raw_lhs, '[') : NULL;
                    const char *rb = lb ? strchr(lb + 1, ']') : NULL;
                    if (lb && rb && strncmp(lb + 1, "$&", 2) == 0 &&
                        (rb[1] == '\0' || rb[1] == '='))
                    {
                        char idx_raw[128], idx_exp[128];
                        size_t il = (size_t)(rb - (lb + 3));
                        size_t el = 0;
                        if (il > 0 && il < sizeof(idx_raw)) {
                            memcpy(idx_raw, lb + 3, il);
                            idx_raw[il] = '\0';
                            if (control_expand_word_fast(idx_raw, idx_exp, sizeof(idx_exp), &el)) {
                                struct dvec *iv = vec_get(idx_exp);
                                if (iv && (iv->v_flags & VF_PERMANENT) && !iv->v_link2 &&
                                    isreal(iv) && iv->v_length == 1 && iv->v_realdata)
                                {
                                    ch->co_peep_idx_vec[li] = iv;
                                    ch->co_peep_idx_id[li]  = ng_fe_obj_track_dvec(iv);
                                    if (!ch->co_peep_idx_id[li])
                                        all_lhs_cacheable = FALSE;
                                } else
                                    all_lhs_cacheable = FALSE;
                            } else {
                                all_lhs_cacheable = FALSE;
                            }
                        } else {
                            all_lhs_cacheable = FALSE;
                        }
                    } else if (lb && strchr(lb, '$') != NULL) {
                        all_lhs_cacheable = FALSE;
                    }
                }
                if (lcur) lcur = lcur->co_next;
            }
            ch->co_peep_plot_id = all_lhs_cacheable ? ng_fe_obj_ensure_plot_id(plot_cur) : 0;
            ch->co_peep_after_destroy = after_destroy;
            ch->co_peep_ckt_id = cur_ckt_id;
        }
    }

peep_run_direct:
    /* All LHS vectors and RHS node equations pre-validated! Execute direct-probe analysis. */
    ckt->CKTprobeOnlyMode = anal_kind;
    ckt->CKTprobeEq = shared_eq;
    ckt->CKTprobeRes0 = 0.0;
    ckt->CKTprobeRes1 = 0.0;
    ckt->CKTprobeResMax = 0.0;

    bool ran_ok = FALSE;
    int sim_st = 0;

    if (ch->co_direct_job_ready && ft_curckt->ci_defTask &&
        (!ft_curckt->ci_curOpt || ft_curckt->ci_curOpt == ft_curckt->ci_defOpt))
    {
        static int s_types_init = 0, s_op_type = -1, s_ac_type = -1, s_tr_type = -1;
        if (!s_types_init) {
            s_op_type = ft_find_analysis("DCOP");
            if (s_op_type < 0) s_op_type = ft_find_analysis("OP");
            s_ac_type = ft_find_analysis("AC");
            s_tr_type = ft_find_analysis("TRAN");
            s_types_init = 1;
        }
        int jtype = (anal_kind == 1) ? s_op_type : ((anal_kind == 2) ? s_ac_type : s_tr_type);
        if (jtype >= 0) {
            TSKtask stack_task = *(const TSKtask *)ft_curckt->ci_defTask;
            JOB op_job;
            ACAN ac_job;
            TRANan tr_job;
            if (anal_kind == 1) {
                memset(&op_job, 0, sizeof(op_job));
                op_job.JOBtype = jtype;
                op_job.JOBname = "Operating Point";
                stack_task.jobs = &op_job;
            } else if (anal_kind == 2) {
                memset(&ac_job, 0, sizeof(ac_job));
                ac_job.JOBtype = jtype;
                ac_job.JOBname = "AC Analysis";
                ac_job.ACstepType = ch->co_ac_step_type;
                ac_job.ACnumberSteps = ch->co_ac_nsteps;
                ac_job.ACstartFreq = ch->co_ac_fstart;
                ac_job.ACstopFreq = ch->co_ac_fstop;
                stack_task.jobs = (JOB *)&ac_job;
            } else {
                memset(&tr_job, 0, sizeof(tr_job));
                tr_job.JOBtype = jtype;
                tr_job.JOBname = "Transient Analysis";
                tr_job.TRANstep = ch->co_tr_tstep;
                tr_job.TRANfinalTime = ch->co_tr_tstop;
                stack_task.jobs = (JOB *)&tr_job;
            }

            NIresetwarnmsg();
            ft_setflag = TRUE;
            ft_intrpt = FALSE;
            ft_curckt->ci_inprogress = TRUE;
#if NGSPICE_OPT_GENERAL
            int was_warm = ckt->CKThasWarmDcOp;
            long it0 = (anal_kind == 1 && ckt->CKTstat) ? ckt->CKTstat->STATnumIter : 0;
            double t_job0 = pvt_prof_active() ? pvt_prof_now() : 0.0;
#endif
            int job_err = CKTdoJob(ckt, 1, &stack_task);
#if NGSPICE_OPT_GENERAL
            if (s_pvt_prof_en > 0) {
                double dt = pvt_prof_now() - t_job0;
                if (anal_kind == 1) {
                    long dit = ckt->CKTstat ? (ckt->CKTstat->STATnumIter - it0) : 0;
                    if (was_warm) { s_pvt_op_warm_s += dt; s_pvt_op_warm_n++; s_pvt_op_warm_iters += dit; }
                    else          { s_pvt_op_cold_s += dt; s_pvt_op_cold_n++; s_pvt_op_cold_iters += dit; }
                } else if (anal_kind == 2) {
                    s_pvt_ac_s += dt; s_pvt_ac_n++;
                } else if (anal_kind == 3) {
                    s_pvt_tran_s += dt; s_pvt_tran_n++;
                }
            }
#endif
            ft_curckt->ci_inprogress = FALSE;
            ft_curckt->ci_runonce = TRUE;
            ft_setflag = FALSE;

            sim_st = (job_err == OK || job_err == E_PAUSE) ? 0 : 1;
            if (sim_status_var)
                sim_status_var->va_num = sim_st;
            else
                cp_vset("sim_status", CP_NUM, &sim_st);
            ran_ok = TRUE;
        }
    }

    if (!ran_ok) {
        ran_ok = docommand_try_fast(ch);
        if (ran_ok) {
            for (struct variable *v = variables; v; v = v->va_next) {
                if (eq(v->va_name, "sim_status") && v->va_type == CP_NUM) {
                    sim_st = v->va_num;
                    break;
                }
            }
        }
    }

    ckt->CKTprobeOnlyMode = 0;
    ckt->CKTprobeEq = 0;

    if (!ran_ok || sim_st != 0)
        return FALSE;

    bool had_defer_resolved = FALSE;
    for (int m = 0; m < n_lets; m++) {
        if (targets[m].eq_num == -2 && targets[m].defer_br[0] != '\0') {
            targets[m].eq_num = peep_lookup_ckt_eq(ckt, targets[m].defer_br, TRUE);
            if (targets[m].eq_num < 0)
                targets[m].eq_num = 0;
            had_defer_resolved = TRUE;
        }
        double val = 0.0;
        switch (targets[m].kind) {
        case PEEP_OP_VAL:
            val = (targets[m].eq_num <= 0) ? 0.0
                  : targets[m].sign * ckt->CKTrhsOld[targets[m].eq_num];
            break;
        case PEEP_RES_0:
            val = ckt->CKTprobeRes0;
            break;
        case PEEP_RES_1:
            val = ckt->CKTprobeRes1;
            break;
        case PEEP_RES_MAX:
            val = ckt->CKTprobeResMax;
            break;
        default:
            break;
        }
        struct dvec *vd = targets[m].vec;
        if (targets[m].has_idx) {
            vd->v_realdata[targets[m].idx] = val;
        } else {
            vd->v_length = 1;
            vd->v_numdims = 1;
            vd->v_dims[0] = 1;
            vd->v_realdata[0] = val;
        }
        vd->v_minsignal = 0.0;
        vd->v_maxsignal = 0.0;
        vd->v_scale = NULL;
    }
    if (had_defer_resolved && !ckt->CKTtopologyDirty) {
        uint64_t post_ckt_id = ng_fe_obj_get_ckt_id(ckt);
        if (post_ckt_id != 0) {
            ch->co_peep_nlets = (unsigned char)n_lets;
            ch->co_peep_shared_eq = shared_eq;
            struct control *lcur = ch->co_next;
            bool all_lhs_cacheable = (plot_cur != NULL);
            for (int li = 0; li < n_lets; li++) {
                ch->co_peep_tkind[li] = (unsigned char)targets[li].kind;
                ch->co_peep_teq[li]   = targets[li].eq_num;
                ch->co_peep_tsign[li] = targets[li].sign;
                ch->co_peep_lhs_vec[li] = targets[li].vec;
                ch->co_peep_lhs_id[li]  = (targets[li].vec && (targets[li].vec->v_flags & VF_PERMANENT))
                                          ? ng_fe_obj_track_dvec(targets[li].vec) : 0;
                if (!ch->co_peep_lhs_id[li])
                    all_lhs_cacheable = FALSE;
                ch->co_peep_idx_vec[li] = NULL;
                ch->co_peep_idx_id[li]  = 0;
                ch->co_peep_fixed_idx[li] = targets[li].has_idx ? targets[li].idx : -1;
                if (all_lhs_cacheable && targets[li].has_idx && lcur && lcur->co_text && lcur->co_text->wl_next) {
                    const char *raw_lhs = lcur->co_text->wl_next->wl_word;
                    const char *lb = raw_lhs ? strchr(raw_lhs, '[') : NULL;
                    const char *rb = lb ? strchr(lb + 1, ']') : NULL;
                    if (lb && rb && strncmp(lb + 1, "$&", 2) == 0 &&
                        (rb[1] == '\0' || rb[1] == '='))
                    {
                        char idx_raw[128], idx_exp[128];
                        size_t il = (size_t)(rb - (lb + 3));
                        size_t el = 0;
                        if (il > 0 && il < sizeof(idx_raw)) {
                            memcpy(idx_raw, lb + 3, il);
                            idx_raw[il] = '\0';
                            if (control_expand_word_fast(idx_raw, idx_exp, sizeof(idx_exp), &el)) {
                                struct dvec *iv = vec_get(idx_exp);
                                if (iv && (iv->v_flags & VF_PERMANENT) && !iv->v_link2 &&
                                    isreal(iv) && iv->v_length == 1 && iv->v_realdata)
                                {
                                    ch->co_peep_idx_vec[li] = iv;
                                    ch->co_peep_idx_id[li]  = ng_fe_obj_track_dvec(iv);
                                    if (!ch->co_peep_idx_id[li])
                                        all_lhs_cacheable = FALSE;
                                } else
                                    all_lhs_cacheable = FALSE;
                            } else {
                                all_lhs_cacheable = FALSE;
                            }
                        } else {
                            all_lhs_cacheable = FALSE;
                        }
                    } else if (lb && strchr(lb, '$') != NULL) {
                        all_lhs_cacheable = FALSE;
                    }
                }
                if (lcur) lcur = lcur->co_next;
            }
            ch->co_peep_plot_id = all_lhs_cacheable ? ng_fe_obj_ensure_plot_id(plot_cur) : 0;
            ch->co_peep_after_destroy = after_destroy;
            ch->co_peep_ckt_id = post_ckt_id;
        }
    }

    ng_skip_vlink2_gc = 1;
    *out_next = after_destroy;
    return TRUE;
}
#endif

static char *doblock(struct control *bl, int *num);
#include "control_par_foreach.h"


/* Note that we only do io redirection when we get to here - we also
 * postpone some other things until now.  */
static void
docommand(wordlist *wlist)
{
    wordlist *rwlist;

    if (cp_debug) {
        printf("docommand ");
        wl_print(wlist, stdout);
        putc('\n', stdout);
    }

    /* Do all the things that used to be done by cshpar when the line
     * was read...  */
    wlist = cp_variablesubst(wlist);

    if (!wlist || !wlist->wl_word)
        return;

    pwlist(wlist, "After variable substitution");

    wlist = cp_bquote(wlist);
    pwlist(wlist, "After backquote substitution");

    /* Do not expand braces after command circbyline, keep them intact */
    if (!eq(wlist->wl_word, "circbyline"))
        wlist = cp_doglob(wlist);
    pwlist(wlist, "After globbing");

    pwlist_echo(wlist, "Becomes >");

    if (!wlist || !wlist->wl_word) /*CDHW need to free wlist in second case? CDHW*/
        return;

    /* Now loop through all of the commands given. */
    rwlist = wlist;
    while (wlist) {

        char *s;
        int i;
        struct comm *command;
        wordlist *nextc, *ee;

        nextc = wl_find(cp_csep, wlist);

        if (nextc == wlist) {   /* skip leading `;' */
            wlist = wlist->wl_next;
            continue;
        }

        /* Temporarily hide the rest of the command... */
        ee = wlist->wl_prev;
        wl_chop(nextc);
        wl_chop(wlist);

        /* And do the redirection. */
        cp_ioreset();
        for (i = 0; noredirect[i]; i++)
            if (eq(wlist->wl_word, noredirect[i]))
                break;
        if (!noredirect[i])
            if ((wlist = cp_redirect(wlist)) == NULL) {
                cp_ioreset();
                return;
            }

        s = wlist->wl_word;

        /* Look for the command in the command list. */
        for (i = 0; cp_coms[i].co_comname; i++)
            if (strcasecmp(cp_coms[i].co_comname, s) == 0)
                break;

        command = &cp_coms[i];

        /* Now give the user-supplied command routine a try... */
        if (!command->co_func && cp_oddcomm(s, wlist->wl_next))
            goto out;

        /* If it's not there, try it as a unix command. */
        if (!command->co_comname) {
            if (cp_dounixcom && cp_unixcom(wlist))
                goto out;
            fprintf(cp_err, "%s: no such command available in %s\n",
                    s, cp_program);
            goto out;

            /* If it hasn't been implemented */
        } else if (!command->co_func) {
            fprintf(cp_err, "%s: command is not implemented\n", s);
            goto out;
            /* If it's there but spiceonly, and this is nutmeg, error. */
        } else if (ft_nutmeg && command->co_spiceonly) {
            fprintf(cp_err, "%s: command available only in spice\n", s);
            goto out;
        }

        /* The command was a valid spice/nutmeg command. */
        {
            int nargs = wl_length(wlist->wl_next);
            if (nargs < command->co_minargs) {
                if (command->co_argfn &&
                    cp_getvar("interactive", CP_BOOL, NULL, 0)) {
                    command->co_argfn (wlist->wl_next, command);
                } else {
                    fprintf(cp_err, "%s: too few args.\n", s);
                }
            } else if (nargs > command->co_maxargs) {
                fprintf(cp_err, "%s: too many args.\n", s);
            } else {
                command->co_func (wlist->wl_next);
            }
        }

    out:
        wl_append(ee, wlist);
        wl_append(wlist, nextc);

        if (!ee)
            rwlist = wlist;

        wlist = nextc;
    }

    wl_free(rwlist);

    /* Do periodic sorts of things... */
    cp_periodic();

    cp_ioreset();
}


/* Execute a block.  There can be a number of return values from this routine.
 *  NORMAL indicates a normal termination
 *  BROKEN indicates a break -- if the caller is a breakable loop,
 *      terminate it, otherwise pass the break upwards
 *  CONTINUED indicates a continue -- if the caller is a continuable loop,
 *      continue, else pass the continue upwards
 *  Any other return code is considered a pointer to a string which is
 *      a label somewhere -- if this label is present in the block,
 *      goto it, otherwise pass it up. Note that this prevents jumping
 *      into a loop, which is good.
 *
 * Note that here is where we expand variables, ``, and globs for
 * controls.
 *
 * The 'num' argument is used by break n and continue n.  */
static char *
doblock(struct control *bl, int *num)
{
    struct control *ch, *cn = NULL;
    wordlist *wl, *wltmp;
    char *i, *wlword;
    int nn;

    nn = *num + 1; /*CDHW this is a guess... CDHW*/

    switch (bl->co_type) {
    case CO_WHILE:
        if (!bl->co_children) {
            fprintf(cp_err, "Warning: Executing empty 'while' block.\n"
                    "         (Use a label statement as a no-op "
                    "to suppress this warning.)\n");
        }
        while (bl->co_cond && cp_istrue(bl->co_cond)) {
            if (!bl->co_children) cp_periodic();  /*CDHW*/
            for (ch = bl->co_children; ch; ch = cn) {
                cn = ch->co_next;
#if NGSPICE_OPT_GENERAL
                if (control_try_peephole_probe(ch, &cn))
                    continue;
#endif
                i = doblock(ch, &nn);
                switch (*i) {

                case NORMAL:
                    break;

                case BROKEN:    /* Break. */
                    if (nn < 2) {
                        return (NORMAL_STR);
                    } else {
                        *num = nn - 1;
                        return (BROKEN_STR);
                    }

                case CONTINUED: /* Continue. */
                    if (nn < 2) {
                        cn = NULL;
                        break;
                    } else {
                        *num = nn - 1;
                        return (CONTINUED_STR);
                    }

                default:
                    cn = findlabel(i, bl->co_children);
                    if (!cn)
                        return (i);
                }
            }
        }
        break;

    case CO_DOWHILE:
        do {
            for (ch = bl->co_children; ch; ch = cn) {
                cn = ch->co_next;
#if NGSPICE_OPT_GENERAL
                if (control_try_peephole_probe(ch, &cn))
                    continue;
#endif
                i = doblock(ch, &nn);
                switch (*i) {

                case NORMAL:
                    break;

                case BROKEN:    /* Break. */
                    if (nn < 2) {
                        return (NORMAL_STR);
                    } else {
                        *num = nn - 1;
                        return (BROKEN_STR);
                    }

                case CONTINUED: /* Continue. */
                    if (nn < 2) {
                        cn = NULL;
                        break;
                    } else {
                        *num = nn - 1;
                        return (CONTINUED_STR);
                    }

                default:
                    cn = findlabel(i, bl->co_children);
                    if (!cn)
                        return (i);
                }
            }
        } while (bl->co_cond && cp_istrue(bl->co_cond));
        break;

    case CO_REPEAT:
        if (!bl->co_children) {
            fprintf(cp_err, "Warning: Executing empty 'repeat' block.\n");
            fprintf(cp_err, "         (Use a label statement as a no-op to suppress this warning.)\n");
        }
        if (!bl->co_timestodo) bl->co_timestodo = bl->co_numtimes;
        /*bl->co_numtimes: total repeat count
          bl->co_numtimes = -1: repeat forever
          bl->co_timestodo: remaining repeats*/
        while ((bl->co_timestodo > 0) ||
               (bl->co_timestodo == -1)) {
            if (!bl->co_children) cp_periodic();  /*CDHW*/
            if (bl->co_timestodo != -1) bl->co_timestodo--;
            /* loop through all stements inside rpeat ... end */
            for (ch = bl->co_children; ch; ch = cn) {
                cn = ch->co_next;
#if NGSPICE_OPT_GENERAL
                if (control_try_peephole_probe(ch, &cn))
                    continue;
#endif
                i = doblock(ch, &nn);
                switch (*i) {

                case NORMAL:
                    break;

                case BROKEN:    /* Break. */
                    /* before leaving repeat loop set remaining timestodo to 0 */
                    bl->co_timestodo = 0;
                    if (nn < 2) {
                        return (NORMAL_STR);
                    } else {
                        *num = nn - 1;
                        return (BROKEN_STR);
                    }

                case CONTINUED: /* Continue. */
                    if (nn < 2) {
                        cn = NULL;
                        break;
                    } else {
                        /* before leaving repeat loop set remaining timestodo to 0 */
                        bl->co_timestodo = 0;
                        *num = nn - 1;
                        return (CONTINUED_STR);
                    }

                default:
                    cn = findlabel(i, bl->co_children);

                    if (!cn) {
                        /* no label found inside repeat loop:
                           before leaving loop set remaining timestodo to 0 */
                        bl->co_timestodo = 0;
                        return (i);
                    }
                }
            }
        }
        break;

    case CO_IF:
        if (bl->co_cond && cp_istrue(bl->co_cond)) {
            for (ch = bl->co_children; ch; ch = cn) {
                cn = ch->co_next;
#if NGSPICE_OPT_GENERAL
                if (control_try_peephole_probe(ch, &cn))
                    continue;
#endif
                i = doblock(ch, &nn);
                if (*i > 2) {
                    cn = findlabel(i,
                                   bl->co_children);
                    if (!cn)
                        return (i);
                    else
                        tfree(i);
                } else if (*i != NORMAL) {
                    *num = nn;
                    return (i);
                }
            }
        } else {
            for (ch = bl->co_elseblock; ch; ch = cn) {
                cn = ch->co_next;
#if NGSPICE_OPT_GENERAL
                if (control_try_peephole_probe(ch, &cn))
                    continue;
#endif
                i = doblock(ch, &nn);
                if (*i > 2) {
                    cn = findlabel(i, bl->co_elseblock);
                    if (!cn)
                        return (i);
                } else if (*i != NORMAL) {
                    *num = nn;
                    return (i);
                }
            }
        }
        break;

    case CO_FOREACH:
#if NGSPICE_OPT_PAR_FOREACH && NGSPICE_OPT_GENERAL && defined(__linux__) && defined(USE_OMP)
        if (control_try_parallel_foreach(bl))
            break;
#endif
        wltmp = cp_variablesubst(cp_bquote(cp_doglob(wl_copy(bl->co_text))));
        for (wl = wltmp; wl; wl = wl->wl_next) {
            cp_vset(bl->co_foreachvar, CP_STRING, wl->wl_word);
            for (ch = bl->co_children; ch; ch = cn) {
                cn = ch->co_next;
#if NGSPICE_OPT_GENERAL
                if (control_try_peephole_probe(ch, &cn))
                    continue;
#endif
                i = doblock(ch, &nn);
                switch (*i) {

                case NORMAL:
                    break;

                case BROKEN:    /* Break. */
                    if (nn < 2) {
                        wl_free(wltmp);
                        return (NORMAL_STR);
                    } else {
                        *num = nn - 1;
                        wl_free(wltmp);
                        return (BROKEN_STR);
                    }

                case CONTINUED: /* Continue. */
                    if (nn < 2) {
                        cn = NULL;
                        break;
                    } else {
                        *num = nn - 1;
                        wl_free(wltmp);
                        return (CONTINUED_STR);
                    }

                default:
                    cn = findlabel(i, bl->co_children);
                    if (!cn) {
                        wl_free(wltmp);
                        return (i);
                    }
                }
            }
        }
        wl_free(wltmp);
        break;

    case CO_BREAK:
        if (bl->co_numtimes > 0) {
            *num = bl->co_numtimes;
            return (BROKEN_STR);
        } else {
            fprintf(cp_err, "Warning: break %d a no-op\n",
                    bl->co_numtimes);
            return (NORMAL_STR);
        }

    case CO_CONTINUE:
        if (bl->co_numtimes > 0) {
            *num = bl->co_numtimes;
            return (CONTINUED_STR);
        } else {
            fprintf(cp_err, "Warning: continue %d a no-op\n",
                    bl->co_numtimes);
            return (NORMAL_STR);
        }

    case CO_GOTO:
        wl = cp_variablesubst(cp_bquote(cp_doglob(wl_copy(bl->co_text))));
        wlword = wl->wl_word;
        wl->wl_word = NULL;
        wl_free(wl);
        return (wlword);

    case CO_LABEL:
        /* Do nothing. */
        cp_periodic();  /*CDHW needed to avoid lock-ups when loop contains only a label CDHW*/
        break;

    case CO_STATEMENT:
#if NGSPICE_OPT_GENERAL
        if (docommand_try_fast(bl))
            break;
#endif
        docommand(wl_copy(bl->co_text));
        break;

    case CO_UNFILLED:
        /* There was probably an error here... */
        fprintf(cp_err, "Warning: ignoring previous error\n");
        break;

    default:
        fprintf(cp_err,
                "doblock: Internal Error: bad block type %d\n",
                bl->co_type);
        return (NORMAL_STR);
    }
    return (NORMAL_STR);
}


/* Maxiumum number of cheverons used for the alternative prompt */
#define MAX_CHEVRONS    16

/* Get the alternate prompt.
   Number of chevrons indicates stack depth.
   Returns NULL when there is no alternate prompt.
   SJB 28th April 2005 */
char *
get_alt_prompt(void)
{
    int i = 0;
    static char buf[MAX_CHEVRONS + 2];  /* includes terminating space & null */
    struct control *c;

    /* If nothing on the command stack return NULL */
    if (cend[stackp] == NULL)
        return NULL;

    /* measure stack depth */
    for (c = cend[stackp]->co_parent; c; c = c->co_parent)
        i++;

    if (i == 0) {
        return NULL;
    }

    /* Avoid overflow of buffer and
       indicate when we've limited the chevrons by starting with a '+' */
    if (i > MAX_CHEVRONS) {
        i = MAX_CHEVRONS;
        buf[0] = '+';
    } else {
        buf[0] = '>';
    }

    /* return one chevron per command stack depth */
    {
        int j;
        for (j = 1; j < i; j++)
            buf[j] = '>';

        /* Add space and terminate */
        buf[j] = ' ';
        buf[j + 1] = '\0';
    }

    return buf;
} /* end of function get_alt_prompt */



/* Get a command. This does all the bookkeeping things like turning
 * command completion on and off...  */
static wordlist *
getcommand(char *string)
{
    wordlist *wlist;

    if (cp_debug) {
        fprintf(cp_err, "calling getcommand %s\n", string ? string : "");
    }

#if !defined(HAVE_GNUREADLINE) && !defined(HAVE_BSDEDITLINE)
    /* set cp_altprompt for use by the lexer - see parser/lexical.c */
    cp_altprompt = get_alt_prompt();
#else
    cp_cwait = TRUE;
#endif /* !defined(HAVE_GNUREADLINE) && !defined(HAVE_BSDEDITLINE) */

    wlist = cp_parse(string);
    cp_cwait = FALSE;
    if (cp_debug) {
        printf("getcommand ");
        wl_print(wlist, stdout);
        putc('\n', stdout);
    }
    return wlist;
}


/* va: TODO: free control structure(s) before overwriting (memory leakage) */
int
cp_evloop(char *string)
{
    wordlist *wlist, *ww, *freewl;
    struct control *x;
    char *i;

#define newblock                                                \
    do {                                                        \
        cend[stackp]->co_children = TMALLOC(struct control, 1); \
        ZERO(cend[stackp]->co_children, struct control);        \
        cend[stackp]->co_children->co_parent = cend[stackp];    \
        cend[stackp] = cend[stackp]->co_children;               \
        cend[stackp]->co_type = CO_UNFILLED;                    \
    } while(0)

    for (;;) {
        freewl = wlist = getcommand(string);
        if (wlist == NULL) { /* End of file or end of user input. */
            if (cend[stackp] && cend[stackp]->co_parent && !string) {
                cp_resetcontrol(TRUE);
                continue;
            }
            else {
                return (0);
            }
        }
        if ((wlist->wl_word == NULL) || (*wlist->wl_word == '\0')) {
            /* User just typed return. */
            wl_free(wlist); /* va, avoid memory leak */
            if (string) {
                return 1;
            }
            else {
                cp_event--;
                continue;
            }
        }

        /* Just a check... */
        for (ww = wlist; ww; ww = ww->wl_next) {
            if (!ww->wl_word) {
                fprintf(cp_err,
                        "cp_evloop: Internal Error: NULL word pointer\n");
                wl_free(wlist);
                continue;
            }
        }


        /* Add this to the control structure list. If cend->co_type is
         * CO_UNFILLED, the last line was the beginning of a block,
         * and this is the unfilled first statement.
         */
        /* va: TODO: free old structure and its content, before overwriting */
        if (cend[stackp] && (cend[stackp]->co_type != CO_UNFILLED)) {
            cend[stackp]->co_next = TMALLOC(struct control, 1);
            ZERO(cend[stackp]->co_next, struct control);
            cend[stackp]->co_next->co_prev = cend[stackp];
            cend[stackp]->co_next->co_parent = cend[stackp]->co_parent;
            cend[stackp] = cend[stackp]->co_next;
        } else if (!cend[stackp]) {
            control[stackp] = cend[stackp] = TMALLOC(struct control, 1);
            ZERO(cend[stackp], struct control);
        }

        if (eq(wlist->wl_word, "while")) {
            cend[stackp]->co_type = CO_WHILE;
            cend[stackp]->co_cond = wl_copy(wlist->wl_next); /* va, wl_copy */
            if (!cend[stackp]->co_cond) {
                fprintf(stderr,
                        "Error: missing while condition, 'false' will be assumed.\n");
            }
            newblock;
        } else if (eq(wlist->wl_word, "dowhile")) {
            cend[stackp]->co_type = CO_DOWHILE;
            cend[stackp]->co_cond = wl_copy(wlist->wl_next); /* va, wl_copy */
            if (!cend[stackp]->co_cond) {
                /* va: prevent misinterpretation as trigraph sequence with \-sign */
                fprintf(stderr,
                        "Error: missing dowhile condition, '?\?\?' will be assumed.\n");
            }
            newblock;
        } else if (eq(wlist->wl_word, "repeat")) {
            cend[stackp]->co_type = CO_REPEAT;
            if (!wlist->wl_next) {
                cend[stackp]->co_numtimes = -1;
            } else {
                char *s = "1";
                double val;

                struct wordlist *t;  /*CDHW*/
                /*CDHW wlist = cp_variablesubst(cp_bquote(cp_doglob(wl_copy(wlist)))); Wrong order? Leak? CDHW*/
                t = cp_doglob(cp_bquote(cp_variablesubst(wl_copy(wlist)))); /*CDHW leak from cp_doglob? */

                if (!t->wl_next) {
                    fprintf(cp_err, "Error: Undefined number after command 'repeat', assume 1\n");
                }
                else
                    s = t->wl_next->wl_word;

                if (ft_numparse(&s, FALSE, &val) > 0) {
                    /* Can be converted to int */
                    if (val < 0) {
                        fprintf(cp_err,
                                "Error: can't repeat a negative number of times\n");
                        val = 0.0;
                    }
                    cend[stackp]->co_numtimes = (int) val;
                }
                else {
                    fprintf(cp_err,
                            "Error: bad repeat argument %s\n",
                            t->wl_next->wl_word); /* CDHW */
                }
                wl_free(t);
                t = NULL;  /* CDHW */
            }
            newblock;

        } else if (eq(wlist->wl_word, "if")) {
            cend[stackp]->co_type = CO_IF;
            cend[stackp]->co_cond = wl_copy(wlist->wl_next); /* va, wl_copy */
            if (!cend[stackp]->co_cond) {
                fprintf(stderr,
                        "Error: missing if condition.\n");
            }
            newblock;

        } else if (eq(wlist->wl_word, "foreach")) {
            cend[stackp]->co_type = CO_FOREACH;
            if (wlist->wl_next) {
                wlist = wlist->wl_next;
                cend[stackp]->co_foreachvar =
                    copy(wlist->wl_word);
                wlist = wlist->wl_next;
            }
            else {
                fprintf(stderr,
                        "Error: missing foreach variable.\n");
                wl_free(wlist);
                continue;
            }
            wlist = cp_doglob(wlist);
            cend[stackp]->co_text = wl_copy(wlist);
            newblock;
        } else if (eq(wlist->wl_word, "label")) {
            cend[stackp]->co_type = CO_LABEL;
            if (wlist->wl_next) {
                cend[stackp]->co_text = wl_copy(wlist->wl_next);
                /* I think of everything, don't I? */
                cp_addkword(CT_LABEL, wlist->wl_next->wl_word);
                if (wlist->wl_next->wl_next)
                    fprintf(cp_err,
                            "Warning: ignored extra junk after label.\n");
            } else {
                fprintf(stderr, "Error: missing label.\n");
            }

        } else if (eq(wlist->wl_word, "goto")) {
            /* Incidentally, this won't work if the values 1 and 2 ever get
             * to be valid character pointers -- I think it's reasonably
             * safe to assume they aren't...  */
            cend[stackp]->co_type = CO_GOTO;
            if (wlist->wl_next) {
                cend[stackp]->co_text = wl_copy(wlist->wl_next);
                if (wlist->wl_next->wl_next)
                    fprintf(cp_err,
                            "Warning: ignored extra junk after goto.\n");
            } else {
                fprintf(stderr, "Error: missing label.\n");
            }
        } else if (eq(wlist->wl_word, "continue")) {
            cend[stackp]->co_type = CO_CONTINUE;
            if (wlist->wl_next) {
                cend[stackp]->co_numtimes = scannum(wlist->wl_next->wl_word);
                if (wlist->wl_next->wl_next)
                    fprintf(cp_err,
                            "Warning: ignored extra junk after continue %d.\n",
                            cend[stackp]->co_numtimes);
            } else {
                cend[stackp]->co_numtimes = 1;
            }
        } else if (eq(wlist->wl_word, "break")) {
            cend[stackp]->co_type = CO_BREAK;
            if (wlist->wl_next) {
                cend[stackp]->co_numtimes = scannum(wlist->wl_next->wl_word);
                if (wlist->wl_next->wl_next)
                    fprintf(cp_err,
                            "Warning: ignored extra junk after break %d.\n",
                            cend[stackp]->co_numtimes);
            } else {
                cend[stackp]->co_numtimes = 1;
            }
        } else if (eq(wlist->wl_word, "end")) {
            /* Throw away this thing if not in a block. */
            if (!cend[stackp]->co_parent) {
                fprintf(stderr, "Error: no block to end.\n");
                cend[stackp]->co_type = CO_UNFILLED;
            } else if (cend[stackp]->co_prev) {
                cend[stackp]->co_prev->co_next = NULL;
                x = cend[stackp];
                cend[stackp] = cend[stackp]->co_parent;
                tfree(x);
                x = NULL;
            } else {
                x = cend[stackp];
                cend[stackp] = cend[stackp]->co_parent;
                cend[stackp]->co_children = NULL;
                tfree(x);
                x = NULL;
            }
        } else if (eq(wlist->wl_word, "else")) {
            if (!cend[stackp]->co_parent ||
                    (cend[stackp]->co_parent->co_type != CO_IF)) {
                fprintf(stderr, "Error: misplaced else.\n");
                cend[stackp]->co_type = CO_UNFILLED;
            } else {
                if (cend[stackp]->co_prev)
                    cend[stackp]->co_prev->co_next = NULL;
                else
                    cend[stackp]->co_parent->co_children = NULL;
                cend[stackp]->co_parent->co_elseblock = cend[stackp];
                cend[stackp]->co_prev = NULL;
            }
        } else {
            cend[stackp]->co_type = CO_STATEMENT;
            cend[stackp]->co_text = wl_copy(wlist);
        }

        if (!cend[stackp]->co_parent) {
            x = cend[stackp];
            /* We have to toss this do-while loop in here so
             * that gotos at the top level will work.
             */
            do {
                int nn = 0; /* CDHW */
                i = doblock(x, &nn);
                switch (*i) {
                case NORMAL:
                    break;
                case BROKEN:
                    fprintf(cp_err,
                            "Error: break not in loop or too many break levels given\n");
                    break;
                case CONTINUED:
                    fprintf(cp_err,
                            "Error: continue not in loop or too many continue levels given\n");
                    break;
                default:
                    x = findlabel(i, control[stackp]);
                    if (!x)
                        fprintf(cp_err, "Error: label %s not found\n", i);
                    tfree(i);
                }
                if (x)
                    x = x->co_next;
            } while (x);
        }
        wl_free(freewl);
        if (string)
            return (1); /* The return value is irrelevant. */
    } /* end of unconditional loop */
} /* end of function cp_evloop */


/* This blows away the control structures... */
void cp_resetcontrol(bool warn)
{
    if (warn) {
        fprintf(cp_err, "Warning: clearing control structures\n");
        if (cend[stackp] && cend[stackp]->co_parent)
            fprintf(cp_err, "Warning: EOF before block terminated\n");
    }
    /* free the control structures */
    cp_free_control();
    control[0] = cend[0] = NULL;
    stackp = 0;
    cp_kwswitch(CT_LABEL, NULL);
}


/* Push or pop a new control structure set... */
void
cp_popcontrol(void)
{
    if (cp_debug)
        fprintf(cp_err, "pop: stackp: %d -> %d\n", stackp, stackp - 1);
    if (stackp < 1) {
        fprintf(cp_err, "cp_popcontrol: Internal Error: stack empty\n");
    } else {
        /* va: free unused control structure */
        ctl_free(control[stackp]);
        stackp--;
    }
}


void
cp_pushcontrol(void)
{
    if (cp_debug)
        fprintf(cp_err, "push: stackp: %d -> %d\n", stackp, stackp + 1);
    if (stackp > CONTROLSTACKSIZE - 2) {
        fprintf(cp_err, "Error: stack overflow -- max depth = %d\n",
                CONTROLSTACKSIZE);
        stackp = 0;
    } else {
        stackp++;
        control[stackp] = cend[stackp] = NULL;
    }
}


/* And this returns to the top level (for use in the interrupt handlers). */
void
cp_toplevel(void)
{
    stackp = 0;
    if (cend[stackp])
        while (cend[stackp]->co_parent)
            cend[stackp] = cend[stackp]->co_parent;
}


/* va: This totally frees the control structures */
static void
cp_free_control(void)
{
    int i;

    /* Free the control structures */
    for (i = stackp; i >= 0; i--) {
        ctl_free(control[i]);
    }

    control[0] = cend[0] = NULL;
    stackp = 0;
}
