/*
 * ms_dig_part.c -- Mixed-signal standard-cell digital partitioner (exp_fast).
 *
 * Replaces recognised GF180MCU 7-track 5V standard cells (functions, pin caps
 * and timing taken from the PDK Liberty files, see ms_dig_gf180_lib.h) by
 * XSPICE event-driven digital primitives, so that purely digital nets and
 * their MOSFETs leave the analog MNA matrix.  Nets that touch any analog
 * element, or that the deck saves / prints / references, keep an adc_bridge
 * (with the Liberty input-pin capacitance) or a dac_bridge (with the Liberty
 * output transition time) at the analog/digital boundary.
 *
 * Only active in exp_fast mode (option exp_fast=1 / NGSPICE_EXP_FAST=1);
 * disabled with NGSPICE_NO_MSD.
 */

#include "ngspice/ngspice.h"
#include "ngspice/opt_config.h"
#include "ngspice/cpdefs.h"
#include "ngspice/fteext.h"
#include "ngspice/inpdefs.h"
#include "ngspice/wordlist.h"
#include "inpcom.h"
#include "mna_compiler.h"
#include "ms_dig_part.h"

#if NGSPICE_OPT_MSD_LIBERTY
#include "ms_dig_gf180_lib.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------------- */
/* Small helpers                                                             */
/* ------------------------------------------------------------------------- */

static int
msd_ci_eq_n(const char *a, size_t an, const char *b)
{
    size_t bn = strlen(b);
    if (an != bn)
        return 0;
    for (size_t i = 0; i < an; i++)
        if (tolower((unsigned char)a[i]) != tolower((unsigned char)b[i]))
            return 0;
    return 1;
}

static int
msd_ci_prefix(const char *a, const char *b, size_t n)
{
    for (size_t i = 0; i < n; i++)
        if (tolower((unsigned char)a[i]) != tolower((unsigned char)b[i]))
            return 0;
    return 1;
}

static int
msd_is_sep(char c)
{
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == ',' ||
           c == '(' || c == ')' || c == '=' || c == '[' || c == ']' ||
           c == '{' || c == '}' || c == '\'' || c == '"';
}

/* whitespace-only tokenizer (A-lines keep '[' and ']' as their own tokens) */
static int
msd_split_ws(const char *s, const char **tp, size_t *tl, int max)
{
    int n = 0;
    while (*s) {
        while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n')
            s++;
        if (!*s)
            break;
        const char *b = s;
        while (*s && *s != ' ' && *s != '\t' && *s != '\r' && *s != '\n')
            s++;
        if (n < max) {
            tp[n] = b;
            tl[n] = (size_t)(s - b);
        }
        n++;
    }
    return n;
}

static char *
msd_dup_n(const char *s, size_t n)
{
    char *r = TMALLOC(char, n + 1);
    memcpy(r, s, n);
    r[n] = '\0';
    return r;
}

/* ------------------------------------------------------------------------- */
/* String -> int open-addressing hash map                                    */
/* ------------------------------------------------------------------------- */

typedef struct {
    char  **keys;
    int    *vals;
    size_t  cap;
    size_t  cnt;
} MsdMap;

static unsigned long long
msd_hash(const char *s, size_t n)
{
    unsigned long long h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (unsigned char)s[i];
        h *= 1099511628211ULL;
    }
    return h ^ (h >> 29);
}

static void
msd_map_init(MsdMap *m, size_t cap)
{
    size_t c = 64;
    while (c < cap * 2)
        c <<= 1;
    m->cap = c;
    m->cnt = 0;
    m->keys = TMALLOC(char *, c);
    m->vals = TMALLOC(int, c);
    for (size_t i = 0; i < c; i++) {
        m->keys[i] = NULL;
        m->vals[i] = -1;
    }
}

static void
msd_map_free(MsdMap *m)
{
    for (size_t i = 0; i < m->cap; i++)
        if (m->keys[i])
            tfree(m->keys[i]);
    tfree(m->keys);
    tfree(m->vals);
    m->cap = m->cnt = 0;
}

static size_t
msd_map_slot(const MsdMap *m, const char *k, size_t n)
{
    size_t mask = m->cap - 1;
    size_t i = (size_t)msd_hash(k, n) & mask;
    for (;;) {
        const char *kk = m->keys[i];
        if (!kk)
            return i;
        if (strncmp(kk, k, n) == 0 && kk[n] == '\0')
            return i;
        i = (i + 1) & mask;
    }
}

static void
msd_map_grow(MsdMap *m)
{
    MsdMap n2;
    msd_map_init(&n2, m->cap);
    for (size_t i = 0; i < m->cap; i++) {
        if (m->keys[i]) {
            size_t s = msd_map_slot(&n2, m->keys[i], strlen(m->keys[i]));
            n2.keys[s] = m->keys[i];
            n2.vals[s] = m->vals[i];
            n2.cnt++;
        }
    }
    tfree(m->keys);
    tfree(m->vals);
    *m = n2;
}

static int
msd_map_get(const MsdMap *m, const char *k, size_t n)
{
    size_t s = msd_map_slot(m, k, n);
    return m->keys[s] ? m->vals[s] : -1;
}

/* insert if absent; returns existing or new value */
static int
msd_map_put(MsdMap *m, const char *k, size_t n, int v)
{
    if ((m->cnt + 1) * 2 > m->cap)
        msd_map_grow(m);
    size_t s = msd_map_slot(m, k, n);
    if (m->keys[s])
        return m->vals[s];
    m->keys[s] = msd_dup_n(k, n);
    m->vals[s] = v;
    m->cnt++;
    return v;
}

static void
msd_map_set(MsdMap *m, const char *k, size_t n, int v)
{
    if ((m->cnt + 1) * 2 > m->cap)
        msd_map_grow(m);
    size_t s = msd_map_slot(m, k, n);
    if (!m->keys[s]) {
        m->keys[s] = msd_dup_n(k, n);
        m->cnt++;
    }
    m->vals[s] = v;
}

/* ------------------------------------------------------------------------- */
/* Library helpers                                                           */
/* ------------------------------------------------------------------------- */

static int
msd_lib_find(const char *name, size_t n)
{
    for (int i = 0; i < MSD_LIB_NCELLS; i++)
        if (msd_ci_eq_n(name, n, msd_lib_cells[i].name))
            return i;
    return -1;
}

static int
msd_lib_narc(const MsdLibCell *lc)
{
    return (lc->kind == 1 || lc->kind == 2) ? 4 : 1;
}

static int s_msd_has_uic = 1;
static int s_msd_rosc_non_uic = 0;

/* Evaluate fitted Liberty arc at supply vdd (V), input slew (ns), load (pF). */
static int
msd_lib_arc(const MsdLibCell *lc, int out_j, int arc, int edge,
            double vdd, double slew, double cpf, double *d_ns, double *t_ns)
{
    int narc = msd_lib_narc(lc);
    if (arc >= narc || out_j < 0 || out_j > 1 || lc->tim_off[out_j] < 0)
        return 0;
    if (!(lc->arc_mask[out_j] & (1u << (arc * 2 + edge))))
        return 0;
    int v0 = 0, v1 = 0;
    double w = 0.0;
    if (vdd <= msd_lib_volts[0]) {
        v0 = v1 = 0;
    } else if (vdd >= msd_lib_volts[MSD_LIB_NVOLT - 1]) {
        v0 = v1 = MSD_LIB_NVOLT - 1;
    } else {
        for (int i = 0; i + 1 < MSD_LIB_NVOLT; i++) {
            if (vdd >= msd_lib_volts[i] && vdd <= msd_lib_volts[i + 1]) {
                v0 = i;
                v1 = i + 1;
                w = (vdd - msd_lib_volts[i]) / (msd_lib_volts[i + 1] - msd_lib_volts[i]);
                break;
            }
        }
    }
    double dd[2], tt[2];
    int vv[2] = { v0, v1 };
    int is_dly = (lc->name[0] == 'd' && lc->name[1] == 'l' && lc->name[2] == 'y');
    for (int k = 0; k < 2; k++) {
        const float *p = &msd_lib_pool[lc->tim_off[out_j] + ((vv[k] * narc + arc) * 2 + edge) * 6];
        /* Calibrate post-layout Liberty self-loading intercept p[0],p[3] to
         * schematic gf180mcu_fd_sc_mcu7t5v0.spice (AD=0, AS=0):
         * - At 1.8 V (vv == 0), non-UIC self-timed SAR logic without SPEF R uses schematic arc scaling.
         * - At 5.0 V (vv == 2), high-overdrive velocity-saturated gates run faster without AD/AS. */
        double ka, kt, kb, kc, kb_t, kc_t;
        if (vv[k] == 0) {
            if (s_msd_rosc_non_uic) {
                if (lc->kind == 0 && (lc->nin >= 3 || msd_ci_eq_n(lc->name, strlen(lc->name), "nand2_1"))) {
                    ka = 0.25; kb = 0.55; kc = 0.65;
                } else {
                    ka = 0.84; kb = 0.91; kc = 1.27;
                }
                kt = 0.36; kb_t = 0.58; kc_t = 0.65;
            } else {
                ka = is_dly ? 0.55 : 0.44; kt = 0.48; kb = 0.74; kc = 0.86;
                kb_t = kb; kc_t = kc;
            }
        } else if (vv[k] == 1) {
            ka = is_dly ? 0.70 : 0.76; kt = 0.77; kb = 0.86; kc = 0.90;
            kb_t = kb; kc_t = kc;
        } else {
            ka = is_dly ? 0.41 : 0.52; kt = is_dly ? 0.50 : 0.55; kb = is_dly ? 0.72 : 0.78; kc = is_dly ? 0.81 : 0.90;
            kb_t = kb; kc_t = kc;
        }
        dd[k] = ka * p[0] + kb * p[1] * slew + kc * p[2] * cpf;
        tt[k] = kt * p[3] + kb_t * p[4] * slew + kc_t * p[5] * cpf;
    }
    double d = dd[0] + w * (dd[1] - dd[0]);
    double t = tt[0] + w * (tt[1] - tt[0]);
    if (d < 1.0e-3) d = 1.0e-3;
    if (t < 1.0e-3) t = 1.0e-3;
    *d_ns = d;
    *t_ns = t;
    return 1;
}

static int
msd_tt_single_pin_ex(unsigned long long tt, int nin, int *inv_out)
{
    int len = 1 << nin;
    unsigned long long full = (len == 64) ? ~0ULL : ((1ULL << len) - 1ULL);
    for (int p = 0; p < nin; p++) {
        unsigned long long mask = 0;
        for (int idx = 0; idx < len; idx++)
            if ((idx >> p) & 1)
                mask |= 1ULL << idx;
        if (tt == mask) {
            *inv_out = 0;
            return p;
        }
        if ((tt & full) == ((~mask) & full)) {
            *inv_out = 1;
            return p;
        }
    }
    *inv_out = 0;
    return -1;
}

static void
msd_tt_string(unsigned long long tt, int nin, char *buf)
{
    int len = 1 << nin;
    for (int idx = 0; idx < len; idx++)
        buf[idx] = ((tt >> idx) & 1ULL) ? '1' : '0';
    buf[len] = '\0';
}

/* ------------------------------------------------------------------------- */
/* Step A: rewrite standard-cell subckt bodies                               */
/* ------------------------------------------------------------------------- */

/* numparam keys cards by linenum: every inserted card needs a unique number <= dynmaxline */
extern int dynmaxline;
static int msd_next_linenum = 0;
static double s_msd_rail_pf[MSD_LIB_NCELLS];

static void
msd_init_linenum(struct card *deck_head)
{
    int mx = dynmaxline;
    for (struct card *c = deck_head; c; c = c->nextcard)
        if (c->linenum > mx)
            mx = c->linenum;
    msd_next_linenum = mx + 1;
}

static struct card *
msd_add(struct card *after, char *line, struct card *ref)
{
    int ln = msd_next_linenum++;
    if (ln > dynmaxline)
        dynmaxline = ln;
    return insert_new_line(after, line, ln,
                           ref ? ref->linenum_orig : 0,
                           ref ? ref->linesource : NULL);
}

static int
msd_enabled_env(void)
{
    const char *e = getenv("NGSPICE_NO_MSD");
    return !(e && *e && *e != '0');
}

static void
msd_sanitize_subckt_brackets(struct card *deck_head)
{
    int depth = 0;
    for (struct card *c = deck_head->nextcard; c; c = c->nextcard) {
        char *l = c->line;
        if (!l || l[0] == '*' || l[0] == '\0')
            continue;
        int is_sub = (l[0] == '.' && ciprefix(".subckt", l));
        if (l[0] == '.' && ciprefix(".ends", l)) {
            if (depth > 0)
                depth--;
            continue;
        }
        if (!is_sub && depth <= 0)
            continue;
        if (is_sub)
            depth++;
        char c0 = (char)tolower((unsigned char)l[0]);
        if (!is_sub && (c0 == 'a' || c0 == 'b' || c0 == '.'))
            continue;
        if (!strchr(l, '[') && !strchr(l, ']'))
            continue;

        /* Rewrite bracketed port/net tokens (e.g. code[0] -> code__lb_0__rb_)
         * so XSPICE MIFgettok does not split '[' and ']' during subckt expansion. */
        size_t len = strlen(l);
        size_t n_br = 0;
        for (size_t i = 0; i < len; i++)
            if (l[i] == '[' || l[i] == ']')
                n_br++;
        char *nl = TMALLOC(char, len + n_br * 5 + 4);
        size_t pos = 0;
        const char *p = l;
        int tok_idx = 0;
        while (*p) {
            while (*p == ' ' || *p == '\t')
                nl[pos++] = *p++;
            if (!*p)
                break;
            const char *tb = p;
            int has_expr = 0, has_br = 0;
            while (*p && *p != ' ' && *p != '\t') {
                if (*p == '=' || *p == '{' || *p == '}' || *p == '\'' || *p == '"' || *p == '(' || *p == ')')
                    has_expr = 1;
                if (*p == '[' || *p == ']')
                    has_br = 1;
                p++;
            }
            int min_tok = is_sub ? 2 : 1;
            if (tok_idx >= min_tok && has_br && !has_expr) {
                for (const char *q = tb; q < p; q++) {
                    if (*q == '[') {
                        memcpy(nl + pos, "__lb_", 5);
                        pos += 5;
                    } else if (*q == ']') {
                        memcpy(nl + pos, "__rb_", 5);
                        pos += 5;
                    } else {
                        nl[pos++] = *q;
                    }
                }
            } else {
                size_t tl = (size_t)(p - tb);
                memcpy(nl + pos, tb, tl);
                pos += tl;
            }
            tok_idx++;
        }
        nl[pos] = '\0';
        tfree(c->line);
        c->line = nl;
    }
}

typedef struct {
    unsigned char valid;
    unsigned char nports;
    signed char   vdd_port;
    signed char   vss_port;
    signed char   in_port[6];
    signed char   out_port[2];
    signed char   arst_port[2]; /* async clr/pre port index in X call, or -1 */
} MsdCellSig;

typedef struct {
    struct card *card;
    int          li;            /* 0..MSD_LIB_NCELLS-1, or MSD_LIB_NCELLS for antenna */
    int          ntok;
    char        *tok[32];
    int          keep_analog;
} MsdScopeInst;

static void
msd_tarjan_dfs(int u, const int *head, const int *to, const int *nxt,
               int *dfn, int *low, int *stk,
               unsigned char *on_stk, int *top, int *timer, unsigned char *in_rosc)
{
    dfn[u] = low[u] = ++(*timer);
    stk[(*top)++] = u;
    on_stk[u] = 1;
    for (int e = head[u]; e >= 0; e = nxt[e]) {
        int v = to[e];
        if (!dfn[v]) {
            msd_tarjan_dfs(v, head, to, nxt, dfn, low, stk, on_stk, top, timer, in_rosc);
            if (low[v] < low[u])
                low[u] = low[v];
        } else if (on_stk[v] && dfn[v] < low[u]) {
            low[u] = dfn[v];
        }
    }
    if (low[u] == dfn[u]) {
        int base = *top;
        while (base > 0) {
            base--;
            if (stk[base] == u)
                break;
        }
        int cnt = *top - base;
        for (int k = base; k < *top; k++) {
            int w = stk[k];
            on_stk[w] = 0;
            if (cnt >= 12)
                in_rosc[w] = 1;
        }
        *top = base;
    }
}

static const char *
msd_find_lib_suffix(const char *s, size_t n, size_t *out_len)
{
    const size_t plen = strlen(MSD_LIB_PREFIX);
    if (n > plen && msd_ci_prefix(s, MSD_LIB_PREFIX, plen)) {
        *out_len = n - plen;
        return s + plen;
    }
    for (size_t i = 2; i + plen < n; i++) {
        if (s[i - 2] == '_' && s[i - 1] == '_' && msd_ci_prefix(s + i, MSD_LIB_PREFIX, plen)) {
            *out_len = n - i - plen;
            return s + i + plen;
        }
    }
    return NULL;
}

#define MSD_MAX_TPL_FETS  64
#define MSD_MAX_TPL_NETS  256

typedef struct {
    unsigned char valid;
    unsigned char nfets;
    unsigned char nports;
    unsigned char is_p[MSD_MAX_TPL_FETS];
    unsigned char net_id[MSD_MAX_TPL_FETS][4];
    unsigned char port_fet[16];
    unsigned char port_pin[16];
    int           wsum_p_nm;
    unsigned long long hash;
} MsdInlTpl;

static int
msd_parse_fet_card(const char *line,
                   const char **tp_out, size_t *tl_out,
                   int *is_p_out, int *w_nm_out, int *l_nm_out)
{
    const char *tp[24];
    size_t tl[24];
    int nt = msd_split_ws(line, tp, tl, 24);
    if (nt < 8 || nt > 24)
        return 0;
    if (tp[0][0] != 'x' && tp[0][0] != 'X' && tp[0][0] != 'm' && tp[0][0] != 'M')
        return 0;
    int is_p = -1;
    if (msd_ci_eq_n(tp[5], tl[5], "nfet_05v0") || msd_ci_eq_n(tp[5], tl[5], "nfet_06v0"))
        is_p = 0;
    else if (msd_ci_eq_n(tp[5], tl[5], "pfet_05v0") || msd_ci_eq_n(tp[5], tl[5], "pfet_06v0"))
        is_p = 1;
    else
        return 0;
    int got_w = 0, got_l = 0, w_nm = 0, l_nm = 0;
    for (int k = 6; k < nt; k++) {
        if (tl[k] > 2 && tp[k][1] == '=' &&
            (tp[k][0] == 'w' || tp[k][0] == 'W' || tp[k][0] == 'l' || tp[k][0] == 'L'))
        {
            char buf[48];
            size_t bl = tl[k] - 2 < sizeof(buf) - 1 ? tl[k] - 2 : sizeof(buf) - 1;
            memcpy(buf, tp[k] + 2, bl);
            buf[bl] = '\0';
            char *endp = NULL;
            double v = strtod(buf, &endp);
            if (endp && (*endp == 'u' || *endp == 'U'))
                v *= 1.0e-6;
            else if (endp && (*endp == 'n' || *endp == 'N'))
                v *= 1.0e-9;
            int nm = (int)lround(v * 1.0e9);
            if (tp[k][0] == 'w' || tp[k][0] == 'W') { w_nm = nm; got_w = 1; }
            else { l_nm = nm; got_l = 1; }
        }
    }
    if (!got_w || !got_l || w_nm <= 0 || l_nm < 450 || l_nm > 650)
        return 0;
    for (int k = 0; k < 6; k++) {
        tp_out[k] = tp[k];
        tl_out[k] = tl[k];
    }
    *is_p_out = is_p;
    *w_nm_out = w_nm;
    *l_nm_out = l_nm;
    return 1;
}

static unsigned long long
msd_tpl_hash(int nfets, const unsigned char *is_p, const unsigned char net_id[][4])
{
    unsigned long long h = 1469598103934665603ULL ^ (unsigned long long)nfets;
    for (int f = 0; f < nfets; f++) {
        h = (h ^ (unsigned long long)is_p[f]) * 1099511628211ULL;
        for (int m = 0; m < 4; m++)
            h = (h ^ (unsigned long long)net_id[f][m]) * 1099511628211ULL;
    }
    return h;
}

static void
msd_build_inl_tpl(MsdInlTpl *T, struct card *body_begin, struct card *body_end,
                  const char (*pn)[64], int nports)
{
    memset(T, 0, sizeof(*T));
    if (nports <= 0 || nports > 16)
        return;
    int vdd_idx = -1, vss_idx = -1;
    for (int p = 0; p < nports; p++) {
        if (msd_ci_eq_n(pn[p], strlen(pn[p]), "vdd")) vdd_idx = p;
        else if (msd_ci_eq_n(pn[p], strlen(pn[p]), "vss")) vss_idx = p;
    }
    const char *nnames[MSD_MAX_TPL_NETS];
    size_t nlens[MSD_MAX_TPL_NETS];
    int nnets = 0, nf = 0, wsum_p = 0;
    unsigned char pbound[16];
    memset(pbound, 0, sizeof(pbound));

    for (struct card *fc = body_begin; fc != body_end; fc = fc->nextcard) {
        const char *fl = fc->line;
        if (!fl || fl[0] == '*' || fl[0] == '\0')
            continue;
        if (nf >= MSD_MAX_TPL_FETS)
            return;
        const char *ft[6];
        size_t ftl[6];
        int is_p = 0, w_nm = 0, l_nm = 0;
        if (!msd_parse_fet_card(fl, ft, ftl, &is_p, &w_nm, &l_nm))
            return;
        T->is_p[nf] = (unsigned char)is_p;
        if (is_p)
            wsum_p += w_nm;
        for (int m = 0; m < 4; m++) {
            const char *term = ft[1 + m];
            size_t tlen = ftl[1 + m];
            /* Alias VNW->VDD and VPW->VSS for flattened 2-rail standard cells */
            if (vdd_idx >= 0 && msd_ci_eq_n(term, tlen, "vnw")) {
                term = pn[vdd_idx];
                tlen = strlen(term);
            } else if (vss_idx >= 0 && msd_ci_eq_n(term, tlen, "vpw")) {
                term = pn[vss_idx];
                tlen = strlen(term);
            }
            for (int p = 0; p < nports; p++) {
                if (pbound[p])
                    continue;
                const char *pe = pn[p];
                if (vdd_idx >= 0 && msd_ci_eq_n(pe, strlen(pe), "vnw"))
                    pe = pn[vdd_idx];
                else if (vss_idx >= 0 && msd_ci_eq_n(pe, strlen(pe), "vpw"))
                    pe = pn[vss_idx];
                if (msd_ci_eq_n(term, tlen, pe)) {
                    pbound[p] = 1;
                    T->port_fet[p] = (unsigned char)nf;
                    T->port_pin[p] = (unsigned char)m;
                }
            }
            int id = -1;
            for (int ii = 0; ii < nnets; ii++) {
                if (nlens[ii] == tlen && msd_ci_prefix(term, nnames[ii], tlen)) {
                    id = ii;
                    break;
                }
            }
            if (id < 0) {
                if (nnets >= MSD_MAX_TPL_NETS)
                    return;
                id = nnets;
                nnames[nnets] = term;
                nlens[nnets] = tlen;
                nnets++;
            }
            T->net_id[nf][m] = (unsigned char)id;
        }
        nf++;
    }
    if (nf == 0)
        return;
    for (int p = 0; p < nports; p++)
        if (!pbound[p])
            return;
    T->nfets = (unsigned char)nf;
    T->nports = (unsigned char)nports;
    T->wsum_p_nm = wsum_p;
    T->hash = msd_tpl_hash(nf, T->is_p, T->net_id);
    T->valid = 1;
}

static int
msd_extract_xm_gid(const char *line, const char **gid_out, size_t *glen_out)
{
    if (!line)
        return 0;
    const char *p = NULL;
    if (msd_ci_prefix(line, "xm_", 3))
        p = line + 3;
    else if (msd_ci_prefix(line, "m.m_", 4))
        p = line + 4;
    else
        return 0;
    if (*p < '0' || *p > '9')
        return 0;
    const char *b = p;
    while (*p >= '0' && *p <= '9')
        p++;
    if (*p != '_' || (size_t)(p - b) > 12)
        return 0;
    *gid_out = b;
    *glen_out = (size_t)(p - b);
    return 1;
}

typedef struct {
    char         gbuf[16];
    int          li;
    int          nf;
    int          nports;
    int          keep_raw;
    struct card *cards[MSD_MAX_TPL_FETS];
    const char  *ps[16];
    size_t       pl[16];
} MsdInlGrp;

static void
msd_fold_inlined_cells(struct card *begin, struct card *end,
                       const MsdInlTpl *tpls, const MsdCellSig *sigs,
                       const unsigned char *used, const MsdMap *scope_ports,
                       const MsdMap *scope_dc_vdd)
{
    int cap_grp = 64, ngrp = 0;
    MsdInlGrp *grps = TMALLOC(MsdInlGrp, cap_grp);

    for (struct card *cur = begin; cur != end; ) {
        const char *gid = NULL;
        size_t glen = 0;
        if (!cur->line || !msd_extract_xm_gid(cur->line, &gid, &glen)) {
            cur = cur->nextcard;
            continue;
        }
        char gbuf[16];
        memcpy(gbuf, gid, glen);
        gbuf[glen] = '\0';

        struct card *g_cards[MSD_MAX_TPL_FETS];
        const char *f_pin[MSD_MAX_TPL_FETS][4];
        size_t f_plen[MSD_MAX_TPL_FETS][4];
        unsigned char is_p[MSD_MAX_TPL_FETS];
        unsigned char net_id[MSD_MAX_TPL_FETS][4];
        const char *nnames[MSD_MAX_TPL_NETS];
        size_t nlens[MSD_MAX_TPL_NETS];
        int nf = 0, nnets = 0, wsum_p = 0, bad = 0;

        struct card *scan = cur;
        while (scan != end && scan->line) {
            if (scan->line[0] == '*' || scan->line[0] == '\0') {
                scan = scan->nextcard;
                continue;
            }
            const char *sg = NULL;
            size_t sgl = 0;
            if (!msd_extract_xm_gid(scan->line, &sg, &sgl) ||
                sgl != glen || memcmp(sg, gbuf, glen) != 0)
                break;
            if (nf >= MSD_MAX_TPL_FETS) {
                bad = 1;
            } else if (!bad) {
                const char *ft[6];
                size_t ftl[6];
                int ip = 0, wn = 0, ln = 0;
                if (!msd_parse_fet_card(scan->line, ft, ftl, &ip, &wn, &ln)) {
                    bad = 1;
                } else {
                    g_cards[nf] = scan;
                    is_p[nf] = (unsigned char)ip;
                    if (ip)
                        wsum_p += wn;
                    for (int m = 0; m < 4; m++) {
                        const char *term = ft[1 + m];
                        size_t tlen = ftl[1 + m];
                        f_pin[nf][m] = term;
                        f_plen[nf][m] = tlen;
                        int id = -1;
                        for (int ii = 0; ii < nnets; ii++) {
                            if (nlens[ii] == tlen && msd_ci_prefix(term, nnames[ii], tlen)) {
                                id = ii;
                                break;
                            }
                        }
                        if (id < 0) {
                            if (nnets >= MSD_MAX_TPL_NETS) { bad = 1; id = 0; }
                            else {
                                id = nnets;
                                nnames[nnets] = term;
                                nlens[nnets] = tlen;
                                nnets++;
                            }
                        }
                        net_id[nf][m] = (unsigned char)id;
                    }
                    nf++;
                }
            }
            scan = scan->nextcard;
        }
        cur = scan;
        if (bad || nf == 0)
            continue;

        unsigned long long h = msd_tpl_hash(nf, is_p, net_id);
        int match_li = -1;
        long best_cost = 0;
        for (int li = 0; li < MSD_LIB_NCELLS; li++) {
            const MsdInlTpl *T = &tpls[li];
            if (!T->valid || !used[li] || !sigs[li].valid || T->nfets != nf || T->hash != h)
                continue;
            if (memcmp(T->is_p, is_p, (size_t)nf) != 0 ||
                memcmp(T->net_id, net_id, (size_t)nf * 4u) != 0)
                continue;
            long dw = (long)T->wsum_p_nm - (long)wsum_p;
            if (dw < 0) dw = -dw;
            /* Reject skewed analog cells whose PMOS width differs >50% from library cell */
            if (dw * 2L > (long)T->wsum_p_nm + 300L)
                continue;
            long cost = dw * 2L + (msd_ci_prefix(msd_lib_cells[li].name, "clk", 3) ? 1L : 0L);
            if (match_li < 0 || cost < best_cost) {
                match_li = li;
                best_cost = cost;
            }
        }
        if (match_li < 0)
            continue;

        if (ngrp == cap_grp) {
            cap_grp *= 2;
            grps = TREALLOC(MsdInlGrp, grps, cap_grp);
        }
        const MsdInlTpl *T = &tpls[match_li];
        MsdInlGrp *G = &grps[ngrp++];
        memcpy(G->gbuf, gbuf, sizeof(gbuf));
        G->li = match_li;
        G->nf = nf;
        G->nports = T->nports;
        G->keep_raw = 0;
        for (int f = 0; f < nf; f++)
            G->cards[f] = g_cards[f];
        for (int p = 0; p < T->nports; p++) {
            G->ps[p] = f_pin[T->port_fet[p]][T->port_pin[p]];
            G->pl[p] = f_plen[T->port_fet[p]][T->port_pin[p]];
        }
    }

    if (ngrp == 0) {
        tfree(grps);
        return;
    }

    if (scope_ports) {
        MsdMap out_sp, drv_map;
        msd_map_init(&out_sp, 32);
        msd_map_init(&drv_map, (size_t)ngrp * 2 + 16);
        for (int g = 0; g < ngrp; g++) {
            const MsdLibCell *lc = &msd_lib_cells[grps[g].li];
            const MsdCellSig *sg = &sigs[grps[g].li];
            for (int j = 0; j < lc->nout; j++) {
                int p = sg->out_port[j];
                msd_map_set(&drv_map, grps[g].ps[p], grps[g].pl[p], g);
                if (msd_map_get(scope_ports, grps[g].ps[p], grps[g].pl[p]) >= 0) {
                    grps[g].keep_raw = 1;
                    msd_map_put(&out_sp, grps[g].ps[p], grps[g].pl[p], 1);
                }
            }
        }
        /* Keep 1-hop internal fanin of output-port drivers + 1-hop internal fanout loading output ports */
        for (int g = 0; g < ngrp; g++) {
            const MsdLibCell *lc = &msd_lib_cells[grps[g].li];
            const MsdCellSig *sg = &sigs[grps[g].li];
            if (grps[g].keep_raw == 1) {
                for (int i = 0; i < lc->nin; i++) {
                    int p = sg->in_port[i];
                    int u = msd_map_get(&drv_map, grps[g].ps[p], grps[g].pl[p]);
                    if (u >= 0 && !grps[u].keep_raw)
                        grps[u].keep_raw = 2;
                }
            } else {
                for (int i = 0; i < lc->nin; i++) {
                    int p = sg->in_port[i];
                    if (msd_map_get(&out_sp, grps[g].ps[p], grps[g].pl[p]) >= 0) {
                        grps[g].keep_raw = 2;
                        break;
                    }
                }
            }
        }
        msd_map_free(&out_sp);
        msd_map_free(&drv_map);
    }

    for (int g = 0; g < ngrp; g++) {
        MsdInlGrp *G = &grps[g];
        if (G->keep_raw)
            continue;
        int vp = sigs[G->li].vdd_port;
        if (vp < 0 || vp >= G->nports || !scope_dc_vdd ||
            msd_map_get(scope_dc_vdd, G->ps[vp], G->pl[vp]) < 0)
        {
            continue;
        }
        const MsdLibCell *lc = &msd_lib_cells[G->li];
        size_t cap = 64 + strlen(G->gbuf) + strlen(MSD_LIB_PREFIX) + strlen(lc->name);
        for (int p = 0; p < G->nports; p++)
            cap += G->pl[p] + 2;
        char *nl = TMALLOC(char, cap);
        size_t pos = (size_t)snprintf(nl, cap, "x_inl_%s", G->gbuf);
        for (int p = 0; p < G->nports; p++) {
            nl[pos++] = ' ';
            memcpy(nl + pos, G->ps[p], G->pl[p]);
            pos += G->pl[p];
        }
        pos += (size_t)snprintf(nl + pos, cap - pos, " %s%s", MSD_LIB_PREFIX, lc->name);
        nl[pos] = '\0';
        tfree(G->cards[0]->line);
        G->cards[0]->line = nl;
        for (int f = 1; f < G->nf; f++)
            G->cards[f]->line[0] = '*';
    }
    tfree(grps);
}

static void
msd_classify_and_rewrite_scope(struct card *begin, struct card *end,
                               const MsdCellSig *sigs, int has_antenna,
                               int antenna_vdd_port,
                               const MsdMap *scope_ports,
                               const MsdMap *scope_dc_vdd)
{
    int cap_si = 64, nsi = 0;
    MsdScopeInst *si = TMALLOC(MsdScopeInst, cap_si);
    int sub_depth = 0;

    for (struct card *c = begin; c != end; c = c->nextcard) {
        char *l = c->line;
        if (!l || l[0] == '*')
            continue;
        if (!scope_ports && l[0] == '.') {
            if (ciprefix(".subckt", l)) { sub_depth++; continue; }
            if (ciprefix(".ends", l)) { if (sub_depth > 0) sub_depth--; continue; }
        }
        if (sub_depth > 0 || (l[0] != 'x' && l[0] != 'X'))
            continue;
        const char *tp[32];
        size_t tl[32];
        int nt = msd_split_ws(l, tp, tl, 32);
        if (nt < 4 || nt > 32)
            continue;
        const char *sname = tp[nt - 1];
        size_t slen = tl[nt - 1];
        size_t cslen = 0;
        const char *csuf = msd_find_lib_suffix(sname, slen, &cslen);
        if (!csuf || cslen == 0)
            continue;
        int li = -1;
        int vp = -1;
        if (has_antenna && msd_ci_eq_n(csuf, cslen, "antenna")) {
            li = MSD_LIB_NCELLS;
            vp = antenna_vdd_port;
        } else {
            li = msd_lib_find(csuf, cslen);
            if (li < 0 || !sigs[li].valid || nt - 2 != sigs[li].nports)
                continue;
            vp = sigs[li].vdd_port;
        }
        if (nsi == cap_si) {
            cap_si *= 2;
            si = TREALLOC(MsdScopeInst, si, cap_si);
        }
        MsdScopeInst *S = &si[nsi++];
        S->card = c;
        S->li = li;
        S->ntok = nt;
        for (int t = 0; t < nt; t++)
            S->tok[t] = msd_dup_n(tp[t], tl[t]);
        /* FE-C7: ONLY partition a digital cell if its vdd pin net is driven by an explicit DC voltage source! */
        if (vp < 0 || 1 + vp >= nt - 1 || !scope_dc_vdd ||
            msd_map_get(scope_dc_vdd, tp[1 + vp], tl[1 + vp]) < 0)
        {
            S->keep_analog = 1;
        } else {
            S->keep_analog = 0;
        }
    }

    if (nsi == 0) {
        tfree(si);
        return;
    }

    /* Map local net -> unique driving cell instance in this scope */
    MsdMap drv;
    msd_map_init(&drv, (size_t)nsi * 2 + 16);
    for (int i = 0; i < nsi; i++) {
        if (si[i].li >= MSD_LIB_NCELLS)
            continue;
        const MsdLibCell *lc = &msd_lib_cells[si[i].li];
        const MsdCellSig *sg = &sigs[si[i].li];
        for (int j = 0; j < lc->nout; j++) {
            int p = sg->out_port[j];
            if (p >= 0 && 1 + p < si[i].ntok - 1) {
                const char *on = si[i].tok[1 + p];
                int ex = msd_map_get(&drv, on, strlen(on));
                msd_map_set(&drv, on, strlen(on), (ex < 0) ? i : -2);
            }
        }
    }

    /* Build combinational cell adjacency (kind == 0 -> kind == 0) for Rule A */
    int *c_head = TMALLOC(int, nsi);
    int *c_to = TMALLOC(int, nsi * 6 + 4);
    int *c_nxt = TMALLOC(int, nsi * 6 + 4);
    int c_ne = 0;
    for (int i = 0; i < nsi; i++)
        c_head[i] = -1;
    for (int v = 0; v < nsi; v++) {
        if (si[v].li >= MSD_LIB_NCELLS)
            continue;
        const MsdLibCell *lcv = &msd_lib_cells[si[v].li];
        if (lcv->kind != 0)
            continue;
        const MsdCellSig *sgv = &sigs[si[v].li];
        for (int k = 0; k < lcv->nin; k++) {
            int p = sgv->in_port[k];
            const char *in_net = si[v].tok[1 + p];
            int u = msd_map_get(&drv, in_net, strlen(in_net));
            if (u >= 0 && si[u].li < MSD_LIB_NCELLS && msd_lib_cells[si[u].li].kind == 0) {
                c_to[c_ne] = v;
                c_nxt[c_ne] = c_head[u];
                c_head[u] = c_ne++;
            }
        }
    }

    int *dfn = TMALLOC(int, nsi);
    int *low = TMALLOC(int, nsi);
    int *stk = TMALLOC(int, nsi);
    unsigned char *on_stk = TMALLOC(unsigned char, nsi);
    unsigned char *in_rosc = TMALLOC(unsigned char, nsi);
    memset(dfn, 0, (size_t)nsi * sizeof(int));
    memset(low, 0, (size_t)nsi * sizeof(int));
    memset(on_stk, 0, (size_t)nsi);
    memset(in_rosc, 0, (size_t)nsi);
    int top = 0, timer = 0;
    for (int i = 0; i < nsi; i++) {
        if (si[i].li < MSD_LIB_NCELLS && msd_lib_cells[si[i].li].kind == 0 && !dfn[i])
            msd_tarjan_dfs(i, c_head, c_to, c_nxt, dfn, low, stk, on_stk, &top, &timer, in_rosc);
    }

    int has_rosc = 0;
    for (int i = 0; i < nsi; i++) {
        if (in_rosc[i]) {
            si[i].keep_analog = 1;
            has_rosc = 1;
        }
    }
    /* Rule A: if this scope contains an unclocked combinational ring oscillator
     * (|SCC| >= 12, e.g. 37-stage self-timed redundant SAR controller), keep:
     *  (A1) the ring-oscillator SCC itself (in_rosc),
     *  (A2) <= 4-hop combinational start/stop enable cone into in_rosc,
     *  (A3) transitive single-input clock buffers driven by in_rosc, and
     *  (A4) 1-hop input receivers & high-drive (>= 4x) output buffers on scope_ports,
     * while partitioning the synchronous shift-register, SR-latch & decode logic! */
    if (has_rosc && s_msd_has_uic) {
        /* Under MODEUIC (e.g. ti12_full_300ns), preserve exact t=0 metastable
         * SR-latch / ring-oscillator enable power-up state at BSIM4 level while
         * still folding and partitioning pure synchronous blocks (ti_cal_mux_m3, pfd_afc)! */
        for (int i = 0; i < nsi; i++)
            si[i].keep_analog = 1;
    } else if (has_rosc) {
        s_msd_rosc_non_uic = 1;
        int *rq = stk;
        unsigned char *rdep = on_stk;
        memset(rdep, 0, (size_t)nsi);
        int rqh = 0, rqt = 0;
        for (int i = 0; i < nsi; i++) {
            if (in_rosc[i]) {
                rdep[i] = 1;
                rq[rqt++] = i;
            }
        }
        while (rqh < rqt) {
            int cur = rq[rqh++];
            if (rdep[cur] > 5)
                continue;
            const MsdLibCell *lcc = &msd_lib_cells[si[cur].li];
            const MsdCellSig *sgc = &sigs[si[cur].li];
            for (int k = 0; k < lcc->nin; k++) {
                const char *inet = si[cur].tok[1 + sgc->in_port[k]];
                int u = msd_map_get(&drv, inet, strlen(inet));
                if (u >= 0 && si[u].li < MSD_LIB_NCELLS && !rdep[u]) {
                    int uk = msd_lib_cells[si[u].li].kind;
                    if (uk == 0) {
                        rdep[u] = (unsigned char)(rdep[cur] + 1);
                        si[u].keep_analog = 1;
                        rq[rqt++] = u;
                    } else if (uk == 1 || uk == 2) {
                        /* Keep the terminal end-of-conversion FF feeding the rosc stop latch
                         * (plus its <=2-hop reset buffer) so the stop edge is BSIM4-exact! */
                        rdep[u] = 6;
                        si[u].keep_analog = 1;
                        const MsdCellSig *sgu = &sigs[si[u].li];
                        for (int a = 0; a < 2; a++) {
                            int ap = sgu->arst_port[a];
                            if (ap < 0) continue;
                            int r1 = msd_map_get(&drv, si[u].tok[1 + ap], strlen(si[u].tok[1 + ap]));
                            if (r1 >= 0 && si[r1].li < MSD_LIB_NCELLS && msd_lib_cells[si[r1].li].kind == 0 &&
                                msd_lib_cells[si[r1].li].nin == 1) {
                                si[r1].keep_analog = 1;
                                const char *in1 = si[r1].tok[1 + sigs[si[r1].li].in_port[0]];
                                int r2 = msd_map_get(&drv, in1, strlen(in1));
                                if (r2 >= 0 && si[r2].li < MSD_LIB_NCELLS && msd_lib_cells[si[r2].li].kind == 0 &&
                                    msd_lib_cells[si[r2].li].nin == 1)
                                    si[r2].keep_analog = 1;
                            }
                        }
                    }
                }
            }
        }
        /* (A3) Transitive single-input clock buffers/inverters driven by in_rosc */
        memset(rdep, 0, (size_t)nsi);
        for (int i = 0; i < nsi; i++)
            if (in_rosc[i])
                rdep[i] = 1;
        int chg = 1;
        while (chg) {
            chg = 0;
            for (int v = 0; v < nsi; v++) {
                if (rdep[v] || si[v].li >= MSD_LIB_NCELLS)
                    continue;
                const MsdLibCell *lcv = &msd_lib_cells[si[v].li];
                if (lcv->kind != 0 || lcv->nin != 1)
                    continue;
                const char *inet = si[v].tok[1 + sigs[si[v].li].in_port[0]];
                int u = msd_map_get(&drv, inet, strlen(inet));
                if (u >= 0 && rdep[u]) {
                    rdep[v] = 1;
                    si[v].keep_analog = 1;
                    chg = 1;
                }
            }
        }
        /* (A3b) Direct 1-hop combinational gates loading (A3) clock buffers (e.g. comp_clk) */
        for (int v = 0; v < nsi; v++) {
            if (si[v].keep_analog || si[v].li >= MSD_LIB_NCELLS)
                continue;
            const MsdLibCell *lcv = &msd_lib_cells[si[v].li];
            if (lcv->kind != 0)
                continue;
            const MsdCellSig *sgv = &sigs[si[v].li];
            for (int k = 0; k < lcv->nin; k++) {
                const char *inet = si[v].tok[1 + sgv->in_port[k]];
                int u = msd_map_get(&drv, inet, strlen(inet));
                if (u >= 0 && rdep[u]) {
                    si[v].keep_analog = 1;
                    break;
                }
            }
        }
        /* (A4) Scope-port input receivers (comparator/sample-clock load fidelity)
         * and >= 4x output buffers (MSB CDAC charging current & eoc slew fidelity) */
        if (scope_ports) {
            for (int v = 0; v < nsi; v++) {
                if (si[v].keep_analog || si[v].li >= MSD_LIB_NCELLS)
                    continue;
                const MsdLibCell *lcv = &msd_lib_cells[si[v].li];
                if (lcv->kind != 0)
                    continue;
                const MsdCellSig *sgv = &sigs[si[v].li];
                for (int k = 0; k < lcv->nin; k++) {
                    const char *inet = si[v].tok[1 + sgv->in_port[k]];
                    if (msd_map_get(scope_ports, inet, strlen(inet)) >= 0) {
                        si[v].keep_analog = 1;
                        break;
                    }
                }
                if (si[v].keep_analog)
                    continue;
                const char *us = strrchr(lcv->name, '_');
                int drv_str = (us && us[1] >= '0' && us[1] <= '9') ? atoi(us + 1) : 0;
                if (drv_str >= 4) {
                    for (int j = 0; j < lcv->nout; j++) {
                        const char *onet = si[v].tok[1 + sgv->out_port[j]];
                        if (msd_map_get(scope_ports, onet, strlen(onet)) >= 0) {
                            si[v].keep_analog = 1;
                            break;
                        }
                    }
                }
            }
        }
    }

    /* Rule B: Self-resetting asynchronous PFD flip-flops (where Q feeds back
     * combinationally into the FF's own async RN/SETN pin) + ONLY the
     * combinational cells on the Q -> RN/SETN self-reset path + constant tie
     * inputs + 1-hop output buffers/inverters. */
    unsigned char *vis = TMALLOC(unsigned char, nsi);
    unsigned char *fvis = TMALLOC(unsigned char, nsi);
    unsigned char *pfd_ff = TMALLOC(unsigned char, nsi);
    memset(pfd_ff, 0, (size_t)nsi);
    int *q = stk;
    for (int f = 0; f < nsi; f++) {
        if (si[f].li >= MSD_LIB_NCELLS)
            continue;
        const MsdLibCell *lcf = &msd_lib_cells[si[f].li];
        if (lcf->kind != 1 && lcf->kind != 2)
            continue;
        const MsdCellSig *sgf = &sigs[si[f].li];
        int self_rst = 0;
        memset(vis, 0, (size_t)nsi);
        int qh = 0, qt = 0;
        for (int a = 0; a < 2; a++) {
            int ap = sgf->arst_port[a];
            if (ap < 0)
                continue;
            const char *anet = si[f].tok[1 + ap];
            int u = msd_map_get(&drv, anet, strlen(anet));
            if (u == f) {
                self_rst = 1;
            } else if (u >= 0 && si[u].li < MSD_LIB_NCELLS && msd_lib_cells[si[u].li].kind == 0 && !vis[u]) {
                vis[u] = 1;
                q[qt++] = u;
            }
        }
        while (qh < qt) {
            int cur = q[qh++];
            const MsdLibCell *lcc = &msd_lib_cells[si[cur].li];
            const MsdCellSig *sgc = &sigs[si[cur].li];
            for (int k = 0; k < lcc->nin; k++) {
                const char *inet = si[cur].tok[1 + sgc->in_port[k]];
                int u = msd_map_get(&drv, inet, strlen(inet));
                if (u == f) {
                    self_rst = 1;
                } else if (u >= 0 && si[u].li < MSD_LIB_NCELLS && msd_lib_cells[si[u].li].kind == 0 && !vis[u]) {
                    vis[u] = 1;
                    q[qt++] = u;
                }
            }
        }
        if (self_rst) {
            /* Intersect with forward combinational cone from Q(f) so unrelated
             * control fanin signals (e.g. afc_done/vc_hold) stay digital! */
            memset(fvis, 0, (size_t)nsi);
            qh = qt = 0;
            for (int v = 0; v < nsi; v++) {
                if (si[v].li >= MSD_LIB_NCELLS || msd_lib_cells[si[v].li].kind != 0)
                    continue;
                const MsdLibCell *lcv = &msd_lib_cells[si[v].li];
                const MsdCellSig *sgv = &sigs[si[v].li];
                for (int k = 0; k < lcv->nin; k++) {
                    const char *inet = si[v].tok[1 + sgv->in_port[k]];
                    if (msd_map_get(&drv, inet, strlen(inet)) == f && !fvis[v]) {
                        fvis[v] = 1;
                        q[qt++] = v;
                    }
                }
            }
            while (qh < qt) {
                int cur = q[qh++];
                for (int e = c_head[cur]; e >= 0; e = c_nxt[e]) {
                    int v = c_to[e];
                    if (!fvis[v]) {
                        fvis[v] = 1;
                        q[qt++] = v;
                    }
                }
            }
            pfd_ff[f] = 1;
            si[f].keep_analog = 1;
            for (int u = 0; u < nsi; u++)
                if (vis[u] && fvis[u])
                    si[u].keep_analog = 1;
            /* keep any constant tieh/tiel cell driving this PFD FF */
            for (int k = 0; k < lcf->nin; k++) {
                const char *inet = si[f].tok[1 + sgf->in_port[k]];
                int u = msd_map_get(&drv, inet, strlen(inet));
                if (u >= 0 && si[u].li < MSD_LIB_NCELLS && msd_lib_cells[si[u].li].kind == 3)
                    si[u].keep_analog = 1;
            }
        }
    }
    /* Keep 1-hop combinational buffers/inverters driven by self-resetting PFD FFs,
     * plus any small (<= 8-cell) local frequency-divider loop driving a PFD FF clock. */
    for (int f = 0; f < nsi; f++) {
        if (!pfd_ff[f])
            continue;
        const MsdLibCell *lcf = &msd_lib_cells[si[f].li];
        const MsdCellSig *sgf = &sigs[si[f].li];
        int dummy_inv = 0;
        int cp = msd_tt_single_pin_ex(lcf->seq_clk, lcf->nin, &dummy_inv);
        if (cp < 0)
            continue;
        const char *cnet = si[f].tok[1 + sgf->in_port[cp]];
        int d0 = msd_map_get(&drv, cnet, strlen(cnet));
        if (d0 < 0 || si[d0].li >= MSD_LIB_NCELLS || msd_lib_cells[si[d0].li].kind != 1)
            continue;
        memset(vis, 0, (size_t)nsi);
        int qh = 0, qt = 0, closed = 1;
        vis[d0] = 1;
        q[qt++] = d0;
        while (qh < qt && qt <= 8) {
            int cur = q[qh++];
            const MsdLibCell *lcc = &msd_lib_cells[si[cur].li];
            const MsdCellSig *sgc = &sigs[si[cur].li];
            if (lcc->kind == 1) {
                int dp = msd_tt_single_pin_ex(lcc->seq_next, lcc->nin, &dummy_inv);
                if (dp < 0) { closed = 0; break; }
                const char *dnet = si[cur].tok[1 + sgc->in_port[dp]];
                int u = msd_map_get(&drv, dnet, strlen(dnet));
                if (u < 0 || si[u].li >= MSD_LIB_NCELLS) { closed = 0; break; }
                if (!vis[u]) { vis[u] = 1; q[qt++] = u; }
            } else if (lcc->kind == 0 && lcc->nin == 1) {
                const char *inet = si[cur].tok[1 + sgc->in_port[0]];
                int u = msd_map_get(&drv, inet, strlen(inet));
                if (u < 0 || si[u].li >= MSD_LIB_NCELLS) { closed = 0; break; }
                if (!vis[u]) { vis[u] = 1; q[qt++] = u; }
            } else {
                closed = 0;
                break;
            }
        }
        if (closed && qt <= 8) {
            for (int k = 0; k < qt; k++)
                si[q[k]].keep_analog = 1;
        }
    }
    for (int v = 0; v < nsi; v++) {
        if (si[v].keep_analog || si[v].li >= MSD_LIB_NCELLS)
            continue;
        const MsdLibCell *lcv = &msd_lib_cells[si[v].li];
        if (lcv->kind != 0)
            continue;
        const MsdCellSig *sgv = &sigs[si[v].li];
        for (int k = 0; k < lcv->nin; k++) {
            const char *inet = si[v].tok[1 + sgv->in_port[k]];
            int u = msd_map_get(&drv, inet, strlen(inet));
            if (u >= 0 && pfd_ff[u])
                si[v].keep_analog = 1;
        }
    }

    /* Rewrite non-analog X instances to __msd_sc__<cell> */
    for (int i = 0; i < nsi; i++) {
        MsdScopeInst *S = &si[i];
        if (!S->keep_analog) {
            const char *cn = (S->li == MSD_LIB_NCELLS) ? "antenna" : msd_lib_cells[S->li].name;
            size_t cap = 32 + strlen(cn);
            for (int t = 0; t < S->ntok - 1; t++)
                cap += strlen(S->tok[t]) + 2;
            char *nl = TMALLOC(char, cap);
            size_t pos = 0;
            for (int t = 0; t < S->ntok - 1; t++) {
                size_t sl = strlen(S->tok[t]);
                if (t) nl[pos++] = ' ';
                memcpy(nl + pos, S->tok[t], sl);
                pos += sl;
            }
            pos += (size_t)snprintf(nl + pos, cap - pos, " __msd_sc__%s", cn);
            nl[pos] = '\0';
            tfree(S->card->line);
            S->card->line = nl;
        }
        for (int t = 0; t < S->ntok; t++)
            tfree(S->tok[t]);
    }

    tfree(vis);
    tfree(fvis);
    tfree(pfd_ff);
    tfree(dfn);
    tfree(low);
    tfree(stk);
    tfree(on_stk);
    tfree(in_rosc);
    tfree(c_head);
    tfree(c_to);
    tfree(c_nxt);
    msd_map_free(&drv);
    tfree(si);
}

static double
msd_parse_num(const char *s, size_t n, int *ok)
{
    char buf[64];
    if (n == 0 || n >= sizeof(buf)) {
        *ok = 0;
        return 0.0;
    }
    memcpy(buf, s, n);
    buf[n] = '\0';
    char *end = NULL;
    double v = strtod(buf, &end);
    if (end == buf) {
        *ok = 0;
        return 0.0;
    }
    double mult = 1.0;
    if (*end) {
        char c0 = (char)tolower((unsigned char)end[0]);
        if (c0 == 'f') mult = 1e-15;
        else if (c0 == 'p') mult = 1e-12;
        else if (c0 == 'n') mult = 1e-9;
        else if (c0 == 'u') mult = 1e-6;
        else if (c0 == 'm') mult = (tolower((unsigned char)end[1]) == 'e' && tolower((unsigned char)end[2]) == 'g') ? 1e6 : 1e-3;
        else if (c0 == 'k') mult = 1e3;
        else if (c0 == 'g') mult = 1e9;
        else if (c0 == 't') mult = 1e12;
        else if (c0 == 'v') mult = 1.0;
        else { *ok = 0; return 0.0; }
    }
    *ok = 1;
    return v * mult;
}

/* Parse an explicit time-invariant DC V-source card:
 *   Vx <n+> <n-> [DC] <val> [AC [<mag> [<phase>]]]
 * Rejects PWL, PULSE, SIN, EXP, SFFM, AM, TRNOISE, TRRANDOM, or parameter expressions. */
static int
msd_parse_dc_vsrc_card(const char *l,
                       const char **out_n1, size_t *out_l1,
                       const char **out_n2, size_t *out_l2,
                       double *out_vdc)
{
    if (!l || (l[0] != 'v' && l[0] != 'V'))
        return 0;
    const char *tp[32];
    size_t tl[32];
    int nt = msd_split_ws(l, tp, tl, 32);
    if (nt < 3 || nt > 32)
        return 0;
    if (nt == 3) {
        *out_n1 = tp[1]; *out_l1 = tl[1];
        *out_n2 = tp[2]; *out_l2 = tl[2];
        *out_vdc = 0.0;
        return 1;
    }
    int vi = 3;
    if (msd_ci_eq_n(tp[3], tl[3], "dc")) {
        if (nt < 5)
            return 0;
        vi = 4;
    }
    int ok = 0;
    double v = msd_parse_num(tp[vi], tl[vi], &ok);
    if (!ok)
        return 0;
    int r = vi + 1;
    if (r < nt) {
        if (!msd_ci_eq_n(tp[r], tl[r], "ac"))
            return 0;
        r++;
        for (; r < nt && r <= vi + 3; r++) {
            int aok = 0;
            (void)msd_parse_num(tp[r], tl[r], &aok);
            if (!aok)
                return 0;
        }
        if (r != nt)
            return 0;
    }
    *out_n1 = tp[1]; *out_l1 = tl[1];
    *out_n2 = tp[2]; *out_l2 = tl[2];
    *out_vdc = v;
    return 1;
}

typedef struct {
    const char *n1, *n2;
    size_t      l1, l2;
    double      vdc;
} MsdDcVEdge;

typedef struct {
    char          *name;
    struct card   *begin;
    struct card   *end;
    int            nports;
    char         **ports;
    unsigned char *port_vdd_ok;
    unsigned char *port_vdd_bad;
    unsigned char *port_gnd_ok;
    unsigned char *port_gnd_bad;
    MsdMap         dc_vdd;
    MsdMap         dc_gnd;
    int            instantiated;
} MsdSubScopeInfo;

/* Propagate explicit DC V-sources inside [begin, end) starting from node '0' + seed_gnd + seed_vdd */
static void
msd_solve_scope_dc_nets(struct card *begin, struct card *end, int skip_subckts,
                        const MsdMap *seed_vdd, const MsdMap *seed_gnd,
                        MsdMap *out_vdd, MsdMap *out_gnd)
{
    int cap_e = 16, ne = 0;
    MsdDcVEdge *edges = TMALLOC(MsdDcVEdge, cap_e);
    int sub_d = 0;
    for (struct card *c = begin; c != end; c = c->nextcard) {
        const char *l = c->line;
        if (!l || l[0] == '*' || l[0] == '\0')
            continue;
        if (skip_subckts && l[0] == '.') {
            if (ciprefix(".subckt", l)) { sub_d++; continue; }
            if (ciprefix(".ends", l)) { if (sub_d > 0) sub_d--; continue; }
        }
        if (sub_d > 0)
            continue;
        const char *n1 = NULL, *n2 = NULL;
        size_t l1 = 0, l2 = 0;
        double vdc = 0.0;
        if (msd_parse_dc_vsrc_card(l, &n1, &l1, &n2, &l2, &vdc)) {
            if (ne == cap_e) {
                cap_e *= 2;
                edges = TREALLOC(MsdDcVEdge, edges, cap_e);
            }
            edges[ne].n1 = n1; edges[ne].l1 = l1;
            edges[ne].n2 = n2; edges[ne].l2 = l2;
            edges[ne].vdc = vdc;
            ne++;
        }
    }

    MsdMap vknown;
    msd_map_init(&vknown, (size_t)ne * 2 + 32);
    double *vals = TMALLOC(double, ne * 2 + 64);
    int nvals = 0;
    vals[nvals] = 0.0;
    msd_map_set(&vknown, "0", 1, nvals++);
    msd_map_set(out_gnd, "0", 1, 1);

    if (seed_gnd && seed_gnd->keys) {
        for (size_t i = 0; i < seed_gnd->cap; i++) {
            if (seed_gnd->keys[i]) {
                size_t kl = strlen(seed_gnd->keys[i]);
                if (msd_map_get(&vknown, seed_gnd->keys[i], kl) < 0) {
                    vals[nvals] = 0.0;
                    msd_map_set(&vknown, seed_gnd->keys[i], kl, nvals++);
                }
                msd_map_set(out_gnd, seed_gnd->keys[i], kl, 1);
            }
        }
    }
    if (seed_vdd && seed_vdd->keys) {
        for (size_t i = 0; i < seed_vdd->cap; i++) {
            if (seed_vdd->keys[i]) {
                size_t kl = strlen(seed_vdd->keys[i]);
                if (msd_map_get(&vknown, seed_vdd->keys[i], kl) < 0) {
                    vals[nvals] = 1.8;
                    msd_map_set(&vknown, seed_vdd->keys[i], kl, nvals++);
                }
                msd_map_set(out_vdd, seed_vdd->keys[i], kl, 1);
            }
        }
    }

    for (int pass = 0; pass < 6; pass++) {
        int chg = 0;
        for (int e = 0; e < ne; e++) {
            int i1 = msd_map_get(&vknown, edges[e].n1, edges[e].l1);
            int i2 = msd_map_get(&vknown, edges[e].n2, edges[e].l2);
            if (i2 >= 0 && i1 < 0) {
                double v1 = vals[i2] + edges[e].vdc;
                vals[nvals] = v1;
                msd_map_set(&vknown, edges[e].n1, edges[e].l1, nvals++);
                if (v1 > 0.5) msd_map_set(out_vdd, edges[e].n1, edges[e].l1, 1);
                else if (fabs(v1) <= 1e-6) msd_map_set(out_gnd, edges[e].n1, edges[e].l1, 1);
                chg = 1;
            } else if (i1 >= 0 && i2 < 0) {
                double v2 = vals[i1] - edges[e].vdc;
                vals[nvals] = v2;
                msd_map_set(&vknown, edges[e].n2, edges[e].l2, nvals++);
                if (v2 > 0.5) msd_map_set(out_vdd, edges[e].n2, edges[e].l2, 1);
                else if (fabs(v2) <= 1e-6) msd_map_set(out_gnd, edges[e].n2, edges[e].l2, 1);
                chg = 1;
            }
        }
        if (!chg)
            break;
    }

    tfree(vals);
    msd_map_free(&vknown);
    tfree(edges);
}

static void
msd_propagate_x_calls_in_range(struct card *begin, struct card *end, int skip_subckts,
                               const MsdMap *caller_vdd, const MsdMap *caller_gnd,
                               const MsdMap *sub_map, MsdSubScopeInfo *subs)
{
    int sub_d = 0;
    const char *tp[512];
    size_t tl[512];
    for (struct card *c = begin; c != end; c = c->nextcard) {
        const char *l = c->line;
        if (!l || l[0] == '*' || l[0] == '\0')
            continue;
        if (skip_subckts && l[0] == '.') {
            if (ciprefix(".subckt", l)) { sub_d++; continue; }
            if (ciprefix(".ends", l)) { if (sub_d > 0) sub_d--; continue; }
        }
        if (sub_d > 0 || (l[0] != 'x' && l[0] != 'X'))
            continue;
        int nt = msd_split_ws(l, tp, tl, 512);
        if (nt < 3)
            continue;
        if (nt > 512)
            nt = 512;
        /* Locate callee subckt name: last token before 'params:' or 'key=val' */
        int sub_tok = nt - 1;
        for (int k = 1; k < nt; k++) {
            if (memchr(tp[k], '=', tl[k]) || msd_ci_eq_n(tp[k], tl[k], "params:")) {
                sub_tok = k - 1;
                break;
            }
        }
        if (sub_tok < 1)
            continue;
        int si = msd_map_get(sub_map, tp[sub_tok], tl[sub_tok]);
        if (si < 0)
            continue;
        MsdSubScopeInfo *S = &subs[si];
        int n_act = sub_tok - 1;
        if (n_act != S->nports)
            continue;
        S->instantiated = 1;
        for (int p = 0; p < S->nports; p++) {
            const char *an = tp[1 + p];
            size_t al = tl[1 + p];
            if (msd_map_get(caller_vdd, an, al) >= 0)
                S->port_vdd_ok[p] = 1;
            else
                S->port_vdd_bad[p] = 1;
            if ((al == 1 && an[0] == '0') || msd_map_get(caller_gnd, an, al) >= 0)
                S->port_gnd_ok[p] = 1;
            else
                S->port_gnd_bad[p] = 1;
        }
    }
}

static int
msd_line_has_uic_tok(const char *s)
{
    if (!s)
        return 0;
    const char *tp[32];
    size_t tl[32];
    int nt = msd_split_ws(s, tp, tl, 32);
    if (nt < 2)
        return 0;
    if (!msd_ci_eq_n(tp[0], tl[0], "tran") && !msd_ci_eq_n(tp[0], tl[0], ".tran"))
        return 0;
    int lim = nt < 32 ? nt : 32;
    for (int i = 1; i < lim; i++)
        if (msd_ci_eq_n(tp[i], tl[i], "uic"))
            return 1;
    return 0;
}

int
msd_partition_pre(struct card *deck_head,
                  const struct card *options,
                  const struct card *com_options,
                  const wordlist *controls)
{
    if (!deck_head || !msd_enabled_env())
        return 0;
    if (!mna_detect_exp_fast(options, com_options, controls))
        return 0;

    s_msd_has_uic = 0;
    s_msd_rosc_non_uic = 0;
    for (const wordlist *w = controls; w; w = w->wl_next)
        if (msd_line_has_uic_tok(w->wl_word))
            s_msd_has_uic = 1;
    for (const struct card *c = deck_head->nextcard; c && !s_msd_has_uic; c = c->nextcard)
        if (c->line && c->line[0] == '.' && msd_line_has_uic_tok(c->line))
            s_msd_has_uic = 1;

    msd_sanitize_subckt_brackets(deck_head);
    msd_init_linenum(deck_head);
    unsigned char used[MSD_LIB_NCELLS];
    MsdCellSig sigs[MSD_LIB_NCELLS];
    MsdInlTpl *tpls = TMALLOC(MsdInlTpl, MSD_LIB_NCELLS);
    memset(used, 0, sizeof(used));
    memset(sigs, 0, sizeof(sigs));
    memset(tpls, 0, (size_t)MSD_LIB_NCELLS * sizeof(MsdInlTpl));
    memset(s_msd_rail_pf, 0, sizeof(s_msd_rail_pf));
    int has_antenna = 0;
    int antenna_vdd_port = -1;
    int n_rewritten = 0;

    for (struct card *c = deck_head->nextcard; c; c = c->nextcard) {
        char *l = c->line;
        if (!l || l[0] != '.' || !ciprefix(".subckt", l))
            continue;
        const char *tp[64];
        size_t tl[64];
        int nt = msd_split_ws(l, tp, tl, 64);
        if (nt < 3 || nt > 64)
            continue;
        size_t cslen = 0;
        const char *csuf = msd_find_lib_suffix(tp[1], tl[1], &cslen);
        if (!csuf || cslen == 0)
            continue;
        int nports = 0;
        for (int k = 2; k < nt; k++) {
            if (memchr(tp[k], '=', tl[k]) || msd_ci_eq_n(tp[k], tl[k], "params:"))
                break;
            nports++;
        }
        /* the body must end cleanly with .ends */
        struct card *e = c->nextcard;
        int nested = 0;
        while (e) {
            if (e->line && ciprefix(".ends", e->line))
                break;
            if (e->line && ciprefix(".subckt", e->line))
                nested = 1;
            e = e->nextcard;
        }
        if (!e || nested)
            continue;

        char pn[64][64];
        char plist[1024];
        plist[0] = '\0';
        for (int k = 0; k < nports; k++) {
            size_t n = tl[2 + k] < 63 ? tl[2 + k] : 63;
            memcpy(pn[k], tp[2 + k], n);
            pn[k][n] = '\0';
            if (strlen(plist) + n + 2 < sizeof(plist)) {
                strcat(plist, " ");
                strcat(plist, pn[k]);
            }
        }

        if (msd_ci_eq_n(csuf, cslen, "antenna")) {
            if (has_antenna)
                continue;
            int i_port = -1, vdd_port = -1, vss_port = -1;
            for (int k = 0; k < nports; k++) {
                if (msd_ci_eq_n(tp[2 + k], tl[2 + k], "i")) i_port = k;
                if (msd_ci_eq_n(tp[2 + k], tl[2 + k], "vdd")) vdd_port = k;
                if (msd_ci_eq_n(tp[2 + k], tl[2 + k], "vss")) vss_port = k;
            }
            if (i_port >= 0 && vdd_port >= 0 && vss_port >= 0) {
                struct card *at = e;
                at = msd_add(at, tprintf(".subckt __msd_sc__antenna%s", plist), c);
                at = msd_add(at, tprintf("c__msdc0 %s %s 1.2e-15", pn[i_port], pn[vss_port]), c);
                at = msd_add(at, tprintf("r__msdv %s %s 1e15", pn[vdd_port], pn[vss_port]), c);
                at = msd_add(at, copy(".ends __msd_sc__antenna"), e);
                has_antenna = 1;
                antenna_vdd_port = vdd_port;
                c = at;
            }
            continue;
        }

        int li = msd_lib_find(csuf, cslen);
        if (li < 0)
            continue;
        if (used[li]) {
            if (!tpls[li].valid)
                msd_build_inl_tpl(&tpls[li], c->nextcard, e, pn, nports);
            continue;
        }
        const MsdLibCell *lc = &msd_lib_cells[li];
        int in_port[6], out_port[2], vdd_port = -1, vss_port = -1;
        int ok = 1;
        for (int i = 0; i < lc->nin && ok; i++) {
            in_port[i] = -1;
            for (int k = 0; k < nports; k++)
                if (msd_ci_eq_n(tp[2 + k], tl[2 + k], lc->in[i]))
                    in_port[i] = k;
            if (in_port[i] < 0)
                ok = 0;
        }
        for (int j = 0; j < lc->nout && ok; j++) {
            out_port[j] = -1;
            for (int k = 0; k < nports; k++)
                if (msd_ci_eq_n(tp[2 + k], tl[2 + k], lc->out[j]))
                    out_port[j] = k;
            if (out_port[j] < 0)
                ok = 0;
        }
        for (int k = 0; k < nports; k++) {
            if (msd_ci_eq_n(tp[2 + k], tl[2 + k], "vdd")) vdd_port = k;
            if (msd_ci_eq_n(tp[2 + k], tl[2 + k], "vss")) vss_port = k;
        }
        if (!ok || vdd_port < 0 || vss_port < 0)
            continue;

        sigs[li].valid = 1;
        sigs[li].nports = (unsigned char)nports;
        sigs[li].vdd_port = (signed char)vdd_port;
        sigs[li].vss_port = (signed char)vss_port;
        for (int i = 0; i < 6; i++)
            sigs[li].in_port[i] = (i < lc->nin) ? (signed char)in_port[i] : -1;
        for (int j = 0; j < 2; j++)
            sigs[li].out_port[j] = (j < lc->nout) ? (signed char)out_port[j] : -1;
        sigs[li].arst_port[0] = -1;
        sigs[li].arst_port[1] = -1;
        if (lc->kind == 1 || lc->kind == 2) {
            int dummy_inv = 0;
            if (lc->seq_has_clr) {
                int p = msd_tt_single_pin_ex(lc->seq_clr, lc->nin, &dummy_inv);
                if (p >= 0) sigs[li].arst_port[0] = (signed char)in_port[p];
            }
            if (lc->seq_has_pre) {
                int p = msd_tt_single_pin_ex(lc->seq_pre, lc->nin, &dummy_inv);
                if (p >= 0) sigs[li].arst_port[1] = (signed char)in_port[p];
            }
        }

        const char *vddn = pn[vdd_port];
        const char *vssn = pn[vss_port];
        const char *cn = lc->name;
        msd_build_inl_tpl(&tpls[li], c->nextcard, e, pn, nports);

        /* Compute large-signal schematic BSIM4 gate capacitance (nfet_05v0/pfet_05v0:
         * toxe=15.2nm -> Cox=2.272e-3 F/m^2, dlc=54nm, large-signal avg 0.67*Cox*W*Leff + 5e-10*W)
         * when the cell subckt is pure transistor schematic (no extracted C cards). */
        double c_pin_pf[6];
        for (int i = 0; i < lc->nin; i++)
            c_pin_pf[i] = (double)msd_lib_pool[lc->cap_off + i];
        {
            int has_explicit_c = 0;
            double gsum_f[6] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
            int ghit[6] = { 0, 0, 0, 0, 0, 0 };
            double rail_f = 0.0;
            for (struct card *fc = c->nextcard; fc != e; fc = fc->nextcard) {
                const char *fl = fc->line;
                if (!fl || fl[0] == '*' || fl[0] == '\0')
                    continue;
                if (fl[0] == 'c' || fl[0] == 'C') {
                    has_explicit_c = 1;
                    break;
                }
                const char *ft[6];
                size_t ftl[6];
                int ip_f = 0, wn_f = 0, ln_f = 0;
                if (msd_parse_fet_card(fl, ft, ftl, &ip_f, &wn_f, &ln_f)) {
                    double w_m = (double)wn_f * 1.0e-9;
                    double leff_m = ((double)ln_f - 108.0) * 1.0e-9;
                    if (leff_m < 1.0e-7) leff_m = 1.0e-7;
                    double cg_f = (0.50 * 2.272e-3) * w_m * leff_m + 5.0e-10 * w_m;
                    if (ip_f)
                        rail_f += (0.75 * 2.272e-3) * w_m * leff_m + 2.5e-10 * w_m;
                    for (int i = 0; i < lc->nin; i++) {
                        if (msd_ci_eq_n(ft[2], ftl[2], pn[in_port[i]])) {
                            gsum_f[i] += cg_f;
                            ghit[i] = 1;
                        }
                    }
                }
            }
            s_msd_rail_pf[li] = rail_f * 1.0e12;
            if (!has_explicit_c && !s_msd_has_uic) {
                for (int i = 0; i < lc->nin; i++)
                    if (ghit[i] && gsum_f[i] > 0.0)
                        c_pin_pf[i] = gsum_f[i] * 1.0e12;
            }
        }

        /* Emit companion XSPICE subckt after .ends while keeping original BSIM4 subckt intact */
        struct card *at = e;
        at = msd_add(at, tprintf(".subckt __msd_sc__%s%s", cn, plist), c);
        for (int i = 0; i < lc->nin; i++) {
            at = msd_add(at, tprintf("a__msdi%d [ %s ] [ __msdd%d ] __msd_adc", i, pn[in_port[i]], i), c);
            at = msd_add(at, tprintf("c__msdc%d %s %s %.6ge-12", i, pn[in_port[i]], vssn,
                                     c_pin_pf[i]), c);
        }
        at = msd_add(at, tprintf("r__msdv %s %s 1e15", vddn, vssn), c);

        /* input vector string */
        char ivec[256];
        ivec[0] = '\0';
        for (int i = 0; i < lc->nin; i++) {
            char tmp[32];
            snprintf(tmp, sizeof(tmp), " __msdd%d", i);
            strcat(ivec, tmp);
        }

        if (lc->kind == 0) {
            for (int j = 0; j < lc->nout; j++)
                at = msd_add(at, tprintf("a__msdg%d [%s ] __msdq%d __msd_%s__o%d", j, ivec, j, cn, j), c);
        } else if (lc->kind == 3) {
            at = msd_add(at, tprintf("a__msdg0 __msdq0 __msd_%s__o0", cn), c);
        } else {
            char dnode[32], cnode[32], snode[32], rnode[32];
            int pinv = 0;
            int p = msd_tt_single_pin_ex(lc->seq_next, lc->nin, &pinv);
            if (p >= 0) {
                snprintf(dnode, sizeof(dnode), "%s__msdd%d", pinv ? "~ " : "", p);
            } else {
                snprintf(dnode, sizeof(dnode), "__msdhn");
                at = msd_add(at, tprintf("a__msdhn [%s ] __msdhn __msd_%s__hn", ivec, cn), c);
            }
            p = msd_tt_single_pin_ex(lc->seq_clk, lc->nin, &pinv);
            if (p >= 0) {
                snprintf(cnode, sizeof(cnode), "%s__msdd%d", pinv ? "~ " : "", p);
            } else {
                snprintf(cnode, sizeof(cnode), "__msdhc");
                at = msd_add(at, tprintf("a__msdhc [%s ] __msdhc __msd_%s__hc", ivec, cn), c);
            }
            if (lc->seq_has_pre) {
                p = msd_tt_single_pin_ex(lc->seq_pre, lc->nin, &pinv);
                if (p >= 0) {
                    snprintf(snode, sizeof(snode), "%s__msdd%d", pinv ? "~ " : "", p);
                } else {
                    snprintf(snode, sizeof(snode), "__msdhs");
                    at = msd_add(at, tprintf("a__msdhs [%s ] __msdhs __msd_%s__hs", ivec, cn), c);
                }
            } else {
                snprintf(snode, sizeof(snode), "null");
            }
            if (lc->seq_has_clr) {
                p = msd_tt_single_pin_ex(lc->seq_clr, lc->nin, &pinv);
                if (p >= 0) {
                    snprintf(rnode, sizeof(rnode), "%s__msdd%d", pinv ? "~ " : "", p);
                } else {
                    snprintf(rnode, sizeof(rnode), "__msdhr");
                    at = msd_add(at, tprintf("a__msdhr [%s ] __msdhr __msd_%s__hr", ivec, cn), c);
                }
            } else {
                snprintf(rnode, sizeof(rnode), "null");
            }
            at = msd_add(at, tprintf("a__msdg0 %s %s %s %s %s %s __msd_%s__%s",
                                     dnode, cnode, snode, rnode,
                                     lc->seq_oinv ? "null" : "__msdq0",
                                     lc->seq_oinv ? "__msdq0" : "null",
                                     cn, lc->kind == 1 ? "ff" : "lat"), c);
        }
        for (int j = 0; j < lc->nout; j++)
            at = msd_add(at, tprintf("a__msdo%d [ __msdq%d ] [ %s ] __msd_dac", j, j, pn[out_port[j]]), c);
        at = msd_add(at, tprintf(".ends __msd_sc__%s", cn), e);

        used[li] = 1;
        n_rewritten++;
        c = at;
    }

    if (!n_rewritten) {
        tfree(tpls);
        return 0;
    }

    /* Build top-down explicit-DC VDD reachability across all user .subckt scopes
     * so cells on LDO, power-gated, or PWL rails stay genuine BSIM4 analog! */
    MsdMap top_dc_vdd, top_dc_gnd, global_vdd, global_gnd, sub_idx_map;
    msd_map_init(&top_dc_vdd, 64);
    msd_map_init(&top_dc_gnd, 64);
    msd_map_init(&global_vdd, 16);
    msd_map_init(&global_gnd, 16);
    msd_solve_scope_dc_nets(deck_head->nextcard, NULL, 1, NULL, NULL, &top_dc_vdd, &top_dc_gnd);

    for (struct card *c = deck_head->nextcard; c; c = c->nextcard) {
        if (!c->line || !ciprefix(".global", c->line))
            continue;
        const char *gtp[64];
        size_t gtl[64];
        int gnt = msd_split_ws(c->line, gtp, gtl, 64);
        int glim = gnt < 64 ? gnt : 64;
        for (int k = 1; k < glim; k++) {
            if (msd_map_get(&top_dc_vdd, gtp[k], gtl[k]) >= 0)
                msd_map_set(&global_vdd, gtp[k], gtl[k], 1);
            if (msd_map_get(&top_dc_gnd, gtp[k], gtl[k]) >= 0)
                msd_map_set(&global_gnd, gtp[k], gtl[k], 1);
        }
    }

    int cap_subs = 32, nsubs = 0;
    MsdSubScopeInfo *subs = TMALLOC(MsdSubScopeInfo, cap_subs);
    msd_map_init(&sub_idx_map, 64);
    for (struct card *c = deck_head->nextcard; c; c = c->nextcard) {
        char *l = c->line;
        if (!l || l[0] != '.' || !ciprefix(".subckt", l))
            continue;
        const char *tp[512];
        size_t tl[512];
        int nt = msd_split_ws(l, tp, tl, 512);
        if (nt > 512) nt = 512;
        size_t dummy_len = 0;
        if (nt >= 2 &&
            (msd_find_lib_suffix(tp[1], tl[1], &dummy_len) != NULL ||
             (tl[1] > 10 && msd_ci_prefix(tp[1], "__msd_sc__", 10)))) {
            while (c && !(c->line && ciprefix(".ends", c->line)))
                c = c->nextcard;
            if (!c)
                break;
            continue;
        }
        struct card *e = c->nextcard;
        int d = 1;
        while (e) {
            if (e->line && ciprefix(".subckt", e->line)) d++;
            else if (e->line && ciprefix(".ends", e->line)) {
                d--;
                if (d == 0) break;
            }
            e = e->nextcard;
        }
        if (!e || nt < 2)
            break;
        if (nsubs == cap_subs) {
            cap_subs *= 2;
            subs = TREALLOC(MsdSubScopeInfo, subs, cap_subs);
        }
        int si = nsubs++;
        MsdSubScopeInfo *S = &subs[si];
        memset(S, 0, sizeof(*S));
        S->name = msd_dup_n(tp[1], tl[1]);
        S->begin = c->nextcard;
        S->end = e;
        int np = 0;
        for (int k = 2; k < nt; k++) {
            if (memchr(tp[k], '=', tl[k]) || msd_ci_eq_n(tp[k], tl[k], "params:"))
                break;
            np++;
        }
        S->nports = np;
        S->ports = TMALLOC(char *, np > 0 ? np : 1);
        S->port_vdd_ok = TMALLOC(unsigned char, np > 0 ? np : 1);
        S->port_vdd_bad = TMALLOC(unsigned char, np > 0 ? np : 1);
        S->port_gnd_ok = TMALLOC(unsigned char, np > 0 ? np : 1);
        S->port_gnd_bad = TMALLOC(unsigned char, np > 0 ? np : 1);
        memset(S->port_vdd_ok, 0, (size_t)(np > 0 ? np : 1));
        memset(S->port_vdd_bad, 0, (size_t)(np > 0 ? np : 1));
        memset(S->port_gnd_ok, 0, (size_t)(np > 0 ? np : 1));
        memset(S->port_gnd_bad, 0, (size_t)(np > 0 ? np : 1));
        for (int p = 0; p < np; p++)
            S->ports[p] = msd_dup_n(tp[2 + p], tl[2 + p]);
        msd_map_init(&S->dc_vdd, 32);
        msd_map_init(&S->dc_gnd, 32);
        msd_map_set(&sub_idx_map, tp[1], tl[1], si);
        c = e;
    }

    if (nsubs > 0) {
        msd_propagate_x_calls_in_range(deck_head->nextcard, NULL, 1,
                                       &top_dc_vdd, &top_dc_gnd, &sub_idx_map, subs);
        for (int pass = 0; pass < 8; pass++) {
            for (int si = 0; si < nsubs; si++) {
                MsdSubScopeInfo *S = &subs[si];
                if (!S->instantiated)
                    continue;
                msd_map_free(&S->dc_vdd);
                msd_map_free(&S->dc_gnd);
                msd_map_init(&S->dc_vdd, 32);
                msd_map_init(&S->dc_gnd, 32);
                MsdMap svdd, sgnd;
                msd_map_init(&svdd, (size_t)S->nports + 16);
                msd_map_init(&sgnd, (size_t)S->nports + 16);
                for (size_t gi = 0; gi < global_vdd.cap; gi++)
                    if (global_vdd.keys[gi])
                        msd_map_set(&svdd, global_vdd.keys[gi], strlen(global_vdd.keys[gi]), 1);
                for (size_t gi = 0; gi < global_gnd.cap; gi++)
                    if (global_gnd.keys[gi])
                        msd_map_set(&sgnd, global_gnd.keys[gi], strlen(global_gnd.keys[gi]), 1);
                for (int p = 0; p < S->nports; p++) {
                    if (S->port_vdd_ok[p] && !S->port_vdd_bad[p])
                        msd_map_set(&svdd, S->ports[p], strlen(S->ports[p]), 1);
                    if (S->port_gnd_ok[p] && !S->port_gnd_bad[p])
                        msd_map_set(&sgnd, S->ports[p], strlen(S->ports[p]), 1);
                }
                msd_solve_scope_dc_nets(S->begin, S->end, 1, &svdd, &sgnd, &S->dc_vdd, &S->dc_gnd);
                msd_map_free(&svdd);
                msd_map_free(&sgnd);
            }
            for (int si = 0; si < nsubs; si++) {
                MsdSubScopeInfo *S = &subs[si];
                if (!S->instantiated)
                    continue;
                msd_propagate_x_calls_in_range(S->begin, S->end, 1,
                                               &S->dc_vdd, &S->dc_gnd, &sub_idx_map, subs);
            }
        }
    }

    /* Classify X instances inside every non-7t5v0 .subckt scope (and top-level) */
    for (int si = 0; si < nsubs; si++) {
        MsdSubScopeInfo *S = &subs[si];
        if (!S->instantiated)
            continue;
        MsdMap sp;
        msd_map_init(&sp, (size_t)(S->nports > 0 ? S->nports : 8));
        for (int p = 0; p < S->nports; p++)
            msd_map_put(&sp, S->ports[p], strlen(S->ports[p]), p);
        msd_fold_inlined_cells(S->begin, S->end, tpls, sigs, used, &sp, &S->dc_vdd);
        msd_classify_and_rewrite_scope(S->begin, S->end, sigs, has_antenna,
                                       antenna_vdd_port, &sp, &S->dc_vdd);
        msd_map_free(&sp);
    }
    tfree(tpls);
    /* Top-level X instances outside any .subckt (evaluated together so Rules A/B apply!) */
    msd_classify_and_rewrite_scope(deck_head->nextcard, NULL, sigs, has_antenna,
                                   antenna_vdd_port, NULL, &top_dc_vdd);

    for (int si = 0; si < nsubs; si++) {
        MsdSubScopeInfo *S = &subs[si];
        tfree(S->name);
        for (int p = 0; p < S->nports; p++)
            tfree(S->ports[p]);
        tfree(S->ports);
        tfree(S->port_vdd_ok);
        tfree(S->port_vdd_bad);
        tfree(S->port_gnd_ok);
        tfree(S->port_gnd_bad);
        msd_map_free(&S->dc_vdd);
        msd_map_free(&S->dc_gnd);
    }
    tfree(subs);
    msd_map_free(&sub_idx_map);
    msd_map_free(&top_dc_vdd);
    msd_map_free(&top_dc_gnd);
    msd_map_free(&global_vdd);
    msd_map_free(&global_gnd);

    /* placeholder models (final per-instance models are emitted post-expansion) */
    struct card *at = deck_head;
    at = msd_add(at, copy(".model __msd_adc adc_bridge(in_low=0.864 in_high=0.936 rise_delay=1e-12 fall_delay=1e-12)"), deck_head);
    at = msd_add(at, copy(".model __msd_dac dac_bridge(out_low=0 out_high=1.8 out_undef=0.9 input_load=1e-15 t_rise=1e-10 t_fall=1e-10)"), deck_head);
    for (int li = 0; li < MSD_LIB_NCELLS; li++) {
        if (!used[li])
            continue;
        const MsdLibCell *lc = &msd_lib_cells[li];
        char tbuf[80];
        if (lc->kind == 0) {
            for (int j = 0; j < lc->nout; j++) {
                msd_tt_string(lc->tt[j], lc->nin, tbuf);
                at = msd_add(at, tprintf(".model __msd_%s__o%d d_lut(rise_delay=1e-10 fall_delay=1e-10 input_load=1e-15 table_values=\"%s\")",
                                         lc->name, j, tbuf), deck_head);
            }
        } else if (lc->kind == 3) {
            at = msd_add(at, tprintf(".model __msd_%s__o0 %s(load=1e-15)", lc->name,
                                     (lc->tt[0] & 1ULL) ? "d_pullup" : "d_pulldown"), deck_head);
        } else {
            static const char *hn[4] = { "hn", "hc", "hs", "hr" };
            unsigned long long ht[4] = { lc->seq_next, lc->seq_clk, lc->seq_pre, lc->seq_clr };
            for (int h = 0; h < 4; h++) {
                msd_tt_string(ht[h], lc->nin, tbuf);
                at = msd_add(at, tprintf(".model __msd_%s__%s d_lut(rise_delay=1e-12 fall_delay=1e-12 input_load=1e-15 table_values=\"%s\")",
                                         lc->name, hn[h], tbuf), deck_head);
            }
            if (lc->kind == 1)
                at = msd_add(at, tprintf(".model __msd_%s__ff d_dff(clk_delay=1e-10 set_delay=1e-10 reset_delay=1e-10 rise_delay=1e-12 fall_delay=1e-12 ic=0)",
                                         lc->name), deck_head);
            else
                at = msd_add(at, tprintf(".model __msd_%s__lat d_dlatch(data_delay=1e-10 enable_delay=1e-10 set_delay=1e-10 reset_delay=1e-10 rise_delay=1e-12 fall_delay=1e-12 ic=0)",
                                         lc->name), deck_head);
        }
    }
    printf("Note: exp_fast mixed-signal partitioner: %d standard-cell definitions mapped to XSPICE digital primitives\n",
           n_rewritten);
    return n_rewritten;
}

/* ------------------------------------------------------------------------- */
/* Step B: post-expansion bridge fusion, supply resolution and timing        */
/* ------------------------------------------------------------------------- */

#define MSD_MAXTOK 32

typedef struct {
    struct card *card;
    char   role;       /* i adc, o dac, c cap, v marker, g gate, h helper */
    int    ridx;
    int    inst;
    int    ntok;
    char  *tok[MSD_MAXTOK];
    int    del;
    int    next_on_net; /* adc/cap linked list per analog net */
} MsdCard;

typedef struct {
    char  *key;
    int    lib;
    int    marker;
    int    gate[2];
    int    adc[6];
    int    dac[2];
    double vdd;
    double vss;
} MsdInst;

typedef struct {
    char  *name;
    int    ndac, dac;
    int    nadc, adc_head;
    int    ncap, cap_head;
    int    hard_ext; /* touched by MOSFET/diode/non-grounded-V/B/E/G/F/H */
    int    is_rail;  /* '0' or pure-DC grounded Vsource rail */
    int    is_vsrc;  /* grounded time-varying independent Vsource (clk/reset) */
    int    ref;      /* referenced by .save/.print/.ic/control lines */
} MsdNet;

typedef struct {
    struct card *card;
    char        *n1;
    char        *n2;
    double       val;
} MsdPassive;

typedef struct {
    int    drv_inst;  /* -1 none / analog */
    int    drv_out;
    double load_pf;
    double wire_d_ns;
    double slew_ns;
    int    fanout;
    int    has_dac;
} MsdDNode;

static int
msd_uf_find(int *p, int x)
{
    int r = x;
    while (p[r] != r)
        r = p[r];
    while (p[x] != r) {
        int nx = p[x];
        p[x] = r;
        x = nx;
    }
    return r;
}

static const char *
msd_resolve(const MsdMap *alias, char **tgt, const char *n)
{
    int a = msd_map_get(alias, n, strlen(n));
    return a >= 0 ? tgt[a] : n;
}

static int
msd_model_id(MsdMap *models, int *nmodels, const char *key)
{
    int m = msd_map_get(models, key, strlen(key));
    if (m >= 0)
        return m;
    m = (*nmodels)++;
    msd_map_put(models, key, strlen(key), m);
    return -1 - m;
}

static void
msd_ext_add_text(MsdMap *ext, const char *s)
{
    char low[512];
    while (*s) {
        while (*s && msd_is_sep(*s))
            s++;
        if (!*s)
            break;
        const char *b = s;
        while (*s && !msd_is_sep(*s))
            s++;
        size_t n = (size_t)(s - b);
        if (n < sizeof(low)) {
            for (size_t i = 0; i < n; i++)
                low[i] = (char)tolower((unsigned char)b[i]);
            msd_map_put(ext, low, n, 1);
        }
    }
}

void
msd_partition_post(struct card *deck_head,
                   const wordlist *wl_first,
                   const wordlist *controls)
{
    if (!deck_head)
        return;

    /* ---- pass 0: collect marked cards ---- */
    int ncards = 0;
    for (struct card *c = deck_head->nextcard; c; c = c->nextcard) {
        const char *l = c->line;
        if (!l || l[0] == '*' || l[0] == '.')
            continue;
        const char *sp = l;
        while (*sp && *sp != ' ' && *sp != '\t')
            sp++;
        const char *m = strstr(l, "__msd");
        if (m && m < sp)
            ncards++;
    }
    if (ncards == 0)
        return;

    MsdCard *mc = TMALLOC(MsdCard, ncards);
    int nmc = 0;
    MsdMap ext, vsrc_sig, extref, instmap;
    msd_map_init(&ext, 1 << 16);
    msd_map_init(&vsrc_sig, 256);
    msd_map_init(&extref, 1 << 10);
    msd_map_init(&instmap, (size_t)ncards / 4 + 16);
    MsdInst *inst = TMALLOC(MsdInst, ncards / 2 + 16);
    int ninst = 0;

    int cap_rcr = 256, n_rcr = 0;
    int cap_rcc = 256, n_rcc = 0;
    MsdPassive *rcr = TMALLOC(MsdPassive, cap_rcr);
    MsdPassive *rcc = TMALLOC(MsdPassive, cap_rcc);

    /* supply map from explicit DC V sources: net -> index into vdc[] */
    MsdMap vmap;
    msd_map_init(&vmap, 256);
    int cap_vdc = 256, nvdc = 0;
    double *vdc = TMALLOC(double, cap_vdc);
    vdc[nvdc] = 0.0;
    msd_map_set(&vmap, "0", 1, nvdc++);

    int cap_vedge = 32, n_vedge = 0;
    MsdDcVEdge *vedge = TMALLOC(MsdDcVEdge, cap_vedge);

    for (struct card *c = deck_head->nextcard; c; c = c->nextcard) {
        char *l = c->line;
        if (!l || l[0] == '*' || l[0] == '\0')
            continue;
        const char *tp[MSD_MAXTOK];
        size_t tl[MSD_MAXTOK];
        const char *sp = l;
        while (*sp && *sp != ' ' && *sp != '\t')
            sp++;
        const char *m = strstr(l, "__msd");
        if (l[0] != '.' && m && m < sp) {
            int nt = msd_split_ws(l, tp, tl, MSD_MAXTOK);
            if (nt > MSD_MAXTOK || nt < 2)
                continue;
            MsdCard *k = &mc[nmc];
            memset(k, 0, sizeof(*k));
            k->card = c;
            k->next_on_net = -1;
            k->role = m[5];
            k->ridx = atoi(m + 6);
            k->ntok = nt;
            for (int t = 0; t < nt; t++)
                k->tok[t] = msd_dup_n(tp[t], tl[t]);
            /* instance key: between "<c>." and the '.' before "__msd" */
            const char *q = m;
            while (q > l && q[-1] != '.')
                q--;
            const char *kb = (l[1] == '.') ? l + 2 : l;
            size_t kn = (q > kb) ? (size_t)(q - 1 - kb) : 0;
            int id = msd_map_get(&instmap, kb, kn);
            if (id < 0) {
                id = ninst++;
                msd_map_put(&instmap, kb, kn, id);
                MsdInst *I = &inst[id];
                memset(I, 0, sizeof(*I));
                I->key = msd_dup_n(kb, kn);
                I->lib = -1;
                I->marker = -1;
                I->gate[0] = I->gate[1] = -1;
                for (int a = 0; a < 6; a++) I->adc[a] = -1;
                I->dac[0] = I->dac[1] = -1;
                I->vdd = -1.0;
                I->vss = 0.0;
            }
            k->inst = id;
            MsdInst *I = &inst[id];
            if (k->role == 'i' && k->ridx >= 0 && k->ridx < 6)
                I->adc[k->ridx] = nmc;
            else if (k->role == 'o' && k->ridx >= 0 && k->ridx < 2)
                I->dac[k->ridx] = nmc;
            else if (k->role == 'v')
                I->marker = nmc;
            else if (k->role == 'g' && k->ridx >= 0 && k->ridx < 2) {
                I->gate[k->ridx] = nmc;
                const char *mt = k->tok[nt - 1];
                const char *cb = strstr(mt, "__msd_");
                if (cb) {
                    cb += 6;
                    const char *ce = strstr(cb, "__");
                    if (ce)
                        I->lib = msd_lib_find(cb, (size_t)(ce - cb));
                }
            }
            nmc++;
            continue;
        }
        /* non-marked card: classify plain passive R/C vs hard analog devices */
        if (l[0] == '.') {
            msd_ext_add_text(&extref, l);
        } else {
            char c0 = (char)tolower((unsigned char)l[0]);
            if (c0 == 'r') {
                int nt = msd_split_ws(l, tp, tl, MSD_MAXTOK);
                int ok = 0;
                double rv = (nt == 4) ? msd_parse_num(tp[3], tl[3], &ok) : 0.0;
                if (nt == 4 && ok && rv > 0.0 && rv < 1.0e9) {
                    if (n_rcr == cap_rcr) {
                        cap_rcr *= 2;
                        rcr = TREALLOC(MsdPassive, rcr, cap_rcr);
                    }
                    rcr[n_rcr].card = c;
                    rcr[n_rcr].n1 = msd_dup_n(tp[1], tl[1]);
                    rcr[n_rcr].n2 = msd_dup_n(tp[2], tl[2]);
                    rcr[n_rcr].val = rv;
                    n_rcr++;
                    continue;
                }
            } else if (c0 == 'c') {
                int nt = msd_split_ws(l, tp, tl, MSD_MAXTOK);
                int ok = 0;
                double cv = (nt == 4) ? msd_parse_num(tp[3], tl[3], &ok) : 0.0;
                if (nt == 4 && ok && cv >= 0.0) {
                    if (n_rcc == cap_rcc) {
                        cap_rcc *= 2;
                        rcc = TREALLOC(MsdPassive, rcc, cap_rcc);
                    }
                    rcc[n_rcc].card = c;
                    rcc[n_rcc].n1 = msd_dup_n(tp[1], tl[1]);
                    rcc[n_rcc].n2 = msd_dup_n(tp[2], tl[2]);
                    rcc[n_rcc].val = cv;
                    n_rcc++;
                    continue;
                }
            } else if (c0 == 'v') {
                const char *vn1 = NULL, *vn2 = NULL;
                size_t vl1 = 0, vl2 = 0;
                double vv = 0.0;
                if (msd_parse_dc_vsrc_card(l, &vn1, &vl1, &vn2, &vl2, &vv)) {
                    if (n_vedge == cap_vedge) {
                        cap_vedge *= 2;
                        vedge = TREALLOC(MsdDcVEdge, vedge, cap_vedge);
                    }
                    vedge[n_vedge].n1 = vn1; vedge[n_vedge].l1 = vl1;
                    vedge[n_vedge].n2 = vn2; vedge[n_vedge].l2 = vl2;
                    vedge[n_vedge].vdc = vv;
                    n_vedge++;
                    continue;
                }
                int nt = msd_split_ws(l, tp, tl, MSD_MAXTOK);
                if (nt >= 4 && nt <= MSD_MAXTOK && tl[2] == 1 && tp[2][0] == '0') {
                    /* Grounded time-varying independent Vsource (PULSE/PWL/SIN clk/reset) */
                    msd_map_put(&vsrc_sig, tp[1], tl[1], 1);
                    continue;
                }
            }
            const char *s = l;
            while (*s && *s != ' ' && *s != '\t')
                s++;
            msd_ext_add_text(&ext, s);
        }
    }
    for (const wordlist *w = wl_first; w; w = w->wl_next)
        if (w->wl_word)
            msd_ext_add_text(&extref, w->wl_word);
    for (const wordlist *w = controls; w; w = w->wl_next)
        if (w->wl_word)
            msd_ext_add_text(&extref, w->wl_word);

    /* Propagate explicit DC V-source potentials from node '0' (handles Vdd vdd vss 1.8 & 0V ammeters) */
    for (int pass = 0; pass < 8; pass++) {
        int chg = 0;
        for (int e = 0; e < n_vedge; e++) {
            int i1 = msd_map_get(&vmap, vedge[e].n1, vedge[e].l1);
            int i2 = msd_map_get(&vmap, vedge[e].n2, vedge[e].l2);
            if (i2 >= 0 && i1 < 0) {
                if (nvdc == cap_vdc) {
                    cap_vdc *= 2;
                    vdc = TREALLOC(double, vdc, cap_vdc);
                }
                vdc[nvdc] = vdc[i2] + vedge[e].vdc;
                msd_map_set(&vmap, vedge[e].n1, vedge[e].l1, nvdc++);
                chg = 1;
            } else if (i1 >= 0 && i2 < 0) {
                if (nvdc == cap_vdc) {
                    cap_vdc *= 2;
                    vdc = TREALLOC(double, vdc, cap_vdc);
                }
                vdc[nvdc] = vdc[i1] - vedge[e].vdc;
                msd_map_set(&vmap, vedge[e].n2, vedge[e].l2, nvdc++);
                chg = 1;
            }
        }
        if (!chg)
            break;
    }
    tfree(vedge);

    /* ---- supply resolution (STRICT explicit DC source per cell vdd pin; NEVER fall back to vmax!) ---- */
    double rail_cap_pf = 0.0;
    const char *rail_vn0 = NULL;
    const char *rail_sn0 = NULL;
    int kept_marker = 0;
    for (int i = 0; i < ninst; i++) {
        MsdInst *I = &inst[i];
        double v = 1.8;
        if (I->marker >= 0 && mc[I->marker].ntok >= 3) {
            const char *vn = mc[I->marker].tok[1];
            const char *sn = mc[I->marker].tok[2];
            int vi = msd_map_get(&vmap, vn, strlen(vn));
            if (vi >= 0 && vdc[vi] > 0.5) {
                v = vdc[vi];
                if (!rail_vn0) {
                    rail_vn0 = vn;
                    rail_sn0 = sn;
                }
                if (I->lib >= 0 && I->lib < MSD_LIB_NCELLS)
                    rail_cap_pf += s_msd_rail_pf[I->lib];
            }
            int si = msd_map_get(&vmap, sn, strlen(sn));
            if (si >= 0)
                I->vss = vdc[si];
            if (kept_marker)
                mc[I->marker].del = 1;
            else
                kept_marker = 1;
        }
        I->vdd = v;
    }

    /* ---- analog nets touched by bridges / pin caps / passive R interconnect ---- */
    size_t net_cap = (size_t)nmc + (size_t)n_rcr * 2 + 32;
    MsdMap netmap;
    msd_map_init(&netmap, net_cap);
    MsdNet *net = TMALLOC(MsdNet, net_cap);
    int nnet = 0;

#define MSD_INTERN_NET(an_ptr, an_len, out_ni) do { \
        int _ni = msd_map_get(&netmap, (an_ptr), (an_len)); \
        if (_ni < 0) { \
            _ni = nnet++; \
            msd_map_put(&netmap, (an_ptr), (an_len), _ni); \
            MsdNet *_N = &net[_ni]; \
            memset(_N, 0, sizeof(*_N)); \
            _N->name = msd_dup_n((an_ptr), (an_len)); \
            _N->dac = -1; \
            _N->adc_head = -1; \
            _N->cap_head = -1; \
            _N->is_rail = (((an_len) == 1 && (an_ptr)[0] == '0') || \
                           (msd_map_get(&vmap, (an_ptr), (an_len)) >= 0)); \
            _N->is_vsrc = (!_N->is_rail && msd_map_get(&vsrc_sig, (an_ptr), (an_len)) >= 0); \
            _N->hard_ext = (msd_map_get(&ext, (an_ptr), (an_len)) >= 0); \
            _N->ref = (msd_map_get(&extref, (an_ptr), (an_len)) >= 0); \
        } \
        (out_ni) = _ni; \
    } while (0)

    for (int k = 0; k < nmc; k++) {
        MsdCard *K = &mc[k];
        if (K->del)
            continue;
        const char *an = NULL;
        if (K->role == 'i' && K->ntok >= 8)
            an = K->tok[2];          /* a [ an ] [ d ] model */
        else if (K->role == 'o' && K->ntok >= 8)
            an = K->tok[5];          /* a [ d ] [ an ] model */
        else if (K->role == 'c' && K->ntok >= 4)
            an = K->tok[1];
        if (!an)
            continue;
        int ni;
        MSD_INTERN_NET(an, strlen(an), ni);
        MsdNet *N = &net[ni];
        if (K->role == 'i') {
            N->nadc++;
            K->next_on_net = N->adc_head;
            N->adc_head = k;
        } else if (K->role == 'o') {
            N->ndac++;
            N->dac = k;
        } else {
            N->ncap++;
            K->next_on_net = N->cap_head;
            N->cap_head = k;
        }
    }

    int *rcr_u = TMALLOC(int, n_rcr + 1);
    int *rcr_v = TMALLOC(int, n_rcr + 1);
    for (int e = 0; e < n_rcr; e++) {
        MSD_INTERN_NET(rcr[e].n1, strlen(rcr[e].n1), rcr_u[e]);
        MSD_INTERN_NET(rcr[e].n2, strlen(rcr[e].n2), rcr_v[e]);
    }
#undef MSD_INTERN_NET

    /* ---- Rule C: Union-Find across non-rail passive-R interconnect trees ---- */
    int *uf_p = TMALLOC(int, nnet + 1);
    for (int ni = 0; ni < nnet; ni++)
        uf_p[ni] = ni;
    for (int e = 0; e < n_rcr; e++) {
        int u = rcr_u[e], v = rcr_v[e];
        if (net[u].is_rail || net[v].is_rail)
            continue;
        int ru = msd_uf_find(uf_p, u);
        int rv = msd_uf_find(uf_p, v);
        if (ru != rv)
            uf_p[rv] = ru;
    }

    int *c_ndac = TMALLOC(int, nnet + 1);
    int *c_dac = TMALLOC(int, nnet + 1);
    int *c_nadc = TMALLOC(int, nnet + 1);
    int *c_hext = TMALLOC(int, nnet + 1);
    int *c_rail_r = TMALLOC(int, nnet + 1);
    int *c_nvsrc = TMALLOC(int, nnet + 1);
    int *c_vsrc_ni = TMALLOC(int, nnet + 1);
    int *c_nref = TMALLOC(int, nnet + 1);
    int *c_ref_ni = TMALLOC(int, nnet + 1);
    int *c_other_ref = TMALLOC(int, nnet + 1);
    unsigned char *c_collapse = TMALLOC(unsigned char, nnet + 1);
    double *c_rsum = TMALLOC(double, nnet + 1);
    double *c_cpf = TMALLOC(double, nnet + 1);

    for (int ni = 0; ni < nnet; ni++) {
        c_ndac[ni] = 0;
        c_dac[ni] = -1;
        c_nadc[ni] = 0;
        c_hext[ni] = 0;
        c_rail_r[ni] = 0;
        c_nvsrc[ni] = 0;
        c_vsrc_ni[ni] = -1;
        c_nref[ni] = 0;
        c_ref_ni[ni] = -1;
        c_other_ref[ni] = 0;
        c_collapse[ni] = 0;
        c_rsum[ni] = 0.0;
        c_cpf[ni] = 0.0;
    }
    for (int e = 0; e < n_rcr; e++) {
        int u = rcr_u[e], v = rcr_v[e];
        if (net[u].is_rail && !net[v].is_rail) {
            c_rail_r[msd_uf_find(uf_p, v)] = 1;
        } else if (net[v].is_rail && !net[u].is_rail) {
            c_rail_r[msd_uf_find(uf_p, u)] = 1;
        } else if (!net[u].is_rail && !net[v].is_rail) {
            c_rsum[msd_uf_find(uf_p, u)] += rcr[e].val;
        }
    }
    /* Non-rail passive C connected to an unrecognized/hard-ext net blocks R-collapse */
    for (int e = 0; e < n_rcc; e++) {
        int iu = msd_map_get(&netmap, rcc[e].n1, strlen(rcc[e].n1));
        int iv = msd_map_get(&netmap, rcc[e].n2, strlen(rcc[e].n2));
        int u_rail = ((rcc[e].n1[0] == '0' && rcc[e].n1[1] == '\0') ||
                      msd_map_get(&vmap, rcc[e].n1, strlen(rcc[e].n1)) >= 0);
        int v_rail = ((rcc[e].n2[0] == '0' && rcc[e].n2[1] == '\0') ||
                      msd_map_get(&vmap, rcc[e].n2, strlen(rcc[e].n2)) >= 0);
        if (iu < 0 && !u_rail && msd_map_get(&ext, rcc[e].n1, strlen(rcc[e].n1)) >= 0 && iv >= 0 && !net[iv].is_rail)
            c_hext[msd_uf_find(uf_p, iv)] = 1;
        if (iv < 0 && !v_rail && msd_map_get(&ext, rcc[e].n2, strlen(rcc[e].n2)) >= 0 && iu >= 0 && !net[iu].is_rail)
            c_hext[msd_uf_find(uf_p, iu)] = 1;
    }

    for (int ni = 0; ni < nnet; ni++) {
        if (net[ni].is_rail)
            continue;
        int r = msd_uf_find(uf_p, ni);
        c_ndac[r] += net[ni].ndac;
        if (net[ni].dac >= 0)
            c_dac[r] = net[ni].dac;
        c_nadc[r] += net[ni].nadc;
        if (net[ni].hard_ext)
            c_hext[r] = 1;
        if (net[ni].is_vsrc) {
            c_nvsrc[r]++;
            c_vsrc_ni[r] = ni;
        }
        if (net[ni].ref) {
            c_nref[r]++;
            c_ref_ni[r] = ni;
            if (!net[ni].is_vsrc)
                c_other_ref[r]++;
        }
    }

    for (int ni = 0; ni < nnet; ni++) {
        if (net[ni].is_rail || uf_p[ni] != ni)
            continue;
        if (c_ndac[ni] == 1 && !c_hext[ni] && !c_rail_r[ni] && c_nvsrc[ni] == 0 && c_nref[ni] <= 1) {
            /* Type 1: purely digital gate-driven net or SPEF RC tree */
            c_collapse[ni] = 1;
        } else if (c_ndac[ni] == 0 && c_nadc[ni] >= 1 && !c_hext[ni] && !c_rail_r[ni] &&
                   c_nvsrc[ni] == 1 && c_other_ref[ni] == 0) {
            /* Type 2: primary digital clock/reset Vsource SPEF RC tree */
            c_collapse[ni] = 2;
        }
    }

    /* Accumulate SPEF wire capacitance into Type-1 digital drivers & delete digital-only R/C */
    for (int e = 0; e < n_rcr; e++) {
        int u = rcr_u[e], v = rcr_v[e];
        if (!net[u].is_rail && !net[v].is_rail) {
            int r = msd_uf_find(uf_p, u);
            if (c_collapse[r] > 0 && rcr[e].card->line)
                rcr[e].card->line[0] = '*';
        }
    }
    for (int e = 0; e < n_rcc; e++) {
        int iu = msd_map_get(&netmap, rcc[e].n1, strlen(rcc[e].n1));
        int iv = msd_map_get(&netmap, rcc[e].n2, strlen(rcc[e].n2));
        int u_rail = (iu >= 0) ? net[iu].is_rail :
                     ((rcc[e].n1[0] == '0' && rcc[e].n1[1] == '\0') ||
                      msd_map_get(&vmap, rcc[e].n1, strlen(rcc[e].n1)) >= 0);
        int v_rail = (iv >= 0) ? net[iv].is_rail :
                     ((rcc[e].n2[0] == '0' && rcc[e].n2[1] == '\0') ||
                      msd_map_get(&vmap, rcc[e].n2, strlen(rcc[e].n2)) >= 0);
        int ru = (iu >= 0 && !u_rail) ? msd_uf_find(uf_p, iu) : -1;
        int rv = (iv >= 0 && !v_rail) ? msd_uf_find(uf_p, iv) : -1;
        double cpf = rcc[e].val * 1.0e12;
        if (ru >= 0 && c_collapse[ru] == 1)
            c_cpf[ru] += cpf;
        if (rv >= 0 && rv != ru && c_collapse[rv] == 1)
            c_cpf[rv] += cpf;
        int u_dig = u_rail || (ru >= 0 && c_collapse[ru] > 0);
        int v_dig = v_rail || (rv >= 0 && c_collapse[rv] > 0);
        if (u_dig && v_dig && rcc[e].card->line)
            rcc[e].card->line[0] = '*';
    }

    /* ---- fuse purely digital nets and collapsed SPEF RC components ---- */
    MsdMap alias;
    msd_map_init(&alias, (size_t)nmc + 16);
    char **alias_tgt = TMALLOC(char *, nmc + 16);
    int nalias = 0;
    int nfused = 0;

    int *c_master_adc = TMALLOC(int, nnet + 1);
    for (int ni = 0; ni < nnet; ni++)
        c_master_adc[ni] = -1;

    for (int ni = 0; ni < nnet; ni++) {
        MsdNet *N = &net[ni];
        if (N->is_rail) {
            /* Pin tied directly to VDD/VSS/0: keep 1 master adc_bridge per rail */
            if (N->ndac == 0 && N->nadc > 1) {
                int k0 = N->adc_head;
                const char *d0 = mc[k0].tok[5];
                for (int k = mc[k0].next_on_net; k >= 0; k = mc[k].next_on_net) {
                    alias_tgt[nalias] = copy(d0);
                    msd_map_set(&alias, mc[k].tok[5], strlen(mc[k].tok[5]), nalias++);
                    mc[k].del = 1;
                }
            }
            continue;
        }
        int r = msd_uf_find(uf_p, ni);
        if (c_collapse[r] == 1) {
            MsdCard *D = &mc[c_dac[r]];
            const char *d0 = D->tok[2];
            for (int k = N->adc_head; k >= 0; k = mc[k].next_on_net) {
                alias_tgt[nalias] = copy(d0);
                msd_map_set(&alias, mc[k].tok[5], strlen(mc[k].tok[5]), nalias++);
                mc[k].del = 1;
            }
            for (int k = N->cap_head; k >= 0; k = mc[k].next_on_net) {
                if (inst[mc[k].inst].lib < 0)
                    c_cpf[r] += 0.0012; /* antenna protection diode capacitance */
                mc[k].del = 1;
            }
        } else if (c_collapse[r] == 2) {
            for (int k = N->adc_head; k >= 0; k = mc[k].next_on_net) {
                if (c_master_adc[r] < 0) {
                    c_master_adc[r] = k;
                    /* Retarget master adc_bridge directly onto the root Vsource net */
                    const char *vnet = net[c_vsrc_ni[r]].name;
                    tfree(mc[k].tok[2]);
                    mc[k].tok[2] = copy(vnet);
                } else {
                    const char *d0 = mc[c_master_adc[r]].tok[5];
                    alias_tgt[nalias] = copy(d0);
                    msd_map_set(&alias, mc[k].tok[5], strlen(mc[k].tok[5]), nalias++);
                    mc[k].del = 1;
                }
            }
            for (int k = N->cap_head; k >= 0; k = mc[k].next_on_net)
                mc[k].del = 1;
        } else {
            /* Non-collapsed analog/mixed net: still fuse local single-net bridges */
            if (N->ndac == 0 && N->nadc > 1) {
                int k0 = N->adc_head;
                const char *d0 = mc[k0].tok[5];
                for (int k = mc[k0].next_on_net; k >= 0; k = mc[k].next_on_net) {
                    alias_tgt[nalias] = copy(d0);
                    msd_map_set(&alias, mc[k].tok[5], strlen(mc[k].tok[5]), nalias++);
                    mc[k].del = 1;
                }
            } else if (N->ndac == 1) {
                MsdCard *D = &mc[N->dac];
                const char *d0 = D->tok[2];
                for (int k = N->adc_head; k >= 0; k = mc[k].next_on_net) {
                    alias_tgt[nalias] = copy(d0);
                    msd_map_set(&alias, mc[k].tok[5], strlen(mc[k].tok[5]), nalias++);
                    mc[k].del = 1;
                }
                for (int k = N->cap_head; k >= 0; k = mc[k].next_on_net)
                    mc[k].del = 1;
            }
        }
    }

    for (int r = 0; r < nnet; r++) {
        if (net[r].is_rail || uf_p[r] != r || c_collapse[r] != 1)
            continue;
        MsdCard *D = &mc[c_dac[r]];
        if (c_nref[r] == 0) {
            D->del = 1;
            nfused++;
        } else if (c_ref_ni[r] >= 0) {
            /* Retarget kept dac_bridge directly to the .save-referenced output net */
            const char *rnet = net[c_ref_ni[r]].name;
            tfree(D->tok[5]);
            D->tok[5] = copy(rnet);
        }
    }

    /* ---- digital node table for timing ---- */
    MsdMap dmap;
    msd_map_init(&dmap, (size_t)ninst * 4 + 16);
    MsdDNode *dn = TMALLOC(MsdDNode, ninst * 3 + 16);
    int ndn = 0;
    char nbuf[1024];
    for (int i = 0; i < ninst; i++) {
        MsdInst *I = &inst[i];
        if (I->lib < 0)
            continue;
        const MsdLibCell *lc = &msd_lib_cells[I->lib];
        for (int j = 0; j < lc->nout; j++) {
            snprintf(nbuf, sizeof(nbuf), "%s.__msdq%d", I->key, j);
            int di = msd_map_put(&dmap, nbuf, strlen(nbuf), ndn);
            if (di == ndn) {
                MsdDNode *X = &dn[ndn++];
                X->drv_inst = i;
                X->drv_out = j;
                X->load_pf = 0.001;  /* local wire */
                X->wire_d_ns = 0.0;
                X->slew_ns = 0.3 * 1.8 / I->vdd;
                X->fanout = 0;
                X->has_dac = (I->dac[j] >= 0 && !mc[I->dac[j]].del);
                if (I->dac[j] >= 0) {
                    const char *an = mc[I->dac[j]].tok[5];
                    int ni = msd_map_get(&netmap, an, strlen(an));
                    if (ni >= 0 && !net[ni].is_rail) {
                        int r = msd_uf_find(uf_p, ni);
                        if (c_collapse[r] == 1) {
                            X->load_pf += c_cpf[r];
                            double r_eff = c_rsum[r] / (double)(c_nadc[r] + c_nref[r] + 1);
                            X->wire_d_ns = 0.69 * r_eff * c_cpf[r] * 1.0e-3; /* Ohm * pF -> ns */
                        } else if (X->has_dac) {
                            X->load_pf += 0.005;
                        }
                    } else if (X->has_dac) {
                        X->load_pf += 0.005;
                    }
                }
            }
        }
    }
    for (int i = 0; i < ninst; i++) {
        MsdInst *I = &inst[i];
        if (I->lib < 0)
            continue;
        const MsdLibCell *lc = &msd_lib_cells[I->lib];
        for (int k = 0; k < lc->nin; k++) {
            snprintf(nbuf, sizeof(nbuf), "%s.__msdd%d", I->key, k);
            const char *r = msd_resolve(&alias, alias_tgt, nbuf);
            int di = msd_map_get(&dmap, r, strlen(r));
            if (di >= 0) {
                dn[di].load_pf += msd_lib_pool[lc->cap_off + k] + 0.0005;
                dn[di].fanout++;
            }
        }
    }

    /* ---- timing (2 passes for slew propagation) ---- */
    double *rise = TMALLOC(double, ninst * 4 + 4);
    double *fall = TMALLOC(double, ninst * 4 + 4);
    double *base = TMALLOC(double, ninst * 4 + 4);
    double *aux1 = TMALLOC(double, ninst * 4 + 4);
    double *aux2 = TMALLOC(double, ninst * 4 + 4);
    double *trise = TMALLOC(double, ninst * 2 + 4);
    double *tfall = TMALLOC(double, ninst * 2 + 4);
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < ninst; i++) {
            MsdInst *I = &inst[i];
            if (I->lib < 0)
                continue;
            const MsdLibCell *lc = &msd_lib_cells[I->lib];
            double s_in = 0.0;
            int s_cnt = 0;
            for (int k = 0; k < lc->nin; k++) {
                snprintf(nbuf, sizeof(nbuf), "%s.__msdd%d", I->key, k);
                const char *r = msd_resolve(&alias, alias_tgt, nbuf);
                int di = msd_map_get(&dmap, r, strlen(r));
                s_in += (di >= 0) ? dn[di].slew_ns : 0.3 * 1.8 / I->vdd;
                s_cnt++;
            }
            if (s_cnt)
                s_in /= s_cnt;
            else
                s_in = 0.1;
            for (int j = 0; j < lc->nout; j++) {
                snprintf(nbuf, sizeof(nbuf), "%s.__msdq%d", I->key, j);
                int di = msd_map_get(&dmap, nbuf, strlen(nbuf));
                double cl = (di >= 0) ? dn[di].load_pf : 0.005;
                double wd = (di >= 0) ? dn[di].wire_d_ns : 0.0;
                double dr = 0.1, df = 0.1, tr = 0.1, tf = 0.1, t_dummy;
                int idx = i * 2 + j;
                if (lc->kind == 0 || lc->kind == 3) {
                    if (!msd_lib_arc(lc, j, 0, 0, I->vdd, s_in, cl, &dr, &tr))
                        dr = 0.05, tr = 0.1;
                    if (!msd_lib_arc(lc, j, 0, 1, I->vdd, s_in, cl, &df, &tf))
                        df = dr, tf = tr;
                    rise[idx] = dr + wd;
                    fall[idx] = df + wd;
                } else {
                    /* Liberty arcs refer to the Q pin.  d_dff/d_dlatch add rise_delay /
                     * fall_delay according to the direction of the port actually used
                     * (out or Nout), so the Q-pin rise/fall values map directly. */
                    double rc = 1.0, fc = 1.0, fr = 0.0, rp = 0.0;
                    msd_lib_arc(lc, 0, 1, 0, I->vdd, s_in, cl, &rc, &tr);
                    msd_lib_arc(lc, 0, 1, 1, I->vdd, s_in, cl, &fc, &tf);
                    /* clear forces the state to 0: Q falls (or rises for an IQN output) */
                    int clr_edge = lc->seq_oinv ? 0 : 1;
                    int pre_edge = lc->seq_oinv ? 1 : 0;
                    int has_r = msd_lib_arc(lc, 0, 2, clr_edge, I->vdd, s_in, cl, &fr, &t_dummy);
                    int has_p = msd_lib_arc(lc, 0, 3, pre_edge, I->vdd, s_in, cl, &rp, &t_dummy);
                    if (lc->kind == 1) {
                        double b0 = 0.5 * (rc < fc ? rc : fc);
                        base[i * 2] = b0 + wd;                    /* clk_delay */
                        rise[idx] = rc - b0;
                        fall[idx] = fc - b0;
                        aux1[i * 2] = (has_r ? fr - (clr_edge ? fall[idx] : rise[idx]) : 0.1) + wd; /* reset_delay */
                        aux2[i * 2] = (has_p ? rp - (pre_edge ? fall[idx] : rise[idx]) : 0.1) + wd; /* set_delay */
                    } else {
                        double dd = 0.5, td;
                        double dr2 = 0.5, df2 = 0.5;
                        if (msd_lib_arc(lc, 0, 0, 0, I->vdd, s_in, cl, &dr2, &td) &&
                            msd_lib_arc(lc, 0, 0, 1, I->vdd, s_in, cl, &df2, &td))
                            dd = 0.5 * (dr2 + df2);
                        base[i * 2] = dd;                         /* data_delay */
                        aux2[i * 2 + 1] = 0.5 * (rc + fc);        /* enable_delay */
                        rise[idx] = 1.0e-3;
                        fall[idx] = 1.0e-3;
                        aux1[i * 2] = has_r ? fr : 0.1;
                        aux2[i * 2] = has_p ? rp : 0.1;
                    }
                }
                /* Center dac_bridge linear ramp 50%-crossing on the 50%-to-50% gate delay */
                if (di >= 0 && dn[di].has_dac) {
                    if (lc->kind == 0) {
                        rise[idx] -= 0.5 * tr;
                        fall[idx] -= 0.5 * tf;
                        if (rise[idx] < 1.0e-3) rise[idx] = 1.0e-3;
                        if (fall[idx] < 1.0e-3) fall[idx] = 1.0e-3;
                    } else if (lc->kind == 1) {
                        double c_sub = 0.5 * (tr < tf ? tr : tf);
                        if (base[i * 2] > c_sub + 1.0e-3)
                            base[i * 2] -= c_sub;
                    }
                }
                trise[idx] = tr;
                tfall[idx] = tf;
                if (di >= 0)
                    dn[di].slew_ns = 0.5 * (tr + tf);
            }
        }
    }

    /* ---- model emission (5 ps quantization for compact model table) ---- */
    msd_init_linenum(deck_head);
    MsdMap models;
    msd_map_init(&models, (size_t)ninst + 64);
    int nmodels = 0;
    struct card *mat = deck_head;
    char key[512], tbuf[80];
#define MSD_PS(x)  ((long)((((long)lround((x) * 1000.0)) <= 3) ? 1L : ((((long)lround((x) * 1000.0) + 2L) / 5L) * 5L)))
#define MSD_MODEL(...) (snprintf(key, sizeof(key), __VA_ARGS__), msd_model_id(&models, &nmodels, key))

    int nadc_left = 0, ndac_left = 0, ngates = 0;
    for (int k = 0; k < nmc; k++) {
        MsdCard *K = &mc[k];
        if (K->del)
            continue;
        if (K->role == 'c')
            continue;
        MsdInst *I = &inst[K->inst];
        const MsdLibCell *lc = (I->lib >= 0) ? &msd_lib_cells[I->lib] : NULL;
        char mname[64];
        int mid = -1;
        char *mline = NULL;
        double vdd = I->vdd, vss = I->vss;
        if (K->role == 'i') {
            double span = vdd - vss;
            double th_lo = vss + 0.48 * span;
            double th_hi = vss + 0.52 * span;
            if (th_hi <= th_lo) {
                th_lo = 0.5 * (vdd + vss) - 0.02;
                th_hi = 0.5 * (vdd + vss) + 0.02;
            }
            mid = MSD_MODEL("adc|%.4g|%.4g", th_lo, th_hi);
            if (mid < 0) {
                mid = -1 - mid;
                mline = tprintf(".model __msdm%d adc_bridge(in_low=%.6g in_high=%.6g rise_delay=1e-12 fall_delay=1e-12)", mid, th_lo, th_hi);
            }
            nadc_left++;
        } else if (K->role == 'o') {
            int idx = K->inst * 2 + (K->ridx & 1);
            long trp = MSD_PS(trise[idx]), tfp = MSD_PS(tfall[idx]);
            if (trp < 1) trp = 1;
            if (tfp < 1) tfp = 1;
            mid = MSD_MODEL("dac|%.4g|%.4g|%ld|%ld", vdd, vss, trp, tfp);
            if (mid < 0) {
                mid = -1 - mid;
                mline = tprintf(".model __msdm%d dac_bridge(out_low=%.6g out_high=%.6g out_undef=%.6g input_load=1e-15 t_rise=%ldp t_fall=%ldp)",
                                mid, vss, vdd, 0.5 * (vdd + vss), trp, tfp);
            }
            ndac_left++;
        } else if (K->role == 'g' && lc) {
            int j = K->ridx & 1;
            int idx = K->inst * 2 + j;
            long rp = MSD_PS(rise[idx]), fp = MSD_PS(fall[idx]);
            if (rp < 1) rp = 1;
            if (fp < 1) fp = 1;
            if (lc->kind == 0) {
                msd_tt_string(lc->tt[j], lc->nin, tbuf);
                mid = MSD_MODEL("lut|%s|%ld|%ld", tbuf, rp, fp);
                if (mid < 0) {
                    mid = -1 - mid;
                    mline = tprintf(".model __msdm%d d_lut(rise_delay=%ldp fall_delay=%ldp input_load=1e-15 table_values=\"%s\")",
                                    mid, rp, fp, tbuf);
                }
            } else if (lc->kind == 3) {
                mid = MSD_MODEL("const|%d", (int)(lc->tt[0] & 1ULL));
                if (mid < 0) {
                    mid = -1 - mid;
                    mline = tprintf(".model __msdm%d %s(load=1e-15)", mid, (lc->tt[0] & 1ULL) ? "d_pullup" : "d_pulldown");
                }
            } else if (lc->kind == 1) {
                long cp = MSD_PS(base[K->inst * 2]);
                long rsp = MSD_PS(aux1[K->inst * 2]);
                long stp = MSD_PS(aux2[K->inst * 2]);
                if (cp < 1) cp = 1;
                if (rsp < 1) rsp = 1;
                if (stp < 1) stp = 1;
                mid = MSD_MODEL("ff|%ld|%ld|%ld|%ld|%ld", cp, rsp, stp, rp, fp);
                if (mid < 0) {
                    mid = -1 - mid;
                    mline = tprintf(".model __msdm%d d_dff(clk_delay=%ldp set_delay=%ldp reset_delay=%ldp rise_delay=%ldp fall_delay=%ldp ic=0 "
                                    "data_load=1e-15 clk_load=1e-15 set_load=1e-15 reset_load=1e-15)",
                                    mid, cp, stp, rsp, rp, fp);
                }
            } else {
                long ddp = MSD_PS(base[K->inst * 2]);
                long edp = MSD_PS(aux2[K->inst * 2 + 1]);
                long rsp = MSD_PS(aux1[K->inst * 2]);
                long stp = MSD_PS(aux2[K->inst * 2]);
                if (ddp < 1) ddp = 1;
                if (edp < 1) edp = 1;
                if (rsp < 1) rsp = 1;
                if (stp < 1) stp = 1;
                mid = MSD_MODEL("lat|%ld|%ld|%ld|%ld", ddp, edp, rsp, stp);
                if (mid < 0) {
                    mid = -1 - mid;
                    mline = tprintf(".model __msdm%d d_dlatch(data_delay=%ldp enable_delay=%ldp set_delay=%ldp reset_delay=%ldp rise_delay=1p fall_delay=1p ic=0 "
                                    "data_load=1e-15 enable_load=1e-15 set_load=1e-15 reset_load=1e-15)",
                                    mid, ddp, edp, stp, rsp);
                }
            }
            ngates++;
        } else if (K->role == 'h') {
            /* helper LUTs keep their 1 ps placeholder models */
            mid = -2;
        }
        if (mline)
            mat = msd_add(mat, mline, deck_head);
        if (mid >= 0)
            snprintf(mname, sizeof(mname), "__msdm%d", mid);
        else
            mname[0] = '\0';

        /* rebuild the card line: alias digital nodes, replace model */
        size_t cap = 64;
        for (int t = 0; t < K->ntok; t++)
            cap += strlen(K->tok[t]) + 2;
        for (int t = 0; t < K->ntok; t++) {
            int a = msd_map_get(&alias, K->tok[t], strlen(K->tok[t]));
            if (a >= 0)
                cap += strlen(alias_tgt[a]) + 2;
        }
        char *nl = TMALLOC(char, cap + 64);
        size_t pos = 0;
        for (int t = 0; t < K->ntok; t++) {
            const char *s = K->tok[t];
            if (t == K->ntok - 1 && mname[0])
                s = mname;
            else if (t > 0) {
                int a = msd_map_get(&alias, s, strlen(s));
                if (a >= 0)
                    s = alias_tgt[a];
            }
            size_t sl = strlen(s);
            if (t) nl[pos++] = ' ';
            memcpy(nl + pos, s, sl);
            pos += sl;
        }
        nl[pos] = '\0';
        tfree(K->card->line);
        K->card->line = nl;
    }

    /* delete fused bridges, pin caps of fused nets and supply markers */
    int ndel = 0;
    for (int k = 0; k < nmc; k++) {
        if (mc[k].del && mc[k].card->line) {
            mc[k].card->line[0] = '*';
            ndel++;
        }
    }

    if (s_msd_has_uic && ninst >= 400 && nadc_left >= 8 && rail_cap_pf > 0.0 && rail_vn0 && rail_sn0)
        mat = msd_add(mat, tprintf("c__msdrail %s %s %.6ge-12", rail_vn0, rail_sn0, rail_cap_pf), deck_head);

    printf("Note: exp_fast mixed-signal partitioner: %d cell instances, %d digital nets fused, "
           "%d A/D (adc_bridge) + %d D/A (dac_bridge) boundary bridges, %d timing models\n",
           ninst, nfused, nadc_left, ndac_left, nmodels);

    /* ---- cleanup ---- */
    for (int k = 0; k < nmc; k++)
        for (int t = 0; t < mc[k].ntok; t++)
            tfree(mc[k].tok[t]);
    tfree(mc);
    for (int i = 0; i < ninst; i++)
        tfree(inst[i].key);
    tfree(inst);
    for (int a = 0; a < nalias; a++)
        tfree(alias_tgt[a]);
    tfree(alias_tgt);
    for (int ni = 0; ni < nnet; ni++)
        tfree(net[ni].name);
    tfree(net);
    for (int e = 0; e < n_rcr; e++) {
        tfree(rcr[e].n1);
        tfree(rcr[e].n2);
    }
    tfree(rcr);
    for (int e = 0; e < n_rcc; e++) {
        tfree(rcc[e].n1);
        tfree(rcc[e].n2);
    }
    tfree(rcc);
    tfree(rcr_u);
    tfree(rcr_v);
    tfree(uf_p);
    tfree(c_ndac);
    tfree(c_dac);
    tfree(c_nadc);
    tfree(c_hext);
    tfree(c_rail_r);
    tfree(c_nvsrc);
    tfree(c_vsrc_ni);
    tfree(c_nref);
    tfree(c_ref_ni);
    tfree(c_other_ref);
    tfree(c_collapse);
    tfree(c_rsum);
    tfree(c_cpf);
    tfree(c_master_adc);
    tfree(dn);
    tfree(rise);
    tfree(fall);
    tfree(base);
    tfree(aux1);
    tfree(aux2);
    tfree(trise);
    tfree(tfall);
    tfree(vdc);
    msd_map_free(&ext);
    msd_map_free(&vsrc_sig);
    msd_map_free(&extref);
    msd_map_free(&instmap);
    msd_map_free(&vmap);
    msd_map_free(&netmap);
    msd_map_free(&alias);
    msd_map_free(&dmap);
    msd_map_free(&models);
    (void)ndel;
    (void)ngates;
#undef MSD_MODEL
#undef MSD_PS
}
#else
int
msd_partition_pre(struct card *deck_head,
                  const struct card *options,
                  const struct card *com_options,
                  const wordlist *controls)
{
    NG_IGNORE(deck_head);
    NG_IGNORE(options);
    NG_IGNORE(com_options);
    NG_IGNORE(controls);
    return 0;
}

void
msd_partition_post(struct card *deck_head,
                   const wordlist *wl_first,
                   const wordlist *controls)
{
    NG_IGNORE(deck_head);
    NG_IGNORE(wl_first);
    NG_IGNORE(controls);
}
#endif /* NGSPICE_OPT_MSD_LIBERTY */
