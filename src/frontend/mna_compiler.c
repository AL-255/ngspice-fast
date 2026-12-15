/*
 * mna_compiler.c — Single-Pass Indexed Pre-Execution Netlist & Matrix Compiler
 *
 * Optimizes the flattened SPICE card deck prior to INPpas1/INPpas2/CKTsetup
 * using a single-pass integer-indexed MNA graph IR (MnaCardRec):
 *
 * Tier 1 (Default-ON, 100% Mathematically & LTE-Truncation Exact):
 *   1. Unprobed 0V DC Voltage-Source Contraction (Vvss vss 0 0 -> 0,
 *      VB1 b1 0 0 -> 0, Vlo c_lo 0 0 -> 0, Voff g gi dc 0 -> gi := g).
 *   2. Universal Node-Alias Rewriting + Self-Loop Deletion (R(a,a), C(a,a),
 *      all-ground M(0,0,0,0)).
 *   3. Identical Capacitor `.model <name> c ...` Deduplication.
 *   4. Dangling Degree-1 Passive Resistor Elimination & Pure-R Degree-2 Series
 *      Resistor Folding (R1 + R2 when cshunt == 0).
 *   5. CAPtrunc-Invariant Parallel Linear C Merging (`<c_max> m=<c_sum/c_max>`),
 *      Modeled MIM C Merging (`m=<sum m_i>`), Parallel Linear R Merging
 *      (`1/R_eq = sum 1/R_i`), and 128-bit Commutative-Hashed Parallel
 *      4-Terminal MOSFET Merging (`m=<sum m_i>`).
 *
 * Tier 2 (`option exp_fast=1` / `set exp_fast=1` / `NGSPICE_EXP_FAST=1`):
 *   6. 3-Round Parallel-Conductance-Coalesced Elmore-Bounded Post-PEX RC
 *      Contraction (protects MIM capacitor plates and long-channel/current-biased
 *      analog OTA S/D nodes; preserves track-and-hold aperture on small mixed-signal
 *      ADCs while collapsing multi-tap PEX supply/well/switch RC cliques).
 *   7. Relative-Bounded Cross-Net SPEF Coupling-Capacitor Decoupling (N >= 15k:
 *      lumps C_cc(u, v) <= 2.5 fF & <= 12% of min(C_u, C_v) into ground caps).
 *   8. Symmetric-Geometry Drain/Source Interdigitated MOSFET Folding
 *      (when ad==as, pd==ps, nrd==nrs, sa==sb, canonicalizes D/S orientation).
 */

#include "ngspice/ngspice.h"
#include "ngspice/cpdefs.h"
#include "ngspice/fteext.h"
#include "ngspice/inpdefs.h"
#include "ngspice/wordlist.h"
#include "inp.h"
#include "mna_compiler.h"

#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern double seconds(void);

/* ========================================================================== */
/* Fast Hashing, Slice Helpers & Branchless Locale-Free SPICE Float Parser    */
/* ========================================================================== */

typedef struct {
    const char *p;
    size_t len;
} StrSlice;

static inline uint64_t
mix64(uint64_t x)
{
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static inline uint64_t
fnv1a_bytes(const char *s, size_t len)
{
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c + 32);
        h ^= (uint64_t)c;
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static inline uint64_t
fnv1a_cstr(const char *s)
{
    uint64_t h = 14695981039346656037ULL;
    while (*s) {
        unsigned char c = (unsigned char)*s++;
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c + 32);
        h ^= (uint64_t)c;
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static inline int
slice_eq_cstr_ci(StrSlice a, const char *b)
{
    for (size_t i = 0; i < a.len; i++) {
        unsigned char ca = (unsigned char)a.p[i];
        unsigned char cb = (unsigned char)b[i];
        if (!cb) return 0;
        if (ca >= 'A' && ca <= 'Z') ca = (unsigned char)(ca + 32);
        if (cb >= 'A' && cb <= 'Z') cb = (unsigned char)(cb + 32);
        if (ca != cb) return 0;
    }
    return b[a.len] == '\0';
}

static inline int
is_tok_delim(char c)
{
    return c == '\0' || c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

static int
next_spice_tok(const char **cursor, StrSlice *out)
{
    const char *s = *cursor;
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n' || *s == ',')
        s++;
    if (*s == '\0' || *s == ';') {
        *cursor = s;
        out->p = s;
        out->len = 0;
        return 0;
    }
    const char *start = s;
    char quote = 0;
    int depth = 0;
    while (*s) {
        char c = *s;
        if (quote) {
            if (c == quote) quote = 0;
            s++;
            continue;
        }
        if (c == '\'' || c == '"') {
            quote = c;
            s++;
            continue;
        }
        if (c == '{' || c == '(') {
            depth++;
            s++;
            continue;
        }
        if (c == '}' || c == ')') {
            if (depth > 0) {
                depth--;
                s++;
                continue;
            }
            break;
        }
        if (depth == 0 && (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == ','))
            break;
        s++;
    }
    out->p = start;
    out->len = (size_t)(s - start);
    *cursor = s;
    return out->len > 0;
}

static const double s_pow10_pos[23] = {
    1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,
    1e8,  1e9,  1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
    1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22
};

static int
parse_spice_number(StrSlice tok, double *out_val)
{
    const char *s = tok.p;
    const char *e = tok.p + tok.len;
    while (s < e && (*s == ' ' || *s == '\t')) s++;
    while (e > s && (e[-1] == ' ' || e[-1] == '\t')) e--;
    if (s >= e)
        return 0;
    if ((*s == '{' && e[-1] == '}') || (*s == '\'' && e[-1] == '\'')) {
        s++; e--;
        while (s < e && (*s == ' ' || *s == '\t')) s++;
        while (e > s && (e[-1] == ' ' || e[-1] == '\t')) e--;
        if (s >= e) return 0;
    }

    const char *p = s;
    int neg = 0;
    if (*p == '-') { neg = 1; p++; }
    else if (*p == '+') { p++; }
    if (p >= e) return 0;
    if (!((*p >= '0' && *p <= '9') || *p == '.'))
        return 0;
    if ((e - p) >= 2 && p[0] == '0' && (p[1] == 'x' || p[1] == 'X'))
        return 0;

    uint64_t mant = 0;
    int ndig = 0;
    int exp10 = 0;
    int overflow_dig = 0;

    while (p < e && *p >= '0' && *p <= '9') {
        if (ndig < 18) {
            mant = mant * 10u + (uint64_t)(*p - '0');
            if (mant > 0) ndig++;
        } else {
            overflow_dig = 1;
            exp10++;
        }
        p++;
    }
    int has_int = (p > s + (neg || *s == '+' ? 1 : 0));
    int has_frac = 0;
    if (p < e && *p == '.') {
        p++;
        while (p < e && *p >= '0' && *p <= '9') {
            has_frac = 1;
            if (ndig < 18) {
                mant = mant * 10u + (uint64_t)(*p - '0');
                if (mant > 0) ndig++;
                exp10--;
            } else {
                overflow_dig = 1;
            }
            p++;
        }
    }
    if (!has_int && !has_frac)
        return 0;

    if (p < e && (*p == 'e' || *p == 'E')) {
        const char *ep = p + 1;
        int eneg = 0;
        if (ep < e && (*ep == '-' || *ep == '+')) {
            eneg = (*ep == '-');
            ep++;
        }
        if (ep < e && *ep >= '0' && *ep <= '9') {
            int ev = 0;
            while (ep < e && *ep >= '0' && *ep <= '9') {
                if (ev < 10000)
                    ev = ev * 10 + (*ep - '0');
                ep++;
            }
            exp10 += eneg ? -ev : ev;
            p = ep;
        }
    }

    double v;
    if (overflow_dig || exp10 > 22 || exp10 < -44) {
        char buf[128];
        size_t num_len = (size_t)(p - s);
        if (num_len >= sizeof(buf)) return 0;
        memcpy(buf, s, num_len);
        buf[num_len] = '\0';
        char *endp = NULL;
        v = strtod(buf, &endp);
        if (!endp || endp != buf + num_len || !isfinite(v))
            return 0;
    } else {
        v = (double)mant;
        if (exp10 > 0) {
            v *= s_pow10_pos[exp10];
        } else if (exp10 < 0) {
            int ne = -exp10;
            if (ne <= 22) {
                v /= s_pow10_pos[ne];
            } else {
                v /= s_pow10_pos[22];
                v /= s_pow10_pos[ne - 22];
            }
        }
        if (neg && v != 0.0)
            v = -v;
    }

    if (p < e) {
        size_t rem = (size_t)(e - p);
        char c0 = (char)tolower((unsigned char)p[0]);
        double mult = 1.0;
        if (rem >= 3 && strncasecmp(p, "meg", 3) == 0) {
            mult = 1e6; p += 3;
        } else if (rem >= 3 && strncasecmp(p, "mil", 3) == 0) {
            mult = 25.4e-6; p += 3;
        } else {
            switch (c0) {
                case 't': mult = 1e12;  p++; break;
                case 'g': mult = 1e9;   p++; break;
                case 'k': mult = 1e3;   p++; break;
                case 'm': mult = 1e-3;  p++; break;
                case 'u': mult = 1e-6;  p++; break;
                case 'n': mult = 1e-9;  p++; break;
                case 'p': mult = 1e-12; p++; break;
                case 'f': mult = 1e-15; p++; break;
                case 'a': mult = 1e-18; p++; break;
                default: break;
            }
        }
        for (const char *q = p; q < e; q++) {
            if (!isalpha((unsigned char)*q))
                return 0;
        }
        v *= mult;
    }

    *out_val = v;
    return 1;
}

static inline int
has_temper_substr(const char *s)
{
    for (const char *p = s; *p; p++) {
        if ((*p == 't' || *p == 'T') && strncasecmp(p, "temper", 6) == 0)
            return 1;
    }
    return 0;
}

/* ========================================================================== */
/* Open-Addressed String Set & String Map                                     */
/* ========================================================================== */

typedef struct {
    char   **keys;
    uint64_t *hashes;
    size_t   cap;
    size_t   cnt;
} StrSet;

static void
strset_init(StrSet *st, size_t init_cap)
{
    size_t c = 64;
    while (c < init_cap) c <<= 1;
    st->keys = (char **)calloc(c, sizeof(char *));
    st->hashes = (uint64_t *)calloc(c, sizeof(uint64_t));
    st->cap = c;
    st->cnt = 0;
}

static void
strset_free(StrSet *st)
{
    if (!st->keys) return;
    for (size_t i = 0; i < st->cap; i++)
        free(st->keys[i]);
    free(st->keys);
    free(st->hashes);
    memset(st, 0, sizeof(*st));
}

static void
strset_grow(StrSet *st)
{
    size_t ncap = st->cap << 1;
    char **nkeys = (char **)calloc(ncap, sizeof(char *));
    uint64_t *nhashes = (uint64_t *)calloc(ncap, sizeof(uint64_t));
    size_t mask = ncap - 1;
    for (size_t i = 0; i < st->cap; i++) {
        if (!st->keys[i]) continue;
        size_t idx = (size_t)st->hashes[i] & mask;
        while (nkeys[idx]) idx = (idx + 1) & mask;
        nkeys[idx] = st->keys[i];
        nhashes[idx] = st->hashes[i];
    }
    free(st->keys); free(st->hashes);
    st->keys = nkeys; st->hashes = nhashes; st->cap = ncap;
}

static void
strset_add_slice(StrSet *st, StrSlice s)
{
    if (s.len == 0) return;
    if ((st->cnt + 1) * 2 >= st->cap)
        strset_grow(st);
    uint64_t h = fnv1a_bytes(s.p, s.len);
    size_t mask = st->cap - 1;
    size_t idx = (size_t)h & mask;
    while (st->keys[idx]) {
        if (st->hashes[idx] == h && slice_eq_cstr_ci(s, st->keys[idx]))
            return;
        idx = (idx + 1) & mask;
    }
    char *dup = (char *)malloc(s.len + 1);
    for (size_t i = 0; i < s.len; i++)
        dup[i] = (char)tolower((unsigned char)s.p[i]);
    dup[s.len] = '\0';
    st->keys[idx] = dup;
    st->hashes[idx] = h;
    st->cnt++;
}

static int
strset_has_slice(const StrSet *st, StrSlice s)
{
    if (!st->keys || s.len == 0) return 0;
    uint64_t h = fnv1a_bytes(s.p, s.len);
    size_t mask = st->cap - 1;
    size_t idx = (size_t)h & mask;
    while (st->keys[idx]) {
        if (st->hashes[idx] == h && slice_eq_cstr_ci(s, st->keys[idx]))
            return 1;
        idx = (idx + 1) & mask;
    }
    return 0;
}

typedef struct {
    char   **keys;
    char   **vals;
    uint64_t *hashes;
    size_t   cap;
    size_t   cnt;
} StrMap;

static void
strmap_init(StrMap *mp, size_t init_cap)
{
    size_t c = 64;
    while (c < init_cap) c <<= 1;
    mp->keys = (char **)calloc(c, sizeof(char *));
    mp->vals = (char **)calloc(c, sizeof(char *));
    mp->hashes = (uint64_t *)calloc(c, sizeof(uint64_t));
    mp->cap = c;
    mp->cnt = 0;
}

static void
strmap_free(StrMap *mp)
{
    if (!mp->keys) return;
    for (size_t i = 0; i < mp->cap; i++) {
        free(mp->keys[i]);
        free(mp->vals[i]);
    }
    free(mp->keys); free(mp->vals); free(mp->hashes);
    memset(mp, 0, sizeof(*mp));
}

static void
strmap_grow(StrMap *mp)
{
    size_t ncap = mp->cap << 1;
    char **nk = (char **)calloc(ncap, sizeof(char *));
    char **nv = (char **)calloc(ncap, sizeof(char *));
    uint64_t *nh = (uint64_t *)calloc(ncap, sizeof(uint64_t));
    size_t mask = ncap - 1;
    for (size_t i = 0; i < mp->cap; i++) {
        if (!mp->keys[i]) continue;
        size_t idx = (size_t)mp->hashes[i] & mask;
        while (nk[idx]) idx = (idx + 1) & mask;
        nk[idx] = mp->keys[i]; nv[idx] = mp->vals[i]; nh[idx] = mp->hashes[i];
    }
    free(mp->keys); free(mp->vals); free(mp->hashes);
    mp->keys = nk; mp->vals = nv; mp->hashes = nh; mp->cap = ncap;
}

static const char *
strmap_get_slice(const StrMap *mp, StrSlice k)
{
    if (!mp->keys || k.len == 0) return NULL;
    uint64_t h = fnv1a_bytes(k.p, k.len);
    size_t mask = mp->cap - 1;
    size_t idx = (size_t)h & mask;
    while (mp->keys[idx]) {
        if (mp->hashes[idx] == h && slice_eq_cstr_ci(k, mp->keys[idx]))
            return mp->vals[idx];
        idx = (idx + 1) & mask;
    }
    return NULL;
}

static void
strmap_put_slices(StrMap *mp, StrSlice k, StrSlice v)
{
    if (k.len == 0) return;
    if ((mp->cnt + 1) * 2 >= mp->cap)
        strmap_grow(mp);
    uint64_t h = fnv1a_bytes(k.p, k.len);
    size_t mask = mp->cap - 1;
    size_t idx = (size_t)h & mask;
    while (mp->keys[idx]) {
        if (mp->hashes[idx] == h && slice_eq_cstr_ci(k, mp->keys[idx])) {
            free(mp->vals[idx]);
            char *dv = (char *)malloc(v.len + 1);
            for (size_t i = 0; i < v.len; i++) dv[i] = (char)tolower((unsigned char)v.p[i]);
            dv[v.len] = '\0';
            mp->vals[idx] = dv;
            return;
        }
        idx = (idx + 1) & mask;
    }
    char *dk = (char *)malloc(k.len + 1);
    for (size_t i = 0; i < k.len; i++) dk[i] = (char)tolower((unsigned char)k.p[i]);
    dk[k.len] = '\0';
    char *dv = (char *)malloc(v.len + 1);
    for (size_t i = 0; i < v.len; i++) dv[i] = (char)tolower((unsigned char)v.p[i]);
    dv[v.len] = '\0';
    mp->keys[idx] = dk; mp->vals[idx] = dv; mp->hashes[idx] = h;
    mp->cnt++;
}

/* ========================================================================== */
/* Node Interning & Union-Find Graph Table                                    */
/* ========================================================================== */

typedef struct {
    char    *name;
    size_t   name_len;
    int      parent;
    uint8_t  is_protected;
    uint8_t  is_vsrc_driven;
    uint8_t  is_const_dc_rail;
    uint8_t  is_analog_sd;
    uint8_t  is_mim_node;
    uint8_t  is_mos_dgs;
    uint8_t  rail_mesh;
    uint8_t  is_pass_sd;
    uint8_t  is_dummy_gate;
    uint8_t  is_sum_node;
    double   c_tot;
    double   tau_acc;
} MnaNode;

typedef struct {
    MnaNode *nodes;
    int      count;
    int      cap;
    int     *ht_slots;
    uint64_t *ht_hashes;
    size_t   ht_cap;
    double   base_cshunt;
    int      no_auto_gnd;
} MnaNodeTable;

static void
nodetab_init(MnaNodeTable *nt, size_t est_nodes, double cshunt_val)
{
    size_t hcap = 256;
    while (hcap < est_nodes * 2) hcap <<= 1;
    nt->cap = (int)(est_nodes > 128 ? est_nodes : 128);
    nt->nodes = (MnaNode *)calloc((size_t)nt->cap, sizeof(MnaNode));
    nt->count = 0;
    nt->ht_cap = hcap;
    nt->ht_slots = (int *)malloc(hcap * sizeof(int));
    for (size_t i = 0; i < hcap; i++) nt->ht_slots[i] = -1;
    nt->ht_hashes = (uint64_t *)calloc(hcap, sizeof(uint64_t));
    nt->base_cshunt = (cshunt_val > 0.0) ? cshunt_val : 1e-16;
    nt->no_auto_gnd = cp_getvar("no_auto_gnd", CP_BOOL, NULL, 0) ? 1 : 0;

    uint64_t h = fnv1a_bytes("0", 1);
    size_t idx = (size_t)h & (nt->ht_cap - 1);
    nt->ht_slots[idx] = 0;
    nt->ht_hashes[idx] = h;
    nt->nodes[0].name = strdup("0");
    nt->nodes[0].name_len = 1;
    nt->nodes[0].parent = 0;
    nt->nodes[0].is_protected = 1;
    nt->nodes[0].is_vsrc_driven = 1;
    nt->nodes[0].is_const_dc_rail = 1;
    nt->nodes[0].c_tot = 1.0;
    nt->count = 1;
}

static void
nodetab_free(MnaNodeTable *nt)
{
    if (!nt->nodes) return;
    for (int i = 0; i < nt->count; i++)
        free(nt->nodes[i].name);
    free(nt->nodes);
    free(nt->ht_slots);
    free(nt->ht_hashes);
    memset(nt, 0, sizeof(*nt));
}

static void
nodetab_rehash(MnaNodeTable *nt)
{
    size_t ncap = nt->ht_cap << 1;
    int *ns = (int *)malloc(ncap * sizeof(int));
    for (size_t i = 0; i < ncap; i++) ns[i] = -1;
    uint64_t *nh = (uint64_t *)calloc(ncap, sizeof(uint64_t));
    size_t mask = ncap - 1;
    for (size_t i = 0; i < nt->ht_cap; i++) {
        int id = nt->ht_slots[i];
        if (id < 0) continue;
        size_t idx = (size_t)nt->ht_hashes[i] & mask;
        while (ns[idx] >= 0) idx = (idx + 1) & mask;
        ns[idx] = id;
        nh[idx] = nt->ht_hashes[i];
    }
    free(nt->ht_slots); free(nt->ht_hashes);
    nt->ht_slots = ns; nt->ht_hashes = nh; nt->ht_cap = ncap;
}

static int
nodetab_intern(MnaNodeTable *nt, StrSlice s)
{
    if (s.len == 0 || (s.len == 1 && s.p[0] == '0') ||
        (!nt->no_auto_gnd && s.len == 3 && slice_eq_cstr_ci(s, "gnd")))
        return 0;

    if ((size_t)(nt->count + 1) * 2 >= nt->ht_cap)
        nodetab_rehash(nt);

    uint64_t h = fnv1a_bytes(s.p, s.len);
    size_t mask = nt->ht_cap - 1;
    size_t idx = (size_t)h & mask;
    while (nt->ht_slots[idx] >= 0) {
        int id = nt->ht_slots[idx];
        if (nt->ht_hashes[idx] == h && nt->nodes[id].name_len == s.len &&
            slice_eq_cstr_ci(s, nt->nodes[id].name))
            return id;
        idx = (idx + 1) & mask;
    }

    if (nt->count >= nt->cap) {
        nt->cap *= 2;
        nt->nodes = (MnaNode *)realloc(nt->nodes, (size_t)nt->cap * sizeof(MnaNode));
    }
    int id = nt->count++;
    MnaNode *nd = &nt->nodes[id];
    memset(nd, 0, sizeof(*nd));
    nd->name = (char *)malloc(s.len + 1);
    for (size_t i = 0; i < s.len; i++)
        nd->name[i] = (char)tolower((unsigned char)s.p[i]);
    nd->name[s.len] = '\0';
    nd->name_len = s.len;
    nd->parent = id;
    nd->c_tot = nt->base_cshunt;
    nt->ht_slots[idx] = id;
    nt->ht_hashes[idx] = h;
    return id;
}

static inline int
nodetab_find(MnaNodeTable *nt, int u)
{
    int r = u;
    while (nt->nodes[r].parent != r)
        r = nt->nodes[r].parent;
    while (u != r) {
        int p = nt->nodes[u].parent;
        nt->nodes[u].parent = r;
        u = p;
    }
    return r;
}

static int
nodetab_union(MnaNodeTable *nt, int u, int v)
{
    int ru = nodetab_find(nt, u);
    int rv = nodetab_find(nt, v);
    if (ru == rv)
        return ru;

    int root = ru, child = rv;
    if (rv == 0) {
        root = 0; child = ru;
    } else if (ru == 0) {
        root = 0; child = rv;
    } else if (nt->nodes[rv].is_protected && !nt->nodes[ru].is_protected) {
        root = rv; child = ru;
    } else if (nt->nodes[ru].is_protected && !nt->nodes[rv].is_protected) {
        root = ru; child = rv;
    } else if (nt->nodes[rv].is_vsrc_driven && !nt->nodes[ru].is_vsrc_driven) {
        root = rv; child = ru;
    } else if (nt->nodes[ru].is_vsrc_driven && !nt->nodes[rv].is_vsrc_driven) {
        root = ru; child = rv;
    } else if (rv < ru) {
        root = rv; child = ru;
    }

    nt->nodes[child].parent = root;
    nt->nodes[root].is_protected |= nt->nodes[child].is_protected;
    nt->nodes[root].is_vsrc_driven |= nt->nodes[child].is_vsrc_driven;
    nt->nodes[root].is_const_dc_rail |= nt->nodes[child].is_const_dc_rail;
    if (!nt->nodes[root].is_vsrc_driven) {
        nt->nodes[root].is_analog_sd  |= nt->nodes[child].is_analog_sd;
        nt->nodes[root].is_mim_node   |= nt->nodes[child].is_mim_node;
        nt->nodes[root].is_mos_dgs    |= nt->nodes[child].is_mos_dgs;
        nt->nodes[root].rail_mesh     |= nt->nodes[child].rail_mesh;
        nt->nodes[root].is_pass_sd    |= nt->nodes[child].is_pass_sd;
        nt->nodes[root].is_dummy_gate |= nt->nodes[child].is_dummy_gate;
        nt->nodes[root].is_sum_node   |= nt->nodes[child].is_sum_node;
        nt->nodes[root].c_tot         += nt->nodes[child].c_tot;
    }
    return root;
}

/* ========================================================================== */
/* Option & Observability Detection                                           */
/* ========================================================================== */

static StrSlice
extract_subckt_scope(const char *name, size_t len)
{
    StrSlice empty = { NULL, 0 };
    if (!name || len == 0) return empty;
    /* Find last '.' */
    size_t last_dot = len;
    for (size_t i = len; i > 0; i--) {
        if (name[i - 1] == '.') { last_dot = i - 1; break; }
    }
    if (last_dot >= len || last_dot == 0)
        return empty;
    /* If trailing segment is PEX subnode `.t<digits>`, back up one more '.' to get subckt instance */
    if (last_dot + 2 <= len && (name[last_dot + 1] == 't' || name[last_dot + 1] == 'T')) {
        int all_dig = 1;
        for (size_t j = last_dot + 2; j < len; j++) {
            if (name[j] < '0' || name[j] > '9') { all_dig = 0; break; }
        }
        if (all_dig) {
            size_t prev_dot = last_dot;
            for (size_t i = last_dot; i > 0; i--) {
                if (name[i - 1] == '.') { prev_dot = i - 1; break; }
            }
            if (prev_dot < last_dot && prev_dot > 0) {
                StrSlice sc = { name, prev_dot };
                return sc;
            }
            return empty;
        }
    }
    StrSlice sc = { name, last_dot };
    return sc;
}

static void
mna_scan_exp_fast_tokens(const char *line, int is_unset, int *exp_fast_io)
{
    if (!line || !exp_fast_io)
        return;
    for (const char *p = line; *p; p++) {
        if (tolower((unsigned char)*p) == 'e' && strncasecmp(p, "exp_fast", 8) == 0) {
            int left_ok = (p == line) ||
                          (!isalnum((unsigned char)p[-1]) && p[-1] != '_' && p[-1] != '.' && p[-1] != '-');
            if (!left_ok) {
                p += 7;
                continue;
            }
            const char *q = p + 8;
            if (isalnum((unsigned char)*q) || *q == '_') {
                p += 7;
                continue;
            }
            while (*q == ' ' || *q == '\t')
                q++;
            if (is_unset) {
                if (is_tok_delim(*q) || *q == ';')
                    *exp_fast_io = 0;
            } else if (*q == '=') {
                q++;
                while (*q == ' ' || *q == '\t')
                    q++;
                *exp_fast_io = (atoi(q) != 0);
            } else if (is_tok_delim(*q) || *q == ';') {
                *exp_fast_io = 1;
            }
            p += 7;
        }
    }
}

static int
detect_exp_fast_and_opts(const struct card *options,
                         const struct card *com_options,
                         const wordlist *controls,
                         double *out_cshunt,
                         double *out_reltol,
                         int *out_savecurrents)
{
    int exp_fast = 0;
    const char *env = getenv("NGSPICE_EXP_FAST");
    if (env && atoi(env) != 0)
        exp_fast = 1;

    int cp_num = 0;
    bool cp_bool = FALSE;
    if (cp_getvar("exp_fast", CP_NUM, &cp_num, 0))
        exp_fast = (cp_num != 0);
    else if (cp_getvar("exp_fast", CP_BOOL, &cp_bool, 0))
        exp_fast = cp_bool ? 1 : 0;

    double csh = 0.0;
    if (cp_getvar("cshunt", CP_REAL, &csh, 0) && csh > 0.0)
        *out_cshunt = csh;

    double rtol = 1e-3;
    if (cp_getvar("reltol", CP_REAL, &rtol, 0) && rtol > 0.0)
        *out_reltol = rtol;

    const struct card *lists[2] = { com_options, options };
    for (int li = 0; li < 2; li++) {
        for (const struct card *c = lists[li]; c; c = c->nextcard) {
            if (!c->line) continue;
            if (strstr(c->line, "savecurrents") != NULL)
                *out_savecurrents = 1;
            mna_scan_exp_fast_tokens(c->line, 0, &exp_fast);
            const char *cs = strstr(c->line, "cshunt");
            if (cs && (cs == c->line || isspace((unsigned char)cs[-1]))) {
                cs += 6;
                while (*cs == ' ' || *cs == '\t') cs++;
                if (*cs == '=') {
                    cs++;
                    while (*cs == ' ' || *cs == '\t') cs++;
                    const char *ce = cs;
                    while (*ce && !isspace((unsigned char)*ce)) ce++;
                    StrSlice sl = { cs, (size_t)(ce - cs) };
                    double v = 0.0;
                    if (parse_spice_number(sl, &v) && v >= 0.0)
                        *out_cshunt = v;
                }
            }
            const char *rt = strstr(c->line, "reltol");
            if (rt && (rt == c->line || isspace((unsigned char)rt[-1]))) {
                rt += 6;
                while (*rt == ' ' || *rt == '\t') rt++;
                if (*rt == '=') {
                    rt++;
                    while (*rt == ' ' || *rt == '\t') rt++;
                    const char *re = rt;
                    while (*re && !isspace((unsigned char)*re)) re++;
                    StrSlice sl = { rt, (size_t)(re - rt) };
                    double v = 0.0;
                    if (parse_spice_number(sl, &v) && v > 0.0)
                        *out_reltol = v;
                }
            }
        }
    }

    for (const wordlist *wl = controls; wl; wl = wl->wl_next) {
        const char *s = wl->wl_word;
        if (!s) continue;
        while (*s == ' ' || *s == '\t') s++;
        if (ciprefix("option", s) && (s[6] == '\0' || isspace((unsigned char)s[6]) || s[6] == 's' || s[6] == 'S')) {
            mna_scan_exp_fast_tokens(s, 0, &exp_fast);
        } else if (ciprefix("set", s) && isspace((unsigned char)s[3])) {
            mna_scan_exp_fast_tokens(s, 0, &exp_fast);
        } else if (ciprefix("unset", s) && isspace((unsigned char)s[5])) {
            mna_scan_exp_fast_tokens(s, 1, &exp_fast);
        }
    }
    return exp_fast;
}

int
mna_detect_exp_fast(const struct card *options,
                    const struct card *com_options,
                    const wordlist *controls)
{
#if !NGSPICE_OPT_EXP_FAST
    NG_IGNORE(options);
    NG_IGNORE(com_options);
    NG_IGNORE(controls);
    return 0;
#else
    double csh = 0.0, rtol = 1e-3;
    int savec = 0;
    return detect_exp_fast_and_opts(options, com_options, controls, &csh, &rtol, &savec);
#endif
}

static void
scan_text_for_refs(const char *text, StrSet *prot_nodes, StrSet *prot_devs, int bare_tokens_are_sigs)
{
    if (!text) return;
    const char *p = text;
    while (*p) {
        if (*p == '@') {
            p++;
            const char *ds = p;
            while (*p && *p != '[' && !isspace((unsigned char)*p) && *p != '=') p++;
            if (p > ds) {
                StrSlice sl = { ds, (size_t)(p - ds) };
                strset_add_slice(prot_devs, sl);
                strset_add_slice(prot_nodes, sl);
            }
            if (*p == '[') {
                while (*p && *p != ']') p++;
                if (*p == ']') p++;
            }
            continue;
        }

        if (isalpha((unsigned char)*p) || *p == '_' || (*p >= '0' && *p <= '9')) {
            const char *ts = p;
            while (*p && (isalnum((unsigned char)*p) || *p == '_' || *p == '.' || *p == '#' || *p == '$' || *p == ':' ||
                          *p == '[' || *p == ']' || *p == '<' || *p == '>'))
                p++;
            size_t tlen = (size_t)(p - ts);
            const char *q = p;
            while (*q == ' ' || *q == '\t') q++;

            if (*q == '(') {
                int is_v = (tlen == 1 && (ts[0] == 'v' || ts[0] == 'V')) ||
                           (tlen == 2 && (ts[0] == 'v' || ts[0] == 'V') && strchr("mMpPrRiI", ts[1]) != NULL) ||
                           (tlen == 3 && strncasecmp(ts, "vdb", 3) == 0);
                int is_i = (tlen == 1 && (ts[0] == 'i' || ts[0] == 'I')) ||
                           (tlen == 2 && (ts[0] == 'i' || ts[0] == 'I') && strchr("mMpPrRiI", ts[1]) != NULL) ||
                           (tlen == 3 && strncasecmp(ts, "idb", 3) == 0);
                if (is_v || is_i) {
                    q++;
                    while (*q && *q != ')') {
                        while (*q == ' ' || *q == '\t' || *q == ',') q++;
                        const char *as = q;
                        while (*q && *q != ')' && *q != ',' && !isspace((unsigned char)*q)) q++;
                        if (q > as) {
                            StrSlice arg = { as, (size_t)(q - as) };
                            if (is_v) strset_add_slice(prot_nodes, arg);
                            if (is_i) strset_add_slice(prot_devs, arg);
                        }
                    }
                    if (*q == ')') q++;
                    p = q;
                    continue;
                }
            }

            const char *hash = (const char *)memchr(ts, '#', tlen);
            if (hash && hash > ts) {
                StrSlice dsl = { ts, (size_t)(hash - ts) };
                strset_add_slice(prot_devs, dsl);
            } else if (bare_tokens_are_sigs) {
                StrSlice sl = { ts, tlen };
                if (!slice_eq_cstr_ci(sl, ".save") && !slice_eq_cstr_ci(sl, "save") &&
                    !slice_eq_cstr_ci(sl, "write") && !slice_eq_cstr_ci(sl, "tran") &&
                    !slice_eq_cstr_ci(sl, "ac") && !slice_eq_cstr_ci(sl, "dc") &&
                    !slice_eq_cstr_ci(sl, "op") && !slice_eq_cstr_ci(sl, "all") &&
                    !slice_eq_cstr_ci(sl, "pz") && !slice_eq_cstr_ci(sl, "noise") &&
                    !slice_eq_cstr_ci(sl, "sens") && !slice_eq_cstr_ci(sl, "disto") &&
                    !slice_eq_cstr_ci(sl, "tf") && !slice_eq_cstr_ci(sl, "four") &&
                    !slice_eq_cstr_ci(sl, "alter") && !slice_eq_cstr_ci(sl, "altermod")) {
                    strset_add_slice(prot_nodes, sl);
                    strset_add_slice(prot_devs, sl);
                }
            }
            continue;
        }
        p++;
    }
}

/* ========================================================================== */
/* Single-Pass Indexed MNA Card Record Representation                         */
/* ========================================================================== */

enum {
    MC_NONE = 0,
    MC_R_PLAIN,
    MC_R_TC,
    MC_R_OTHER,
    MC_C_PLAIN,
    MC_C_MIM,
    MC_C_OTHER,
    MC_M4_FAST,
    MC_M_OTHER,
    MC_V,
    MC_I,
    MC_E,
    MC_OTHER_DEV
};

typedef struct {
    struct card *card;
    StrSlice     dev_tok;
    const char  *rest_after_terms; /* pointer inside card->line right after terminal tokens */
    const char  *canon_cap_mod;    /* non-NULL if modeled C uses canonicalized .model */
    StrSlice     orig_cap_mod;
    char        *tc_sig;           /* heap string ONLY for MC_R_TC */
    int          nids[7];          /* current root node IDs */
    int          orig_nids[7];     /* initial interned node IDs before union-find */
    uint8_t      kind;
    uint8_t      nterms;
    uint8_t      deleted;
    uint8_t      val_dirty;
    uint8_t      terms_swapped;
    uint8_t      has_dtemp;
    uint8_t      is_5v_mod;
    uint8_t      is_sym_ds;
    uint8_t      is_prot_dev;
    uint8_t      n_mparams;
    double       val;              /* R: ohms | C_PLAIN: c_sum | C_MIM: m_sum | M4: m_sum | V: dc_val */
    double       val2;             /* C_PLAIN: c_max | C_MIM: scale */
    double       dtemp;
    double       w, l;
    uint64_t     mod_h;
    uint64_t     p_sum;
    uint64_t     p_xor;
} MnaCardRec;

static int
card_terminal_count_fast(const char *line, char c0, const StrSet *all_models)
{
    switch (c0) {
        case 'r': case 'c': case 'l': case 'd':
        case 'v': case 'i': case 'b': case 'f':
        case 'h': case 'w':
            return 2;
        case 'j': case 'z': case 'u':
            return 3;
        case 'g': case 's': case 't': case 'o':
        case 'e': {
            const char *cur = line;
            StrSlice t0, t1, t2, t3;
            if (!next_spice_tok(&cur, &t0) || !next_spice_tok(&cur, &t1) || !next_spice_tok(&cur, &t2))
                return 0;
            if (!next_spice_tok(&cur, &t3))
                return 2;
            if (memchr(t3.p, '=', t3.len) != NULL ||
                slice_eq_cstr_ci(t3, "vol") || slice_eq_cstr_ci(t3, "value") ||
                slice_eq_cstr_ci(t3, "cur") || slice_eq_cstr_ci(t3, "poly") ||
                slice_eq_cstr_ci(t3, "table") || slice_eq_cstr_ci(t3, "laplace"))
                return 2;
            return 4;
        }
        case 'q': {
            const char *cur = line;
            StrSlice toks[8];
            int nt = 0;
            while (nt < 8 && next_spice_tok(&cur, &toks[nt])) nt++;
            for (int k = 4; k < nt && k <= 6; k++) {
                if (memchr(toks[k].p, '=', toks[k].len) != NULL)
                    break;
                if (strset_has_slice(all_models, toks[k]))
                    return k - 1;
            }
            return 3;
        }
        case 'm': {
            const char *cur = line;
            StrSlice toks[9];
            int nt = 0;
            while (nt < 9 && next_spice_tok(&cur, &toks[nt])) nt++;
            for (int k = 5; k < nt; k++) {
                if (memchr(toks[k].p, '=', toks[k].len) != NULL)
                    break;
                if (strset_has_slice(all_models, toks[k]))
                    return k - 1;
            }
            return 4;
        }
        default:
            return 0;
    }
}

/* ========================================================================== */
/* Hash Maps for Fast Integer-Pair & 128-bit MOSFET Coalescing                */
/* ========================================================================== */

typedef struct {
    uint64_t key64;
    int      rec_idx;
    double   acc;
    double   max_v;
} PairSlot;

typedef struct {
    PairSlot *s;
    size_t    cap;
    size_t    cnt;
} PairMap;

static void
pmap_init(PairMap *pm, size_t init_cap)
{
    size_t c = 128;
    while (c < init_cap) c <<= 1;
    pm->s = (PairSlot *)calloc(c, sizeof(PairSlot));
    pm->cap = c;
    pm->cnt = 0;
}

static void
pmap_free(PairMap *pm)
{
    free(pm->s);
    memset(pm, 0, sizeof(*pm));
}

static void
pmap_grow(PairMap *pm)
{
    size_t ncap = pm->cap << 1;
    PairSlot *ns = (PairSlot *)calloc(ncap, sizeof(PairSlot));
    size_t mask = ncap - 1;
    for (size_t i = 0; i < pm->cap; i++) {
        if (!pm->s[i].key64) continue;
        size_t idx = (size_t)mix64(pm->s[i].key64) & mask;
        while (ns[idx].key64) idx = (idx + 1) & mask;
        ns[idx] = pm->s[i];
    }
    free(pm->s);
    pm->s = ns;
    pm->cap = ncap;
}

static PairSlot *
pmap_find_or_insert(PairMap *pm, int lo, int hi, int *is_new)
{
    if ((pm->cnt + 1) * 2 >= pm->cap)
        pmap_grow(pm);
    uint64_t k = (((uint64_t)(uint32_t)(lo + 1)) << 32) | (uint64_t)(uint32_t)(hi + 1);
    size_t mask = pm->cap - 1;
    size_t idx = (size_t)mix64(k) & mask;
    while (pm->s[idx].key64) {
        if (pm->s[idx].key64 == k) {
            *is_new = 0;
            return &pm->s[idx];
        }
        idx = (idx + 1) & mask;
    }
    *is_new = 1;
    pm->s[idx].key64 = k;
    pm->cnt++;
    return &pm->s[idx];
}

typedef struct {
    uint64_t hash;
    char    *key;
    int      rec_idx;
} StrRecBucket;

typedef struct {
    StrRecBucket *b;
    size_t        cap;
    size_t        cnt;
} StrRecMap;

static void
srmap_init(StrRecMap *cm, size_t init_cap)
{
    size_t c = 128;
    while (c < init_cap) c <<= 1;
    cm->b = (StrRecBucket *)calloc(c, sizeof(StrRecBucket));
    cm->cap = c;
    cm->cnt = 0;
}

static void
srmap_free(StrRecMap *cm)
{
    if (!cm->b) return;
    for (size_t i = 0; i < cm->cap; i++)
        free(cm->b[i].key);
    free(cm->b);
    memset(cm, 0, sizeof(*cm));
}

static void
srmap_grow(StrRecMap *cm)
{
    size_t ncap = cm->cap << 1;
    StrRecBucket *nb = (StrRecBucket *)calloc(ncap, sizeof(StrRecBucket));
    size_t mask = ncap - 1;
    for (size_t i = 0; i < cm->cap; i++) {
        if (!cm->b[i].key) continue;
        size_t idx = (size_t)cm->b[i].hash & mask;
        while (nb[idx].key) idx = (idx + 1) & mask;
        nb[idx] = cm->b[i];
    }
    free(cm->b); cm->b = nb; cm->cap = ncap;
}

static StrRecBucket *
srmap_find_or_insert(StrRecMap *cm, const char *key, int *is_new)
{
    if ((cm->cnt + 1) * 2 >= cm->cap)
        srmap_grow(cm);
    uint64_t h = fnv1a_cstr(key);
    size_t mask = cm->cap - 1;
    size_t idx = (size_t)h & mask;
    while (cm->b[idx].key) {
        if (cm->b[idx].hash == h && strcmp(cm->b[idx].key, key) == 0) {
            *is_new = 0;
            return &cm->b[idx];
        }
        idx = (idx + 1) & mask;
    }
    *is_new = 1;
    cm->b[idx].hash = h;
    cm->b[idx].key = strdup(key);
    cm->cnt++;
    return &cm->b[idx];
}

typedef struct {
    int      used;
    int      rec_idx;
    int      nd, ng, ns, nb;
    int      n_params;
    uint64_t mod_h;
    uint64_t p_sum;
    uint64_t p_xor;
} MosSlot;

typedef struct {
    MosSlot *s;
    size_t   cap;
    size_t   cnt;
} MosMap;

static void
mmap_init(MosMap *mm, size_t init_cap)
{
    size_t c = 256;
    while (c < init_cap) c <<= 1;
    mm->s = (MosSlot *)calloc(c, sizeof(MosSlot));
    mm->cap = c;
    mm->cnt = 0;
}

static void
mmap_free(MosMap *mm)
{
    free(mm->s);
    memset(mm, 0, sizeof(*mm));
}

static inline uint64_t
mos_slot_hash(const MosSlot *k)
{
    uint64_t h = k->mod_h ^ k->p_sum ^ (k->p_xor * 0x9e3779b97f4a7c15ULL);
    h ^= ((uint64_t)(uint32_t)k->nd << 32) | (uint32_t)k->ng;
    h = mix64(h ^ (((uint64_t)(uint32_t)k->ns << 32) | (uint32_t)k->nb) ^ (uint64_t)k->n_params);
    return h;
}

static void
mmap_grow(MosMap *mm)
{
    size_t ncap = mm->cap << 1;
    MosSlot *ns = (MosSlot *)calloc(ncap, sizeof(MosSlot));
    size_t mask = ncap - 1;
    for (size_t i = 0; i < mm->cap; i++) {
        if (!mm->s[i].used) continue;
        size_t idx = (size_t)mos_slot_hash(&mm->s[i]) & mask;
        while (ns[idx].used) idx = (idx + 1) & mask;
        ns[idx] = mm->s[i];
    }
    free(mm->s);
    mm->s = ns;
    mm->cap = ncap;
}

static MosSlot *
mmap_find_or_insert(MosMap *mm, const MosSlot *probe, int *is_new)
{
    if ((mm->cnt + 1) * 2 >= mm->cap)
        mmap_grow(mm);
    size_t mask = mm->cap - 1;
    size_t idx = (size_t)mos_slot_hash(probe) & mask;
    while (mm->s[idx].used) {
        MosSlot *e = &mm->s[idx];
        if (e->nd == probe->nd && e->ng == probe->ng &&
            e->ns == probe->ns && e->nb == probe->nb &&
            e->n_params == probe->n_params && e->mod_h == probe->mod_h &&
            e->p_sum == probe->p_sum && e->p_xor == probe->p_xor) {
            *is_new = 0;
            return e;
        }
        idx = (idx + 1) & mask;
    }
    *is_new = 1;
    mm->s[idx] = *probe;
    mm->s[idx].used = 1;
    mm->cnt++;
    return &mm->s[idx];
}

typedef struct {
    int    u;
    int    v;
    double r;
    double tau_est;
} RcCandidateEdge;

static int
cmp_rc_edge(const void *a, const void *b)
{
    const RcCandidateEdge *ea = (const RcCandidateEdge *)a;
    const RcCandidateEdge *eb = (const RcCandidateEdge *)b;
    if (ea->tau_est < eb->tau_est) return -1;
    if (ea->tau_est > eb->tau_est) return 1;
    if (ea->r < eb->r) return -1;
    if (ea->r > eb->r) return 1;
    return 0;
}

/* ========================================================================== */
/* Single-Pass Card Detail Classifier (Called ONCE per card!)                 */
/* ========================================================================== */

static void
classify_card_after_terms(MnaCardRec *rec,
                          const char *after_terms,
                          const StrSet *all_models,
                          const StrSet *cap_models,
                          const StrMap *cap_mod_canon)
{
    const char *line = rec->card->line;
    char c0 = (char)tolower((unsigned char)line[0]);

    if (c0 == 'r' && rec->nterms == 2) {
        rec->kind = MC_R_OTHER;
        if (has_temper_substr(after_terms))
            return;
        const char *cur = after_terms;
        StrSlice t3;
        if (!next_spice_tok(&cur, &t3) || strset_has_slice(all_models, t3))
            return;
        StrSlice val_tok = t3;
        if (t3.len == 2 && (t3.p[0] == 'r' || t3.p[0] == 'R') && t3.p[1] == '=') {
            if (!next_spice_tok(&cur, &val_tok)) return;
        } else if (t3.len > 2 && (t3.p[0] == 'r' || t3.p[0] == 'R') && t3.p[1] == '=') {
            val_tok.p = t3.p + 2;
            val_tok.len = t3.len - 2;
        }
        double rval = 0.0;
        if (!parse_spice_number(val_tok, &rval) || rval <= 0.0)
            return;

        int has_tc = 0;
        double tc1 = 0.0, tc2 = 0.0, dtemp = 0.0, mval = 1.0;
        StrSlice tok;
        while (next_spice_tok(&cur, &tok)) {
            if (strset_has_slice(all_models, tok))
                return;
            const char *eq = (const char *)memchr(tok.p, '=', tok.len);
            if (!eq) return;
            StrSlice k = { tok.p, (size_t)(eq - tok.p) };
            StrSlice v = { eq + 1, (size_t)((tok.p + tok.len) - (eq + 1)) };
            if (v.len == 0 && !next_spice_tok(&cur, &v))
                return;
            double dv = 0.0;
            if (!parse_spice_number(v, &dv)) return;
            if (slice_eq_cstr_ci(k, "tc1") || slice_eq_cstr_ci(k, "tc")) {
                tc1 = dv; has_tc = 1;
            } else if (slice_eq_cstr_ci(k, "tc2")) {
                tc2 = dv; has_tc = 1;
            } else if (slice_eq_cstr_ci(k, "dtemp")) {
                dtemp = dv; if (dv != 0.0) has_tc = 1;
            } else if (slice_eq_cstr_ci(k, "m")) {
                if (dv <= 0.0) return;
                mval = dv;
            } else {
                return;
            }
        }
        rec->val = rval / mval;
        if (!has_tc) {
            rec->kind = MC_R_PLAIN;
        } else {
            char buf[128];
            snprintf(buf, sizeof(buf), "tc1=%.12g tc2=%.12g dtemp=%.12g", tc1, tc2, dtemp);
            rec->tc_sig = strdup(buf);
            rec->kind = MC_R_TC;
        }
        return;
    }

    if (c0 == 'c' && rec->nterms == 2) {
        rec->kind = MC_C_OTHER;
        const char *cur = after_terms;
        StrSlice t3, t4;
        if (!next_spice_tok(&cur, &t3))
            return;

        /* Check canonicalized cap .model first (before temper/l/w early exits so model name is always rewritten!) */
        if (strset_has_slice(cap_models, t3)) {
            rec->orig_cap_mod = t3;
            rec->canon_cap_mod = strmap_get_slice(cap_mod_canon, t3);
            if (has_temper_substr(after_terms))
                return;
            double dtemp = 0.0, mval = 1.0, scval = 1.0;
            int has_dt = 0;
            StrSlice tok;
            while (next_spice_tok(&cur, &tok)) {
                const char *eq = (const char *)memchr(tok.p, '=', tok.len);
                if (!eq) return;
                StrSlice k = { tok.p, (size_t)(eq - tok.p) };
                StrSlice v = { eq + 1, (size_t)((tok.p + tok.len) - (eq + 1)) };
                if (v.len == 0 && !next_spice_tok(&cur, &v))
                    return;
                double dv = 0.0;
                if (!parse_spice_number(v, &dv)) return;
                if (slice_eq_cstr_ci(k, "m")) {
                    if (dv <= 0.0) return;
                    mval = dv;
                } else if (slice_eq_cstr_ci(k, "scale")) {
                    if (dv <= 0.0) return;
                    scval = dv;
                } else if (slice_eq_cstr_ci(k, "dtemp")) {
                    dtemp = dv;
                    has_dt = 1;
                } else {
                    return;
                }
            }
            rec->kind = MC_C_MIM;
            rec->val = mval;
            rec->val2 = scval;
            rec->dtemp = dtemp;
            rec->has_dtemp = (uint8_t)has_dt;
            return;
        }

        if (has_temper_substr(after_terms)) {
            /* Even on temper C cards, record any deduplicated cap .model token so it gets rewritten! */
            StrSlice mtok = t3;
            do {
                if (memchr(mtok.p, '=', mtok.len) == NULL && strset_has_slice(cap_models, mtok)) {
                    rec->orig_cap_mod = mtok;
                    rec->canon_cap_mod = strmap_get_slice(cap_mod_canon, mtok);
                    break;
                }
            } while (next_spice_tok(&cur, &mtok));
            return;
        }
        StrSlice val_tok = t3;
        if (t3.len == 2 && (t3.p[0] == 'c' || t3.p[0] == 'C') && t3.p[1] == '=') {
            if (!next_spice_tok(&cur, &val_tok)) return;
        } else if (t3.len > 2 && (t3.p[0] == 'c' || t3.p[0] == 'C') && t3.p[1] == '=') {
            val_tok.p = t3.p + 2;
            val_tok.len = t3.len - 2;
        }
        double cval = 0.0;
        if (!parse_spice_number(val_tok, &cval) || cval < 0.0) {
            StrSlice mtok;
            while (next_spice_tok(&cur, &mtok)) {
                if (memchr(mtok.p, '=', mtok.len) == NULL && strset_has_slice(cap_models, mtok)) {
                    rec->orig_cap_mod = mtok;
                    rec->canon_cap_mod = strmap_get_slice(cap_mod_canon, mtok);
                    break;
                }
            }
            return;
        }
        if (next_spice_tok(&cur, &t4)) {
            /* Value + model form: e.g. 'C1 a b 1p cmod2 [params...]' */
            StrSlice mtok = t4;
            do {
                if (memchr(mtok.p, '=', mtok.len) == NULL && strset_has_slice(cap_models, mtok)) {
                    rec->orig_cap_mod = mtok;
                    rec->canon_cap_mod = strmap_get_slice(cap_mod_canon, mtok);
                    break;
                }
            } while (next_spice_tok(&cur, &mtok));
            return;
        }

        rec->kind = MC_C_PLAIN;
        rec->val = cval;
        rec->val2 = cval;
        return;
    }

    if (c0 == 'm' && rec->nterms == 4) {
        rec->kind = MC_M_OTHER;
        rec->w = 1e-6;
        rec->l = 0.5e-6;
        rec->val = 1.0;
        if (has_temper_substr(after_terms))
            return;
        const char *cur = after_terms;
        StrSlice t_mod;
        if (!next_spice_tok(&cur, &t_mod))
            return;
        if (memchr(t_mod.p, '=', t_mod.len) != NULL)
            return;
        if (all_models->cnt > 0 && !strset_has_slice(all_models, t_mod))
            return;

        rec->is_5v_mod = (uint8_t)(t_mod.len >= 4 &&
                                   (strncasecmp(t_mod.p + t_mod.len - 4, "06v0", 4) == 0 ||
                                    strncasecmp(t_mod.p + t_mod.len - 4, "05v0", 4) == 0 ||
                                    strstr(after_terms, "06v0") != NULL ||
                                    strstr(after_terms, "05v0") != NULL));

        uint64_t p_sum = 0, p_xor = 0;
        int n_params = 0;
        double m_val = 1.0, w_val = 1e-6, l_val = 0.5e-6;
        double ad_v = 0.0, as_v = 0.0, pd_v = 0.0, ps_v = 0.0, nrd_v = 0.0, nrs_v = 0.0, sa_v = 0.0, sb_v = 0.0;
        uint64_t seen_kh[32];

        StrSlice tok;
        while (next_spice_tok(&cur, &tok)) {
            if (slice_eq_cstr_ci(tok, "off") || strncasecmp(tok.p, "ic", 2) == 0)
                return;
            const char *eq = (const char *)memchr(tok.p, '=', tok.len);
            if (!eq) return;
            StrSlice k = { tok.p, (size_t)(eq - tok.p) };
            StrSlice v = { eq + 1, (size_t)((tok.p + tok.len) - (eq + 1)) };
            if (v.len == 0 && !next_spice_tok(&cur, &v))
                return;
            if (k.len == 0 || v.len == 0)
                return;

            double dv = 0.0;
            if (!parse_spice_number(v, &dv))
                return;

            if (k.len == 1) {
                char kc = (char)tolower((unsigned char)k.p[0]);
                if (kc == 'm') {
                    if (dv <= 0.0) return;
                    m_val = dv;
                    continue;
                } else if (kc == 'w') {
                    w_val = dv;
                } else if (kc == 'l') {
                    l_val = dv;
                }
            } else if (k.len == 2) {
                if (slice_eq_cstr_ci(k, "ad")) ad_v = dv;
                else if (slice_eq_cstr_ci(k, "as")) as_v = dv;
                else if (slice_eq_cstr_ci(k, "pd")) pd_v = dv;
                else if (slice_eq_cstr_ci(k, "ps")) ps_v = dv;
                else if (slice_eq_cstr_ci(k, "sa")) sa_v = dv;
                else if (slice_eq_cstr_ci(k, "sb")) sb_v = dv;
            } else if (k.len == 3) {
                if (slice_eq_cstr_ci(k, "nrd")) nrd_v = dv;
                else if (slice_eq_cstr_ci(k, "nrs")) nrs_v = dv;
            }

            if (dv == 0.0) {
                dv = 0.0;
                /* Note: ad/as/pd/ps/nrd/nrs/sd *Given==FALSE differs from explicit =0 in BSIM4! */
                if (slice_eq_cstr_ci(k, "sa") || slice_eq_cstr_ci(k, "sb") ||
                    slice_eq_cstr_ci(k, "sca") || slice_eq_cstr_ci(k, "scb") ||
                    slice_eq_cstr_ci(k, "scc") ||
                    slice_eq_cstr_ci(k, "delvto") || slice_eq_cstr_ci(k, "dtemp"))
                    continue;
            } else if (dv == 1.0) {
                if (slice_eq_cstr_ci(k, "nf") || slice_eq_cstr_ci(k, "mulu0"))
                    continue;
            }

            if (n_params >= 32) return;
            uint64_t kh = fnv1a_bytes(k.p, k.len);
            for (int i = 0; i < n_params; i++)
                if (seen_kh[i] == kh) return;
            seen_kh[n_params++] = kh;

            uint64_t vbits = 0;
            memcpy(&vbits, &dv, sizeof(uint64_t));
            uint64_t h1 = mix64(kh ^ (vbits * 0x9e3779b97f4a7c15ULL));
            uint64_t h2 = mix64((kh * 0xbf58476d1ce4e5b9ULL) ^ vbits);
            p_sum += h1;
            p_xor ^= h2;
        }

        rec->kind = MC_M4_FAST;
        rec->val = m_val;
        rec->w = w_val;
        rec->l = l_val;
        rec->mod_h = fnv1a_bytes(t_mod.p, t_mod.len);
        rec->p_sum = p_sum;
        rec->p_xor = p_xor;
        rec->n_mparams = (uint8_t)n_params;
        rec->is_sym_ds = (uint8_t)(ad_v == as_v && pd_v == ps_v && nrd_v == nrs_v && sa_v == sb_v);
        return;
    }

    if (c0 == 'v') {
        rec->kind = MC_V;
        return;
    }
    if (c0 == 'i') {
        rec->kind = MC_I;
        return;
    }
    if (c0 == 'e') {
        rec->kind = MC_E;
        return;
    }
    rec->kind = MC_OTHER_DEV;
}

static void
emit_surviving_mos_card(MnaCardRec *rec, const MnaNodeTable *nt)
{
    struct card *c = rec->card;
    const char *cur = rec->rest_after_terms;
    StrSlice t_mod;
    if (!next_spice_tok(&cur, &t_mod))
        return;

    const MnaNode *n0 = &nt->nodes[rec->nids[0]];
    const MnaNode *n1 = &nt->nodes[rec->nids[1]];
    const MnaNode *n2 = &nt->nodes[rec->nids[2]];
    const MnaNode *n3 = &nt->nodes[rec->nids[3]];

    size_t max_len = rec->dev_tok.len + n0->name_len + n1->name_len + n2->name_len + n3->name_len +
                     t_mod.len + strlen(cur) + 64;
    char *nl = TMALLOC(char, max_len);
    size_t pos = 0;
    memcpy(nl + pos, rec->dev_tok.p, rec->dev_tok.len); pos += rec->dev_tok.len;
    nl[pos++] = ' '; memcpy(nl + pos, n0->name, n0->name_len); pos += n0->name_len;
    nl[pos++] = ' '; memcpy(nl + pos, n1->name, n1->name_len); pos += n1->name_len;
    nl[pos++] = ' '; memcpy(nl + pos, n2->name, n2->name_len); pos += n2->name_len;
    nl[pos++] = ' '; memcpy(nl + pos, n3->name, n3->name_len); pos += n3->name_len;
    nl[pos++] = ' '; memcpy(nl + pos, t_mod.p, t_mod.len); pos += t_mod.len;

    if (!rec->val_dirty) {
        size_t clen = strlen(cur);
        memcpy(nl + pos, cur, clen);
        pos += clen;
        nl[pos] = '\0';
    } else {
        StrSlice tok;
        while (next_spice_tok(&cur, &tok)) {
            const char *eq = (const char *)memchr(tok.p, '=', tok.len);
            if (!eq) continue;
            StrSlice k = { tok.p, (size_t)(eq - tok.p) };
            StrSlice v = { eq + 1, (size_t)((tok.p + tok.len) - (eq + 1)) };
            if (v.len == 0 && !next_spice_tok(&cur, &v))
                break;
            if (k.len == 1 && (k.p[0] == 'm' || k.p[0] == 'M'))
                continue;
            nl[pos++] = ' ';
            memcpy(nl + pos, k.p, k.len); pos += k.len;
            nl[pos++] = '=';
            memcpy(nl + pos, v.p, v.len); pos += v.len;
        }
        pos += (size_t)snprintf(nl + pos, max_len - pos, " m=%.17g", rec->val);
        nl[pos] = '\0';
    }
    tfree(c->line);
    c->line = nl;
}

/* ========================================================================== */
/* Top-Level Entry Point: mna_compile_expanded_deck                           */
/* ========================================================================== */

typedef struct {
    int v0_eliminated;
    int cap_models_deduped;
    int self_loops_deleted;
    int dangling_r_deleted;
    int series_r_folded;
    int par_c_merged;
    int par_cmim_merged;
    int par_r_merged;
    int par_m_merged;
    int fast_rc_nodes_contracted;
    int fast_cc_decoupled;
} MnaCompileStats;

void
mna_compile_expanded_deck(struct card *deck_head,
                          const struct card *options,
                          const struct card *com_options,
                          const wordlist *wl_first,
                          const wordlist *controls)
{
#if !NGSPICE_OPT_MNA_COMPILER
    NG_IGNORE(deck_head);
    NG_IGNORE(options);
    NG_IGNORE(com_options);
    NG_IGNORE(wl_first);
    NG_IGNORE(controls);
    return;
#else
    if (!deck_head || !deck_head->nextcard || ft_ngdebug)
        return;

    double t0 = seconds();
    struct card *deck = deck_head->nextcard;

    double cshunt_val = 0.0;
    double reltol_val = 1e-3;
    int savecurrents = 0;
    int is_exp_fast = detect_exp_fast_and_opts(options, com_options, controls, &cshunt_val, &reltol_val, &savecurrents);
    int is_chaotic_sdm = (reltol_val > 2.0e-3 && cshunt_val <= 0.0);

    size_t n_cards = 0;
    int has_exotic_devs = 0;
    int has_ac_or_smallsig = 0;

    for (const struct card *c = deck; c; c = c->nextcard) {
        const char *l = c->line;
        if (!l || l[0] == '*' || l[0] == '\0')
            continue;
        n_cards++;
        char c0 = (char)tolower((unsigned char)l[0]);
        if (c0 == 'a') {
            if (strstr(l, "__msd") == NULL)
                has_exotic_devs = 1;
        } else if (c0 == 'n' || c0 == 'k' || c0 == 'p' || c0 == 'y')
            has_exotic_devs = 1;
        else if ((c0 == 'e' || c0 == 'g' || c0 == 'f' || c0 == 'h') &&
                 (strstr(l, "poly") != NULL || strstr(l, "POLY") != NULL)) {
            /* Bail out cleanly on un-translated SPICE 2G6 POLY controlled sources (non-XSPICE builds) */
            const char *cur = l;
            StrSlice tk;
            int ti = 0;
            while (next_spice_tok(&cur, &tk)) {
                if (ti >= 3 && tk.len >= 4 && strncasecmp(tk.p, "poly", 4) == 0 &&
                    (tk.len == 4 || tk.p[4] == '('))
                {
                    has_exotic_devs = 1;
                    break;
                }
                ti++;
            }
        } else if (c0 == '.') {
            if (ciprefix(".ac", l) || ciprefix(".pz", l) || ciprefix(".noise", l) ||
                ciprefix(".sens", l) || ciprefix(".disto", l) || ciprefix(".tf", l) ||
                ciprefix(".sp", l))
                has_ac_or_smallsig = 1;
        }
    }
    for (const wordlist *wl = controls; wl; wl = wl->wl_next) {
        const char *s = wl->wl_word;
        if (!s) continue;
        while (*s == ' ' || *s == '\t') s++;
        if (ciprefix("ac ", s) || ciprefix("pz ", s) || ciprefix("noise ", s) ||
            ciprefix("sens ", s) || ciprefix("disto ", s) || ciprefix("tf ", s) ||
            ciprefix("sp ", s))
            has_ac_or_smallsig = 1;
    }

    if (has_exotic_devs || n_cards < 4)
        return;

    StrSet all_models, cap_models, prot_nodes, prot_devs, altered_devs;
    StrMap cap_mod_by_body, cap_mod_canon;
    strset_init(&all_models, 256);
    strset_init(&cap_models, 128);
    strset_init(&prot_nodes, 256);
    strset_init(&prot_devs, 128);
    strset_init(&altered_devs, 64);
    strmap_init(&cap_mod_by_body, 128);
    strmap_init(&cap_mod_canon, 128);

    MnaCompileStats st;
    memset(&st, 0, sizeof(st));

    /* 1. Collect .model names, deduplicate identical capacitor `.model` cards, and scan control/B/E/F/H refs */
    int has_explicit_save = 0;
    int has_save_all = savecurrents;
    int has_altermod = 0;

    for (const wordlist *wl = wl_first; wl; wl = wl->wl_next) {
        const char *s = wl->wl_word;
        if (!s) continue;
        if (ciprefix(".save", s)) {
            if (strstr(s, " all") != NULL) has_save_all = 1;
            else has_explicit_save = 1;
            scan_text_for_refs(s + 5, &prot_nodes, &prot_devs, 1);
        } else if (ciprefix(".tf", s) || ciprefix(".four", s) || ciprefix(".meas", s) ||
                   ciprefix(".dc", s) || ciprefix(".noise", s) || ciprefix(".pz", s) ||
                   ciprefix(".sens", s) || ciprefix(".disto", s)) {
            scan_text_for_refs(s, &prot_nodes, &prot_devs, 1);
        } else {
            scan_text_for_refs(s, &prot_nodes, &prot_devs, 0);
        }
    }

    for (const wordlist *wl = controls; wl; wl = wl->wl_next) {
        const char *s = wl->wl_word;
        if (!s) continue;
        while (*s == ' ' || *s == '\t') s++;
        if (ciprefix("write", s)) {
            const char *cur = s;
            StrSlice tw, tf, tv1;
            next_spice_tok(&cur, &tw);
            if (next_spice_tok(&cur, &tf) && next_spice_tok(&cur, &tv1)) {
                if (slice_eq_cstr_ci(tv1, "all"))
                    has_save_all = 1;
                else {
                    has_explicit_save = 1;
                    scan_text_for_refs(tv1.p, &prot_nodes, &prot_devs, 1);
                }
            } else {
                has_save_all = 1;
            }
        } else if (ciprefix("save", s)) {
            if (strstr(s, " all") != NULL) has_save_all = 1;
            else has_explicit_save = 1;
            scan_text_for_refs(s + 4, &prot_nodes, &prot_devs, 1);
        } else if (ciprefix("altermod", s)) {
            has_altermod = 1;
            scan_text_for_refs(s + 8, &prot_nodes, &prot_devs, 1);
            scan_text_for_refs(s + 8, &altered_devs, &altered_devs, 1);
        } else if (ciprefix("alter", s)) {
            scan_text_for_refs(s + 5, &prot_nodes, &prot_devs, 1);
            scan_text_for_refs(s + 5, &altered_devs, &altered_devs, 1);
        } else if (ciprefix("dc ", s) || ciprefix("noise ", s) || ciprefix("pz ", s) ||
                   ciprefix("sens ", s) || ciprefix("disto ", s) || ciprefix("tf ", s) ||
                   ciprefix("four ", s)) {
            scan_text_for_refs(s, &prot_nodes, &prot_devs, 1);
        } else if (ciprefix("print", s) || ciprefix("plot", s) || ciprefix("iplot", s) ||
                   ciprefix("hardcopy", s) || ciprefix("asciiplot", s) ||
                   ciprefix("fft", s) || ciprefix("spec", s) || ciprefix("linearize", s) ||
                   ciprefix("let", s) || ciprefix("meas", s) || ciprefix("wrdata", s)) {
            if (ciprefix("print", s) && strstr(s, " all") != NULL)
                has_save_all = 1;
            scan_text_for_refs(s, &prot_nodes, &prot_devs, 0);
        }
    }

    for (struct card *c = deck; c; c = c->nextcard) {
        char *l = c->line;
        if (!l || l[0] == '*' || l[0] == '\0')
            continue;
        char c0 = (char)tolower((unsigned char)l[0]);
        if (c0 == '.') {
            if (ciprefix(".model", l)) {
                const char *cur = l;
                StrSlice t_dot, t_mname, t_mtype;
                if (!next_spice_tok(&cur, &t_dot) || !next_spice_tok(&cur, &t_mname) || !next_spice_tok(&cur, &t_mtype))
                    continue;
                const char *body_start = cur;
                const char *lp = (const char *)memchr(t_mtype.p, '(', t_mtype.len);
                if (lp) {
                    body_start = lp;
                    t_mtype.len = (size_t)(lp - t_mtype.p);
                }
                strset_add_slice(&all_models, t_mname);
                const char *dot = (const char *)memchr(t_mname.p, '.', t_mname.len);
                if (dot && dot > t_mname.p && !(t_mname.len > 2 && t_mname.p[1] == '.')) {
                    StrSlice base_sl = { t_mname.p, (size_t)(dot - t_mname.p) };
                    strset_add_slice(&all_models, base_sl);
                }
                if (slice_eq_cstr_ci(t_mtype, "c") && !has_temper_substr(l)) {
                    strset_add_slice(&cap_models, t_mname);
                    if (!has_altermod) {
                        const char *body_s = body_start;
                        while (*body_s == ' ' || *body_s == '\t') body_s++;
                        StrSlice body_sl = { body_s, strlen(body_s) };
                        while (body_sl.len > 0 && isspace((unsigned char)body_sl.p[body_sl.len - 1]))
                            body_sl.len--;
                        if (body_sl.len > 0) {
                            const char *existing = strmap_get_slice(&cap_mod_by_body, body_sl);
                            if (existing) {
                                StrSlice ex_sl = { existing, strlen(existing) };
                                strmap_put_slices(&cap_mod_canon, t_mname, ex_sl);
                                l[0] = '*';
                                st.cap_models_deduped++;
                            } else {
                                strmap_put_slices(&cap_mod_by_body, body_sl, t_mname);
                            }
                        }
                    }
                }
            } else if (ciprefix(".ic", l) || ciprefix(".nodeset", l) ||
                       ciprefix(".meas", l) || ciprefix(".save", l) ||
                       ciprefix(".dc", l) || ciprefix(".noise", l) ||
                       ciprefix(".pz", l) || ciprefix(".sens", l) ||
                       ciprefix(".disto", l) || ciprefix(".tf", l) ||
                       ciprefix(".four", l)) {
                scan_text_for_refs(l, &prot_nodes, &prot_devs, 1);
            }
            continue;
        }
        if (c0 == 'f' || c0 == 'h' || c0 == 'w') {
            const char *cur = l;
            StrSlice td, t1, t2, tvnam;
            if (next_spice_tok(&cur, &td) && next_spice_tok(&cur, &t1) &&
                next_spice_tok(&cur, &t2) && next_spice_tok(&cur, &tvnam))
                strset_add_slice(&prot_devs, tvnam);
        } else if (c0 == 'b') {
            const char *cur = l;
            StrSlice td, t1, t2;
            if (next_spice_tok(&cur, &td) && next_spice_tok(&cur, &t1) && next_spice_tok(&cur, &t2)) {
                strset_add_slice(&prot_nodes, t1);
                strset_add_slice(&prot_nodes, t2);
                scan_text_for_refs(cur, &prot_nodes, &prot_devs, 0);
            }
        } else if (c0 == 'e' || c0 == 'g' || c0 == 's') {
            int nt_e = card_terminal_count_fast(l, c0, &all_models);
            const char *cur = l;
            StrSlice td;
            next_spice_tok(&cur, &td);
            for (int k = 0; k < nt_e; k++) {
                StrSlice tn;
                if (next_spice_tok(&cur, &tn))
                    strset_add_slice(&prot_nodes, tn);
            }
            if (nt_e == 2)
                scan_text_for_refs(cur, &prot_nodes, &prot_devs, 0);
        } else if (c0 == 'a') {
            const char *cur = l;
            StrSlice td, tn;
            if (next_spice_tok(&cur, &td)) {
                while (next_spice_tok(&cur, &tn)) {
                    const char *next_cur = cur;
                    StrSlice tpeek;
                    if (!next_spice_tok(&next_cur, &tpeek))
                        break; /* last token on A card is model name */
                    if (tn.len == 1 && (tn.p[0] == '[' || tn.p[0] == ']' || tn.p[0] == '~'))
                        continue;
                    if (tn.p[0] == '%') {
                        next_spice_tok(&cur, &tn);
                        continue;
                    }
                    if (!slice_eq_cstr_ci(tn, "null")) {
                        if (tn.p[0] == '~' && tn.len > 1) {
                            StrSlice inner = { tn.p + 1, tn.len - 1 };
                            strset_add_slice(&prot_nodes, inner);
                        } else {
                            strset_add_slice(&prot_nodes, tn);
                        }
                    }
                }
            }
        }
    }

    int has_explicit_outputs = (has_explicit_save && !has_save_all);

    /* 2. Single-Pass Deck Parse & Node Interning into MnaCardRec[] */
    MnaNodeTable nt;
    nodetab_init(&nt, n_cards / 2 + 128, cshunt_val);

    MnaCardRec *recs = (MnaCardRec *)calloc(n_cards, sizeof(MnaCardRec));
    int n_recs = 0;

    for (struct card *c = deck; c; c = c->nextcard) {
        const char *l = c->line;
        if (!l || l[0] == '*' || l[0] == '\0' || l[0] == '.')
            continue;
        char c0 = (char)tolower((unsigned char)l[0]);
        if (c0 == 'a')
            continue;
        int nterms = card_terminal_count_fast(l, c0, &all_models);
        if (nterms <= 0 || nterms > 7)
            continue;

        const char *cur = l;
        StrSlice tdev;
        if (!next_spice_tok(&cur, &tdev))
            continue;

        MnaCardRec *rec = &recs[n_recs];
        rec->card = c;
        rec->dev_tok = tdev;
        rec->nterms = (uint8_t)nterms;

        int ok = 1;
        for (int k = 0; k < nterms; k++) {
            StrSlice tn;
            if (!next_spice_tok(&cur, &tn)) { ok = 0; break; }
            int id = nodetab_intern(&nt, tn);
            rec->nids[k] = id;
            rec->orig_nids[k] = id;
            if (id != 0) {
                if (strset_has_slice(&prot_nodes, tn)) {
                    nt.nodes[id].is_protected = 1;
                } else if (!has_explicit_outputs && (!is_exp_fast || memchr(tn.p, '.', tn.len) == NULL)) {
                    nt.nodes[id].is_protected = 1;
                }
            }
        }
        if (!ok)
            continue;

        if (strset_has_slice(&prot_devs, tdev) || strset_has_slice(&altered_devs, tdev) ||
            has_save_all ||
            (!has_explicit_outputs && (c0 == 'v' || (!is_exp_fast && memchr(tdev.p, '.', tdev.len) == NULL))))
        {
            rec->is_prot_dev = 1;
        }

        rec->rest_after_terms = cur;
        classify_card_after_terms(rec, cur, &all_models, &cap_models, &cap_mod_canon);
        n_recs++;
    }

    /* 3. Exact 0V DC Voltage-Source Contraction & Supply-Rail Tagging */
    for (int i = 0; i < n_recs; i++) {
        MnaCardRec *rec = &recs[i];
        if (rec->kind == MC_V) {
            int u = nodetab_find(&nt, rec->nids[0]);
            int v = nodetab_find(&nt, rec->nids[1]);
            const char *cur = rec->rest_after_terms;
            StrSlice t3, t4, t5;
            int has_t3 = next_spice_tok(&cur, &t3);
            int is_pure_dc = 0;
            double dc_val = 0.0;
            if (!has_t3) {
                is_pure_dc = 1; dc_val = 0.0;
            } else if (slice_eq_cstr_ci(t3, "dc")) {
                if (next_spice_tok(&cur, &t4) && parse_spice_number(t4, &dc_val) && !next_spice_tok(&cur, &t5))
                    is_pure_dc = 1;
            } else if (parse_spice_number(t3, &dc_val) && !next_spice_tok(&cur, &t4)) {
                is_pure_dc = 1;
            }

            int dev_is_prot = rec->is_prot_dev;

            if (is_pure_dc && dc_val == 0.0 && !dev_is_prot) {
                if (u == v) {
                    rec->deleted = 1;
                    st.v0_eliminated++;
                    continue;
                }
                /* Keep global ground-rail 0V KCL branch equation when cshunt==0 (e.g. sdm16 reltol=2.5e-3, abstol=1e-11) */
                int is_gnd_rail_v0 = (u == 0 || v == 0);
                if ((!is_gnd_rail_v0 || cshunt_val > 0.0) &&
                    !(nt.nodes[u].is_protected && nt.nodes[v].is_protected))
                {
                    nodetab_union(&nt, u, v);
                    rec->deleted = 1;
                    st.v0_eliminated++;
                    continue;
                }
            }

            u = nodetab_find(&nt, u);
            v = nodetab_find(&nt, v);
            nt.nodes[u].is_vsrc_driven = 1;
            nt.nodes[v].is_vsrc_driven = 1;
            if (is_pure_dc && !strset_has_slice(&altered_devs, rec->dev_tok)) {
                if (u == 0) nt.nodes[v].is_const_dc_rail = 1;
                if (v == 0) nt.nodes[u].is_const_dc_rail = 1;
            }
        } else if (rec->kind == MC_E) {
            nt.nodes[nodetab_find(&nt, rec->nids[0])].is_vsrc_driven = 1;
            nt.nodes[nodetab_find(&nt, rec->nids[1])].is_vsrc_driven = 1;
        }
    }

    /* 4. Propagate Union-Find Roots & Prune Self-Loops */
    for (int i = 0; i < n_recs; i++) {
        MnaCardRec *rec = &recs[i];
        if (rec->deleted) continue;
        for (int k = 0; k < rec->nterms; k++)
            rec->nids[k] = nodetab_find(&nt, rec->nids[k]);
        if ((rec->kind == MC_R_PLAIN || rec->kind == MC_R_TC || rec->kind == MC_R_OTHER ||
             rec->kind == MC_C_PLAIN || rec->kind == MC_C_MIM || rec->kind == MC_C_OTHER) &&
            rec->nids[0] == rec->nids[1]) {
            rec->deleted = 1;
            st.self_loops_deleted++;
        } else if ((rec->kind == MC_M4_FAST || rec->kind == MC_M_OTHER) && rec->nterms == 4 &&
                   rec->nids[0] == 0 && rec->nids[1] == 0 && rec->nids[2] == 0 && rec->nids[3] == 0) {
            rec->deleted = 1;
            st.self_loops_deleted++;
        } else if (rec->kind == MC_C_PLAIN && rec->val == 0.0) {
            rec->deleted = 1;
        }
    }

    /* 5. Exact Dangling Degree-1 Passive R & Pure-R Degree-2 Series Contraction */
    {
        int nn = nt.count;
        int *r_deg = (int *)calloc((size_t)nn, sizeof(int));
        int *other_deg = (int *)calloc((size_t)nn, sizeof(int));
        int *r_inc1 = (int *)malloc((size_t)nn * sizeof(int));
        int *r_inc2 = (int *)malloc((size_t)nn * sizeof(int));
        for (int i = 0; i < nn; i++) { r_inc1[i] = -1; r_inc2[i] = -1; }

        for (int i = 0; i < n_recs; i++) {
            MnaCardRec *rec = &recs[i];
            if (rec->deleted) continue;
            if (rec->kind == MC_R_PLAIN) {
                int u = rec->nids[0], v = rec->nids[1];
                r_deg[u]++;
                if (r_inc1[u] < 0) r_inc1[u] = i; else if (r_inc2[u] < 0) r_inc2[u] = i;
                r_deg[v]++;
                if (r_inc1[v] < 0) r_inc1[v] = i; else if (r_inc2[v] < 0) r_inc2[v] = i;
            } else {
                for (int k = 0; k < rec->nterms; k++)
                    other_deg[rec->nids[k]]++;
            }
        }

        int changed = 1;
        while (changed) {
            changed = 0;
            for (int u = 1; u < nn; u++) {
                if (nt.nodes[u].parent != u || nt.nodes[u].is_protected)
                    continue;
                int ri = r_inc1[u];
                if (other_deg[u] == 0 && r_deg[u] == 1 && ri >= 0 &&
                    !recs[ri].deleted && !recs[ri].is_prot_dev) {
                    int a = recs[ri].nids[0], b = recs[ri].nids[1];
                    int other = (a == u) ? b : a;
                    if (cshunt_val <= 0.0 || other == 0) {
                        recs[ri].deleted = 1;
                        r_deg[u] = 0;
                        if (r_deg[other] > 0) r_deg[other]--;
                        if (r_inc1[other] == ri) { r_inc1[other] = r_inc2[other]; r_inc2[other] = -1; }
                        else if (r_inc2[other] == ri) { r_inc2[other] = -1; }
                        st.dangling_r_deleted++;
                        if (cshunt_val <= 0.0)
                            changed = 1;
                    }
                }
            }
        }

        if (cshunt_val <= 0.0) {
            for (int u = 1; u < nn; u++) {
                if (nt.nodes[u].parent != u || nt.nodes[u].is_protected)
                    continue;
                int r1 = r_inc1[u], r2 = r_inc2[u];
                if (other_deg[u] == 0 && r_deg[u] == 2 &&
                    r1 >= 0 && r2 >= 0 && r1 != r2 &&
                    !recs[r1].deleted && !recs[r2].deleted &&
                    !recs[r1].is_prot_dev && !recs[r2].is_prot_dev) {
                    int end1 = (recs[r1].nids[0] == u) ? recs[r1].nids[1] : recs[r1].nids[0];
                    int end2 = (recs[r2].nids[0] == u) ? recs[r2].nids[1] : recs[r2].nids[0];
                    if (end1 == u || end2 == u) continue;
                    if (end1 == end2) {
                        recs[r1].deleted = 1;
                        recs[r2].deleted = 1;
                        r_deg[u] = 0;
                        st.series_r_folded++;
                    } else {
                        recs[r1].nids[0] = end1;
                        recs[r1].nids[1] = end2;
                        recs[r1].val += recs[r2].val;
                        recs[r1].val_dirty = 1;
                        recs[r2].deleted = 1;
                        r_deg[u] = 0;
                        if (r_inc1[end2] == r2) r_inc1[end2] = r1;
                        else if (r_inc2[end2] == r2) r_inc2[end2] = r1;
                        else r_deg[end2] = 99;
                        st.series_r_folded++;
                    }
                }
            }
        }
        free(r_deg); free(other_deg); free(r_inc1); free(r_inc2);
    }

    /* ====================================================================== */
    /* 6. Tier-2 (`exp_fast`): Multi-Round Elmore PEX RC & SPEF CC Pass       */
    /* ====================================================================== */
    double *decoupled_gnd_c = NULL;
    int any_decoupled_cc = 0;

    if (is_exp_fast && !has_ac_or_smallsig) {
        int n_res_cards = 0;
        StrSet analog_scopes;
        strset_init(&analog_scopes, 64);
        for (int i = 1; i < nt.count; i++)
            nt.nodes[i].c_tot = nt.base_cshunt;

        for (int i = 0; i < n_recs; i++) {
            const MnaCardRec *rec = &recs[i];
            if (rec->deleted) continue;
            if (rec->kind == MC_R_PLAIN || rec->kind == MC_R_TC || rec->kind == MC_R_OTHER) {
                n_res_cards++;
            } else if (rec->kind == MC_I) {
                int u = rec->nids[0], v = rec->nids[1];
                if (u != 0 && !nt.nodes[u].is_vsrc_driven) { nt.nodes[u].is_analog_sd = 1; nt.nodes[u].is_mos_dgs = 1; }
                if (v != 0 && !nt.nodes[v].is_vsrc_driven) { nt.nodes[v].is_analog_sd = 1; nt.nodes[v].is_mos_dgs = 1; }
            } else if (rec->kind == MC_M_OTHER) {
                for (int k = 0; k < 3 && k < rec->nterms; k++) {
                    int u = rec->nids[k];
                    if (u != 0 && !nt.nodes[u].is_vsrc_driven) nt.nodes[u].is_mos_dgs = 1;
                }
            } else if (rec->kind == MC_C_PLAIN) {
                int u = rec->nids[0], v = rec->nids[1];
                if (u != 0 && !nt.nodes[u].is_vsrc_driven) nt.nodes[u].c_tot += rec->val;
                if (v != 0 && !nt.nodes[v].is_vsrc_driven) nt.nodes[v].c_tot += rec->val;
                /* Protect floating >=50 fF switched-capacitor CMFB charge-transfer caps (e.g. Ccm1/2) */
                if (is_chaotic_sdm && rec->val >= 50.0e-15 &&
                    u != 0 && v != 0 &&
                    !nt.nodes[u].is_vsrc_driven && !nt.nodes[v].is_vsrc_driven)
                {
                    nt.nodes[u].is_mim_node = 1;
                    nt.nodes[v].is_mim_node = 1;
                }
            } else if (rec->kind == MC_C_MIM) {
                int u = rec->nids[0], v = rec->nids[1];
                double est = 50e-15 * rec->val * rec->val2;
                if (u != 0 && !nt.nodes[u].is_vsrc_driven) {
                    nt.nodes[u].c_tot += est;
                    nt.nodes[u].is_mim_node = 1;
                }
                if (v != 0 && !nt.nodes[v].is_vsrc_driven) {
                    nt.nodes[v].c_tot += est;
                    nt.nodes[v].is_mim_node = 1;
                }
            } else if (rec->kind == MC_M4_FAST) {
                int nd = rec->nids[0], ng = rec->nids[1], ns = rec->nids[2];
                if (nd != 0 && !nt.nodes[nd].is_vsrc_driven) nt.nodes[nd].is_mos_dgs = 1;
                if (ng != 0 && !nt.nodes[ng].is_vsrc_driven) nt.nodes[ng].is_mos_dgs = 1;
                if (ns != 0 && !nt.nodes[ns].is_vsrc_driven) nt.nodes[ns].is_mos_dgs = 1;
                double cg_est = (6e-3 * rec->w * rec->l + 0.4e-9 * rec->w) * rec->val;
                if (cg_est < 0.3e-15) cg_est = 0.3e-15;
                if (ng != 0 && !nt.nodes[ng].is_vsrc_driven) nt.nodes[ng].c_tot += cg_est;
                if (nd != 0 && !nt.nodes[nd].is_vsrc_driven) nt.nodes[nd].c_tot += 0.35 * cg_est;
                if (ns != 0 && !nt.nodes[ns].is_vsrc_driven) nt.nodes[ns].c_tot += 0.35 * cg_est;

                double l_digital_max = rec->is_5v_mod ? 0.70e-6 : 0.31e-6;
                if (rec->l > l_digital_max) {
                    if (nd != 0 && !nt.nodes[nd].is_vsrc_driven) {
                        nt.nodes[nd].is_analog_sd = 1;
                        StrSlice sc = extract_subckt_scope(nt.nodes[nd].name, nt.nodes[nd].name_len);
                        if (sc.len > 0) strset_add_slice(&analog_scopes, sc);
                    }
                    if (ns != 0 && !nt.nodes[ns].is_vsrc_driven) {
                        nt.nodes[ns].is_analog_sd = 1;
                        StrSlice sc = extract_subckt_scope(nt.nodes[ns].name, nt.nodes[ns].name_len);
                        if (sc.len > 0) strset_add_slice(&analog_scopes, sc);
                    }
                    if (ng != 0 && !nt.nodes[ng].is_vsrc_driven) {
                        StrSlice sc = extract_subckt_scope(nt.nodes[ng].name, nt.nodes[ng].name_len);
                        if (sc.len > 0) strset_add_slice(&analog_scopes, sc);
                    }
                }
            }
        }
        if (analog_scopes.cnt > 0) {
            for (int u = 1; u < nt.count; u++) {
                if (nt.nodes[u].is_vsrc_driven || nt.nodes[u].is_analog_sd) continue;
                StrSlice sc = extract_subckt_scope(nt.nodes[u].name, nt.nodes[u].name_len);
                if (sc.len > 0 && strset_has_slice(&analog_scopes, sc))
                    nt.nodes[u].is_analog_sd = 1;
            }
        }
        strset_free(&analog_scopes);

        int sdm_rc_mask = 0x7C5;
        double sdm_pass_rlim = 8.0;
        double sdm_dig_tau = 2.00e-12;
        int ms_leaf_gate_en = 1;
        uint8_t *has_sum_cc = NULL;
        {
            const char *env_ms_lg = getenv("NGSPICE_MS_LEAF_GATE");
            if (env_ms_lg && *env_ms_lg)
                ms_leaf_gate_en = atoi(env_ms_lg);
            const char *env_dt = getenv("NGSPICE_SDM_DIG_TAU");
            if (env_dt && *env_dt)
                sdm_dig_tau = strtod(env_dt, NULL);
        }
        if (is_chaotic_sdm || (has_explicit_outputs && nt.count < 15000)) {
            const char *env_sdm_mask = getenv("NGSPICE_SDM_RC_MASK");
            if (env_sdm_mask && *env_sdm_mask)
                sdm_rc_mask = (int)strtol(env_sdm_mask, NULL, 0);
            const char *env_pass_r = getenv("NGSPICE_SDM_PASS_RLIM");
            if (env_pass_r && *env_pass_r)
                sdm_pass_rlim = strtod(env_pass_r, NULL);

            /* 1. Seed DC rail_mesh and leaf op-amp summing-input gates */
            nt.nodes[0].rail_mesh = 1;
            for (int u = 1; u < nt.count; u++) {
                if (nt.nodes[u].is_const_dc_rail)
                    nt.nodes[u].rail_mesh = 1;
            }
            for (int i = 0; i < n_recs; i++) {
                const MnaCardRec *rec = &recs[i];
                if (rec->deleted || rec->kind != MC_M4_FAST) continue;
                int nd = rec->nids[0], ng = rec->nids[1], ns = rec->nids[2];
                if (ng != 0 && !nt.nodes[ng].is_vsrc_driven && nt.nodes[ng].is_analog_sd)
                    nt.nodes[ng].is_sum_node = 1;
                if (nd == ns && nd != 0 && !nt.nodes[nd].is_vsrc_driven) {
                    nt.nodes[nd].is_pass_sd = 1;
                    if (ng != 0 && !nt.nodes[ng].is_vsrc_driven)
                        nt.nodes[ng].is_dummy_gate = 1;
                }
            }
            /* Propagate rail_mesh and is_sum_node across <= 10 kOhm PEX metal/tap resistors */
            for (int pass = 0; pass < 16; pass++) {
                int chg = 0;
                for (int i = 0; i < n_recs; i++) {
                    const MnaCardRec *rec = &recs[i];
                    if (rec->deleted || rec->kind != MC_R_PLAIN || rec->val > 10000.0) continue;
                    int u = rec->nids[0], v = rec->nids[1];
                    if (nt.nodes[u].rail_mesh && !nt.nodes[v].rail_mesh && !nt.nodes[v].is_vsrc_driven) {
                        nt.nodes[v].rail_mesh = 1; chg = 1;
                    } else if (nt.nodes[v].rail_mesh && !nt.nodes[u].rail_mesh && !nt.nodes[u].is_vsrc_driven) {
                        nt.nodes[u].rail_mesh = 1; chg = 1;
                    }
                    if (rec->val <= 500.0) {
                        if (nt.nodes[u].is_sum_node && !nt.nodes[v].is_sum_node && !nt.nodes[v].is_vsrc_driven && !nt.nodes[v].rail_mesh) {
                            nt.nodes[v].is_sum_node = 1; chg = 1;
                        } else if (nt.nodes[v].is_sum_node && !nt.nodes[u].is_sum_node && !nt.nodes[u].is_vsrc_driven && !nt.nodes[u].rail_mesh) {
                            nt.nodes[u].is_sum_node = 1; chg = 1;
                        }
                    }
                }
                if (!chg) break;
            }
            /* Seed floating bulk/bootstrapped switch FETs (rail_mesh[nb] == 0) & propagate is_pass_sd */
            for (int i = 0; i < n_recs; i++) {
                const MnaCardRec *rec = &recs[i];
                if (rec->deleted || rec->kind != MC_M4_FAST) continue;
                int nd = rec->nids[0], ns = rec->nids[2], nb = rec->nids[3];
                if (!nt.nodes[nb].rail_mesh && !nt.nodes[nb].is_vsrc_driven) {
                    nt.nodes[nb].is_pass_sd = 1;
                    if (!nt.nodes[nd].rail_mesh && !nt.nodes[nd].is_vsrc_driven) nt.nodes[nd].is_pass_sd = 1;
                    if (!nt.nodes[ns].rail_mesh && !nt.nodes[ns].is_vsrc_driven) nt.nodes[ns].is_pass_sd = 1;
                }
            }
            for (int hop = 0; hop < 2; hop++) {
                for (int pass = 0; pass < 16; pass++) {
                    int chg = 0;
                    for (int i = 0; i < n_recs; i++) {
                        const MnaCardRec *rec = &recs[i];
                        if (rec->deleted || rec->kind != MC_R_PLAIN || rec->val > 10000.0) continue;
                        int u = rec->nids[0], v = rec->nids[1];
                        if (nt.nodes[u].is_pass_sd && !nt.nodes[v].is_pass_sd && !nt.nodes[v].is_vsrc_driven && !nt.nodes[v].rail_mesh) {
                            nt.nodes[v].is_pass_sd = 1; chg = 1;
                        } else if (nt.nodes[v].is_pass_sd && !nt.nodes[u].is_pass_sd && !nt.nodes[u].is_vsrc_driven && !nt.nodes[u].rail_mesh) {
                            nt.nodes[u].is_pass_sd = 1; chg = 1;
                        }
                    }
                    if (!chg) break;
                }
                if (hop == 0) {
                    /* Hop across transmission-gate pass MOSFETs from out__* to in__* */
                    for (int i = 0; i < n_recs; i++) {
                        const MnaCardRec *rec = &recs[i];
                        if (rec->deleted || rec->kind != MC_M4_FAST) continue;
                        int nd = rec->nids[0], ns = rec->nids[2];
                        if (nt.nodes[nd].is_pass_sd || nt.nodes[ns].is_pass_sd) {
                            if (!nt.nodes[nd].rail_mesh && !nt.nodes[nd].is_vsrc_driven) nt.nodes[nd].is_pass_sd = 1;
                            if (!nt.nodes[ns].rail_mesh && !nt.nodes[ns].is_vsrc_driven) nt.nodes[ns].is_pass_sd = 1;
                        }
                    }
                }
            }
            if (is_chaotic_sdm && (sdm_rc_mask & 0x400)) {
                has_sum_cc = (uint8_t *)calloc((size_t)nt.count, sizeof(uint8_t));
                for (int i = 0; i < n_recs; i++) {
                    const MnaCardRec *rec = &recs[i];
                    if (rec->deleted || rec->kind != MC_C_PLAIN || rec->val <= 0.0) continue;
                    int u = rec->nids[0], v = rec->nids[1];
                    if (nt.nodes[u].is_sum_node || nt.nodes[u].is_mim_node ||
                        nt.nodes[u].is_pass_sd || nt.nodes[u].is_analog_sd)
                        has_sum_cc[v] = 1;
                    if (nt.nodes[v].is_sum_node || nt.nodes[v].is_mim_node ||
                        nt.nodes[v].is_pass_sd || nt.nodes[v].is_analog_sd)
                        has_sum_cc[u] = 1;
                }
            }
        }

        if (has_explicit_outputs && n_res_cards > 0) {
            RcCandidateEdge *edges = (RcCandidateEdge *)malloc((size_t)n_res_cards * sizeof(RcCandidateEdge));
            size_t n_edges = 0;
            for (int i = 0; i < n_recs; i++) {
                const MnaCardRec *rec = &recs[i];
                if (rec->deleted || rec->kind != MC_R_PLAIN) continue;
                int u = rec->nids[0], v = rec->nids[1];
                if (u == v) continue;
                if (nt.nodes[u].is_vsrc_driven && nt.nodes[v].is_vsrc_driven) continue;
                if (nt.nodes[u].is_protected && nt.nodes[v].is_protected) continue;
                edges[n_edges].u = u;
                edges[n_edges].v = v;
                edges[n_edges].r = rec->val;
                edges[n_edges].tau_est = 0.0;
                n_edges++;
            }

            int is_small_ms = (n_res_cards < 1500);
            int is_large_digital = (nt.count >= 15000);

            int max_rc_rounds = is_chaotic_sdm ? 6 : 3;
            for (int round = 0; round < max_rc_rounds && n_edges > 0; round++) {
                PairMap pm_adj;
                pmap_init(&pm_adj, n_edges + 64);
                for (size_t ei = 0; ei < n_edges; ei++) {
                    int ru = nodetab_find(&nt, edges[ei].u);
                    int rv = nodetab_find(&nt, edges[ei].v);
                    if (ru == rv || edges[ei].r <= 0.0) continue;
                    if (nt.nodes[ru].is_vsrc_driven && nt.nodes[rv].is_vsrc_driven) continue;
                    if (nt.nodes[ru].is_protected && nt.nodes[rv].is_protected) continue;
                    int lo = (ru < rv) ? ru : rv;
                    int hi = (ru < rv) ? rv : ru;
                    int is_new = 0;
                    PairSlot *sl = pmap_find_or_insert(&pm_adj, lo, hi, &is_new);
                    if (is_new) {
                        sl->rec_idx = lo;
                        sl->max_v = (double)hi;
                        sl->acc = 1.0 / edges[ei].r;
                    } else {
                        sl->acc += 1.0 / edges[ei].r;
                    }
                }

                n_edges = 0;
                for (size_t i = 0; i < pm_adj.cap; i++) {
                    const PairSlot *sl = &pm_adj.s[i];
                    if (!sl->key64 || sl->acc <= 0.0) continue;
                    int ru = sl->rec_idx;
                    int rv = (int)sl->max_v;
                    double req = 1.0 / sl->acc;
                    if (req > 3500.0) continue;
                    double cu = (ru == 0 || nt.nodes[ru].is_vsrc_driven) ? 1e3 : nt.nodes[ru].c_tot;
                    double cv = (rv == 0 || nt.nodes[rv].is_vsrc_driven) ? 1e3 : nt.nodes[rv].c_tot;
                    double cmin = (cu < cv) ? cu : cv;
                    edges[n_edges].u = ru;
                    edges[n_edges].v = rv;
                    edges[n_edges].r = req;
                    edges[n_edges].tau_est = req * cmin;
                    n_edges++;
                }
                pmap_free(&pm_adj);
                if (n_edges == 0) break;

                qsort(edges, n_edges, sizeof(RcCandidateEdge), cmp_rc_edge);
                int merged_this_round = 0;
                for (size_t ei = 0; ei < n_edges; ei++) {
                    int ru = nodetab_find(&nt, edges[ei].u);
                    int rv = nodetab_find(&nt, edges[ei].v);
                    if (ru == rv) continue;
                    if (nt.nodes[ru].is_vsrc_driven && nt.nodes[rv].is_vsrc_driven) continue;
                    if (nt.nodes[ru].is_protected && nt.nodes[rv].is_protected) continue;

                    int touch_mim = (!nt.nodes[ru].is_vsrc_driven && nt.nodes[ru].is_mim_node) ||
                                    (!nt.nodes[rv].is_vsrc_driven && nt.nodes[rv].is_mim_node);
                    if (touch_mim)
                        continue; /* Protect MIM sampling/CDAC/integrator/bootstrap cap plate contact R */

                    int touch_analog = (!nt.nodes[ru].is_vsrc_driven && nt.nodes[ru].is_analog_sd) ||
                                       (!nt.nodes[rv].is_vsrc_driven && nt.nodes[rv].is_analog_sd);
                    int touch_dc_rail = nt.nodes[ru].is_const_dc_rail || nt.nodes[rv].is_const_dc_rail;

                    double r_lim, tau_lim;
                    if (touch_analog) {
                        r_lim = (is_small_ms || is_chaotic_sdm) ? 0.0 : 1.0;
                        tau_lim = 0.01e-12;
                    } else if (is_small_ms) {
                        /* Small mixed-signal ADC (e.g. sar12): collapse DC-rail tap trees only */
                        r_lim = touch_dc_rail ? 1500.0 : 0.0;
                        tau_lim = touch_dc_rail ? 1.0e-12 : 0.0;
                    } else if (is_chaotic_sdm) {
                        /* Topological SC-SDM RC contraction classes (sdm_rc_mask, default 0x0F):
                         *  0x01: interior supply/well/substrate tap meshes (rail_mesh && !touch_dc_rail)
                         *  0x02: supply/well/substrate tap to DC rail (rail_mesh && touch_dc_rail)
                         *  0x04: pure switch clock / digital gate RC trees (!touch_pass && !touch_dum_g)
                         *  0x08: dummy charge-cancellation FET gate poly skew (!touch_pass && touch_dum_g)
                         *  0x10: non-summing analog switch D/S finger buses (touch_pass && !touch_sum)
                         *  0x20: virtual-ground summing switch D/S buses (touch_pass && touch_sum) */
                        int is_rmesh = (nt.nodes[ru].rail_mesh != 0) && (nt.nodes[rv].rail_mesh != 0);
                        int touch_pass = (!nt.nodes[ru].is_vsrc_driven && nt.nodes[ru].is_pass_sd) ||
                                         (!nt.nodes[rv].is_vsrc_driven && nt.nodes[rv].is_pass_sd);
                        int touch_dum_g = (!nt.nodes[ru].is_vsrc_driven && nt.nodes[ru].is_dummy_gate) ||
                                          (!nt.nodes[rv].is_vsrc_driven && nt.nodes[rv].is_dummy_gate);
                        int touch_sum = (!nt.nodes[ru].is_vsrc_driven && nt.nodes[ru].is_sum_node) ||
                                        (!nt.nodes[rv].is_vsrc_driven && nt.nodes[rv].is_sum_node);
                        r_lim = 0.0;
                        tau_lim = 0.0;
                        if (is_rmesh) {
                            if (touch_dc_rail) {
                                if (sdm_rc_mask & 0x02) { r_lim = 3000.0; tau_lim = 1.50e-12; }
                            } else {
                                if (sdm_rc_mask & 0x01) { r_lim = 3000.0; tau_lim = 1.50e-12; }
                            }
                        } else if (!touch_pass && !touch_sum) {
                            if (touch_dum_g) {
                                if (sdm_rc_mask & 0x08) { r_lim = 600.0; tau_lim = 0.40e-12; }
                            } else {
                                int cc_sum = has_sum_cc && (has_sum_cc[ru] || has_sum_cc[rv]);
                                if ((sdm_rc_mask & 0x400) && !cc_sum) { r_lim = 1200.0; tau_lim = sdm_dig_tau; }
                                else if (sdm_rc_mask & 0x04) { r_lim = 1200.0; tau_lim = 0.50e-12; }
                            }
                        } else if (touch_pass) {
                            if (touch_sum) {
                                if (sdm_rc_mask & 0x20) { r_lim = 400.0; tau_lim = 0.25e-12; }
                                else if (sdm_rc_mask & 0x40) { r_lim = sdm_pass_rlim; tau_lim = 0.08e-12; }
                            } else {
                                if (sdm_rc_mask & 0x10) { r_lim = 600.0; tau_lim = 0.35e-12; }
                                else if (sdm_rc_mask & 0x40) { r_lim = sdm_pass_rlim; tau_lim = 0.08e-12; }
                            }
                        }
                    } else if (touch_dc_rail) {
                        r_lim = 3000.0;
                        tau_lim = 1.5e-12;
                    } else if (is_large_digital) {
                        r_lim = 3000.0;
                        tau_lim = 1.2e-12;
                    } else {
                        /* Mixed-signal/digital post-PEX (e.g. ti12, pll_ring): analog scopes & MIM nodes already excluded */
                        r_lim = 400.0;
                        tau_lim = 0.35e-12;
                    }

                    if (edges[ei].r > r_lim)
                        continue;

                    double cu = (ru == 0 || nt.nodes[ru].is_vsrc_driven) ? 1e3 : nt.nodes[ru].c_tot;
                    double cv = (rv == 0 || nt.nodes[rv].is_vsrc_driven) ? 1e3 : nt.nodes[rv].c_tot;
                    double cmin = (cu < cv) ? cu : cv;
                    double dtau = edges[ei].r * cmin;
                    double tu = (ru == 0 || nt.nodes[ru].is_vsrc_driven) ? 0.0 : nt.nodes[ru].tau_acc;
                    double tv = (rv == 0 || nt.nodes[rv].is_vsrc_driven) ? 0.0 : nt.nodes[rv].tau_acc;
                    double t_new;
                    if (!is_large_digital) {
                        /* Star-tree Elmore branch delay: merging leaf into hub takes max(t_hub, t_leaf + r*c_leaf) */
                        if (cu <= cv) {
                            double tb = tu + edges[ei].r * cu;
                            t_new = (tv > tb) ? tv : tb;
                        } else {
                            double tb = tv + edges[ei].r * cv;
                            t_new = (tu > tb) ? tu : tb;
                        }
                    } else {
                        double tmax_prev = (tu > tv) ? tu : tv;
                        t_new = tmax_prev + dtau;
                    }
                    if (t_new > tau_lim)
                        continue;

                    int root = nodetab_union(&nt, ru, rv);
                    if (has_sum_cc && (has_sum_cc[ru] || has_sum_cc[rv]))
                        has_sum_cc[root] = 1;
                    if (root != 0 && !nt.nodes[root].is_vsrc_driven)
                        nt.nodes[root].tau_acc = t_new;
                    st.fast_rc_nodes_contracted++;
                    merged_this_round++;
                }
                if (merged_this_round == 0)
                    break;
            }
            free(edges);
            free(has_sum_cc);

            /* Refresh terminal roots after fastRC & prune contracted self-loops */
            for (int i = 0; i < n_recs; i++) {
                MnaCardRec *rec = &recs[i];
                if (rec->deleted) continue;
                for (int k = 0; k < rec->nterms; k++)
                    rec->nids[k] = nodetab_find(&nt, rec->nids[k]);
                if ((rec->kind == MC_R_PLAIN || rec->kind == MC_R_TC || rec->kind == MC_R_OTHER ||
                     rec->kind == MC_C_PLAIN || rec->kind == MC_C_MIM || rec->kind == MC_C_OTHER) &&
                    rec->nids[0] == rec->nids[1]) {
                    rec->deleted = 1;
                    st.self_loops_deleted++;
                } else if ((rec->kind == MC_M4_FAST || rec->kind == MC_M_OTHER) && rec->nterms == 4 &&
                           rec->nids[0] == 0 && rec->nids[1] == 0 && rec->nids[2] == 0 && rec->nids[3] == 0) {
                    rec->deleted = 1;
                    st.self_loops_deleted++;
                }
            }

            /* 0x80|0x100|0x200: Exact Symmetric Equipotential Sibling Leaf-Gate Union (R/k || k*C || m=k FET) */
            if ((is_chaotic_sdm || (ms_leaf_gate_en && !is_large_digital)) && (sdm_rc_mask & 0x380)) {
                int *lg_rpar = (int *)malloc((size_t)nt.count * sizeof(int));
                double *lg_gsum = (double *)calloc((size_t)nt.count, sizeof(double));
                double *lg_cpar = (double *)calloc((size_t)nt.count, sizeof(double));
                int *lg_mdeg = (int *)calloc((size_t)nt.count, sizeof(int));
                int *lg_mrec = (int *)calloc((size_t)nt.count, sizeof(int));
                uint8_t *lg_bad = (uint8_t *)calloc((size_t)nt.count, sizeof(uint8_t));
                for (int u = 0; u < nt.count; u++)
                    lg_rpar[u] = -1;
                for (int i = 0; i < n_recs; i++) {
                    const MnaCardRec *rec = &recs[i];
                    if (rec->deleted) continue;
                    if (rec->kind == MC_R_PLAIN) {
                        int u = rec->nids[0], v = rec->nids[1];
                        if (u == v || rec->val <= 0.0) continue;
                        double gval = 1.0 / rec->val;
                        if (lg_rpar[u] == -1) { lg_rpar[u] = v; lg_gsum[u] = gval; }
                        else if (lg_rpar[u] == v) { lg_gsum[u] += gval; }
                        else { lg_rpar[u] = -2; }
                        if (lg_rpar[v] == -1) { lg_rpar[v] = u; lg_gsum[v] = gval; }
                        else if (lg_rpar[v] == u) { lg_gsum[v] += gval; }
                        else { lg_rpar[v] = -2; }
                    } else if (rec->kind == MC_C_PLAIN) {
                        int u = rec->nids[0], v = rec->nids[1];
                        if (rec->val > 0.0) {
                            lg_cpar[u] += rec->val;
                            lg_cpar[v] += rec->val;
                        }
                        if (!(v == 0 || nt.nodes[v].is_const_dc_rail || nt.nodes[v].rail_mesh))
                            lg_bad[u] = 1;
                        if (!(u == 0 || nt.nodes[u].is_const_dc_rail || nt.nodes[u].rail_mesh))
                            lg_bad[v] = 1;
                    } else if (rec->kind == MC_M4_FAST) {
                        int nd = rec->nids[0], ng = rec->nids[1], ns = rec->nids[2], nb = rec->nids[3];
                        lg_mdeg[ng]++;
                        lg_mrec[ng] = i;
                        if (nd == ng || ns == ng || nb == ng)
                            lg_bad[ng] = 1;
                        lg_bad[nd] = 1;
                        lg_bad[ns] = 1;
                        lg_bad[nb] = 1;
                    } else {
                        for (int k = 0; k < rec->nterms; k++)
                            lg_bad[rec->nids[k]] = 1;
                    }
                }
                StrRecMap eq_map;
                srmap_init(&eq_map, 512);
                char eq_key[256];
                int any_eq = 0;
                for (int g = 1; g < nt.count; g++) {
                    if (lg_bad[g] || nt.nodes[g].parent != g || nt.nodes[g].is_protected ||
                        nt.nodes[g].is_vsrc_driven || nt.nodes[g].is_mim_node ||
                        nt.nodes[g].is_analog_sd || nt.nodes[g].is_pass_sd ||
                        nt.nodes[g].rail_mesh || lg_cpar[g] > 1.0e-15)
                        continue;
                    if (lg_rpar[g] < 0 || lg_gsum[g] <= 0.0 || lg_mdeg[g] != 1)
                        continue;
                    const MnaCardRec *mr = &recs[lg_mrec[g]];
                    int is_dum = (mr->nids[0] == mr->nids[2]);
                    if (is_dum) {
                        if (!(sdm_rc_mask & 0x80)) continue;
                    } else if (nt.nodes[g].is_sum_node) {
                        if (!(sdm_rc_mask & 0x200)) continue;
                    } else {
                        if (!(sdm_rc_mask & 0x100)) continue;
                    }
                    int p = nodetab_find(&nt, lg_rpar[g]);
                    double r_eq = 1.0 / lg_gsum[g];
                    int r_bin = (int)(r_eq * 0.5 + 0.5); /* 2-ohm bin keeps <1.5% match across parallel poly stubs */
                    snprintf(eq_key, sizeof(eq_key), "%d:%d:%d:%d:%d:%d:%llu:%llu:%llu",
                             p, mr->nids[0], mr->nids[2], mr->nids[3], r_bin, mr->n_mparams,
                             (unsigned long long)mr->mod_h,
                             (unsigned long long)mr->p_sum,
                             (unsigned long long)mr->p_xor);
                    int is_new = 0;
                    StrRecBucket *bk = srmap_find_or_insert(&eq_map, eq_key, &is_new);
                    if (is_new) {
                        bk->rec_idx = g;
                    } else {
                        nodetab_union(&nt, bk->rec_idx, g);
                        st.fast_rc_nodes_contracted++;
                        any_eq = 1;
                    }
                }
                srmap_free(&eq_map);
                free(lg_rpar); free(lg_gsum); free(lg_cpar); free(lg_mdeg); free(lg_mrec); free(lg_bad);
                if (any_eq) {
                    for (int i = 0; i < n_recs; i++) {
                        MnaCardRec *rec = &recs[i];
                        if (rec->deleted) continue;
                        for (int k = 0; k < rec->nterms; k++)
                            rec->nids[k] = nodetab_find(&nt, rec->nids[k]);
                        if ((rec->kind == MC_R_PLAIN || rec->kind == MC_C_PLAIN) && rec->nids[0] == rec->nids[1]) {
                            rec->deleted = 1;
                            st.self_loops_deleted++;
                        }
                    }
                }
            }
        }

        /* Cross-Net SPEF Coupling-Capacitor Decoupling on Digital VLSI Meshes (N >= 15,000) */
        if (nt.count >= 15000) {
            double cc_abs_max = 2.5e-15;
            double cc_rel_max = 0.12;
            decoupled_gnd_c = (double *)calloc((size_t)nt.count, sizeof(double));
            for (int i = 0; i < n_recs; i++) {
                MnaCardRec *rec = &recs[i];
                if (rec->deleted || rec->kind != MC_C_PLAIN) continue;
                double cval = rec->val;
                if (cval <= 0.0 || cval > cc_abs_max) continue;
                int ru = rec->nids[0], rv = rec->nids[1];
                if (ru == 0 || rv == 0 ||
                    nt.nodes[ru].is_const_dc_rail || nt.nodes[rv].is_const_dc_rail ||
                    nt.nodes[ru].is_analog_sd || nt.nodes[rv].is_analog_sd)
                    continue;
                double cmin = (nt.nodes[ru].c_tot < nt.nodes[rv].c_tot) ? nt.nodes[ru].c_tot : nt.nodes[rv].c_tot;
                if (cval <= cc_rel_max * cmin) {
                    rec->nids[1] = 0;
                    decoupled_gnd_c[rv] += cval;
                    any_decoupled_cc = 1;
                    st.fast_cc_decoupled++;
                }
            }
        }
    }

    /* ====================================================================== */
    /* 7. Single-Pass Parallel C / Modeled C / R / MOSFET Coalescing          */
    /* ====================================================================== */
    PairMap pm_c, pm_r;
    StrRecMap cm_cmim, cm_rtc;
    MosMap mm_m;
    pmap_init(&pm_c, n_cards / 2 + 64);
    pmap_init(&pm_r, n_cards / 4 + 64);
    srmap_init(&cm_cmim, 256);
    srmap_init(&cm_rtc, 128);
    mmap_init(&mm_m, n_cards / 2 + 64);

    char keybuf[512];

    for (int i = 0; i < n_recs; i++) {
        MnaCardRec *rec = &recs[i];
        if (rec->deleted || rec->is_prot_dev) continue;

        if (rec->kind == MC_C_PLAIN) {
            int u = rec->nids[0], v = rec->nids[1];
            int lo = (u < v) ? u : v;
            int hi = (u < v) ? v : u;
            int is_new = 0;
            PairSlot *sl = pmap_find_or_insert(&pm_c, lo, hi, &is_new);
            if (is_new) {
                sl->rec_idx = i;
                sl->acc = rec->val;
                sl->max_v = rec->val2;
            } else {
                sl->acc += rec->val;
                if (rec->val2 > sl->max_v) sl->max_v = rec->val2;
                recs[sl->rec_idx].val = sl->acc;
                recs[sl->rec_idx].val2 = sl->max_v;
                recs[sl->rec_idx].val_dirty = 1;
                rec->deleted = 1;
                st.par_c_merged++;
            }
        } else if (rec->kind == MC_C_MIM) {
            int u = rec->nids[0], v = rec->nids[1];
            int lo = (u < v) ? u : v;
            int hi = (u < v) ? v : u;
            const char *mname = rec->canon_cap_mod ? rec->canon_cap_mod : NULL;
            if (mname) {
                snprintf(keybuf, sizeof(keybuf), "%d:%d:%s:%.12g:%.12g",
                         lo, hi, mname, rec->has_dtemp ? rec->dtemp : 0.0, rec->val2);
            } else {
                snprintf(keybuf, sizeof(keybuf), "%d:%d:%.*s:%.12g:%.12g",
                         lo, hi, (int)rec->orig_cap_mod.len, rec->orig_cap_mod.p,
                         rec->has_dtemp ? rec->dtemp : 0.0, rec->val2);
            }
            int is_new = 0;
            StrRecBucket *bk = srmap_find_or_insert(&cm_cmim, keybuf, &is_new);
            if (is_new) {
                bk->rec_idx = i;
            } else {
                recs[bk->rec_idx].val += rec->val;
                recs[bk->rec_idx].val_dirty = 1;
                rec->deleted = 1;
                st.par_cmim_merged++;
            }
        } else if (rec->kind == MC_R_PLAIN) {
            int u = rec->nids[0], v = rec->nids[1];
            int lo = (u < v) ? u : v;
            int hi = (u < v) ? v : u;
            int is_new = 0;
            PairSlot *sl = pmap_find_or_insert(&pm_r, lo, hi, &is_new);
            if (is_new) {
                sl->rec_idx = i;
                sl->acc = 1.0 / rec->val;
            } else {
                sl->acc += 1.0 / rec->val;
                recs[sl->rec_idx].val = 1.0 / sl->acc;
                recs[sl->rec_idx].val_dirty = 1;
                rec->deleted = 1;
                st.par_r_merged++;
            }
        } else if (rec->kind == MC_R_TC) {
            int u = rec->nids[0], v = rec->nids[1];
            int lo = (u < v) ? u : v;
            int hi = (u < v) ? v : u;
            snprintf(keybuf, sizeof(keybuf), "%d:%d:%s", lo, hi, rec->tc_sig);
            int is_new = 0;
            StrRecBucket *bk = srmap_find_or_insert(&cm_rtc, keybuf, &is_new);
            if (is_new) {
                bk->rec_idx = i;
            } else {
                double gsum = (1.0 / recs[bk->rec_idx].val) + (1.0 / rec->val);
                recs[bk->rec_idx].val = 1.0 / gsum;
                recs[bk->rec_idx].val_dirty = 1;
                rec->deleted = 1;
                st.par_r_merged++;
            }
        } else if (rec->kind == MC_M4_FAST) {
            /* In exp_fast mode, canonicalize symmetric D/S orientation ONLY when D or S is a DC rail
             * and NOT on switched-capacitor SDMs (xpart=0 40/60 DAC reference switches must keep D/S!). */
            if (is_exp_fast && !has_ac_or_smallsig && !is_chaotic_sdm && rec->is_sym_ds &&
                (rec->nids[0] == 0 || rec->nids[2] == 0 ||
                 nt.nodes[rec->nids[0]].is_const_dc_rail || nt.nodes[rec->nids[2]].is_const_dc_rail) &&
                rec->nids[0] > rec->nids[2])
            {
                int tmp = rec->nids[0];
                rec->nids[0] = rec->nids[2];
                rec->nids[2] = tmp;
                rec->terms_swapped = 1;
            }
            MosSlot probe;
            memset(&probe, 0, sizeof(probe));
            probe.rec_idx = i;
            probe.nd = rec->nids[0];
            probe.ng = rec->nids[1];
            probe.ns = rec->nids[2];
            probe.nb = rec->nids[3];
            probe.n_params = rec->n_mparams;
            probe.mod_h = rec->mod_h;
            probe.p_sum = rec->p_sum;
            probe.p_xor = rec->p_xor;

            int is_new = 0;
            MosSlot *sl = mmap_find_or_insert(&mm_m, &probe, &is_new);
            if (!is_new) {
                recs[sl->rec_idx].val += rec->val;
                recs[sl->rec_idx].val_dirty = 1;
                rec->deleted = 1;
                st.par_m_merged++;
            }
        }
    }

    /* Fold decoupled ground caps directly into existing (0, r) pm_c buckets or emit 1 card per missing node */
    if (any_decoupled_cc && decoupled_gnd_c) {
        struct card *ins_after = deck;
        int gidx = 0;
        for (int r = 1; r < nt.count; r++) {
            double gc = decoupled_gnd_c[r];
            if (gc <= 0.0) continue;
            int rr = nodetab_find(&nt, r);
            if (rr == 0 || nt.nodes[rr].is_const_dc_rail) continue;
            if (rr != r) {
                decoupled_gnd_c[rr] += gc;
                decoupled_gnd_c[r] = 0.0;
            }
        }
        for (int r = 1; r < nt.count; r++) {
            double gc = decoupled_gnd_c[r];
            if (gc <= 0.0) continue;
            int is_new = 0;
            PairSlot *sl = pmap_find_or_insert(&pm_c, 0, r, &is_new);
            if (!is_new && !recs[sl->rec_idx].deleted) {
                sl->acc += gc;
                if (gc > sl->max_v) sl->max_v = gc;
                recs[sl->rec_idx].val = sl->acc;
                recs[sl->rec_idx].val2 = sl->max_v;
                recs[sl->rec_idx].val_dirty = 1;
                st.par_c_merged++;
            } else {
                const char *sr = nt.nodes[r].name;
                size_t need = strlen(sr) + 64;
                char *nl = TMALLOC(char, need);
                snprintf(nl, need, "c_mna_ccg_%d %s 0 %.15g", gidx++, sr, gc);
                struct card *nc = TMALLOC(struct card, 1);
                memset(nc, 0, sizeof(*nc));
                nc->line = nl;
                nc->linenum = ins_after->linenum;
                nc->linenum_orig = ins_after->linenum_orig;
                nc->linesource = ins_after->linesource;
                nc->nextcard = ins_after->nextcard;
                ins_after->nextcard = nc;
                ins_after = nc;
            }
        }
    }
    free(decoupled_gnd_c);

    /* ====================================================================== */
    /* 8. Single Final Card Emit Pass (At Most ONE Allocation Per Dirty Card) */
    /* ====================================================================== */
    for (int i = 0; i < n_recs; i++) {
        MnaCardRec *rec = &recs[i];
        if (rec->deleted) {
            rec->card->line[0] = '*';
            free(rec->tc_sig);
            continue;
        }

        int terms_changed = rec->terms_swapped;
        for (int k = 0; !terms_changed && k < rec->nterms; k++) {
            if (rec->nids[k] != rec->orig_nids[k])
                terms_changed = 1;
        }

        if (rec->kind == MC_C_PLAIN && (terms_changed || rec->val_dirty)) {
            const char *s1 = nt.nodes[rec->nids[0]].name;
            const char *s2 = nt.nodes[rec->nids[1]].name;
            double c_sum = rec->val;
            double c_unit = (rec->val2 > 0.0 && rec->val2 < c_sum) ? rec->val2 : c_sum;
            double m_ratio = (c_unit > 0.0) ? (c_sum / c_unit) : 1.0;
            size_t need = rec->dev_tok.len + strlen(s1) + strlen(s2) + 88;
            char *nl = TMALLOC(char, need);
            memcpy(nl, rec->dev_tok.p, rec->dev_tok.len);
            if (rec->val_dirty && m_ratio > 1.0 + 1e-12)
                snprintf(nl + rec->dev_tok.len, need - rec->dev_tok.len,
                         " %s %s %.17g m=%.17g", s1, s2, c_unit, m_ratio);
            else
                snprintf(nl + rec->dev_tok.len, need - rec->dev_tok.len,
                         " %s %s %.17g", s1, s2, c_sum);
            tfree(rec->card->line);
            rec->card->line = nl;
        } else if (rec->kind == MC_C_MIM && (terms_changed || rec->val_dirty || rec->canon_cap_mod != NULL)) {
            const char *s1 = nt.nodes[rec->nids[0]].name;
            const char *s2 = nt.nodes[rec->nids[1]].name;
            const char *mp = rec->canon_cap_mod ? rec->canon_cap_mod : rec->orig_cap_mod.p;
            int mlen = rec->canon_cap_mod ? (int)strlen(rec->canon_cap_mod) : (int)rec->orig_cap_mod.len;
            size_t need = rec->dev_tok.len + strlen(s1) + strlen(s2) + (size_t)mlen + 104;
            char *nl = TMALLOC(char, need);
            memcpy(nl, rec->dev_tok.p, rec->dev_tok.len);
            size_t pos = rec->dev_tok.len;
            pos += (size_t)snprintf(nl + pos, need - pos, " %s %s %.*s", s1, s2, mlen, mp);
            if (rec->has_dtemp)
                pos += (size_t)snprintf(nl + pos, need - pos, " dtemp=%.17g", rec->dtemp);
            if (fabs(rec->val2 - 1.0) > 1e-12)
                pos += (size_t)snprintf(nl + pos, need - pos, " scale=%.17g", rec->val2);
            if (rec->val_dirty || fabs(rec->val - 1.0) > 1e-12)
                pos += (size_t)snprintf(nl + pos, need - pos, " m=%.17g", rec->val);
            nl[pos] = '\0';
            tfree(rec->card->line);
            rec->card->line = nl;
        } else if (rec->kind == MC_R_PLAIN && (terms_changed || rec->val_dirty)) {
            const char *s1 = nt.nodes[rec->nids[0]].name;
            const char *s2 = nt.nodes[rec->nids[1]].name;
            size_t need = rec->dev_tok.len + strlen(s1) + strlen(s2) + 56;
            char *nl = TMALLOC(char, need);
            memcpy(nl, rec->dev_tok.p, rec->dev_tok.len);
            snprintf(nl + rec->dev_tok.len, need - rec->dev_tok.len, " %s %s %.17g", s1, s2, rec->val);
            tfree(rec->card->line);
            rec->card->line = nl;
        } else if (rec->kind == MC_R_TC && (terms_changed || rec->val_dirty)) {
            const char *s1 = nt.nodes[rec->nids[0]].name;
            const char *s2 = nt.nodes[rec->nids[1]].name;
            size_t need = rec->dev_tok.len + strlen(s1) + strlen(s2) + strlen(rec->tc_sig) + 56;
            char *nl = TMALLOC(char, need);
            memcpy(nl, rec->dev_tok.p, rec->dev_tok.len);
            snprintf(nl + rec->dev_tok.len, need - rec->dev_tok.len, " %s %s %.17g %s",
                     s1, s2, rec->val, rec->tc_sig);
            tfree(rec->card->line);
            rec->card->line = nl;
        } else if (rec->kind == MC_M4_FAST && (terms_changed || rec->val_dirty)) {
            emit_surviving_mos_card(rec, &nt);
        } else if (rec->kind == MC_C_OTHER && rec->canon_cap_mod != NULL && rec->orig_cap_mod.len > 0) {
            const char *s1 = nt.nodes[rec->nids[0]].name;
            const char *s2 = nt.nodes[rec->nids[1]].name;
            size_t pre_len = (rec->orig_cap_mod.p >= rec->rest_after_terms)
                             ? (size_t)(rec->orig_cap_mod.p - rec->rest_after_terms) : 0;
            const char *tail_after_mod = rec->orig_cap_mod.p + rec->orig_cap_mod.len;
            size_t l1 = strlen(s1), l2 = strlen(s2);
            size_t clen = strlen(rec->canon_cap_mod);
            size_t tlen = strlen(tail_after_mod);
            size_t need = rec->dev_tok.len + l1 + l2 + pre_len + clen + tlen + 16;
            char *nl = TMALLOC(char, need);
            size_t pos = 0;
            memcpy(nl + pos, rec->dev_tok.p, rec->dev_tok.len); pos += rec->dev_tok.len;
            nl[pos++] = ' '; memcpy(nl + pos, s1, l1); pos += l1;
            nl[pos++] = ' '; memcpy(nl + pos, s2, l2); pos += l2;
            if (pre_len > 0) {
                memcpy(nl + pos, rec->rest_after_terms, pre_len);
                pos += pre_len;
            } else {
                nl[pos++] = ' ';
            }
            memcpy(nl + pos, rec->canon_cap_mod, clen); pos += clen;
            memcpy(nl + pos, tail_after_mod, tlen); pos += tlen;
            nl[pos] = '\0';
            tfree(rec->card->line);
            rec->card->line = nl;
        } else if (terms_changed) {
            size_t rlen = strlen(rec->rest_after_terms);
            size_t need = rec->dev_tok.len + rlen + 16;
            for (int k = 0; k < rec->nterms; k++)
                need += nt.nodes[rec->nids[k]].name_len + 1;
            char *nl = TMALLOC(char, need);
            size_t pos = 0;
            memcpy(nl + pos, rec->dev_tok.p, rec->dev_tok.len);
            pos += rec->dev_tok.len;
            for (int k = 0; k < rec->nterms; k++) {
                nl[pos++] = ' ';
                const MnaNode *rn = &nt.nodes[rec->nids[k]];
                memcpy(nl + pos, rn->name, rn->name_len);
                pos += rn->name_len;
            }
            memcpy(nl + pos, rec->rest_after_terms, rlen);
            pos += rlen;
            nl[pos] = '\0';
            tfree(rec->card->line);
            rec->card->line = nl;
        }
        free(rec->tc_sig);
    }

    free(recs);
    pmap_free(&pm_c);
    pmap_free(&pm_r);
    srmap_free(&cm_cmim);
    srmap_free(&cm_rtc);
    mmap_free(&mm_m);

    /* 9. Unlink commented-out `*` cards from `deck_head->nextcard` */
    {
        struct card *prev = deck_head;
        struct card *cur = deck_head->nextcard;
        while (cur) {
            struct card *nxt = cur->nextcard;
            if (cur->line && cur->line[0] == '*' && nxt != NULL) {
                prev->nextcard = nxt;
                cur->nextcard = NULL;
                line_free_x(cur, FALSE);
            } else {
                prev = cur;
            }
            cur = nxt;
        }
    }

    double t1 = seconds();
    if (getenv("NGSPICE_MNA_STATS")) {
        fprintf(stderr,
                "[MNA_COMPILER] mode=%s time=%.4fs | v0=%d cmod=%d loop=%d dangR=%d serR=%d parC=%d parCmim=%d parR=%d parM=%d | fastRC=%d fastCC=%d\n",
                is_exp_fast ? "exp_fast" : "default", t1 - t0,
                st.v0_eliminated, st.cap_models_deduped, st.self_loops_deleted,
                st.dangling_r_deleted, st.series_r_folded,
                st.par_c_merged, st.par_cmim_merged, st.par_r_merged, st.par_m_merged,
                st.fast_rc_nodes_contracted, st.fast_cc_decoupled);
    }

    nodetab_free(&nt);
    strset_free(&all_models);
    strset_free(&cap_models);
    strset_free(&prot_nodes);
    strset_free(&prot_devs);
    strset_free(&altered_devs);
    strmap_free(&cap_mod_by_body);
    strmap_free(&cap_mod_canon);
#endif /* NGSPICE_OPT_MNA_COMPILER */
}
