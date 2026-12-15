/*
 * nglib_cache.h — Explicit PDK / Library Precompiler & Binary Blob Loader
 *
 * Commands / Directives:
 *   CLI:      ngspice --precompile <out.nglib> <in_pdk.spice>
 *   Control:  precompile <out.nglib> <in_pdk.spice>
 *   Netlist:  .uselib "<path/to/pdk.nglib>"
 *
 * Precompiles a PDK library deck (all .lib/.include expansions, line joins,
 * compatibility transforms, top-level .model parameter evaluation, constant
 * folding of zero-switch mismatch expressions in .subckt bodies, and dead
 * local .param elimination) into a compact binary blob (magic "NGLIB001")
 * for rapid reuse across changing top-level netlists.
 */

#ifndef NGSPICE_NGLIB_CACHE_H
#define NGSPICE_NGLIB_CACHE_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <time.h>
#ifndef _WIN32
#include <unistd.h>
#endif
#if NGSPICE_OPT_GENERAL
#include <sys/stat.h>
#endif
#include "subckt.h"

static double
nglib_now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void
nglib_free_cards(struct card *c)
{
    while (c) {
        struct card *next = c->nextcard;
        if (c->actualLine)
            nglib_free_cards(c->actualLine);
        tfree(c->line);
        tfree(c->error);
        tfree(c);
        c = next;
    }
}

#define NGLIB_MAGIC      "NGLIB001"
#define NGLIB_MAGIC_LEN  8
#define NGLIB_VERSION    2u

typedef struct {
    char     magic[NGLIB_MAGIC_LEN];
    uint32_t version;
    uint32_t compat_mask;
    uint64_t build_sig;
    uint32_t num_cards;
    uint64_t total_str_bytes;
} NglibHeader;

static uint64_t
nglib_build_algo_sig(void)
{
    static const char sig_str[] = "NGLIB_V2_ALGO_20261208_R2:" __DATE__;
    uint64_t h = 14695981039346656037ULL;
    h ^= (uint64_t)NGLIB_VERSION;
    h *= 1099511628211ULL;
    for (const char *p = sig_str; *p; p++) {
        h ^= (uint64_t)(unsigned char)*p;
        h *= 1099511628211ULL;
    }
    return h;
}

#if NGSPICE_OPT_GENERAL
static const char *
nglib_get_auto_cache_dir(void)
{
#if !NGSPICE_OPT_NGLIB_CACHE
    return NULL;
#else
    static char dir_buf[128];
    static int dir_state = 0; /* 0=uninit, 1=valid, -1=invalid */
    if (dir_state == 1)
        return dir_buf;
    if (dir_state == -1)
        return NULL;
#ifdef _WIN32
    snprintf(dir_buf, sizeof(dir_buf), "/var/tmp/ngspice_auto_nglib_v2_0");
    (void)mkdir(dir_buf);
    dir_state = 1;
    return dir_buf;
#else
    uid_t uid = getuid();
    snprintf(dir_buf, sizeof(dir_buf), "/var/tmp/ngspice_auto_nglib_v2_%u", (unsigned)uid);
    (void)mkdir(dir_buf, 0700);
    struct stat st;
    if (lstat(dir_buf, &st) != 0 || !S_ISDIR(st.st_mode) || st.st_uid != uid) {
        dir_state = -1;
        return NULL;
    }
    if ((st.st_mode & 0077) != 0) {
        if (chmod(dir_buf, 0700) != 0) {
            dir_state = -1;
            return NULL;
        }
    }
    dir_state = 1;
    return dir_buf;
#endif
#endif /* NGSPICE_OPT_NGLIB_CACHE */
}
#endif

static uint32_t
nglib_current_compat_mask(void)
{
    uint32_t m = 0;
    if (newcompat.hs)  m |= (1u << 0);
    if (newcompat.spe) m |= (1u << 1);
    if (newcompat.ps)  m |= (1u << 2);
    if (newcompat.lt)  m |= (1u << 3);
    if (newcompat.s3)  m |= (1u << 4);
    if (newcompat.a)   m |= (1u << 5);
    if (newcompat.ll)  m |= (1u << 6);
    if (newcompat.ki)  m |= (1u << 7);
    if (newcompat.xs)  m |= (1u << 8);
    return m;
}

static int
nglib_is_ident_char(int c)
{
    return isalnum((unsigned char)c) || c == '_';
}

static int
nglib_contains_ident(const char *haystack, const char *ident)
{
    size_t n = strlen(ident);
    if (n == 0 || !haystack)
        return 0;
    for (const char *p = haystack; *p; p++) {
        if (tolower((unsigned char)*p) == tolower((unsigned char)ident[0]) &&
            strncasecmp(p, ident, n) == 0)
        {
            int left_ok  = (p == haystack) || !nglib_is_ident_char((unsigned char)p[-1]);
            int right_ok = !nglib_is_ident_char((unsigned char)p[n]);
            if (left_ok && right_ok)
                return 1;
            p += n - 1;
        }
    }
    return 0;
}

static int
nglib_line_has_mc_random_fn(const char *s)
{
    if (!s)
        return 0;
    /* Fast reject unless line contains 'g'/'G', 'u'/'U', or 'r'/'R' */
    int maybe = 0;
    for (const char *p = s; *p; p++) {
        unsigned char c = (unsigned char)*p | 0x20u;
        if (c == 'g' || c == 'u' || c == 'r') {
            maybe = 1;
            break;
        }
    }
    if (!maybe)
        return 0;
    return nglib_contains_ident(s, "agauss") ||
           nglib_contains_ident(s, "gauss") ||
           nglib_contains_ident(s, "unif") ||
           nglib_contains_ident(s, "aunif") ||
           nglib_contains_ident(s, "rand");
}

typedef struct {
    char   **keys;
    uint64_t *hashes;
    size_t    cap;
    size_t    cnt;
} NglibIdentSet;

static uint64_t
nglib_fnv1a_ci(const char *s, size_t n)
{
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)(unsigned char)tolower((unsigned char)s[i]);
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static void
nglib_iset_init(NglibIdentSet *st, size_t cap)
{
    size_t c = 64;
    while (c < cap) c <<= 1;
    st->keys = TMALLOC(char *, c);
    memset(st->keys, 0, c * sizeof(char *));
    st->hashes = TMALLOC(uint64_t, c);
    memset(st->hashes, 0, c * sizeof(uint64_t));
    st->cap = c;
    st->cnt = 0;
}

static void
nglib_iset_free(NglibIdentSet *st)
{
    if (!st->keys) return;
    for (size_t i = 0; i < st->cap; i++)
        tfree(st->keys[i]);
    FREE(st->keys);
    FREE(st->hashes);
    st->keys = NULL;
    st->hashes = NULL;
    st->cap = st->cnt = 0;
}

static int
nglib_iset_has_n(const NglibIdentSet *st, const char *s, size_t n)
{
    if (!st || !st->keys || n == 0) return 0;
    uint64_t h = nglib_fnv1a_ci(s, n);
    size_t mask = st->cap - 1;
    size_t idx = (size_t)h & mask;
    while (st->keys[idx]) {
        if (st->hashes[idx] == h && strlen(st->keys[idx]) == n &&
            strncasecmp(st->keys[idx], s, n) == 0)
            return 1;
        idx = (idx + 1) & mask;
    }
    return 0;
}

static int
nglib_iset_has(const NglibIdentSet *st, const char *s)
{
    return s ? nglib_iset_has_n(st, s, strlen(s)) : 0;
}

static void
nglib_iset_add_n(NglibIdentSet *st, const char *s, size_t n)
{
    if (!s || n == 0) return;
    if ((st->cnt + 1) * 2 >= st->cap) {
        size_t ncap = st->cap * 2;
        char **nk = TMALLOC(char *, ncap);
        memset(nk, 0, ncap * sizeof(char *));
        uint64_t *nh = TMALLOC(uint64_t, ncap);
        memset(nh, 0, ncap * sizeof(uint64_t));
        size_t nmask = ncap - 1;
        for (size_t i = 0; i < st->cap; i++) {
            if (!st->keys[i]) continue;
            size_t idx = (size_t)st->hashes[i] & nmask;
            while (nk[idx]) idx = (idx + 1) & nmask;
            nk[idx] = st->keys[i];
            nh[idx] = st->hashes[i];
        }
        FREE(st->keys);
        FREE(st->hashes);
        st->keys = nk;
        st->hashes = nh;
        st->cap = ncap;
    }
    uint64_t h = nglib_fnv1a_ci(s, n);
    size_t mask = st->cap - 1;
    size_t idx = (size_t)h & mask;
    while (st->keys[idx]) {
        if (st->hashes[idx] == h && strlen(st->keys[idx]) == n &&
            strncasecmp(st->keys[idx], s, n) == 0)
            return;
        idx = (idx + 1) & mask;
    }
    st->keys[idx] = copy_substring(s, s + n);
    st->hashes[idx] = h;
    st->cnt++;
}

typedef struct {
    char *name;
    char *rhs;
    int   live;
} NglibParamAssign;

static int
nglib_is_literal_zero(const char *s)
{
    while (*s && isspace((unsigned char)*s)) s++;
    if (*s == '{' || *s == '\'' || *s == '(') {
        char close = (*s == '{') ? '}' : ((*s == '(') ? ')' : '\'');
        s++;
        while (*s && isspace((unsigned char)*s)) s++;
        char *end = NULL;
        double v = strtod(s, &end);
        if (end == s) return 0;
        while (*end && isspace((unsigned char)*end)) end++;
        if (*end != close) return 0;
        end++;
        while (*end && isspace((unsigned char)*end)) end++;
        return (*end == '\0' && v == 0.0);
    }
    char *end = NULL;
    double v = strtod(s, &end);
    if (end == s) return 0;
    while (*end && isspace((unsigned char)*end)) end++;
    return (*end == '\0' && v == 0.0);
}

/* Split a ".param a=1 b='x+y' c={z}" line into individual (name, rhs) pairs */
static void
nglib_parse_param_line(const char *line, NglibParamAssign **arr, int *cnt, int *cap)
{
    const char *p = line;
    while (*p && isspace((unsigned char)*p)) p++;
    if (!ciprefix(".param", p))
        return;
    p += 6;
    /* Handle optional .parameters */
    while (*p && !isspace((unsigned char)*p)) p++;

    while (*p) {
        while (*p && (isspace((unsigned char)*p) || *p == ',')) p++;
        if (!*p) break;

        /* Read parameter name */
        const char *ns = p;
        while (*p && nglib_is_ident_char((unsigned char)*p)) p++;
        size_t nlen = (size_t)(p - ns);
        if (nlen == 0) {
            /* Skip unexpected token */
            while (*p && !isspace((unsigned char)*p)) p++;
            continue;
        }
        while (*p && isspace((unsigned char)*p)) p++;
        if (*p != '=') {
            /* Not an assignment; skip */
            continue;
        }
        p++; /* skip '=' */
        while (*p && isspace((unsigned char)*p)) p++;
        if (!*p) break;

        /* Read RHS respecting quotes, braces, parentheses */
        const char *rs = p;
        int depth_p = 0, depth_b = 0;
        char in_q = 0;
        while (*p) {
            char c = *p;
            if (in_q) {
                if (c == in_q) in_q = 0;
                p++;
                continue;
            }
            if (c == '\'' || c == '"') {
                in_q = c;
                p++;
                continue;
            }
            if (c == '{') { depth_b++; p++; continue; }
            if (c == '}') { if (depth_b > 0) depth_b--; p++; continue; }
            if (c == '(') { depth_p++; p++; continue; }
            if (c == ')') { if (depth_p > 0) depth_p--; p++; continue; }
            if (depth_b == 0 && depth_p == 0 && (isspace((unsigned char)c) || c == ',')) {
                /* Peek ahead: if next non-space token starts an ident followed by '=', stop */
                const char *q = p;
                while (*q && (isspace((unsigned char)*q) || *q == ',')) q++;
                if (!*q) break;
                const char *q2 = q;
                while (*q2 && nglib_is_ident_char((unsigned char)*q2)) q2++;
                if (q2 > q) {
                    const char *q3 = q2;
                    while (*q3 && isspace((unsigned char)*q3)) q3++;
                    if (*q3 == '=')
                        break;
                }
                /* Also stop if RHS already ended with '}' or '\'' */
                if (p > rs && (p[-1] == '}' || p[-1] == '\'' || p[-1] == '"'))
                    break;
            }
            p++;
        }
        const char *re = p;
        while (re > rs && isspace((unsigned char)re[-1])) re--;

        if (*cnt == *cap) {
            int ncap = *cap ? (*cap * 2) : 32;
            *arr = TREALLOC(NglibParamAssign, *arr, ncap);
            *cap = ncap;
        }
        NglibParamAssign *a = &(*arr)[(*cnt)++];
        a->name = copy_substring(ns, ns + nlen);
        a->rhs  = copy_substring(rs, re);
        a->live = 0;
    }
}

/* Check if trimmed expression [s, e) is a multiplicative product containing an unshadowed zero param */
static int
nglib_expr_is_zero_prod(const char *s, const char *e,
                        char **zeros, int nzeros,
                        char **shadow, int nshadow)
{
    while (s < e && isspace((unsigned char)*s)) s++;
    while (e > s && isspace((unsigned char)e[-1])) e--;
    if (s >= e) return 0;

    /* Must be a pure top-level multiplicative product: reject any lower/equal-precedence
     * or division/ternary/comparison/boolean operator at depth == 0 */
    int depth = 0;
    int has_mul = 0;
    for (const char *p = s; p < e; p++) {
        char ch = *p;
        if (ch == '(') {
            depth++;
        } else if (ch == ')') {
            if (depth == 0)
                return 0;
            depth--;
        } else if (depth == 0) {
            if (ch == '*') {
                has_mul = 1;
            } else if (ch == '+' || ch == '-') {
                if (p > s && p[-1] != 'e' && p[-1] != 'E')
                    return 0;
            } else if (ch == '/' || ch == '?' || ch == ':' || ch == '<' || ch == '>' ||
                       ch == '=' || ch == '!' || ch == '|' || ch == '&' || ch == ',') {
                return 0;
            }
        }
    }
    if (!has_mul || depth != 0)
        return 0;

    /* Split at top-level '*' and check if any bare factor is a known global zero (not shadowed) */
    const char *fs = s;
    depth = 0;
    for (const char *p = s; p <= e; p++) {
        if (p < e && *p == '(') depth++;
        else if (p < e && *p == ')') { if (depth > 0) depth--; }
        else if (p == e || (depth == 0 && *p == '*')) {
            const char *a = fs, *b = p;
            while (a < b && isspace((unsigned char)*a)) a++;
            while (b > a && isspace((unsigned char)b[-1])) b--;
            size_t flen = (size_t)(b - a);
            if (flen > 0) {
                int is_z = 0;
                for (int zi = 0; zi < nzeros; zi++) {
                    if (strlen(zeros[zi]) == flen && strncasecmp(zeros[zi], a, flen) == 0) {
                        is_z = 1;
                        break;
                    }
                }
                if (is_z) {
                    int is_sh = 0;
                    for (int si = 0; si < nshadow; si++) {
                        if (strlen(shadow[si]) == flen && strncasecmp(shadow[si], a, flen) == 0) {
                            is_sh = 1;
                            break;
                        }
                    }
                    if (!is_sh)
                        return 1;
                }
            }
            fs = p + 1;
        }
    }
    return 0;
}

/* Check if [s, e) is a pure '*' / '/' term containing an unshadowed zero param in a numerator factor */
static int
nglib_term_has_zero_num_factor(const char *s, const char *e,
                               char **zeros, int nzeros,
                               char **shadow, int nshadow)
{
    while (s < e && isspace((unsigned char)*s)) s++;
    while (e > s && isspace((unsigned char)e[-1])) e--;
    if (s >= e) return 0;

    int depth = 0;
    int has_mul_or_div = 0;
    for (const char *p = s; p < e; p++) {
        char ch = *p;
        if (ch == '(') {
            depth++;
        } else if (ch == ')') {
            if (depth == 0) return 0;
            depth--;
        } else if (depth == 0) {
            if (ch == '*' || ch == '/') {
                has_mul_or_div = 1;
            } else if (ch == '+' || ch == '-') {
                if (p > s && p[-1] != 'e' && p[-1] != 'E' && p[-1] != '*' && p[-1] != '/')
                    return 0;
            } else if (ch == '?' || ch == ':' || ch == '<' || ch == '>' ||
                       ch == '=' || ch == '!' || ch == '|' || ch == '&' || ch == ',' || ch == '^') {
                return 0;
            }
        }
    }
    if (!has_mul_or_div || depth != 0)
        return 0;

    const char *fs = s;
    char prev_op = '*';
    depth = 0;
    for (const char *p = s; p <= e; p++) {
        if (p < e && *p == '(') depth++;
        else if (p < e && *p == ')') { if (depth > 0) depth--; }
        else if (p == e || (depth == 0 && (*p == '*' || *p == '/'))) {
            if (prev_op == '*') {
                const char *a = fs, *b = p;
                while (a < b && isspace((unsigned char)*a)) a++;
                while (b > a && isspace((unsigned char)b[-1])) b--;
                if (a < b && (*a == '+' || *a == '-')) {
                    a++;
                    while (a < b && isspace((unsigned char)*a)) a++;
                }
                size_t flen = (size_t)(b - a);
                if (flen > 0) {
                    int is_z = 0;
                    for (int zi = 0; zi < nzeros; zi++) {
                        if (strlen(zeros[zi]) == flen && strncasecmp(zeros[zi], a, flen) == 0) {
                            is_z = 1;
                            break;
                        }
                    }
                    if (is_z) {
                        int is_sh = 0;
                        for (int si = 0; si < nshadow; si++) {
                            if (strlen(shadow[si]) == flen && strncasecmp(shadow[si], a, flen) == 0) {
                                is_sh = 1;
                                break;
                            }
                        }
                        if (!is_sh)
                            return 1;
                    }
                }
            }
            if (p < e)
                prev_op = *p;
            fs = p + 1;
        }
    }
    return 0;
}

/* Recursively prune additive terms (+ term / - term) that have a known-zero numerator factor */
static char *
nglib_simplify_zero_subexpr(const char *s, const char *e,
                            char **zeros, int nzeros,
                            char **shadow, int nshadow,
                            int *folded_count)
{
    while (s < e && isspace((unsigned char)*s)) s++;
    while (e > s && isspace((unsigned char)e[-1])) e--;
    size_t in_len = (size_t)(e - s);
    if (in_len == 0)
        return copy("");

    if (nglib_expr_is_zero_prod(s, e, zeros, nzeros, shadow, nshadow) ||
        nglib_term_has_zero_num_factor(s, e, zeros, nzeros, shadow, nshadow)) {
        if (folded_count) (*folded_count)++;
        return copy("0");
    }

    /* Check top-level operators: reject ternary/comparison/boolean at depth 0 from additive splitting */
    int depth = 0;
    int has_top_add = 0;
    int unsafe_top = 0;
    for (const char *p = s; p < e; p++) {
        char ch = *p;
        if (ch == '(') depth++;
        else if (ch == ')') { if (depth > 0) depth--; }
        else if (depth == 0) {
            if ((ch == '+' || ch == '-') && p > s &&
                p[-1] != 'e' && p[-1] != 'E' && p[-1] != '*' && p[-1] != '/' && p[-1] != '(') {
                has_top_add = 1;
            } else if (ch == '?' || ch == ':' || ch == '<' || ch == '>' ||
                       ch == '=' || ch == '!' || ch == '|' || ch == '&' || ch == ',') {
                unsafe_top = 1;
            }
        }
    }

    char *out = TMALLOC(char, in_len * 2 + 16);
    size_t oi = 0;

    if (!unsafe_top && has_top_add) {
        /* Split into top-level additive terms and simplify each term */
        const char *ts = s;
        char lead_op = 0;
        depth = 0;
        for (const char *p = s; p <= e; p++) {
            int is_split = 0;
            if (p == e) {
                is_split = 1;
            } else if (*p == '(') {
                depth++;
            } else if (*p == ')') {
                if (depth > 0) depth--;
            } else if (depth == 0 && (*p == '+' || *p == '-') && p > ts &&
                       p[-1] != 'e' && p[-1] != 'E' && p[-1] != '*' && p[-1] != '/') {
                is_split = 1;
            }
            if (is_split) {
                char *sub = nglib_simplify_zero_subexpr(ts, p, zeros, nzeros, shadow, nshadow, folded_count);
                if (lead_op)
                    out[oi++] = lead_op;
                size_t slen = strlen(sub);
                memcpy(out + oi, sub, slen);
                oi += slen;
                tfree(sub);
                if (p < e) {
                    lead_op = *p;
                    ts = p + 1;
                }
            }
        }
        out[oi] = '\0';
        return out;
    }

    /* No top-level additive split: recurse into any parenthesized (...) sub-expressions */
    const char *p = s;
    while (p < e) {
        if (*p == '(') {
            /* Check if preceded by identifier char (function call like abs(...) or sqrt(...)): still safe to simplify args if no comma, nglib_simplify_zero_subexpr checks unsafe_top for commas! */
            const char *ps = p + 1;
            const char *pe = ps;
            int d = 0;
            while (pe < e) {
                if (*pe == '(') d++;
                else if (*pe == ')') {
                    if (d == 0) break;
                    d--;
                }
                pe++;
            }
            if (pe < e && *pe == ')') {
                char *inner = nglib_simplify_zero_subexpr(ps, pe, zeros, nzeros, shadow, nshadow, folded_count);
                out[oi++] = '(';
                size_t ilen = strlen(inner);
                memcpy(out + oi, inner, ilen);
                oi += ilen;
                out[oi++] = ')';
                tfree(inner);
                p = pe + 1;
                continue;
            }
        }
        out[oi++] = *p++;
    }
    out[oi] = '\0';
    return out;
}

/* Fold {expr * Z} -> 0, {1 +- expr * Z} -> 1, and prune +0*... sub-terms inside a single card line */
static char *
nglib_fold_zero_switches_line(const char *line,
                              char **zeros, int nzeros,
                              char **shadow, int nshadow,
                              int *folded_count)
{
    if (nzeros == 0 || !line)
        return copy(line);

    size_t len = strlen(line);
    char *out = TMALLOC(char, len + 16);
    size_t oi = 0;
    const char *p = line;

    while (*p) {
        if (*p == '{' || *p == '\'') {
            char open = *p;
            char close = (open == '{') ? '}' : '\'';
            const char *es = p + 1;
            const char *ee = es;
            int depth = 0;
            while (*ee) {
                if (open == '{') {
                    if (*ee == '{') depth++;
                    else if (*ee == '}') {
                        if (depth == 0) break;
                        depth--;
                    }
                } else {
                    if (*ee == '\'') break;
                }
                ee++;
            }
            if (*ee == close) {
                const char *ts = es, *te = ee;
                while (ts < te && isspace((unsigned char)*ts)) ts++;
                while (te > ts && isspace((unsigned char)te[-1])) te--;

                if (nglib_expr_is_zero_prod(ts, te, zeros, nzeros, shadow, nshadow)) {
                    out[oi++] = '0';
                    if (folded_count) (*folded_count)++;
                    p = ee + 1;
                    continue;
                }
                /* Check "1 - <zero_prod>" or "1 + <zero_prod>" */
                if (te > ts + 2 && ts[0] == '1') {
                    const char *q = ts + 1;
                    while (q < te && isspace((unsigned char)*q)) q++;
                    if (q < te && (*q == '-' || *q == '+')) {
                        q++;
                        if (nglib_expr_is_zero_prod(q, te, zeros, nzeros, shadow, nshadow) ||
                            nglib_term_has_zero_num_factor(q, te, zeros, nzeros, shadow, nshadow)) {
                            out[oi++] = '1';
                            if (folded_count) (*folded_count)++;
                            p = ee + 1;
                            continue;
                        }
                    }
                }
                /* Prune additive zero sub-terms inside complex '...' or {...} expressions (e.g. r_vc1*abs(v(11,21))/r_n) */
                int sub_folded = 0;
                char *simp = nglib_simplify_zero_subexpr(ts, te, zeros, nzeros, shadow, nshadow, &sub_folded);
                if (sub_folded > 0) {
                    if (folded_count) *folded_count += sub_folded;
                    size_t slen = strlen(simp);
                    if (strcmp(simp, "0") == 0) {
                        out[oi++] = '0';
                    } else {
                        /* Ensure output buffer is large enough */
                        size_t rem = strlen(ee + 1);
                        out = TREALLOC(char, out, oi + slen + rem + 24);
                        out[oi++] = open;
                        memcpy(out + oi, simp, slen);
                        oi += slen;
                        out[oi++] = close;
                    }
                    tfree(simp);
                    p = ee + 1;
                    continue;
                }
                tfree(simp);
            }
        }
        out[oi++] = *p++;
    }
    out[oi] = '\0';
    return out;
}

/* Scan parameter assignments (name=...) on a .subckt header or X instance card into dyn_params */
static void
nglib_scan_kv_params_into_set(const char *line, int skip_toks, NglibIdentSet *dyn_params)
{
    if (!line || !dyn_params) return;
    const char *p = line;
    for (int t = 0; t < skip_toks; t++) {
        while (*p && isspace((unsigned char)*p)) p++;
        while (*p && !isspace((unsigned char)*p)) p++;
    }
    while (*p) {
        while (*p && isspace((unsigned char)*p)) p++;
        if (!*p) break;
        const char *ts = p;
        while (*p && nglib_is_ident_char((unsigned char)*p)) p++;
        const char *te = p;
        while (*p && isspace((unsigned char)*p)) p++;
        if (*p == '=') {
            if (te > ts && !(te - ts == 6 && strncasecmp(ts, "params", 6) == 0))
                nglib_iset_add_n(dyn_params, ts, (size_t)(te - ts));
            p++;
            while (*p && isspace((unsigned char)*p)) p++;
            int dp = 0, db = 0;
            char iq = 0;
            while (*p) {
                if (iq) { if (*p == iq) iq = 0; p++; continue; }
                if (*p == '\'' || *p == '"') { iq = *p++; continue; }
                if (*p == '{') { db++; p++; continue; }
                if (*p == '}') { if (db > 0) db--; p++; continue; }
                if (*p == '(') { dp++; p++; continue; }
                if (*p == ')') { if (dp > 0) dp--; p++; continue; }
                if (dp == 0 && db == 0 && isspace((unsigned char)*p)) break;
                p++;
            }
        } else if (*p && !isspace((unsigned char)*p)) {
            while (*p && !isspace((unsigned char)*p)) p++;
        }
    }
}

/* Scan identifiers inside {...} or '...' expressions that are not bound in local_bound into ext_refs */
static void
nglib_scan_expr_free_idents(const char *line, int whole_expr,
                            const NglibIdentSet *local_bound, NglibIdentSet *ext_refs)
{
    if (!line || !ext_refs) return;
    const char *p = line;
    int in_brace = whole_expr ? 1 : 0;
    char quote = 0;
    while (*p) {
        if (!whole_expr) {
            if (quote) {
                if (*p == quote) { quote = 0; p++; continue; }
            } else if (in_brace > 0) {
                if (*p == '{') { in_brace++; p++; continue; }
                if (*p == '}') { in_brace--; p++; continue; }
            } else {
                if (*p == '{') { in_brace = 1; p++; continue; }
                if (*p == '\'') { quote = '\''; p++; continue; }
                p++;
                continue;
            }
        }
        if (isalpha((unsigned char)*p) || *p == '_') {
            const char *ts = p;
            while (*p && nglib_is_ident_char((unsigned char)*p)) p++;
            size_t n = (size_t)(p - ts);
            /* Skip scientific notation suffix right after digit (already handled since digit !isalpha)
             * and skip function calls ident(...) */
            const char *q = p;
            while (*q && isspace((unsigned char)*q)) q++;
            if (*q != '(' && (!local_bound || !nglib_iset_has_n(local_bound, ts, n)))
                nglib_iset_add_n(ext_refs, ts, n);
            continue;
        }
        if (isdigit((unsigned char)*p) || (*p == '.' && isdigit((unsigned char)p[1]))) {
            while (*p && (isalnum((unsigned char)*p) || *p == '.' || *p == '_')) p++;
            continue;
        }
        p++;
    }
}

/* Collect all parameter names dynamically bound/passed in ANY .subckt header, X call, or
 * X-calling outer .subckt local .param, plus all free expression identifiers inside .subckts. */
static void
nglib_collect_dyn_param_sets(const struct card *head,
                             NglibIdentSet *dyn_params,
                             NglibIdentSet *outer_x_locals,
                             NglibIdentSet *ext_sub_refs)
{
    int in_ctrl = 0;
    for (const struct card *c = head; c; c = c->nextcard) {
        if (!c->line) continue;
        const char *s = c->line;
        while (*s && isspace((unsigned char)*s)) s++;
        if (!*s || *s == '*') continue;
        if (*s == '.') {
            if (ciprefix(".control", s)) { in_ctrl++; continue; }
            if (ciprefix(".endc", s)) { if (in_ctrl > 0) in_ctrl--; continue; }
        }
        if (in_ctrl > 0) continue;
        if (*s == '.' && ciprefix(".subckt", s)) {
            nglib_scan_kv_params_into_set(s, 2, dyn_params);
        } else if (*s == 'x' || *s == 'X') {
            nglib_scan_kv_params_into_set(s, 1, dyn_params);
        }
    }

    /* Second pass over top-level .subckt blocks: record outer local .params (if block calls X)
     * and record free identifiers inside .subckt expressions for sound dead-local elimination */
    in_ctrl = 0;
    for (const struct card *c = head; c; ) {
        if (!c->line) { c = c->nextcard; continue; }
        const char *s = c->line;
        while (*s && isspace((unsigned char)*s)) s++;
        if (*s == '.') {
            if (ciprefix(".control", s)) { in_ctrl++; c = c->nextcard; continue; }
            if (ciprefix(".endc", s)) { if (in_ctrl > 0) in_ctrl--; c = c->nextcard; continue; }
        }
        if (in_ctrl == 0 && *s == '.' && ciprefix(".subckt", s)) {
            const struct card *bh = c;
            const struct card *bt = c;
            int d = 1;
            int has_x = 0, nested = 0;
            while (bt->nextcard && d > 0) {
                bt = bt->nextcard;
                const char *bs = bt->line;
                if (!bs) continue;
                while (*bs && isspace((unsigned char)*bs)) bs++;
                if (!*bs || *bs == '*') continue;
                if (*bs == '.') {
                    if (ciprefix(".subckt", bs)) { d++; nested = 1; continue; }
                    if (ciprefix(".ends", bs)) { d--; if (d == 0) break; continue; }
                } else if (*bs == 'x' || *bs == 'X') {
                    has_x = 1;
                }
            }
            NglibIdentSet local_bound;
            nglib_iset_init(&local_bound, 32);
            /* Bind header tokens (ports & params) */
            {
                const char *p = s;
                while (*p && !isspace((unsigned char)*p)) p++; /* .subckt */
                while (*p && isspace((unsigned char)*p)) p++;
                while (*p && !isspace((unsigned char)*p)) p++; /* name */
                while (*p) {
                    while (*p && isspace((unsigned char)*p)) p++;
                    if (!*p) break;
                    const char *ts = p;
                    while (*p && nglib_is_ident_char((unsigned char)*p)) p++;
                    if (p > ts)
                        nglib_iset_add_n(&local_bound, ts, (size_t)(p - ts));
                    while (*p && isspace((unsigned char)*p)) p++;
                    if (*p == '=') {
                        p++;
                        while (*p && isspace((unsigned char)*p)) p++;
                        int dp = 0, db = 0; char iq = 0;
                        while (*p) {
                            if (iq) { if (*p == iq) iq = 0; p++; continue; }
                            if (*p == '\'' || *p == '"') { iq = *p++; continue; }
                            if (*p == '{') { db++; p++; continue; }
                            if (*p == '}') { if (db > 0) db--; p++; continue; }
                            if (*p == '(') { dp++; p++; continue; }
                            if (*p == ')') { if (dp > 0) dp--; p++; continue; }
                            if (dp == 0 && db == 0 && isspace((unsigned char)*p)) break;
                            p++;
                        }
                    } else if (*p && !isspace((unsigned char)*p)) {
                        while (*p && !isspace((unsigned char)*p)) p++;
                    }
                }
            }
            NglibParamAssign *locs = NULL;
            int nlocs = 0, clocs = 0;
            for (const struct card *bc = bh->nextcard; bc && bc != bt; bc = bc->nextcard) {
                if (!bc->line) continue;
                const char *bs = bc->line;
                while (*bs && isspace((unsigned char)*bs)) bs++;
                if (ciprefix(".param", bs))
                    nglib_parse_param_line(bs, &locs, &nlocs, &clocs);
            }
            for (int i = 0; i < nlocs; i++) {
                nglib_iset_add_n(&local_bound, locs[i].name, strlen(locs[i].name));
                if ((has_x || nested) && outer_x_locals)
                    nglib_iset_add_n(outer_x_locals, locs[i].name, strlen(locs[i].name));
            }
            for (int i = 0; i < nlocs; i++) {
                nglib_scan_expr_free_idents(locs[i].rhs, 1, &local_bound, ext_sub_refs);
                tfree(locs[i].name);
                tfree(locs[i].rhs);
            }
            FREE(locs);
            for (const struct card *bc = bh->nextcard; bc && bc != bt; bc = bc->nextcard) {
                if (!bc->line) continue;
                const char *bs = bc->line;
                while (*bs && isspace((unsigned char)*bs)) bs++;
                if (!*bs || *bs == '*' || ciprefix(".param", bs)) continue;
                nglib_scan_expr_free_idents(bs, 0, &local_bound, ext_sub_refs);
            }
            nglib_iset_free(&local_bound);
            c = bt->nextcard;
        } else {
            c = c->nextcard;
        }
    }
}

/* Simplify one .subckt ... .ends block: fold zero switches + eliminate dead local .param */
static void
nglib_optimize_subckt_block(struct card *sub_head, struct card *sub_tail,
                            char **zeros, int nzeros,
                            const NglibIdentSet *dyn_params,
                            const NglibIdentSet *ext_sub_refs,
                            int *folded_exprs, int *dead_params)
{
    /* Skip nested subckts conservatively, and note if this subckt makes any X calls */
    int depth = 0;
    int blk_has_x = 0;
    for (struct card *c = sub_head; c; c = c->nextcard) {
        if (c->line) {
            const char *ls = c->line;
            while (*ls && isspace((unsigned char)*ls)) ls++;
            if (ciprefix(".subckt", ls)) depth++;
            else if (*ls == 'x' || *ls == 'X') blk_has_x = 1;
        }
        if (depth > 1) return;
        if (c == sub_tail) break;
    }

    /* Collect shadowed names from .subckt header (params & ports) and local .param lines */
    char **shadow = NULL;
    int nshadow = 0, cap_shadow = 0;

    /* Header tokens after ".subckt <name>" */
    {
        const char *p = sub_head->line;
        while (*p && isspace((unsigned char)*p)) p++;
        while (*p && !isspace((unsigned char)*p)) p++; /* .subckt */
        while (*p && isspace((unsigned char)*p)) p++;
        while (*p && !isspace((unsigned char)*p)) p++; /* name */
        while (*p) {
            while (*p && isspace((unsigned char)*p)) p++;
            if (!*p) break;
            const char *ts = p;
            while (*p && nglib_is_ident_char((unsigned char)*p)) p++;
            if (p > ts) {
                if (nshadow == cap_shadow) {
                    cap_shadow = cap_shadow ? cap_shadow * 2 : 32;
                    shadow = TREALLOC(char *, shadow, cap_shadow);
                }
                shadow[nshadow++] = copy_substring(ts, p);
            }
            /* Skip '=' and default value if present */
            while (*p && isspace((unsigned char)*p)) p++;
            if (*p == '=') {
                p++;
                while (*p && isspace((unsigned char)*p)) p++;
                int dp = 0, db = 0;
                char iq = 0;
                while (*p) {
                    if (iq) { if (*p == iq) iq = 0; p++; continue; }
                    if (*p == '\'' || *p == '"') { iq = *p++; continue; }
                    if (*p == '{') { db++; p++; continue; }
                    if (*p == '}') { if (db > 0) db--; p++; continue; }
                    if (*p == '(') { dp++; p++; continue; }
                    if (*p == ')') { if (dp > 0) dp--; p++; continue; }
                    if (dp == 0 && db == 0 && isspace((unsigned char)*p)) break;
                    p++;
                }
            } else if (*p && !isspace((unsigned char)*p)) {
                while (*p && !isspace((unsigned char)*p)) p++;
            }
        }
    }

    /* Parse all local .param assignments inside this .subckt */
    NglibParamAssign *locals = NULL;
    int nlocals = 0, cap_locals = 0;
    for (struct card *c = sub_head->nextcard; c && c != sub_tail; c = c->nextcard) {
        if (ciprefix(".param", c->line))
            nglib_parse_param_line(c->line, &locals, &nlocals, &cap_locals);
    }
    int n_hdr_shadow = nshadow;
    for (int i = 0; i < nlocals; i++) {
        if (nshadow == cap_shadow) {
            cap_shadow = cap_shadow ? cap_shadow * 2 : 32;
            shadow = TREALLOC(char *, shadow, cap_shadow);
        }
        shadow[nshadow++] = copy(locals[i].name);
    }

    /* Build effective zero list for this subckt: unshadowed global zeros + non-header literal-0 local .params (e.g. r_vc1=0, r_vc2=0) */
    char **eff_zeros = TMALLOC(char *, (size_t)(nzeros + nlocals + 1));
    int n_eff_zeros = 0;
    for (int zi = 0; zi < nzeros; zi++) {
        if (nglib_iset_has(dyn_params, zeros[zi]))
            continue;
        int sh = 0;
        for (int si = 0; si < nshadow; si++) {
            if (strcasecmp(zeros[zi], shadow[si]) == 0) { sh = 1; break; }
        }
        if (!sh)
            eff_zeros[n_eff_zeros++] = zeros[zi];
    }
    for (int i = 0; i < nlocals; i++) {
        if (!nglib_is_literal_zero(locals[i].rhs))
            continue;
        if (nglib_iset_has(dyn_params, locals[i].name))
            continue;
        int in_hdr = 0;
        for (int si = 0; si < n_hdr_shadow; si++) {
            if (strcasecmp(locals[i].name, shadow[si]) == 0) { in_hdr = 1; break; }
        }
        /* Also ensure not assigned multiple times with a non-zero value */
        int multi = 0;
        for (int j = 0; j < nlocals; j++) {
            if (j != i && strcasecmp(locals[j].name, locals[i].name) == 0 && !nglib_is_literal_zero(locals[j].rhs)) {
                multi = 1; break;
            }
        }
        if (!in_hdr && !multi)
            eff_zeros[n_eff_zeros++] = locals[i].name;
    }

    /* Fold zero-switch expressions inside local .param RHS first */
    for (int i = 0; i < nlocals; i++) {
        char *nr = nglib_fold_zero_switches_line(locals[i].rhs, eff_zeros, n_eff_zeros, NULL, 0, folded_exprs);
        tfree(locals[i].rhs);
        locals[i].rhs = nr;
    }

    /* Fold zero-switch expressions on all body lines */
    for (struct card *c = sub_head->nextcard; c && c != sub_tail; c = c->nextcard) {
        if (!ciprefix(".param", c->line)) {
            char *nl = nglib_fold_zero_switches_line(c->line, eff_zeros, n_eff_zeros, NULL, 0, folded_exprs);
            tfree(c->line);
            c->line = nl;
        }
    }
    FREE(eff_zeros);

    /* Dead local .param elimination */
    if (nlocals > 0) {
        /* Never delete a local .param whose name appears in any .subckt header / X call,
         * or could be dynamically read by a nested callee of this subckt! */
        for (int i = 0; i < nlocals; i++) {
            if (nglib_iset_has(dyn_params, locals[i].name) ||
                (blk_has_x && nglib_iset_has(ext_sub_refs, locals[i].name)))
            {
                locals[i].live = 1;
            }
        }

        /* Seed liveness from non-.param body lines */
        for (struct card *c = sub_head->nextcard; c && c != sub_tail; c = c->nextcard) {
            if (ciprefix(".param", c->line))
                continue;
            for (int i = 0; i < nlocals; i++) {
                if (!locals[i].live && nglib_contains_ident(c->line, locals[i].name))
                    locals[i].live = 1;
            }
        }
        /* Fixed-point backward liveness across local .param dependencies */
        int changed = 1;
        while (changed) {
            changed = 0;
            for (int j = 0; j < nlocals; j++) {
                if (!locals[j].live) continue;
                for (int i = 0; i < nlocals; i++) {
                    if (!locals[i].live && nglib_contains_ident(locals[j].rhs, locals[i].name)) {
                        locals[i].live = 1;
                        changed = 1;
                    }
                }
            }
        }

        int n_dead = 0, n_live = 0;
        for (int i = 0; i < nlocals; i++) {
            if (locals[i].live) n_live++;
            else n_dead++;
        }
        if (n_dead > 0) {
            if (dead_params) *dead_params += n_dead;
            int emitted_live = 0;
            for (struct card *c = sub_head->nextcard; c && c != sub_tail; c = c->nextcard) {
                if (!ciprefix(".param", c->line))
                    continue;
                if (!emitted_live && n_live > 0) {
                    /* Rebuild a single compact .param line with only live locals */
                    size_t tot = 8;
                    for (int i = 0; i < nlocals; i++)
                        if (locals[i].live)
                            tot += strlen(locals[i].name) + strlen(locals[i].rhs) + 3;
                    char *buf = TMALLOC(char, tot + 1);
                    strcpy(buf, ".param");
                    for (int i = 0; i < nlocals; i++) {
                        if (locals[i].live) {
                            strcat(buf, " ");
                            strcat(buf, locals[i].name);
                            strcat(buf, "=");
                            strcat(buf, locals[i].rhs);
                        }
                    }
                    tfree(c->line);
                    c->line = buf;
                    emitted_live = 1;
                } else {
                    /* Mark dead .param card as comment to be stripped before write */
                    tfree(c->line);
                    c->line = copy("*");
                }
            }
        }
    }

    for (int i = 0; i < nlocals; i++) {
        tfree(locals[i].name);
        tfree(locals[i].rhs);
    }
    FREE(locals);
    for (int i = 0; i < nshadow; i++)
        tfree(shadow[i]);
    FREE(shadow);
}

static struct card *
nglib_append_card(struct card **head, struct card **tail, const char *line, int lnum)
{
    struct card *c = TMALLOC(struct card, 1);
    c->linenum = lnum;
    c->linenum_orig = lnum;
    c->linesource = NULL;
    c->line = copy(line);
    c->error = NULL;
    c->nextcard = NULL;
    c->actualLine = NULL;
    c->compmod = 0;
    if (*tail)
        (*tail)->nextcard = c;
    else
        *head = c;
    *tail = c;
    return c;
}

extern unsigned long long ng_rng_draw_gen;

static int
nglib_precompile_ex(const char *in_file, const char *out_file, int silent, int auto_mode)
{
#if !NGSPICE_OPT_NGLIB_CACHE
    (void)in_file; (void)out_file; (void)auto_mode;
    if (!silent)
        fprintf(cp_err, "Error: nglib precompile disabled at build time (--disable-opt-nglib-cache)\n");
    return 1;
#else
    (void)auto_mode;
    if (!in_file || !out_file) {
        fprintf(cp_err, "Error: precompile requires <out.nglib> <in_pdk.spice>\n");
        return 1;
    }

    double t0 = nglib_now_ms();
    FILE *fp = fopen(in_file, "r");
    if (!fp) {
        fprintf(cp_err, "Error: precompile cannot open input file '%s'\n", in_file);
        return 1;
    }

    char *dir_name = ngdirname(in_file);
    bool expr_w_temper = FALSE;
    nglib_precompiling = 1;
    struct card *deck = inp_readall(fp, dir_name, in_file, FALSE, FALSE, &expr_w_temper);
    nglib_precompiling = 0;
    fclose(fp);
    tfree(dir_name);

    if (!deck) {
        fprintf(cp_err, "Error: precompile got empty deck from '%s'\n", in_file);
        return 1;
    }

    /* Separate top-level cards (outside .subckt) and .subckt ... .ends blocks */
    struct card *top_head = NULL, *top_tail = NULL;
    struct card *sub_head = NULL, *sub_tail = NULL;
    int sub_depth = 0;
    int lnum = 1;

    /* Skip title card (first card) */
    for (struct card *c = deck->nextcard; c; c = c->nextcard) {
        if (!c->line) continue;
        char *s = skip_ws(c->line);
        if (!*s || *s == '*') continue;
        if (ciprefix(".end", s) && !ciprefix(".ends", s) && !ciprefix(".endl", s) &&
            (s[4] == '\0' || isspace((unsigned char)s[4])))
            continue;
        if (ciprefix(".title", s))
            continue;

        if (ciprefix(".subckt", s)) {
            sub_depth++;
            nglib_append_card(&sub_head, &sub_tail, s, lnum++);
        } else if (ciprefix(".ends", s)) {
            if (sub_depth > 0) sub_depth--;
            nglib_append_card(&sub_head, &sub_tail, s, lnum++);
        } else if (sub_depth > 0) {
            nglib_append_card(&sub_head, &sub_tail, s, lnum++);
        } else {
            /* FE-C3: NEVER pre-evaluate top-level .lib/.model/.param lines containing
             * Monte-Carlo random draws (agauss, gauss, unif, aunif, rand)! */
            if (nglib_line_has_mc_random_fn(s)) {
                nglib_free_cards(deck);
                nglib_free_cards(top_head);
                nglib_free_cards(sub_head);
                if (!silent)
                    fprintf(cp_err, "Error: precompile aborted — library '%s' contains random distribution draws\n", in_file);
                return 1;
            }
            nglib_append_card(&top_head, &top_tail, s, lnum++);
        }
    }
    nglib_free_cards(deck);

    /* Collect dynamically scoped / passed parameter names across all .subckt & X cards */
    NglibIdentSet dyn_params, outer_x_locals, ext_sub_refs;
    nglib_iset_init(&dyn_params, 128);
    nglib_iset_init(&outer_x_locals, 128);
    nglib_iset_init(&ext_sub_refs, 128);
    nglib_collect_dyn_param_sets(top_head, &dyn_params, &outer_x_locals, &ext_sub_refs);
    nglib_collect_dyn_param_sets(sub_head, &dyn_params, &outer_x_locals, &ext_sub_refs);

    /* 1. Identify literal zero global .param names from top_head (excluding dynamically scoped params) */
    NglibParamAssign *gparams = NULL;
    int ngparams = 0, cap_gparams = 0;
    for (struct card *c = top_head; c; c = c->nextcard) {
        if (ciprefix(".param", c->line))
            nglib_parse_param_line(c->line, &gparams, &ngparams, &cap_gparams);
    }

    char **zeros = NULL;
    int nzeros = 0, cap_zeros = 0;
    for (int i = 0; i < ngparams; i++) {
        /* Last assignment wins */
        int is_last = 1;
        for (int j = i + 1; j < ngparams; j++) {
            if (strcasecmp(gparams[i].name, gparams[j].name) == 0) {
                is_last = 0;
                break;
            }
        }
        if (is_last && nglib_is_literal_zero(gparams[i].rhs) &&
            !nglib_iset_has(&dyn_params, gparams[i].name) &&
            !nglib_iset_has(&outer_x_locals, gparams[i].name))
        {
            if (nzeros == cap_zeros) {
                cap_zeros = cap_zeros ? cap_zeros * 2 : 16;
                zeros = TREALLOC(char *, zeros, cap_zeros);
            }
            zeros[nzeros++] = copy(gparams[i].name);
        }
    }
    for (int i = 0; i < ngparams; i++) {
        tfree(gparams[i].name);
        tfree(gparams[i].rhs);
    }
    FREE(gparams);

    /* 2. Evaluate top-level .model cards via inp_subcktexpand on a synthetic deck.
     *    Run inp_fix_for_numparam on synth_head ONLY so single-quoted HSPICE
     *    expressions are converted to {braces} for numparam without touching sub_head. */
    struct card *synth_head = NULL, *synth_tail = NULL;
    nglib_append_card(&synth_head, &synth_tail, "* nglib_precompile_eval", 0);
    int sln = 1;
    for (struct card *c = top_head; c; c = c->nextcard) {
        if (c->line && (ciprefix(".option", c->line) || ciprefix(".global", c->line)))
            continue;
        struct card *sc = nglib_append_card(&synth_head, &synth_tail, c->line, sln++);
        sc->linesource = c->linesource;
    }
    if (synth_head->nextcard) {
        static char *statfcn[] = { "agauss", "gauss", "aunif", "unif", "limit" };
        struct names *tmp_swp = new_names();
        inp_fix_for_numparam(tmp_swp, synth_head->nextcard);
        inp_remove_excess_ws(synth_head->nextcard);
        sln = inp_split_multi_param_lines(synth_head->nextcard, sln);
        inp_fix_macro_param_func_paren_io(synth_head->nextcard);
        for (int ii = 0; ii < 5; ii++)
            inp_fix_agauss_in_param(synth_head->nextcard, statfcn[ii]);
        inp_fix_temper_in_param(synth_head->nextcard);
        inp_expand_macros_in_deck(NULL, synth_head->nextcard);
        inp_fix_param_values(synth_head->nextcard);
        inp_reorder_params(tmp_swp, synth_head);
        delete_names(tmp_swp);
    }
    /* Count cards for dynmaxline (inp_split_multi_param_lines adds cards) */
    {
        int ncards_synth = 0;
        for (struct card *c = synth_head; c; c = c->nextcard)
            ncards_synth++;
        dynmaxline = ncards_synth + 64;
    }
    unsigned long long rng_before_eval = ng_rng_draw_gen;
    struct card *eval_top = inp_subcktexpand(synth_head->nextcard);
    synth_head->nextcard = eval_top;
    if (ng_rng_draw_gen != rng_before_eval) {
        nglib_free_cards(top_head);
        nglib_free_cards(synth_head);
        nglib_free_cards(sub_head);
        for (int i = 0; i < nzeros; i++) tfree(zeros[i]);
        FREE(zeros);
        nglib_iset_free(&dyn_params);
        nglib_iset_free(&ext_sub_refs);
        return 1;
    }

    /* 3. Optimize every .subckt ... .ends block (zero-switch fold + dead local .param elimination) */
    int folded_exprs = 0, dead_params = 0, n_subckts = 0, n_models = 0;
    {
        struct card *c = sub_head;
        while (c) {
            if (ciprefix(".subckt", c->line)) {
                struct card *blk_head = c;
                int d = 1;
                struct card *blk_tail = c;
                while (blk_tail->nextcard && d > 0) {
                    blk_tail = blk_tail->nextcard;
                    if (ciprefix(".subckt", blk_tail->line)) d++;
                    else if (ciprefix(".ends", blk_tail->line)) d--;
                }
                nglib_optimize_subckt_block(blk_head, blk_tail, zeros, nzeros,
                                            &dyn_params, &ext_sub_refs,
                                            &folded_exprs, &dead_params);
                n_subckts++;
                c = blk_tail->nextcard;
            } else {
                c = c->nextcard;
            }
        }
    }
    nglib_iset_free(&dyn_params);
    nglib_iset_free(&outer_x_locals);
    nglib_iset_free(&ext_sub_refs);

    /* 4. Assemble final compact card list:
     *    - live top-level .param cards (cross-card liveness resolved globally)
     *    - top-level .func/.global/.options cards from top_head
     *    - fully evaluated .model cards from eval_top (zero expressions left!)
     *    - optimized .subckt ... .ends blocks from sub_head
     */
    struct card *out_head = NULL, *out_tail = NULL;
    uint32_t num_cards = 0;
    uint64_t total_str_bytes = 0;

    {
        NglibParamAssign *pa = NULL;
        int npa = 0, cpa = 0;
        for (struct card *c = top_head; c; c = c->nextcard) {
            if (c->line && c->line[0] != '*' && ciprefix(".param", c->line))
                nglib_parse_param_line(c->line, &pa, &npa, &cpa);
        }
        for (int i = 0; i < npa; i++) {
            if (nglib_is_literal_zero(pa[i].rhs)) {
                pa[i].live = 1;
                continue;
            }
            for (struct card *sc = sub_head; sc; sc = sc->nextcard) {
                if (sc->line && sc->line[0] != '*' && nglib_contains_ident(sc->line, pa[i].name)) {
                    pa[i].live = 1;
                    break;
                }
            }
        }
        int changed = 1;
        while (changed) {
            changed = 0;
            for (int j = 0; j < npa; j++) {
                if (!pa[j].live) continue;
                for (int i = 0; i < npa; i++) {
                    if (!pa[i].live && nglib_contains_ident(pa[j].rhs, pa[i].name)) {
                        pa[i].live = 1;
                        changed = 1;
                    }
                }
            }
        }
        for (int i = 0; i < npa; i++) {
            if (pa[i].live) {
                char *buf = tprintf(".param %s=%s", pa[i].name, pa[i].rhs);
                nglib_append_card(&out_head, &out_tail, buf, (int)num_cards + 1);
                total_str_bytes += strlen(buf) + 1;
                num_cards++;
                tfree(buf);
            }
            tfree(pa[i].name);
            tfree(pa[i].rhs);
        }
        FREE(pa);
    }

    for (struct card *c = top_head; c; c = c->nextcard) {
        if (!c->line || c->line[0] == '*') continue;
        if (ciprefix(".model", c->line) || ciprefix(".param", c->line)) continue;
        nglib_append_card(&out_head, &out_tail, c->line, (int)num_cards + 1);
        total_str_bytes += strlen(c->line) + 1;
        num_cards++;
    }

    for (struct card *c = eval_top; c; c = c->nextcard) {
        if (!c->line) continue;
        char *s = skip_ws(c->line);
        if (!*s || *s == '*') continue;
        if (ciprefix(".model", s)) {
            nglib_append_card(&out_head, &out_tail, s, (int)num_cards + 1);
            total_str_bytes += strlen(s) + 1;
            num_cards++;
            n_models++;
        }
    }

    for (struct card *c = sub_head; c; c = c->nextcard) {
        if (!c->line) continue;
        char *s = skip_ws(c->line);
        if (!*s || *s == '*') continue;
        nglib_append_card(&out_head, &out_tail, s, (int)num_cards + 1);
        total_str_bytes += strlen(s) + 1;
        num_cards++;
    }

    /* 5. Write binary NGLIB v2 blob atomically */
    char *tmp_path = tprintf("%s.tmp.%d", out_file, (int)getpid());
    FILE *fo = fopen(tmp_path, "wb");
    if (!fo) {
        fprintf(cp_err, "Error: precompile cannot create '%s'\n", tmp_path);
        tfree(tmp_path);
        nglib_free_cards(top_head);
        nglib_free_cards(synth_head);
        nglib_free_cards(sub_head);
        nglib_free_cards(out_head);
        for (int i = 0; i < nzeros; i++) tfree(zeros[i]);
        FREE(zeros);
        return 1;
    }

    NglibHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, NGLIB_MAGIC, NGLIB_MAGIC_LEN);
    hdr.version = NGLIB_VERSION;
    hdr.compat_mask = nglib_current_compat_mask();
    hdr.build_sig = nglib_build_algo_sig();
    hdr.num_cards = num_cards;
    hdr.total_str_bytes = total_str_bytes;

    uint32_t *lens = TMALLOC(uint32_t, num_cards > 0 ? num_cards : 1);
    uint32_t idx = 0;
    for (struct card *c = out_head; c; c = c->nextcard)
        lens[idx++] = (uint32_t)strlen(c->line);

    int write_ok = 1;
    if (fwrite(&hdr, sizeof(hdr), 1, fo) != 1) write_ok = 0;
    if (write_ok && num_cards > 0 && fwrite(lens, sizeof(uint32_t), num_cards, fo) != num_cards)
        write_ok = 0;
    for (struct card *c = out_head; write_ok && c; c = c->nextcard) {
        size_t sl = strlen(c->line) + 1;
        if (fwrite(c->line, 1, sl, fo) != sl)
            write_ok = 0;
    }
    if (fclose(fo) != 0) write_ok = 0;
    FREE(lens);

    if (!write_ok || rename(tmp_path, out_file) != 0) {
        fprintf(cp_err, "Error: precompile failed writing '%s'\n", out_file);
        remove(tmp_path);
        tfree(tmp_path);
        nglib_free_cards(top_head);
        nglib_free_cards(synth_head);
        nglib_free_cards(sub_head);
        nglib_free_cards(out_head);
        for (int i = 0; i < nzeros; i++) tfree(zeros[i]);
        FREE(zeros);
        return 1;
    }
    tfree(tmp_path);

    double dt_ms = nglib_now_ms() - t0;
    if (!silent) {
        fprintf(stdout,
                "Precompiled library '%s' -> '%s': %u cards (%d models, %d subckts), "
                "folded %d zero-switch exprs, eliminated %d dead local params, %.1f KiB in %.1f ms\n",
                in_file, out_file, num_cards, n_models, n_subckts,
                folded_exprs, dead_params,
                (double)(sizeof(hdr) + (size_t)num_cards * 4 + total_str_bytes) / 1024.0,
                dt_ms);
    }

    nglib_free_cards(top_head);
    nglib_free_cards(synth_head);
    nglib_free_cards(sub_head);
    nglib_free_cards(out_head);
    for (int i = 0; i < nzeros; i++) tfree(zeros[i]);
    FREE(zeros);
    return 0;
#endif /* NGSPICE_OPT_NGLIB_CACHE */
}

int
nglib_precompile(const char *in_file, const char *out_file)
{
    return nglib_precompile_ex(in_file, out_file, 0, 0);
}

#if NGSPICE_OPT_GENERAL
/*
 * Stat-validated in-memory deck index & filtered splicer shared by both
 * .uselib (.nglib blobs) and persistent .lib section caches.
 */
typedef struct {
    char     *name;       /* lowercased subckt name */
    uint32_t  hash;
    uint32_t  start;      /* inclusive .subckt card index */
    uint32_t  end;        /* inclusive .ends card index */
    int       next_same;  /* next subckt with same name, or -1 */
} NgSubcktSpan;

typedef struct {
    char     *name;       /* lowercased full model name */
    uint32_t  name_hash;
    char     *base;       /* lowercased prefix before last '.', or NULL */
    uint32_t  base_hash;
    uint32_t  card_idx;
    uint8_t   has_expr;
    uint8_t   is_flat_mos_bin;
} NgModelSpan;

typedef struct {
    uint32_t  card_idx;
    int8_t    is_single_param; /* 1 if clean single .param name=rhs, 0 otherwise */
    int8_t    rhs_has_ident;
    uint32_t  param_hash;
    uint32_t  rhs_off;         /* offset into idx->payload of rhs */
    char      param_name[80];
} NgTopCard;

typedef struct NgDeckIndex {
    uint32_t      num_cards;
    char         *payload;        /* contiguous NUL-terminated strings */
    uint64_t      total_str_bytes;
    uint32_t     *lens;
    uint64_t     *offsets;
    int          *linenum_orig;
    int           index_valid;    /* 1 if clean top-level .subckt/.ends, no .if/.control/.macro */
    int           has_ako;        /* 1 if any top-level .model references ako: */
    int           any_model_expr; /* 1 if any top-level .model still has '{' or '\'' */
    uint8_t      *card_kind;      /* 0=top, 1=subckt, 2=top-.model, 3=comment */
    int          *card_aux_id;    /* top_id for kind 0, subckt_id for .subckt start, model_id for .model */
    NgSubcktSpan *subckts;
    int           num_subckts;
    int          *sub_buckets;    /* power-of-2 hash table -> subckt index or -1 */
    int           sub_hash_mask;
    NgModelSpan  *models;
    int           num_models;
    NgTopCard    *top_cards;
    int           num_top_cards;
    uint32_t     *head_cards;     /* ordered indices of kind 0, kind 2, and top-level .subckt start */
    int           num_head_cards;
} NgDeckIndex;

static inline uint32_t
ng_fnv1a_lower(const char *s, size_t len)
{
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if ((unsigned)(c - 'A') < 26u) c |= 0x20u;
        h ^= (uint32_t)c;
        h *= 16777619u;
    }
    return h;
}

static inline int
ng_is_tok_delim(unsigned char c)
{
    return c <= ' ' || c == '=' || c == '(' || c == ')' || c == ',' ||
           c == '\'' || c == '"' || c == '{' || c == '}';
}

static int
ng_line_has_ako(const char *s)
{
    for (; *s; s++) {
        if ((s[0] == 'a' || s[0] == 'A') &&
            (s[1] == 'k' || s[1] == 'K') &&
            (s[2] == 'o' || s[2] == 'O') &&
            s[3] == ':')
            return 1;
    }
    return 0;
}

static void
ng_deck_index_free(NgDeckIndex *idx)
{
    if (!idx) return;
    FREE(idx->payload);
    FREE(idx->lens);
    FREE(idx->offsets);
    FREE(idx->linenum_orig);
    FREE(idx->card_kind);
    FREE(idx->card_aux_id);
    if (idx->subckts) {
        for (int i = 0; i < idx->num_subckts; i++)
            tfree(idx->subckts[i].name);
        FREE(idx->subckts);
    }
    FREE(idx->sub_buckets);
    if (idx->models) {
        for (int i = 0; i < idx->num_models; i++) {
            tfree(idx->models[i].name);
            tfree(idx->models[i].base);
        }
        FREE(idx->models);
    }
    FREE(idx->top_cards);
    FREE(idx->head_cards);
    memset(idx, 0, sizeof(*idx));
}

static int ng_parse_single_param_card(const char *s, char *name_out, size_t name_cap,
                                      uint32_t *hash_out, const char **rhs_out);
static int ng_rhs_has_ident(const char *p);

static void
ng_deck_index_build(NgDeckIndex *idx)
{
    uint32_t n = idx->num_cards;
    idx->index_valid = 1;
    idx->has_ako = 0;
    idx->any_model_expr = 0;
    idx->num_subckts = 0;
    idx->num_models = 0;
    idx->num_top_cards = 0;
    idx->num_head_cards = 0;
    if (n == 0)
        return;

    idx->card_kind = TMALLOC(uint8_t, n);
    idx->card_aux_id = TMALLOC(int, n);
    for (uint32_t i = 0; i < n; i++) {
        idx->card_kind[i] = 0;
        idx->card_aux_id[i] = -1;
    }

    int sub_cap = 64, mod_cap = 64, top_cap = 64, head_cap = 128;
    idx->subckts = TMALLOC(NgSubcktSpan, sub_cap);
    idx->models = TMALLOC(NgModelSpan, mod_cap);
    idx->top_cards = TMALLOC(NgTopCard, top_cap);
    idx->head_cards = TMALLOC(uint32_t, head_cap);

    int sub_depth = 0;
    int cur_sub = -1;

    for (uint32_t i = 0; i < n; i++) {
        const char *s = idx->payload + idx->offsets[i];
        while (*s == ' ' || *s == '\t') s++;
        if (*s == '\0' || *s == '*') {
            idx->card_kind[i] = (sub_depth > 0) ? 1 : 3;
            continue;
        }
        if (*s == '.') {
            if ((ciprefix(".if", s) && (s[3] <= ' ' || s[3] == '(')) ||
                (ciprefix(".elseif", s) && (s[7] <= ' ' || s[7] == '(')) ||
                (ciprefix(".else", s) && s[5] <= ' ') ||
                (ciprefix(".endif", s) && s[6] <= ' ') ||
                (ciprefix(".control", s) && s[8] <= ' ') ||
                (ciprefix(".endc", s) && s[5] <= ' ') ||
                (ciprefix(".macro", s) && s[6] <= ' ') ||
                (ciprefix(".eom", s) && s[4] <= ' '))
            {
                idx->index_valid = 0;
                break;
            }
            if (ciprefix(".subckt", s) && (s[7] == ' ' || s[7] == '\t')) {
                if (sub_depth == 0) {
                    const char *p = s + 7;
                    while (*p == ' ' || *p == '\t') p++;
                    const char *pe = p;
                    while (*pe && !ng_is_tok_delim((unsigned char)*pe)) pe++;
                    if (pe == p) {
                        idx->index_valid = 0;
                        break;
                    }
                    if (idx->num_subckts >= sub_cap) {
                        sub_cap *= 2;
                        idx->subckts = TREALLOC(NgSubcktSpan, idx->subckts, sub_cap);
                    }
                    size_t nl = (size_t)(pe - p);
                    char *nm = TMALLOC(char, nl + 1);
                    for (size_t k = 0; k < nl; k++) nm[k] = tolower_c(p[k]);
                    nm[nl] = '\0';
                    cur_sub = idx->num_subckts++;
                    idx->subckts[cur_sub].name = nm;
                    idx->subckts[cur_sub].hash = ng_fnv1a_lower(nm, nl);
                    idx->subckts[cur_sub].start = i;
                    idx->subckts[cur_sub].end = i;
                    idx->subckts[cur_sub].next_same = -1;
                    idx->card_aux_id[i] = cur_sub;
                    if (idx->num_head_cards >= head_cap) {
                        head_cap *= 2;
                        idx->head_cards = TREALLOC(uint32_t, idx->head_cards, head_cap);
                    }
                    idx->head_cards[idx->num_head_cards++] = i;
                }
                sub_depth++;
                idx->card_kind[i] = 1;
                continue;
            }
            if (ciprefix(".ends", s) && (s[5] == '\0' || s[5] <= ' ')) {
                if (sub_depth <= 0) {
                    idx->index_valid = 0;
                    break;
                }
                idx->card_kind[i] = 1;
                sub_depth--;
                if (sub_depth == 0) {
                    idx->subckts[cur_sub].end = i;
                    cur_sub = -1;
                }
                continue;
            }
            if (sub_depth == 0 && ciprefix(".model", s) && (s[6] == ' ' || s[6] == '\t')) {
                if (ng_line_has_ako(s + 6))
                    idx->has_ako = 1;
                const char *p = s + 6;
                while (*p == ' ' || *p == '\t') p++;
                const char *pe = p;
                while (*pe && !ng_is_tok_delim((unsigned char)*pe)) pe++;
                if (pe > p) {
                    if (idx->num_models >= mod_cap) {
                        mod_cap *= 2;
                        idx->models = TREALLOC(NgModelSpan, idx->models, mod_cap);
                    }
                    size_t nl = (size_t)(pe - p);
                    char *nm = TMALLOC(char, nl + 1);
                    for (size_t k = 0; k < nl; k++) nm[k] = tolower_c(p[k]);
                    nm[nl] = '\0';
                    char *dot = strrchr(nm, '.');
                    char *base = NULL;
                    uint32_t bh = 0;
                    if (dot && dot > nm) {
                        size_t bl = (size_t)(dot - nm);
                        base = TMALLOC(char, bl + 1);
                        memcpy(base, nm, bl);
                        base[bl] = '\0';
                        bh = ng_fnv1a_lower(base, bl);
                    }
                    int mid = idx->num_models++;
                    uint8_t hexpr = (strchr(s, '{') != NULL || strchr(s, '\'') != NULL) ? 1 : 0;
                    if (hexpr)
                        idx->any_model_expr = 1;
                    uint8_t flat_mos_bin = 0;
                    if (!hexpr && dot && dot > nm && dot[1] != '\0' && idx->lens[i] > 256) {
                        int all_dig = 1;
                        for (const char *q = dot + 1; *q; q++) {
                            if (!isdigit_c(*q)) { all_dig = 0; break; }
                        }
                        if (all_dig) {
                            const char *ts = pe;
                            while (*ts == ' ' || *ts == '\t') ts++;
                            bool is_mos = (ciprefix("nmos", ts) || ciprefix("pmos", ts)) &&
                                          (ts[4] <= ' ' || ts[4] == '(');
                            if (is_mos && !ng_line_has_ako(s + 6) &&
                                strstr(s, "temper") == NULL && strstr(s, "gauss") == NULL &&
                                strstr(s, "unif") == NULL && strstr(s, "limit") == NULL &&
                                (strstr(s, "level = 54") != NULL || strstr(s, "level=54") != NULL ||
                                 strstr(s, "level = 14") != NULL || strstr(s, "level=14") != NULL))
                            {
                                inp_casefix(idx->payload + idx->offsets[i]);
                                flat_mos_bin = 1;
                            }
                        }
                    }
                    idx->models[mid].name = nm;
                    idx->models[mid].name_hash = ng_fnv1a_lower(nm, nl);
                    idx->models[mid].base = base;
                    idx->models[mid].base_hash = bh;
                    idx->models[mid].card_idx = i;
                    idx->models[mid].has_expr = hexpr;
                    idx->models[mid].is_flat_mos_bin = flat_mos_bin;
                    idx->card_kind[i] = 2;
                    idx->card_aux_id[i] = mid;
                    if (idx->num_head_cards >= head_cap) {
                        head_cap *= 2;
                        idx->head_cards = TREALLOC(uint32_t, idx->head_cards, head_cap);
                    }
                    idx->head_cards[idx->num_head_cards++] = i;
                    continue;
                }
            }
        }
        if (sub_depth > 0) {
            idx->card_kind[i] = 1;
        } else {
            idx->card_kind[i] = 0;
            if (idx->num_top_cards >= top_cap) {
                top_cap *= 2;
                idx->top_cards = TREALLOC(NgTopCard, idx->top_cards, top_cap);
            }
            int ti = idx->num_top_cards++;
            NgTopCard *tc = &idx->top_cards[ti];
            tc->card_idx = i;
            tc->is_single_param = 0;
            tc->rhs_has_ident = 0;
            tc->param_hash = 0;
            tc->rhs_off = 0;
            tc->param_name[0] = '\0';
            if (*s == '.') {
                uint32_t ph = 0;
                const char *prhs = NULL;
                if (ng_parse_single_param_card(s, tc->param_name, sizeof(tc->param_name), &ph, &prhs) == 1) {
                    tc->is_single_param = 1;
                    tc->param_hash = ph;
                    tc->rhs_off = (uint32_t)(prhs - idx->payload);
                    tc->rhs_has_ident = (int8_t)ng_rhs_has_ident(prhs);
                }
            }
            idx->card_aux_id[i] = ti;
            if (idx->num_head_cards >= head_cap) {
                head_cap *= 2;
                idx->head_cards = TREALLOC(uint32_t, idx->head_cards, head_cap);
            }
            idx->head_cards[idx->num_head_cards++] = i;
        }
    }

    if (sub_depth != 0)
        idx->index_valid = 0;

    if (idx->index_valid && idx->num_subckts > 0) {
        int hcap = 64;
        while (hcap < idx->num_subckts * 2) hcap *= 2;
        idx->sub_hash_mask = hcap - 1;
        idx->sub_buckets = TMALLOC(int, hcap);
        for (int b = 0; b < hcap; b++) idx->sub_buckets[b] = -1;
        for (int si = 0; si < idx->num_subckts; si++) {
            uint32_t h = idx->subckts[si].hash;
            int slot = (int)(h & (uint32_t)idx->sub_hash_mask);
            while (idx->sub_buckets[slot] != -1) {
                int existing = idx->sub_buckets[slot];
                if (idx->subckts[existing].hash == h &&
                    strcmp(idx->subckts[existing].name, idx->subckts[si].name) == 0)
                {
                    idx->subckts[si].next_same = idx->subckts[existing].next_same;
                    idx->subckts[existing].next_same = si;
                    goto inserted;
                }
                slot = (slot + 1) & idx->sub_hash_mask;
            }
            idx->sub_buckets[slot] = si;
        inserted:
            ;
        }
    }
}

static inline int
ng_deck_index_find_subckt(const NgDeckIndex *idx, const char *name_lower, uint32_t h)
{
    if (!idx->sub_buckets) return -1;
    int slot = (int)(h & (uint32_t)idx->sub_hash_mask);
    while (idx->sub_buckets[slot] != -1) {
        int si = idx->sub_buckets[slot];
        if (idx->subckts[si].hash == h && strcmp(idx->subckts[si].name, name_lower) == 0)
            return si;
        slot = (slot + 1) & idx->sub_hash_mask;
    }
    return -1;
}

typedef struct {
    uint32_t  *key_offs;   /* offset + 1 into arena; 0 = empty */
    uint32_t  *hashes;
    int        cap;
    int        count;
    char      *arena;
    size_t     arena_used;
    size_t     arena_cap;
} NgTokSet;

static void
ng_tokset_init(NgTokSet *ts)
{
    ts->cap = 512;
    ts->count = 0;
    ts->key_offs = TMALLOC(uint32_t, ts->cap);
    memset(ts->key_offs, 0, (size_t)ts->cap * sizeof(uint32_t));
    ts->hashes = TMALLOC(uint32_t, ts->cap);
    ts->arena_cap = 16384;
    ts->arena_used = 0;
    ts->arena = TMALLOC(char, ts->arena_cap);
}

static void
ng_tokset_free(NgTokSet *ts)
{
    FREE(ts->key_offs);
    FREE(ts->hashes);
    FREE(ts->arena);
}

static inline void
ng_tokset_reset(NgTokSet *ts)
{
    if (!ts->key_offs) {
        ng_tokset_init(ts);
        return;
    }
    memset(ts->key_offs, 0, (size_t)ts->cap * sizeof(uint32_t));
    ts->count = 0;
    ts->arena_used = 0;
}

static inline int
ng_tokset_has(const NgTokSet *ts, const char *tok, uint32_t h)
{
    int mask = ts->cap - 1;
    int slot = (int)(h & (uint32_t)mask);
    while (ts->key_offs[slot] != 0) {
        if (ts->hashes[slot] == h &&
            strcmp(ts->arena + (ts->key_offs[slot] - 1), tok) == 0)
            return 1;
        slot = (slot + 1) & mask;
    }
    return 0;
}

static int
ng_tokset_add(NgTokSet *ts, const char *tok, size_t len, uint32_t h)
{
    if (ts->count * 2 >= ts->cap) {
        int new_cap = ts->cap * 2;
        int new_mask = new_cap - 1;
        uint32_t *noffs = TMALLOC(uint32_t, new_cap);
        memset(noffs, 0, (size_t)new_cap * sizeof(uint32_t));
        uint32_t *nhashes = TMALLOC(uint32_t, new_cap);
        for (int i = 0; i < ts->cap; i++) {
            if (ts->key_offs[i] != 0) {
                int sl = (int)(ts->hashes[i] & (uint32_t)new_mask);
                while (noffs[sl] != 0) sl = (sl + 1) & new_mask;
                noffs[sl] = ts->key_offs[i];
                nhashes[sl] = ts->hashes[i];
            }
        }
        FREE(ts->key_offs);
        FREE(ts->hashes);
        ts->key_offs = noffs;
        ts->hashes = nhashes;
        ts->cap = new_cap;
    }
    int mask = ts->cap - 1;
    int slot = (int)(h & (uint32_t)mask);
    while (ts->key_offs[slot] != 0) {
        if (ts->hashes[slot] == h &&
            strcmp(ts->arena + (ts->key_offs[slot] - 1), tok) == 0)
            return 0;
        slot = (slot + 1) & mask;
    }
    if (ts->arena_used + len + 1 > ts->arena_cap) {
        size_t new_acap = ts->arena_cap * 2;
        while (new_acap < ts->arena_used + len + 1) new_acap *= 2;
        ts->arena = TREALLOC(char, ts->arena, new_acap);
        ts->arena_cap = new_acap;
    }
    uint32_t off = (uint32_t)ts->arena_used;
    memcpy(ts->arena + off, tok, len + 1);
    ts->arena_used += len + 1;
    ts->key_offs[slot] = off + 1;
    ts->hashes[slot] = h;
    ts->count++;
    return 1;
}

typedef struct {
    int k;
    int si;
} NgBfsItem;

static void
ng_scan_line_tokens_bfs(const char *line, NgTokSet *ts,
                        int n_anchors, const NgDeckIndex * const *indices,
                        uint8_t **used,
                        NgBfsItem **q, int *q_tail, int *q_cap)
{
    const char *p = line;
    while (*p == ' ' || *p == '\t') p++;
    if (*p == '\0' || *p == '*')
        return;

    char buf[128];
    while (*p) {
        while (*p && ng_is_tok_delim((unsigned char)*p)) p++;
        if (!*p) break;
        const char *start = p;
        while (*p && !ng_is_tok_delim((unsigned char)*p)) p++;
        size_t len = (size_t)(p - start);
        if (len == 0 || len >= sizeof(buf))
            continue;
        /* Skip pure numeric literals quickly */
        if (isdigit_c(start[0]))
            continue;
        for (size_t i = 0; i < len; i++)
            buf[i] = tolower_c(start[i]);
        buf[len] = '\0';
        uint32_t h = ng_fnv1a_lower(buf, len);
        if (ng_tokset_add(ts, buf, len, h)) {
            for (int k = 0; k < n_anchors; k++) {
                int si = ng_deck_index_find_subckt(indices[k], buf, h);
                while (si >= 0) {
                    if (!used[k][si]) {
                        used[k][si] = 1;
                        if (*q_tail >= *q_cap) {
                            *q_cap = (*q_cap == 0) ? 64 : (*q_cap * 2);
                            *q = TREALLOC(NgBfsItem, *q, *q_cap);
                        }
                        (*q)[(*q_tail)++] = (NgBfsItem){ k, si };
                    }
                    si = indices[k]->subckts[si].next_same;
                }
            }
        }
    }
}

static inline int
ng_is_ident_ch(unsigned char c)
{
    return ((unsigned)((c | 0x20u) - 'a') < 26u) || ((unsigned)(c - '0') < 10u) ||
           c == '_' || c == '$';
}

static void
ng_scan_ident_tokens(const char *line, NgTokSet *id_ts)
{
    const char *p = line;
    while (*p == ' ' || *p == '\t') p++;
    if (*p == '\0' || *p == '*')
        return;
    char buf[128];
    while (*p) {
        while (*p && !ng_is_ident_ch((unsigned char)*p)) p++;
        if (!*p) break;
        const char *start = p;
        while (*p && ng_is_ident_ch((unsigned char)*p)) p++;
        size_t len = (size_t)(p - start);
        if (len == 0 || len >= sizeof(buf) || isdigit_c(start[0]))
            continue;
        for (size_t i = 0; i < len; i++)
            buf[i] = tolower_c(start[i]);
        buf[len] = '\0';
        uint32_t h = ng_fnv1a_lower(buf, len);
        (void)ng_tokset_add(id_ts, buf, len, h);
    }
}

static int
ng_parse_single_param_card(const char *s, char *name_out, size_t name_cap,
                           uint32_t *hash_out, const char **rhs_out)
{
    while (*s == ' ' || *s == '\t') s++;
    if (!ciprefix(".param", s) || (s[6] != ' ' && s[6] != '\t'))
        return 0;
    const char *p = s + 6;
    while (*p == ' ' || *p == '\t') p++;
    const char *ns = p;
    while (*p && ng_is_ident_ch((unsigned char)*p)) p++;
    size_t nlen = (size_t)(p - ns);
    if (nlen == 0 || nlen >= name_cap || isdigit_c(ns[0]))
        return -1;
    while (*p == ' ' || *p == '\t') p++;
    if (*p != '=')
        return -1;
    p++;
    while (*p == ' ' || *p == '\t') p++;
    if (strchr(p, '=') != NULL)
        return -1; /* multi-param or comparison: keep conservatively */
    for (size_t i = 0; i < nlen; i++)
        name_out[i] = tolower_c(ns[i]);
    name_out[nlen] = '\0';
    *hash_out = ng_fnv1a_lower(name_out, nlen);
    *rhs_out = p;
    return 1;
}

static int
ng_rhs_has_ident(const char *p)
{
    for (; *p; p++) {
        unsigned char c = (unsigned char)*p;
        if (c == '_' || c == '$')
            return 1;
        unsigned char lc = c | 0x20u;
        if ((unsigned)(lc - 'a') < 26u) {
            if (lc == 'e' && p[1] != '\0' &&
                (isdigit_c(p[1]) || ((p[1] == '+' || p[1] == '-') && isdigit_c(p[2]))))
                continue;
            return 1;
        }
    }
    return 0;
}

static inline struct card *
ng_materialize_one_card(const NgDeckIndex *idx, uint32_t i,
                        char *src_tag, int *lnum)
{
    uint32_t sl = idx->lens[i];
    struct card *c = TMALLOC(struct card, 1);
    c->linenum = (*lnum)++;
    c->linenum_orig = idx->linenum_orig ? idx->linenum_orig[i] : ((int)i + 1);
    c->linesource = src_tag;
    c->line = TMALLOC(char, (size_t)sl + 1);
    memcpy(c->line, idx->payload + idx->offsets[i], (size_t)sl + 1);
    c->error = NULL;
    c->nextcard = NULL;
    c->actualLine = NULL;
    c->compmod = 0;
    return c;
}

static void
ng_deck_index_splice_multi(struct card *deck_root,
                           int n_anchors,
                           struct card **anchors,
                           const NgDeckIndex * const *indices,
                           char **src_tags,
                           int *line_num_io,
                           int allow_filter)
{
    if (n_anchors <= 0)
        return;

    int can_filter = (allow_filter && !nglib_precompiling && deck_root != NULL);
    for (int k = 0; k < n_anchors && can_filter; k++) {
        if (!indices[k] || !indices[k]->index_valid)
            can_filter = 0;
    }
    if (can_filter) {
        for (struct card *c = deck_root; c; c = c->nextcard) {
            const char *s = c->line;
            while (*s == ' ' || *s == '\t') s++;
            if (ciprefix(".if", s) && (s[3] <= ' ' || s[3] == '(')) {
                can_filter = 0;
                break;
            }
        }
    }

    static NgTokSet s_shared_ts, s_shared_id_ts;
    static int s_ts_in_use = 0;
    NgTokSet local_ts, local_id_ts;
    NgTokSet *tsp = NULL, *id_tsp = NULL;
    int own_local_ts = 0;
    uint8_t **used = NULL;
    uint8_t **keep_top = NULL;
    NgBfsItem *q = NULL;
    int q_head = 0, q_tail = 0, q_cap = 0;

    if (can_filter) {
        if (!s_ts_in_use) {
            s_ts_in_use = 1;
            ng_tokset_reset(&s_shared_ts);
            ng_tokset_reset(&s_shared_id_ts);
            tsp = &s_shared_ts;
            id_tsp = &s_shared_id_ts;
        } else {
            own_local_ts = 1;
            ng_tokset_init(&local_ts);
            ng_tokset_init(&local_id_ts);
            tsp = &local_ts;
            id_tsp = &local_id_ts;
        }
        used = TMALLOC(uint8_t *, n_anchors);
        keep_top = TMALLOC(uint8_t *, n_anchors);
        for (int k = 0; k < n_anchors; k++) {
            int ns = indices[k]->num_subckts;
            used[k] = TMALLOC(uint8_t, ns > 0 ? ns : 1);
            memset(used[k], 0, (size_t)(ns > 0 ? ns : 1));
            int ntc = indices[k]->num_top_cards;
            keep_top[k] = TMALLOC(uint8_t, ntc > 0 ? ntc : 1);
            memset(keep_top[k], 0, (size_t)(ntc > 0 ? ntc : 1));
        }

        /* Seed from all non-comment lines in the user deck */
        for (struct card *c = deck_root; c; c = c->nextcard) {
            ng_scan_line_tokens_bfs(c->line, tsp, n_anchors, indices, used,
                                    &q, &q_tail, &q_cap);
            ng_scan_ident_tokens(c->line, id_tsp);
        }

        /* Also seed from any top-level non-param lines inside libraries (O(num_top_cards)) */
        for (int k = 0; k < n_anchors; k++) {
            const NgDeckIndex *idx = indices[k];
            for (int ti = 0; ti < idx->num_top_cards; ti++) {
                const NgTopCard *tc = &idx->top_cards[ti];
                if (!tc->is_single_param) {
                    const char *s = idx->payload + idx->offsets[tc->card_idx];
                    while (*s == ' ' || *s == '\t') s++;
                    if (*s != '.') {
                        ng_scan_line_tokens_bfs(s, tsp, n_anchors, indices, used,
                                                &q, &q_tail, &q_cap);
                    }
                    ng_scan_ident_tokens(s, id_tsp);
                    keep_top[k][ti] = 1;
                }
            }
        }

        /* Transitive BFS over reachable subckts across all library anchors */
        while (q_head < q_tail) {
            NgBfsItem it = q[q_head++];
            const NgDeckIndex *idx = indices[it.k];
            const NgSubcktSpan *sub = &idx->subckts[it.si];
            for (uint32_t j = sub->start; j <= sub->end; j++) {
                const char *sl = idx->payload + idx->offsets[j];
                if (j > sub->start && j < sub->end) {
                    ng_scan_line_tokens_bfs(sl, tsp,
                                            n_anchors, indices, used,
                                            &q, &q_tail, &q_cap);
                }
                ng_scan_ident_tokens(sl, id_tsp);
            }
        }

        /* Also scan any reachable .model line that still has expressions (O(num_models), 0 on .nglib) */
        for (int k = 0; k < n_anchors; k++) {
            const NgDeckIndex *idx = indices[k];
            if (!idx->any_model_expr)
                continue;
            for (int mid = 0; mid < idx->num_models; mid++) {
                const NgModelSpan *m = &idx->models[mid];
                if (!m->has_expr)
                    continue;
                if (idx->has_ako ||
                    ng_tokset_has(tsp, m->name, m->name_hash) ||
                    (m->base && ng_tokset_has(tsp, m->base, m->base_hash)))
                {
                    const char *ml = idx->payload + idx->offsets[m->card_idx];
                    ng_scan_ident_tokens(ml, id_tsp);
                }
            }
        }

        /* Backward fixed-point liveness over top-level single .param cards (O(num_top_cards)) */
        int p_changed = 1;
        while (p_changed) {
            p_changed = 0;
            for (int k = 0; k < n_anchors; k++) {
                const NgDeckIndex *idx = indices[k];
                for (int ti = 0; ti < idx->num_top_cards; ti++) {
                    if (keep_top[k][ti])
                        continue;
                    const NgTopCard *tc = &idx->top_cards[ti];
                    if (tc->is_single_param) {
                        if (ng_tokset_has(id_tsp, tc->param_name, tc->param_hash)) {
                            keep_top[k][ti] = 1;
                            if (tc->rhs_has_ident) {
                                ng_scan_ident_tokens(idx->payload + tc->rhs_off, id_tsp);
                                p_changed = 1;
                            }
                        }
                    } else {
                        keep_top[k][ti] = 1;
                    }
                }
            }
        }
    }

    int lnum = line_num_io ? *line_num_io : 1;
    for (int k = 0; k < n_anchors; k++) {
        const NgDeckIndex *idx = indices[k];
        if (!idx || idx->num_cards == 0 || !anchors[k])
            continue;
        struct card *head = NULL, *tail = NULL;
        if (!can_filter) {
            for (uint32_t i = 0; i < idx->num_cards; i++) {
                struct card *nc = ng_materialize_one_card(idx, i, src_tags[k], &lnum);
                if (tail) tail->nextcard = nc; else head = nc;
                tail = nc;
            }
        } else {
            for (int hi = 0; hi < idx->num_head_cards; hi++) {
                uint32_t i = idx->head_cards[hi];
                uint8_t kind = idx->card_kind[i];
                if (kind == 0) {
                    int ti = idx->card_aux_id[i];
                    if (ti < 0 || !keep_top[k][ti])
                        continue;
                    struct card *nc = ng_materialize_one_card(idx, i, src_tags[k], &lnum);
                    if (tail) tail->nextcard = nc; else head = nc;
                    tail = nc;
                } else if (kind == 2) {
                    int mid = idx->card_aux_id[i];
                    const NgModelSpan *m = &idx->models[mid];
                    if (idx->has_ako ||
                        ng_tokset_has(tsp, m->name, m->name_hash) ||
                        (m->base && ng_tokset_has(tsp, m->base, m->base_hash)))
                    {
                        struct card *nc = ng_materialize_one_card(idx, i, src_tags[k], &lnum);
                        if (m->is_flat_mos_bin)
                            nc->compmod = -77;
                        if (tail) tail->nextcard = nc; else head = nc;
                        tail = nc;
                    }
                } else if (kind == 1) {
                    int si = idx->card_aux_id[i];
                    if (si >= 0 && used[k][si]) {
                        const NgSubcktSpan *sub = &idx->subckts[si];
                        for (uint32_t j = sub->start; j <= sub->end; j++) {
                            struct card *nc = ng_materialize_one_card(idx, j, src_tags[k], &lnum);
                            if (tail) tail->nextcard = nc; else head = nc;
                            tail = nc;
                        }
                    }
                }
            }
        }
        if (head) {
            tail->nextcard = anchors[k]->nextcard;
            anchors[k]->nextcard = head;
        }
    }

    if (line_num_io)
        *line_num_io = lnum;

    if (can_filter) {
        if (own_local_ts) {
            ng_tokset_free(&local_ts);
            ng_tokset_free(&local_id_ts);
        } else {
            s_ts_in_use = 0;
        }
        for (int k = 0; k < n_anchors; k++) {
            FREE(used[k]);
            FREE(keep_top[k]);
        }
        FREE(used);
        FREE(keep_top);
        FREE(q);
    }
}

static void
ng_deck_index_build_from_cards(NgDeckIndex *idx, struct card *first, struct card *stop_excl)
{
    memset(idx, 0, sizeof(*idx));
    uint32_t n = 0;
    uint64_t total_bytes = 0;
    for (struct card *c = first; c && c != stop_excl; c = c->nextcard) {
        n++;
        total_bytes += (uint64_t)strlen(c->line) + 1;
    }
    if (n == 0)
        return;

    idx->num_cards = n;
    idx->total_str_bytes = total_bytes;
    idx->payload = TMALLOC(char, (size_t)total_bytes + 1);
    idx->lens = TMALLOC(uint32_t, n);
    idx->offsets = TMALLOC(uint64_t, n);
    idx->linenum_orig = TMALLOC(int, n);

    uint32_t i = 0;
    uint64_t off = 0;
    for (struct card *c = first; c && c != stop_excl; c = c->nextcard) {
        uint32_t sl = (uint32_t)strlen(c->line);
        idx->lens[i] = sl;
        idx->offsets[i] = off;
        idx->linenum_orig[i] = c->linenum_orig;
        memcpy(idx->payload + off, c->line, (size_t)sl + 1);
        off += (uint64_t)sl + 1;
        i++;
    }
    idx->payload[total_bytes] = '\0';
    ng_deck_index_build(idx);
}

static struct NgDeckIndex *
ng_deck_index_create_from_cards(struct card *first, struct card *stop_excl)
{
    NgDeckIndex *idx = TMALLOC(NgDeckIndex, 1);
    ng_deck_index_build_from_cards(idx, first, stop_excl);
    return idx;
}

static void
ng_deck_index_destroy(struct NgDeckIndex *idx)
{
    if (!idx) return;
    ng_deck_index_free(idx);
    tfree(idx);
}

#define NGLIB_MEM_CACHE_MAX 64

typedef struct {
    char         *path;
    dev_t         st_dev;
    ino_t         st_ino;
    off_t         st_size;
    time_t        mtime_sec;
    long          mtime_nsec;
    uint32_t      compat_mask;
    NgDeckIndex  *idx; /* Heap-allocated so memmove NEVER invalidates returned pointers */
} NglibMemSlot;

static NglibMemSlot nglib_mem_cache[NGLIB_MEM_CACHE_MAX];
static int nglib_mem_count = 0;
static NgDeckIndex **nglib_retired_indices = NULL;
static int nglib_retired_count = 0;
static int nglib_retired_cap = 0;

static void
nglib_retire_index(NgDeckIndex *idx)
{
    if (!idx) return;
    if (nglib_retired_count == nglib_retired_cap) {
        nglib_retired_cap = nglib_retired_cap ? nglib_retired_cap * 2 : 16;
        nglib_retired_indices = TREALLOC(NgDeckIndex *, nglib_retired_indices, nglib_retired_cap);
    }
    nglib_retired_indices[nglib_retired_count++] = idx;
}

static void
nglib_flush_retired_indices(void)
{
    for (int i = 0; i < nglib_retired_count; i++)
        ng_deck_index_destroy(nglib_retired_indices[i]);
    nglib_retired_count = 0;
}

static void
nglib_get_stat_mtime(const struct stat *st, time_t *sec, long *nsec)
{
#if defined(__linux__)
    *sec = st->st_mtim.tv_sec;
    *nsec = st->st_mtim.tv_nsec;
#elif defined(__APPLE__)
    *sec = st->st_mtimespec.tv_sec;
    *nsec = st->st_mtimespec.tv_nsec;
#else
    *sec = st->st_mtime;
    *nsec = 0;
#endif
}

static const NgDeckIndex *
nglib_get_cached_index(const char *blob_path)
{
    struct stat st;
    if (stat(blob_path, &st) != 0) {
        fprintf(cp_err, "Error: .uselib cannot open precompiled library '%s'\n", blob_path);
        return NULL;
    }
    time_t ms; long mn;
    nglib_get_stat_mtime(&st, &ms, &mn);
    uint32_t cur_mask = nglib_current_compat_mask();

    for (int i = 0; i < nglib_mem_count; i++) {
        NglibMemSlot *s = &nglib_mem_cache[i];
        if (s->path && strcmp(s->path, blob_path) == 0) {
            if (s->st_dev == st.st_dev && s->st_ino == st.st_ino &&
                s->st_size == st.st_size && s->mtime_sec == ms &&
                s->mtime_nsec == mn && s->compat_mask == cur_mask && s->idx)
            {
                return s->idx;
            }
            /* Stale entry: retire heap index (safe until pending splices finish) and reload */
            tfree(s->path);
            nglib_retire_index(s->idx);
            s->idx = NULL;
            memmove(&nglib_mem_cache[i], &nglib_mem_cache[i + 1],
                    (size_t)(nglib_mem_count - i - 1) * sizeof(NglibMemSlot));
            nglib_mem_count--;
            break;
        }
    }

    FILE *fi = fopen(blob_path, "rb");
    if (!fi) {
        fprintf(cp_err, "Error: .uselib cannot open precompiled library '%s'\n", blob_path);
        return NULL;
    }

    NglibHeader hdr;
    if (fread(&hdr, sizeof(hdr), 1, fi) != 1 ||
        memcmp(hdr.magic, NGLIB_MAGIC, NGLIB_MAGIC_LEN) != 0 ||
        hdr.version != NGLIB_VERSION ||
        hdr.build_sig != nglib_build_algo_sig())
    {
        fclose(fi);
        return NULL;
    }

    if (hdr.compat_mask != cur_mask) {
        fprintf(cp_err,
                "Warning: .uselib '%s' compat mask (0x%x) differs from current mode (0x%x)\n",
                blob_path, hdr.compat_mask, cur_mask);
    }

    if (hdr.num_cards == 0) {
        fclose(fi);
        return NULL;
    }

    uint32_t *lens = TMALLOC(uint32_t, hdr.num_cards);
    char *payload = TMALLOC(char, (size_t)hdr.total_str_bytes + 1);
    if (fread(lens, sizeof(uint32_t), hdr.num_cards, fi) != hdr.num_cards ||
        fread(payload, 1, (size_t)hdr.total_str_bytes, fi) != (size_t)hdr.total_str_bytes)
    {
        fprintf(cp_err, "Error: truncated precompiled library '%s'\n", blob_path);
        FREE(lens);
        FREE(payload);
        fclose(fi);
        return NULL;
    }
    fclose(fi);
    payload[hdr.total_str_bytes] = '\0';

    uint64_t *offsets = TMALLOC(uint64_t, hdr.num_cards);
    uint64_t off = 0;
    for (uint32_t i = 0; i < hdr.num_cards; i++) {
        uint32_t sl = lens[i];
        if (off + sl + 1 > hdr.total_str_bytes) {
            fprintf(cp_err, "Error: corrupt precompiled library '%s'\n", blob_path);
            FREE(offsets);
            FREE(lens);
            FREE(payload);
            return NULL;
        }
        offsets[i] = off;
        off += (uint64_t)sl + 1;
    }

    if (nglib_mem_count >= NGLIB_MEM_CACHE_MAX) {
        tfree(nglib_mem_cache[0].path);
        nglib_retire_index(nglib_mem_cache[0].idx);
        nglib_mem_cache[0].idx = NULL;
        memmove(&nglib_mem_cache[0], &nglib_mem_cache[1],
                (size_t)(NGLIB_MEM_CACHE_MAX - 1) * sizeof(NglibMemSlot));
        nglib_mem_count--;
    }

    NgDeckIndex *hidx = TMALLOC(NgDeckIndex, 1);
    memset(hidx, 0, sizeof(*hidx));
    hidx->num_cards = hdr.num_cards;
    hidx->payload = payload;
    hidx->total_str_bytes = hdr.total_str_bytes;
    hidx->lens = lens;
    hidx->offsets = offsets;
    hidx->linenum_orig = NULL;
    ng_deck_index_build(hidx);

    NglibMemSlot *slot = &nglib_mem_cache[nglib_mem_count++];
    memset(slot, 0, sizeof(*slot));
    slot->path = copy(blob_path);
    slot->st_dev = st.st_dev;
    slot->st_ino = st.st_ino;
    slot->st_size = st.st_size;
    slot->mtime_sec = ms;
    slot->mtime_nsec = mn;
    slot->compat_mask = cur_mask;
    slot->idx = hidx;

    return hidx;
}
#endif /* NGSPICE_OPT_GENERAL */

struct card *
nglib_load_blob(const char *blob_path, int *line_num_io)
{
#if !NGSPICE_OPT_NGLIB_CACHE
    (void)blob_path; (void)line_num_io;
    return NULL;
#elif NGSPICE_OPT_GENERAL
    const NgDeckIndex *idx = nglib_get_cached_index(blob_path);
    if (!idx)
        return NULL;
    struct card *head = NULL, *tail = NULL;
    int lnum = line_num_io ? *line_num_io : 1;
    for (uint32_t i = 0; i < idx->num_cards; i++) {
        struct card *c = ng_materialize_one_card(idx, i, NULL, &lnum);
        if (tail) tail->nextcard = c; else head = c;
        tail = c;
    }
    if (line_num_io)
        *line_num_io = lnum;
    return head;
#else
    FILE *fi = fopen(blob_path, "rb");
    if (!fi) {
        fprintf(cp_err, "Error: .uselib cannot open precompiled library '%s'\n", blob_path);
        return NULL;
    }

    NglibHeader hdr;
    if (fread(&hdr, sizeof(hdr), 1, fi) != 1 ||
        memcmp(hdr.magic, NGLIB_MAGIC, NGLIB_MAGIC_LEN) != 0 ||
        hdr.version != NGLIB_VERSION)
    {
        fprintf(cp_err, "Error: '%s' is not a valid NGLIB001 precompiled library\n", blob_path);
        fclose(fi);
        return NULL;
    }

    uint32_t cur_mask = nglib_current_compat_mask();
    if (hdr.compat_mask != cur_mask) {
        fprintf(cp_err,
                "Warning: .uselib '%s' compat mask (0x%x) differs from current mode (0x%x)\n",
                blob_path, hdr.compat_mask, cur_mask);
    }

    if (hdr.num_cards == 0) {
        fclose(fi);
        return NULL;
    }

    uint32_t *lens = TMALLOC(uint32_t, hdr.num_cards);
    char *payload = TMALLOC(char, (size_t)hdr.total_str_bytes + 1);
    if (fread(lens, sizeof(uint32_t), hdr.num_cards, fi) != hdr.num_cards ||
        fread(payload, 1, (size_t)hdr.total_str_bytes, fi) != (size_t)hdr.total_str_bytes)
    {
        fprintf(cp_err, "Error: truncated precompiled library '%s'\n", blob_path);
        FREE(lens);
        FREE(payload);
        fclose(fi);
        return NULL;
    }
    fclose(fi);
    payload[hdr.total_str_bytes] = '\0';

    struct card *head = NULL, *tail = NULL;
    size_t off = 0;
    int lnum = line_num_io ? *line_num_io : 1;
    for (uint32_t i = 0; i < hdr.num_cards; i++) {
        uint32_t sl = lens[i];
        if (off + sl + 1 > hdr.total_str_bytes) {
            fprintf(cp_err, "Error: corrupt precompiled library '%s'\n", blob_path);
            nglib_free_cards(head);
            FREE(lens);
            FREE(payload);
            return NULL;
        }
        struct card *c = TMALLOC(struct card, 1);
        c->linenum = lnum++;
        c->linenum_orig = (int)i + 1;
        c->linesource = NULL;
        c->line = TMALLOC(char, (size_t)sl + 1);
        memcpy(c->line, payload + off, (size_t)sl + 1);
        c->error = NULL;
        c->nextcard = NULL;
        c->actualLine = NULL;
        c->compmod = 0;
        if (tail) tail->nextcard = c;
        else head = c;
        tail = c;
        off += (size_t)sl + 1;
    }

    if (line_num_io)
        *line_num_io = lnum;

    FREE(lens);
    FREE(payload);
    return head;
#endif
}

void
com_precompile(wordlist *wl)
{
    if (!wl || !wl->wl_next) {
        fprintf(cp_err, "Usage: precompile <out.nglib> <in_pdk.spice>\n");
        return;
    }
    (void)nglib_precompile(wl->wl_next->wl_word, wl->wl_word);
}

extern bool ft_batchmode;

/*
 * Fast zero-switch constant folding + dead local .param elimination on live decks
 * (e.g. when sw_stat_mismatch=0 and/or sw_stat_global=0 in batch runs without
 * alterparam/mc_source). Shrinks 22-line PDK device .subckt wrappers to 1 device card.
 */
static void
inp_optimize_zero_switch_subckts(struct card *working)
{
    if (!working || ft_ngdebug)
        return;

    /* First scan: abort if any .control block uses alterparam/mc_source or any .if exists,
     * and collect top-level (sub_depth == 0) .param assignments in deck order. */
    NglibParamAssign *gparams = NULL;
    int ngparams = 0, cap_gparams = 0;
    int in_control = 0;
    int sub_depth = 0;
    bool has_subckt = FALSE;

    for (struct card *c = working; c; c = c->nextcard) {
        const char *s = c->line;
        if (!s || *s == '*' || *s == '\0')
            continue;
        if (*s == '.') {
            if (ciprefix(".control", s)) {
                in_control++;
                continue;
            }
            if (ciprefix(".endc", s)) {
                if (in_control > 0)
                    in_control--;
                continue;
            }
        }
        if (in_control > 0) {
            if (strstr(s, "alterparam") != NULL || strstr(s, "mc_source") != NULL) {
                for (int i = 0; i < ngparams; i++) {
                    tfree(gparams[i].name);
                    tfree(gparams[i].rhs);
                }
                FREE(gparams);
                return;
            }
            continue;
        }
        if (*s == '.') {
            if (ciprefix(".if", s) && (s[3] == '\0' || isspace((unsigned char)s[3]) || s[3] == '(')) {
                for (int i = 0; i < ngparams; i++) {
                    tfree(gparams[i].name);
                    tfree(gparams[i].rhs);
                }
                FREE(gparams);
                return;
            }
            if (ciprefix(".subckt", s)) {
                sub_depth++;
                has_subckt = TRUE;
                continue;
            }
            if (ciprefix(".ends", s)) {
                if (sub_depth > 0)
                    sub_depth--;
                continue;
            }
            if (sub_depth == 0 && ciprefix(".param", s)) {
                nglib_parse_param_line(s, &gparams, &ngparams, &cap_gparams);
            }
        }
    }

    if (!has_subckt) {
        for (int i = 0; i < ngparams; i++) {
            tfree(gparams[i].name);
            tfree(gparams[i].rhs);
        }
        FREE(gparams);
        return;
    }

    NglibIdentSet dyn_params, outer_x_locals, ext_sub_refs;
    nglib_iset_init(&dyn_params, 128);
    nglib_iset_init(&outer_x_locals, 128);
    nglib_iset_init(&ext_sub_refs, 128);
    nglib_collect_dyn_param_sets(working, &dyn_params, &outer_x_locals, &ext_sub_refs);

    char **zeros = NULL;
    int nzeros = 0, cap_zeros = 0;
    for (int i = 0; i < ngparams; i++) {
        int is_last = 1;
        for (int j = i + 1; j < ngparams; j++) {
            if (strcasecmp(gparams[i].name, gparams[j].name) == 0) {
                is_last = 0;
                break;
            }
        }
        if (is_last && nglib_is_literal_zero(gparams[i].rhs) &&
            !nglib_iset_has(&dyn_params, gparams[i].name) &&
            !nglib_iset_has(&outer_x_locals, gparams[i].name))
        {
            if (nzeros == cap_zeros) {
                cap_zeros = cap_zeros ? cap_zeros * 2 : 16;
                zeros = TREALLOC(char *, zeros, cap_zeros);
            }
            zeros[nzeros++] = copy(gparams[i].name);
        }
    }
    for (int i = 0; i < ngparams; i++) {
        tfree(gparams[i].name);
        tfree(gparams[i].rhs);
    }
    FREE(gparams);

    /* Optimize top-level .subckt ... .ends blocks whose body references a global zero param or defines a local =0 param */
    in_control = 0;
    for (struct card *c = working; c; ) {
        const char *s = c->line;
        if (!s || *s != '.') {
            c = c->nextcard;
            continue;
        }
        if (ciprefix(".control", s)) {
            in_control++;
            c = c->nextcard;
            continue;
        }
        if (ciprefix(".endc", s)) {
            if (in_control > 0)
                in_control--;
            c = c->nextcard;
            continue;
        }
        if (in_control == 0 && ciprefix(".subckt", s)) {
            struct card *blk_head = c;
            struct card *blk_tail = c;
            int d = 1;
            bool mentions_zero = FALSE;
            while (blk_tail->nextcard && d > 0) {
                blk_tail = blk_tail->nextcard;
                const char *bs = blk_tail->line;
                if (!bs || *bs == '*')
                    continue;
                if (*bs == '.') {
                    if (ciprefix(".subckt", bs)) {
                        d++;
                        continue;
                    }
                    if (ciprefix(".ends", bs)) {
                        d--;
                        if (d == 0)
                            break;
                        continue;
                    }
                    if (ciprefix(".param", bs) && (strstr(bs, "=0") != NULL || strstr(bs, "= 0") != NULL)) {
                        mentions_zero = TRUE;
                    }
                }
                if (!mentions_zero) {
                    for (int zi = 0; zi < nzeros; zi++) {
                        if (nglib_contains_ident(bs, zeros[zi])) {
                            mentions_zero = TRUE;
                            break;
                        }
                    }
                }
            }
            if (mentions_zero && d == 0) {
                int folded = 0, dead = 0;
                nglib_optimize_subckt_block(blk_head, blk_tail, zeros, nzeros,
                                            &dyn_params, &ext_sub_refs,
                                            &folded, &dead);
            }
            c = blk_tail->nextcard;
        } else {
            c = c->nextcard;
        }
    }

    nglib_iset_free(&dyn_params);
    nglib_iset_free(&outer_x_locals);
    nglib_iset_free(&ext_sub_refs);
    for (int zi = 0; zi < nzeros; zi++)
        tfree(zeros[zi]);
    FREE(zeros);

    /* Direct 1-MOSFET identity-wrapper pre-inliner (e.g. nfet_03v3, pfet_03v3, nfet_05v0,
     * pfet_05v0, nfet_06v0, pfet_06v0, nfet_06v0_nvt -> compact single-card M instance):
     * eliminates tens of thousands of leaf subckt expansions & numparam scopes and strips
     * default =0 / nf=1 / m=1 / mulu0=1 tokens before INP2M. */
    {
        for (struct card *c = working; c; c = c->nextcard) {
            const char *l = c->line;
            if (!l || *l == '*' || *l == '\0')
                continue;
            int has_special = 0;
            for (const char *p = l; *p; p++) {
                unsigned char ch = (unsigned char)*p;
                if (ch == '@' || ch == '#') { has_special = 1; break; }
                unsigned char lc = ch | 0x20u;
                if (lc == 'd' && (p[1] | 0x20u) == 'e' && (p[2] | 0x20u) == 'f') { has_special = 1; break; }
                if (lc == 's' && (p[1] | 0x20u) == 'a' && (p[2] | 0x20u) == 'v' && (p[3] | 0x20u) == 'e') { has_special = 1; break; }
            }
            if (has_special &&
                (strstr(l, "@m.") != NULL || strstr(l, "#branch") != NULL ||
                 strstr(l, "savecurrents") != NULL ||
                 strstr(l, "defad") != NULL || strstr(l, "defas") != NULL ||
                 strstr(l, "defpd") != NULL || strstr(l, "defps") != NULL ||
                 strstr(l, "defnrd") != NULL || strstr(l, "defnrs") != NULL))
                return;
        }

        enum { MAX_MOS_WRAPPERS = 32, MAX_WRAP_FORMALS = 24 };
        typedef struct {
            char  name[64];
            char  mid[32];
            char  target_model[64];
            char  ports[4][32];
            int   port_map[4];
            int   n_formals;
            char  fname[MAX_WRAP_FORMALS][24];
            char  fdef[MAX_WRAP_FORMALS][40];
            uint8_t fused[MAX_WRAP_FORMALS];
            uint8_t invalid;
            struct card *blk_head;
            struct card *blk_tail;
        } MosWrapDef;

        MosWrapDef *wraps = TMALLOC(MosWrapDef, MAX_MOS_WRAPPERS);
        memset(wraps, 0, sizeof(MosWrapDef) * MAX_MOS_WRAPPERS);
        int n_wraps = 0;

        in_control = 0;
        for (struct card *c = working; c; ) {
            const char *s = c->line;
            if (!s || *s != '.') { c = c->nextcard; continue; }
            if (ciprefix(".control", s)) { in_control++; c = c->nextcard; continue; }
            if (ciprefix(".endc", s)) { if (in_control > 0) in_control--; c = c->nextcard; continue; }
            if (in_control > 0 || !ciprefix(".subckt", s) || !isspace((unsigned char)s[7])) {
                c = c->nextcard;
                continue;
            }

            struct card *bh = c, *bt = c, *only_card = NULL;
            int d = 1, body_cnt = 0;
            while (bt->nextcard && d > 0) {
                bt = bt->nextcard;
                const char *bs = bt->line;
                if (!bs || *bs == '*' || *bs == '\0') continue;
                if (ciprefix(".subckt", bs)) { d++; body_cnt = 99; continue; }
                if (ciprefix(".ends", bs)) { d--; if (d == 0) break; continue; }
                body_cnt++;
                only_card = bt;
            }
            if (d != 0) { c = bt->nextcard; continue; }

            /* Parse header subckt name to invalidate duplicate definitions */
            const char *p = s + 7;
            while (*p && isspace((unsigned char)*p)) p++;
            const char *ns = p;
            while (*p && !isspace((unsigned char)*p)) p++;
            size_t nlen = (size_t)(p - ns);
            if (nlen == 0 || nlen >= 64) { c = bt->nextcard; continue; }

            int dup_idx = -1;
            for (int wi = 0; wi < n_wraps; wi++) {
                if (strlen(wraps[wi].name) == nlen && strncasecmp(wraps[wi].name, ns, nlen) == 0) {
                    wraps[wi].invalid = 1;
                    dup_idx = wi;
                    break;
                }
            }
            if (dup_idx >= 0 || body_cnt != 1 || !only_card ||
                (only_card->line[0] != 'm' && only_card->line[0] != 'M') ||
                n_wraps >= MAX_MOS_WRAPPERS)
            {
                c = bt->nextcard;
                continue;
            }

            MosWrapDef cand;
            memset(&cand, 0, sizeof(cand));
            memcpy(cand.name, ns, nlen);
            cand.name[nlen] = '\0';
            cand.blk_head = bh;
            cand.blk_tail = bt;

            int hdr_ok = 1;
            for (int pi = 0; pi < 4; pi++) {
                while (*p && isspace((unsigned char)*p)) p++;
                const char *ps = p;
                while (*p && !isspace((unsigned char)*p)) p++;
                size_t plen = (size_t)(p - ps);
                if (plen == 0 || plen >= 32 || memchr(ps, '=', plen) != NULL ||
                    (plen == 7 && strncasecmp(ps, "params:", 7) == 0))
                {
                    hdr_ok = 0;
                    break;
                }
                memcpy(cand.ports[pi], ps, plen);
                cand.ports[pi][plen] = '\0';
            }

            while (hdr_ok && *p) {
                while (*p && isspace((unsigned char)*p)) p++;
                if (!*p) break;
                if (ciprefix("params:", p) && (p[7] == '\0' || isspace((unsigned char)p[7]))) {
                    p += 7;
                    continue;
                }
                const char *ks = p;
                while (*p && nglib_is_ident_char((unsigned char)*p)) p++;
                size_t klen = (size_t)(p - ks);
                while (*p && (*p == ' ' || *p == '\t')) p++;
                if (klen == 0 || klen >= 24 || *p != '=' || cand.n_formals >= MAX_WRAP_FORMALS) {
                    hdr_ok = 0;
                    break;
                }
                p++; /* skip '=' */
                while (*p && (*p == ' ' || *p == '\t')) p++;
                const char *vs = p;
                while (*p && !isspace((unsigned char)*p)) p++;
                size_t vlen = (size_t)(p - vs);
                if (vlen == 0 || vlen >= 40) { hdr_ok = 0; break; }

                /* Default must be a plain numeric literal */
                char vtmp[40];
                memcpy(vtmp, vs, vlen);
                vtmp[vlen] = '\0';
                char *endp = NULL;
                (void)strtod(vtmp, &endp);
                if (!endp || endp == vtmp) { hdr_ok = 0; break; }
                for (const char *u = endp; *u; u++) {
                    if (!isalpha((unsigned char)*u)) { hdr_ok = 0; break; }
                }
                if (!hdr_ok) break;

                int fi = cand.n_formals++;
                memcpy(cand.fname[fi], ks, klen); cand.fname[fi][klen] = '\0';
                memcpy(cand.fdef[fi], vs, vlen);  cand.fdef[fi][vlen] = '\0';
            }

            if (!hdr_ok) { c = bt->nextcard; continue; }

            /* Validate single M card inside body */
            const char *mp = only_card->line;
            while (*mp && isspace((unsigned char)*mp)) mp++;
            const char *ms = mp;
            while (*mp && !isspace((unsigned char)*mp)) mp++;
            size_t mlen = (size_t)(mp - ms);
            if (mlen < 1 || mlen >= 32) { c = bt->nextcard; continue; }
            memcpy(cand.mid, ms, mlen);
            cand.mid[mlen] = '\0';

            int body_ok = 1;
            for (int qi = 0; qi < 4; qi++) {
                while (*mp && isspace((unsigned char)*mp)) mp++;
                const char *qs = mp;
                while (*mp && !isspace((unsigned char)*mp)) mp++;
                size_t qlen = (size_t)(mp - qs);
                int matched = -1;
                for (int pi = 0; pi < 4; pi++) {
                    if (strlen(cand.ports[pi]) == qlen && strncasecmp(cand.ports[pi], qs, qlen) == 0) {
                        matched = pi;
                        break;
                    }
                }
                if (matched < 0) { body_ok = 0; break; }
                cand.port_map[qi] = matched;
            }
            if (!body_ok) { c = bt->nextcard; continue; }

            while (*mp && isspace((unsigned char)*mp)) mp++;
            const char *tms = mp;
            while (*mp && !isspace((unsigned char)*mp)) mp++;
            size_t tmlen = (size_t)(mp - tms);
            if (tmlen == 0 || tmlen >= 64 || memchr(tms, '=', tmlen) != NULL) {
                c = bt->nextcard;
                continue;
            }
            memcpy(cand.target_model, tms, tmlen);
            cand.target_model[tmlen] = '\0';

            while (body_ok && *mp) {
                while (*mp && isspace((unsigned char)*mp)) mp++;
                if (!*mp) break;
                const char *ks = mp;
                while (*mp && nglib_is_ident_char((unsigned char)*mp)) mp++;
                size_t klen = (size_t)(mp - ks);
                while (*mp && (*mp == ' ' || *mp == '\t')) mp++;
                if (klen == 0 || *mp != '=') { body_ok = 0; break; }
                mp++;
                while (*mp && (*mp == ' ' || *mp == '\t')) mp++;
                const char *vs = mp;
                while (*mp && !isspace((unsigned char)*mp)) mp++;
                size_t vlen = (size_t)(mp - vs);
                if (vlen == 0) { body_ok = 0; break; }

                if (klen == vlen && strncasecmp(ks, vs, klen) == 0) {
                    int fmatch = -1;
                    for (int fi = 0; fi < cand.n_formals; fi++) {
                        if (strlen(cand.fname[fi]) == klen && strncasecmp(cand.fname[fi], ks, klen) == 0) {
                            fmatch = fi;
                            break;
                        }
                    }
                    if (fmatch < 0) { body_ok = 0; break; }
                    cand.fused[fmatch] = 1;
                } else if (((klen == 6 && strncasecmp(ks, "delvto", 6) == 0) ||
                            (klen == 5 && strncasecmp(ks, "dtemp", 5) == 0)) &&
                           vlen == 1 && vs[0] == '0') {
                    /* Exact folded BSIM4 zero default */
                } else if (klen == 5 && strncasecmp(ks, "mulu0", 5) == 0 &&
                           vlen == 1 && vs[0] == '1') {
                    /* Exact folded BSIM4 unity default */
                } else {
                    body_ok = 0;
                    break;
                }
            }

            if (body_ok)
                wraps[n_wraps++] = cand;

            c = bt->nextcard;
        }

        if (n_wraps > 0) {
            in_control = 0;
            for (struct card *c = working; c; c = c->nextcard) {
                const char *s = c->line;
                if (!s || *s == '*' || *s == '\0') continue;
                if (*s == '.') {
                    if (ciprefix(".control", s)) { in_control++; continue; }
                    if (ciprefix(".endc", s)) { if (in_control > 0) in_control--; continue; }
                    /* Skip wrapper subckt definitions themselves */
                    if (in_control == 0 && ciprefix(".subckt", s)) {
                        for (int wi = 0; wi < n_wraps; wi++) {
                            if (wraps[wi].blk_head == c) {
                                c = wraps[wi].blk_tail;
                                break;
                            }
                        }
                    }
                    continue;
                }
                if (in_control > 0 || (*s != 'x' && *s != 'X'))
                    continue;

                /* Fast pre-parse 6 leading tokens: x<inst> n0 n1 n2 n3 <wname> */
                const char *p = s;
                const char *ts[6];
                size_t tl[6];
                int tok_ok = 1;
                for (int ti = 0; ti < 6; ti++) {
                    while (*p && (*p == ' ' || *p == '\t')) p++;
                    if (!*p) { tok_ok = 0; break; }
                    ts[ti] = p;
                    while (*p && !isspace((unsigned char)*p)) p++;
                    tl[ti] = (size_t)(p - ts[ti]);
                    if (ti > 0 && memchr(ts[ti], '=', tl[ti]) != NULL) {
                        tok_ok = 0;
                        break;
                    }
                }
                if (!tok_ok) continue;

                const MosWrapDef *W = NULL;
                for (int wi = 0; wi < n_wraps; wi++) {
                    if (!wraps[wi].invalid &&
                        strlen(wraps[wi].name) == tl[5] &&
                        strncasecmp(wraps[wi].name, ts[5], tl[5]) == 0)
                    {
                        W = &wraps[wi];
                        break;
                    }
                }
                if (!W) continue;

                const char *arg_vs[MAX_WRAP_FORMALS];
                size_t arg_vl[MAX_WRAP_FORMALS];
                memset(arg_vs, 0, sizeof(arg_vs));
                memset(arg_vl, 0, sizeof(arg_vl));
                const char *extra_m_vs = NULL;
                size_t extra_m_vl = 0;

                int args_ok = 1;
                while (*p) {
                    while (*p && (isspace((unsigned char)*p) || *p == ',')) p++;
                    if (!*p) break;
                    const char *ks = p;
                    while (*p && nglib_is_ident_char((unsigned char)*p)) p++;
                    size_t klen = (size_t)(p - ks);
                    while (*p && (*p == ' ' || *p == '\t')) p++;
                    if (klen == 0 || *p != '=') { args_ok = 0; break; }
                    p++;
                    while (*p && (*p == ' ' || *p == '\t')) p++;
                    if (!*p) { args_ok = 0; break; }

                    const char *vs = p;
                    int dp = 0, db = 0;
                    char iq = 0;
                    while (*p) {
                        char ch = *p;
                        if (iq) { if (ch == iq) iq = 0; p++; continue; }
                        if (ch == '\'' || ch == '"') { iq = ch; p++; continue; }
                        if (ch == '{') { db++; p++; continue; }
                        if (ch == '}') { if (db > 0) db--; p++; continue; }
                        if (ch == '(') { dp++; p++; continue; }
                        if (ch == ')') { if (dp > 0) dp--; p++; continue; }
                        if (dp == 0 && db == 0 && (isspace((unsigned char)ch) || ch == ','))
                            break;
                        p++;
                    }
                    size_t vlen = (size_t)(p - vs);
                    if (vlen == 0) { args_ok = 0; break; }

                    int fidx = -1;
                    for (int fi = 0; fi < W->n_formals; fi++) {
                        if (strlen(W->fname[fi]) == klen && strncasecmp(W->fname[fi], ks, klen) == 0) {
                            fidx = fi;
                            break;
                        }
                    }
                    if (fidx >= 0) {
                        arg_vs[fidx] = vs;
                        arg_vl[fidx] = vlen;
                    } else if (klen == 1 && (ks[0] == 'm' || ks[0] == 'M')) {
                        extra_m_vs = vs;
                        extra_m_vl = vlen;
                    } else {
                        args_ok = 0;
                        break;
                    }
                }
                if (!args_ok) continue;

                /* Compute output M card buffer size & emit compact M card */
                size_t cap_nl = strlen(s) + 128;
                for (int fi = 0; fi < W->n_formals; fi++)
                    if (W->fused[fi])
                        cap_nl += strlen(W->fname[fi]) + strlen(W->fdef[fi]) + 4;
                char *nl = TMALLOC(char, cap_nl);
                size_t pos = 0;

                /* m.<xname_without_x>.<mid> (preserves exact natcmp sort order vs subckt.c!) */
                nl[pos++] = 'm';
                nl[pos++] = '.';
                if (tl[0] > 1) {
                    memcpy(nl + pos, ts[0] + 1, tl[0] - 1);
                    pos += tl[0] - 1;
                }
                nl[pos++] = '.';
                size_t mid_len = strlen(W->mid);
                memcpy(nl + pos, W->mid, mid_len);
                pos += mid_len;

                for (int qi = 0; qi < 4; qi++) {
                    int pi = W->port_map[qi];
                    nl[pos++] = ' ';
                    memcpy(nl + pos, ts[1 + pi], tl[1 + pi]);
                    pos += tl[1 + pi];
                }
                nl[pos++] = ' ';
                size_t tml = strlen(W->target_model);
                memcpy(nl + pos, W->target_model, tml);
                pos += tml;

                for (int fi = 0; fi < W->n_formals; fi++) {
                    if (!W->fused[fi]) continue;
                    const char *vs = arg_vs[fi] ? arg_vs[fi] : W->fdef[fi];
                    size_t vl = arg_vs[fi] ? arg_vl[fi] : strlen(W->fdef[fi]);
                    const char *fn = W->fname[fi];

                    /* Check exact BSIM4 zero/unity default omission */
                    int omit = 0;
                    if (vl > 0 && vl < 32 && vs[0] != '{' && vs[0] != '\'' && vs[0] != '(') {
                        char vbuf[32];
                        memcpy(vbuf, vs, vl);
                        vbuf[vl] = '\0';
                        char *ep = NULL;
                        double dv = strtod(vbuf, &ep);
                        if (ep && ep > vbuf) {
                            int unit_ok = 1;
                            for (const char *u = ep; *u; u++)
                                if (!isalpha((unsigned char)*u)) { unit_ok = 0; break; }
                            if (unit_ok && dv == 0.0) {
                                /* Note: as=0, ad=0, ps=0, pd=0, nrd=0, nrs=0, sd=0 MUST NOT be omitted
                                 * because BSIM4 *Given==FALSE synthesizes geomod/rgeomod/2*dmcg defaults! */
                                if (strcasecmp(fn, "sa") == 0 || strcasecmp(fn, "sb") == 0 ||
                                    strcasecmp(fn, "sca") == 0 || strcasecmp(fn, "scb") == 0 ||
                                    strcasecmp(fn, "scc") == 0 ||
                                    strcasecmp(fn, "dtemp") == 0 || strcasecmp(fn, "delvto") == 0)
                                    omit = 1;
                            } else if (*ep == '\0' && dv == 1.0) {
                                if (strcasecmp(fn, "nf") == 0 || strcasecmp(fn, "m") == 0 ||
                                    strcasecmp(fn, "mulu0") == 0)
                                    omit = 1;
                            }
                        }
                    }
                    if (omit) continue;

                    size_t fnl = strlen(fn);
                    nl[pos++] = ' ';
                    memcpy(nl + pos, fn, fnl); pos += fnl;
                    nl[pos++] = '=';
                    memcpy(nl + pos, vs, vl); pos += vl;
                }

                if (extra_m_vs && extra_m_vl > 0 && !(extra_m_vl == 1 && extra_m_vs[0] == '1')) {
                    nl[pos++] = ' ';
                    nl[pos++] = 'm';
                    nl[pos++] = '=';
                    memcpy(nl + pos, extra_m_vs, extra_m_vl);
                    pos += extra_m_vl;
                }

                nl[pos] = '\0';
                tfree(c->line);
                c->line = nl;
            }
        }
        FREE(wraps);
    }
}

#endif /* NGSPICE_NGLIB_CACHE_H */
