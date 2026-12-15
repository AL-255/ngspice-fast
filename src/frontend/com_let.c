#include <stddef.h>
#include <limits.h>
#include <math.h>

#include "ngspice/ngspice.h"
#include "ngspice/bool.h"
#include "ngspice/opt_config.h"
#include "ngspice/cpextern.h"
#include "ngspice/dvec.h"
#include "ngspice/fteext.h"
#include "ngspice/stringskip.h"

#include "com_display.h"
#include "com_let.h"
#include "completion.h"

/* Range of index values, such as 2:3 */
typedef struct index_range {
    int low;
    int high;
} index_range_t;

static void copy_vector_data(struct dvec *vec_dst,
        const struct dvec *vec_src);
static void copy_vector_data_with_stride(struct dvec *vec_dst,
        const struct dvec *vec_src,
        int n_dst_index, const index_range_t *p_dst_index);
static int find_indices(char *s, const struct dvec *vec_dst,
        index_range_t *p_index);
static int get_index_values(char *s, int n_elem_this_dim,
        index_range_t *p_range);
int get_one_index_value(const char *s, int *p_index);

static char* kivec(char* rhs);

#if NGSPICE_OPT_GENERAL
extern int ng_cmd_fast_clean;

static inline const char *
let_skip_ws(const char *p)
{
    while (*p == ' ' || *p == '\t')
        p++;
    return p;
}

static void
let_trim_inplace(char *s, char **out_start)
{
    while (*s == ' ' || *s == '\t')
        s++;
    size_t len = strlen(s);
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t'))
        s[--len] = '\0';
    *out_start = s;
}

/* Match prefix CI without trailing identifier chars */
static bool
let_match_call_prefix(const char *s, const char *fn_name, const char **after_lparen)
{
    size_t flen = strlen(fn_name);
    if (strncasecmp(s, fn_name, flen) != 0)
        return FALSE;
    const char *p = let_skip_ws(s + flen);
    if (*p != '(')
        return FALSE;
    *after_lparen = let_skip_ws(p + 1);
    return TRUE;
}

/* Strip matching outer ')' at end of already right-trimmed string */
static bool
let_strip_trailing_rparen(char *s)
{
    size_t len = strlen(s);
    if (len == 0 || s[len - 1] != ')')
        return FALSE;
    s[--len] = '\0';
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t'))
        s[--len] = '\0';
    return TRUE;
}

/* Lookup a single real/complex vector without wildcards or v_link2 */
static struct dvec *
let_fast_lookup_vec(char *name)
{
    if (!name || !*name || strpbrk(name, "*?[] \t+*/"))
        return NULL;
    if (strstr(name, "v(/"))
        return NULL;
    struct dvec *d = vec_get(name);
    if (!d || d->v_link2)
        return NULL;
    return d;
}

/* Evaluate an atomic scalar term: float literal or 1-element real vector (with optional unary +/-) */
static bool
let_eval_scalar_atom(const char **ps, double *out_val)
{
    const char *p = let_skip_ws(*ps);
    double sign = 1.0;
    while (*p == '+' || *p == '-') {
        if (*p == '-')
            sign = -sign;
        p = let_skip_ws(p + 1);
    }
    if (!*p)
        return FALSE;

    if (isdigit_c(*p) || (*p == '.' && isdigit_c(p[1]))) {
        char *endp = NULL;
        double v = strtod(p, &endp);
        if (endp == p)
            return FALSE;
        /* Reject SPICE unit suffixes like 10n, 1meg so standard parser handles them */
        if (isalpha_c(*endp) || *endp == '_')
            return FALSE;
        *out_val = sign * v;
        *ps = endp;
        return TRUE;
    }

    /* Identifier or v(node) / i(src) / plot.vec */
    char tok[128];
    size_t ti = 0;
    int paren_depth = 0;
    while (*p) {
        char c = *p;
        if (paren_depth == 0 && (c == ' ' || c == '\t' || c == '+' || c == '-' ||
                                 c == '*' || c == '/' || c == '[' || c == ']' ||
                                 c == ',' || c == ':'))
        {
            break;
        }
        if (c == '(')
            paren_depth++;
        else if (c == ')') {
            if (paren_depth == 0)
                return FALSE;
            paren_depth--;
            if (ti + 1 >= sizeof(tok))
                return FALSE;
            tok[ti++] = c;
            p++;
            break;
        }
        if (ti + 1 >= sizeof(tok))
            return FALSE;
        tok[ti++] = c;
        p++;
    }
    if (ti == 0 || paren_depth != 0)
        return FALSE;
    tok[ti] = '\0';

    struct dvec *dv = let_fast_lookup_vec(tok);
    if (!dv || !isreal(dv) || dv->v_length != 1 || !dv->v_realdata)
        return FALSE;

    *out_val = sign * dv->v_realdata[0];
    *ps = p;
    return TRUE;
}

static bool
let_eval_muldiv_term(const char **ps, double *out_val)
{
    double acc;
    if (!let_eval_scalar_atom(ps, &acc))
        return FALSE;
    for (;;) {
        const char *p = let_skip_ws(*ps);
        if (*p != '*' && *p != '/')
            break;
        char op = *p;
        *ps = p + 1;
        double rhs;
        if (!let_eval_scalar_atom(ps, &rhs))
            return FALSE;
        if (op == '*') {
            acc *= rhs;
        } else {
            if (rhs == 0.0)
                return FALSE;
            acc /= rhs;
        }
    }
    *out_val = acc;
    return TRUE;
}

static bool
let_eval_addsub_expr(const char *expr, double *out_val)
{
    const char *p = expr;
    double acc;
    if (!let_eval_muldiv_term(&p, &acc))
        return FALSE;
    for (;;) {
        p = let_skip_ws(p);
        if (*p == '\0')
            break;
        if (*p != '+' && *p != '-')
            return FALSE;
        char op = *p++;
        double rhs;
        if (!let_eval_muldiv_term(&p, &rhs))
            return FALSE;
        if (op == '+')
            acc += rhs;
        else
            acc -= rhs;
    }
    *out_val = acc;
    return TRUE;
}

/* Evaluate common scalar vector reductions:
 *   vecmax(v(out)), vecmax(mag(v(out))), mag(v(out)[0]),
 *   v(out)[0], v(out)[length(v(out))-1], or pure arithmetic over scalars.
 */
static bool
let_eval_fast_rhs(char *rhs_in, double *out_val, struct dvec **out_scale)
{
    char *rhs;
    let_trim_inplace(rhs_in, &rhs);
    if (!*rhs || strstr(rhs, "v(/"))
        return FALSE;

    const char *inner = NULL;

    /* 1. vecmax(...) */
    if (let_match_call_prefix(rhs, "vecmax", &inner)) {
        char buf[160];
        size_t ilen = strlen(inner);
        if (ilen >= sizeof(buf))
            return FALSE;
        memcpy(buf, inner, ilen + 1);
        if (!let_strip_trailing_rparen(buf))
            return FALSE;

        const char *mag_in = NULL;
        if (let_match_call_prefix(buf, "mag", &mag_in) ||
            let_match_call_prefix(buf, "abs", &mag_in))
        {
            char vbuf[128];
            size_t mlen = strlen(mag_in);
            if (mlen >= sizeof(vbuf))
                return FALSE;
            memcpy(vbuf, mag_in, mlen + 1);
            if (!let_strip_trailing_rparen(vbuf))
                return FALSE;
            struct dvec *dv = let_fast_lookup_vec(vbuf);
            if (!dv || dv->v_length < 1)
                return FALSE;
            int n = dv->v_length;
            if (iscomplex(dv) && dv->v_compdata) {
                const ngcomplex_t * restrict cd = dv->v_compdata;
                double best_mag = hypot(cd[0].cx_real, cd[0].cx_imag);
                double best_sq = best_mag * best_mag;
                for (int k = 1; k < n; k++) {
                    double r = cd[k].cx_real;
                    double im = cd[k].cx_imag;
                    double sq = r * r + im * im;
                    if (sq >= best_sq * (1.0 - 1.0e-12)) {
                        double m = hypot(r, im);
                        if (m > best_mag) {
                            best_mag = m;
                            best_sq = m * m;
                        }
                    }
                }
                *out_val = best_mag;
                *out_scale = NULL;
                return TRUE;
            } else if (isreal(dv) && dv->v_realdata) {
                const double * restrict rd = dv->v_realdata;
                double best = fabs(rd[0]);
                for (int k = 1; k < n; k++) {
                    double a = fabs(rd[k]);
                    if (a > best)
                        best = a;
                }
                *out_val = best;
                *out_scale = NULL;
                return TRUE;
            }
            return FALSE;
        } else {
            struct dvec *dv = let_fast_lookup_vec(buf);
            if (!dv || !isreal(dv) || dv->v_length < 1 || !dv->v_realdata)
                return FALSE;
            const double * restrict rd = dv->v_realdata;
            double best = rd[0];
            int n = dv->v_length;
            for (int k = 1; k < n; k++) {
                if (rd[k] > best)
                    best = rd[k];
            }
            *out_val = best;
            *out_scale = NULL;
            return TRUE;
        }
    }

    /* 2. mag(vec[idx]) */
    if (let_match_call_prefix(rhs, "mag", &inner) ||
        let_match_call_prefix(rhs, "abs", &inner))
    {
        char buf[160];
        size_t ilen = strlen(inner);
        if (ilen >= sizeof(buf))
            return FALSE;
        memcpy(buf, inner, ilen + 1);
        if (!let_strip_trailing_rparen(buf))
            return FALSE;
        char *lb = strchr(buf, '[');
        if (lb) {
            *lb++ = '\0';
            char *rb = strrchr(lb, ']');
            if (!rb || rb[1] != '\0')
                return FALSE;
            *rb = '\0';
            char *vname;
            let_trim_inplace(buf, &vname);
            double idx_d;
            if (!let_eval_addsub_expr(lb, &idx_d))
                return FALSE;
            int idx = (int)floor(idx_d + 0.5);
            struct dvec *dv = let_fast_lookup_vec(vname);
            if (!dv || idx < 0 || idx >= dv->v_length)
                return FALSE;
            if (iscomplex(dv) && dv->v_compdata) {
                *out_val = hypot(dv->v_compdata[idx].cx_real, dv->v_compdata[idx].cx_imag);
                *out_scale = NULL;
                return TRUE;
            } else if (isreal(dv) && dv->v_realdata) {
                *out_val = fabs(dv->v_realdata[idx]);
                *out_scale = NULL;
                return TRUE;
            }
        }
        return FALSE;
    }

    /* 3. Indexed vector element: vec[0] or vec[length(vec)-1] */
    char *lb = strchr(rhs, '[');
    if (lb && strchr(lb + 1, '[') == NULL) {
        size_t rlen = strlen(rhs);
        if (rlen > 0 && rhs[rlen - 1] == ']') {
            char buf[192];
            if (rlen >= sizeof(buf))
                return FALSE;
            memcpy(buf, rhs, rlen + 1);
            char *b_lb = buf + (lb - rhs);
            *b_lb++ = '\0';
            buf[rlen - 1] = '\0';
            char *vname, *idx_expr;
            let_trim_inplace(buf, &vname);
            let_trim_inplace(b_lb, &idx_expr);
            struct dvec *dv = let_fast_lookup_vec(vname);
            if (dv && isreal(dv) && dv->v_realdata && dv->v_length >= 1) {
                int idx = -1;
                const char *len_in = NULL;
                if (let_match_call_prefix(idx_expr, "length", &len_in)) {
                    const char *rp = strchr(len_in, ')');
                    if (rp) {
                        size_t arg_len = (size_t)(rp - len_in);
                        while (arg_len > 0 && (len_in[arg_len - 1] == ' ' || len_in[arg_len - 1] == '\t'))
                            arg_len--;
                        char lvec_name[128];
                        if (arg_len > 0 && arg_len < sizeof(lvec_name)) {
                            memcpy(lvec_name, len_in, arg_len);
                            lvec_name[arg_len] = '\0';
                            struct dvec *ldv = (strcasecmp(lvec_name, vname) == 0)
                                               ? dv : let_fast_lookup_vec(lvec_name);
                            if (ldv) {
                                const char *tail = let_skip_ws(rp + 1);
                                if (*tail == '\0') {
                                    idx = ldv->v_length;
                                } else if (*tail == '+' || *tail == '-') {
                                    double off = 0.0;
                                    if (let_eval_addsub_expr(tail, &off))
                                        idx = ldv->v_length + (int)floor(off + 0.5);
                                }
                            }
                        }
                    }
                } else {
                    double idx_d;
                    if (let_eval_addsub_expr(idx_expr, &idx_d))
                        idx = (int)floor(idx_d + 0.5);
                }
                if (idx >= 0 && idx < dv->v_length) {
                    *out_val = dv->v_realdata[idx];
                    *out_scale = NULL;
                    return TRUE;
                }
            }
        }
    }

    /* 4. Pure scalar arithmetic (+, -, *, / over float literals and 1-element real vectors) */
    if (let_eval_addsub_expr(rhs, out_val)) {
        *out_scale = NULL;
        return TRUE;
    }

    return FALSE;
}

bool
com_let_resolve_fast_lhs(char *lhs, struct dvec **out_vec, bool *out_has_idx, int *out_idx);
bool
com_let_fast_line(char *line);

bool
com_let_resolve_fast_lhs(char *lhs, struct dvec **out_vec, bool *out_has_idx, int *out_idx)
{
    char *idx_start = strchr(lhs, '[');
    char *idx_expr = NULL;
    if (idx_start) {
        *idx_start++ = '\0';
        /* Only 1-D simple single-element index [expr] without ':' or ',' or second '[' */
        if (strpbrk(idx_start, ":,[") != NULL)
            return FALSE;
        char *rb = strchr(idx_start, ']');
        if (!rb)
            return FALSE;
        const char *after_rb = let_skip_ws(rb + 1);
        if (*after_rb != '\0')
            return FALSE;
        *rb = '\0';
        let_trim_inplace(idx_start, &idx_expr);
        if (!*idx_expr)
            return FALSE;
    }

    char *vec_name;
    let_trim_inplace(lhs, &vec_name);
    if (!*vec_name || isdigit_c(*vec_name) || eq(vec_name, "all") || strchr(vec_name, '@'))
        return FALSE;

    struct dvec *vec_dst = let_fast_lookup_vec(vec_name);
    if (!vec_dst || !isreal(vec_dst) || !vec_dst->v_realdata)
        return FALSE;

    if (vec_dst->v_plot != plot_cur && plot_cur) {
        if (!strchr(vec_name, '.') && cp_getvar("sanelet", CP_BOOL, NULL, 0))
            return FALSE;
    } else {
        if (vec_dst->v_numdims < 1)
            vec_dst->v_numdims = 1;
        if (vec_dst->v_numdims == 1)
            vec_dst->v_dims[0] = vec_dst->v_length;
    }

    int dst_idx = 0;
    if (idx_expr) {
        if (vec_dst->v_numdims > 1)
            return FALSE;
        double idx_d;
        if (!let_eval_addsub_expr(idx_expr, &idx_d))
            return FALSE;
        dst_idx = (int)floor(idx_d + 0.5);
        if (dst_idx < 0 || dst_idx >= vec_dst->v_length)
            return FALSE;
    } else {
        if (vec_dst->v_alloc_length < 1 || vec_dst->v_alloc_length > 2)
            return FALSE;
    }

    *out_vec = vec_dst;
    *out_has_idx = (idx_expr != NULL);
    *out_idx = dst_idx;
    return TRUE;
}

bool
com_let_fast_line(char *line)
{
    if (cp_getvar("plainlet", CP_BOOL, NULL, 0))
        return FALSE;

    char *rhs = strchr(line, '=');
    if (!rhs)
        return FALSE;
    *rhs++ = '\0';

    struct dvec *vec_dst = NULL;
    bool has_idx = FALSE;
    int dst_idx = 0;
    if (!com_let_resolve_fast_lhs(line, &vec_dst, &has_idx, &dst_idx))
        return FALSE;

    double val = 0.0;
    struct dvec *vscale = NULL;
    if (!let_eval_fast_rhs(rhs, &val, &vscale))
        return FALSE;

    if (has_idx) {
        vec_dst->v_realdata[dst_idx] = val;
    } else {
        vec_dst->v_length = 1;
        vec_dst->v_numdims = 1;
        vec_dst->v_dims[0] = 1;
        vec_dst->v_realdata[0] = val;
    }
    vec_dst->v_minsignal = 0.0;
    vec_dst->v_maxsignal = 0.0;
    vec_dst->v_scale = vscale;
    ng_cmd_fast_clean = 1;
    return TRUE;
}

static bool
try_fast_scalar_let(wordlist *wl)
{
    if (!wl || !wl->wl_word)
        return FALSE;

    /* Flatten onto stack buffer with zero heap allocations */
    char line[384];
    size_t pos = 0;
    for (const wordlist *w = wl; w; w = w->wl_next) {
        if (!w->wl_word)
            return FALSE;
        size_t wlen = strlen(w->wl_word);
        if (pos + wlen + 2 >= sizeof(line))
            return FALSE;
        if (pos > 0)
            line[pos++] = ' ';
        memcpy(line + pos, w->wl_word, wlen);
        pos += wlen;
    }
    line[pos] = '\0';
    return com_let_fast_line(line);
}
#endif

/* let <vec_name> = <expr>
 * let <vec_name> = <vec_name_old> if variable 'plainlet' is set
 * let <vec_name>[<bracket_expr>] = <expr>
 *      <bracket_expr> = <index_expr> <sep> <index_expr> <sep> ...
 *                              <index_expr>
 *      <index_expr> = <expr> | <expr> : <expr>
 *      <sep> = "," | "] <ws> ["
 *      <expr> = standard ngspice expression
 */
void com_let(wordlist *wl)
{
    char *line, *vec_name, *rhs, *plot_name, *index_start;
    index_range_t p_dst_index[MAXDIMS];
    int n_dst_index;
    struct pnode *names = (struct pnode *) NULL;
    struct dvec *vec_src = (struct dvec *) NULL;
    struct plot *tplot = NULL;

    /* let with no arguments is equivalent to display */
    if (!wl) {
        com_display(NULL);
        return;
    }

#if NGSPICE_OPT_GENERAL
    if (try_fast_scalar_let(wl))
        return;
#endif

    line = wl_flatten(wl); /* Everything after let -> string */

    /* Separate vector name from RHS of assignment */

    n_dst_index = 0;
    if ((rhs = strchr(line, '=')) == (char *) NULL) {
        fprintf(cp_err, "Error: bad let syntax\n");
        txfree(line);
        return;
    }
    *rhs++ = '\0';
    vec_name = line;

    /* Handle indexing. At start, p = LHS; rhs = RHS. If index is found
     * p = leftmost part of orig p up to first '['. So p always
     * becomes the vector name, possibly with some spaces at the end. */

    if ((index_start = strchr(vec_name, '[')) != NULL) {
        /* This null makes the dest vector name a null-terminated string */
        *index_start++ = '\0';
    }

    /* "Remove" any spaces at the end of the vector name at p by stepping
     * from the end of the word to the first charatcter that is not
     * whitespace and then overwriting the next character (which will be
     * the original NULL if there was no whitespace) with a NULL. */
    {
        char *q;
        for (q = vec_name + strlen(vec_name) - 1;
             *q <= ' ' && vec_name <= q;
             q--) ;
        *++q = '\0';
    }

    /* Sanity check */
    if (eq(vec_name, "all") || strchr(vec_name, '@') ||
        *vec_name == '\0' || isdigit_c(*vec_name)) {
        fprintf(cp_err, "Error: bad variable name \"%s\"\n", vec_name);
        goto quit;
    }

    /* Locate the vector being assigned values. If NULL, the vector
     * does not exist */
    struct dvec *vec_dst = vec_get(vec_name);

    if (vec_dst == (struct dvec *) NULL) {
        /* If the name has a dot (plotname.vecname), remove the plotname
         * and check it.
         */

        plot_name = vec_name;
        vec_name = strchr(vec_name, '.');
        if (vec_name) {
            *vec_name++ = '\0';
            tplot = get_plot(plot_name);
            if (!tplot) {
                txfree(line);
                return; // Error reported by get_plot().
            }
        } else {
            vec_name = plot_name;
            tplot = NULL;
        }
    } else if (vec_dst->v_plot != plot_cur && plot_cur) {
        /* Found a vector in another plot, possibly 'const'.
         * Many scripts likely depend on this so ignore only when
         * explicitly requested.
         */

        if (!strchr(vec_name, '.') && cp_getvar("sanelet", CP_BOOL, NULL, 0))
            vec_dst = (struct dvec *) NULL;
        tplot = NULL;
    } else {
        /* Fix-up dimension count and limit. Sometimes these are
         * not set properly. If not set, give the vector 1 dimension and
         * ensure the right length */
        if (vec_dst->v_numdims < 1) {
            vec_dst->v_numdims = 1;
        }
        if (vec_dst->v_numdims == 1) {
            vec_dst->v_dims[0] = vec_dst->v_length;
        }
    }

    /* If the vector was indexed, find the indices */
    if (index_start != (char *) NULL) {
        /* Test for an attempt to index an undefined vector */
        if (vec_dst == (struct dvec *) NULL) {
            fprintf(cp_err,
                    "When creating a new vector, it cannot be indexed.\n");
            goto quit;
        }

        if (find_indices(index_start, vec_dst, p_dst_index) != 0) {
            txfree(line);
            return;
        }
        n_dst_index = vec_dst->v_numdims;
    } /* end of case that an indexing bracket '[' was found */

    /* Evaluate rhs */

    /* Just copy a vector. rhs has to be a valid existing vector name
       May be used to copy vectors with forbidden characters in their names
       into a vector with a valid name.*/
    if (cp_getvar("plainlet", CP_BOOL, NULL, 0)) {
        vec_src = vec_get(rhs);
        if (vec_src == (struct dvec *) NULL) {
            fprintf(cp_err, "Error: Can't evaluate \"%s\"\n", rhs);
            goto quit;
        }
    }
    /* KiCad special vectors: set "" around node name inside of vector
       v(/out1) -> v("/out1") */
    else if (strstr(rhs, "v(/")) {
        char *rhs2 = kivec(rhs);
        if (rhs2) {
            if ((names = ft_getpnames_from_string(
                rhs2, TRUE)) == (struct pnode*)NULL) {
                fprintf(cp_err, "Error: RHS \"%s\" invalid\n", rhs2);
                tfree(rhs2);
                goto quit;
            }
            if ((vec_src = ft_evaluate(names)) == (struct dvec*)NULL) {
                fprintf(cp_err, "Error: Can't evaluate \"%s\"\n", rhs);
                tfree(rhs2);
                goto quit;
            }
            tfree(rhs2);
        }
        else
            goto quit;
    } else {
        /* Evaluate the rhs expression as usual, math characters may not
         * be used in vec names, so the expression parser then will complain
         * about a syntax error.
         */

        if ((names = ft_getpnames_from_string(
            rhs, TRUE)) == (struct pnode*)NULL) {
            fprintf(cp_err, "Error: RHS \"%s\" invalid\n", rhs);
            goto quit;
        }
        if ((vec_src = ft_evaluate(names)) == (struct dvec*)NULL) {
            fprintf(cp_err, "Error: Can't evaluate \"%s\"\n", rhs);
            goto quit;
        }
    }

    if (vec_src && vec_src->v_link2) {
        fprintf(cp_err, "Warning: extra wildcard values ignored\n");
    }

    /* Fix-up dimension count and limit. Sometimes these are
     * not set properly. If not set, give the vector 1 dimension and ensure
     * the right length */
    if (vec_src->v_numdims < 1) {
        vec_src->v_numdims = 1;
    }
    if (vec_src->v_numdims == 1) {
        vec_src->v_dims[0] = vec_src->v_length;
    }

    if (vec_dst == (struct dvec *) NULL) {
        /* p is not an existing vector. So make a new one equal to vec_src
         * in all ways, except enforce that it is a permanent vector. */
        vec_dst = dvec_alloc(copy(vec_name),
                vec_src->v_type,
                vec_src->v_flags | VF_PERMANENT,
                vec_src->v_length, NULL);

        copy_vector_data(vec_dst, vec_src);
        if (tplot) {
            struct plot *cplot = plot_cur;

            plot_cur = tplot;
            vec_new(vec_dst);
            plot_cur = cplot;
        } else {
            vec_new(vec_dst); /* Add to current plot */
        }
        cp_addkword(CT_VECTOR, vec_dst->v_name);
    } /* end of case of new vector */
    else {
        /* Existing vector.*/

        if (n_dst_index == 0) {
            /* Not indexed, so make equal to source vector as if it
             * was a new vector, except reuse the allocation if it
             * is the same type (real/complex) and the allocation size
             * is sufficient but not too large (>2X) . */
            if (isreal(vec_dst) == isreal(vec_src) &&
                    vec_dst->v_alloc_length >= vec_src->v_length &&
                    vec_dst->v_alloc_length <= 2 * vec_src->v_length) {
                vec_dst->v_length = vec_src->v_length;
                copy_vector_data(vec_dst, vec_src);
            }
            else { /* Something not OK, so free and allocate again */
                int n_elem_alloc = vec_src->v_alloc_length;
                if (isreal(vec_dst)) {
                    tfree(vec_dst->v_realdata);
                }
                else { /* complex */
                    tfree(vec_dst->v_compdata);
                }
                if (isreal(vec_src)) {
                    vec_dst->v_realdata = TMALLOC(double, n_elem_alloc);
                }
                else { /* complex source */
                    vec_dst->v_compdata = TMALLOC(ngcomplex_t, n_elem_alloc);
                }

                /* Make the destination vector the right data type. A few
                 * extra () added to keep some compilers from warning. */
                vec_dst->v_flags = (short int) (
                        ((int) vec_dst->v_flags & ~(VF_REAL | VF_COMPLEX)) |
                        ((int) vec_src->v_flags & (VF_REAL | VF_COMPLEX)));
                vec_dst->v_alloc_length = vec_src->v_alloc_length;
                vec_dst->v_length = vec_src->v_length;
                copy_vector_data(vec_dst, vec_src);
            }
        }
        /* Else indexed. In this case, the source data must fit the indexed
         * range */
        else {
            {
                int n_dst_elem = 1;
                int i;
                for (i = 0; i < n_dst_index; ++i) {
                    index_range_t *p_range_cur = p_dst_index + i;
                    n_dst_elem *= p_range_cur->high - p_range_cur->low + 1;
                }

                /* Check # elem required vs available */
                if (n_dst_elem != vec_src->v_length) {
                    const int v_length = vec_src->v_length;
                    const bool f_1 = v_length == 1;
                    (void) fprintf(cp_err, "Data for an index vector must "
                            "fit exactly. The indexed range required %d "
                            "element%s to fill it, but there %s %d "
                            "element%s supplied.\n",
                            n_dst_elem, n_dst_elem == 1 ? "" : "s",
                            f_1 ? "was" : "were", v_length, f_1 ? "" : "s");
                    goto quit;
                }
            }

            /* Real source data can be put into a complex destination,
             * but the other way around is not possible */
            if (isreal(vec_dst) && iscomplex(vec_src)) {
                (void) fprintf(cp_err, "Complex data cannot be used "
                        "to fill an array of real data.\n");
                goto quit;
            }

            /* OK to copy, so copy */
            copy_vector_data_with_stride(vec_dst, vec_src,
                    n_dst_index, p_dst_index);
        } /* end of indexed vector */
    } /* end of existing vector */

    vec_dst->v_minsignal = 0.0; /* How do these get reset ??? */
    vec_dst->v_maxsignal = 0.0;
    vec_dst->v_scale = vec_src->v_scale;

quit:
    /* va: garbage collection for vec_src, if ft_evaluate() created a
     * new vector while evaluating pnode `names' */
    if (names != (struct pnode *) NULL) {
        if (!names->pn_value && vec_src) {
            vec_free(vec_src);
        }
        /* frees also vec_src, if pnode `names' is simple value */
        free_pnode(names);
    }
    txfree(line);
} /* end of function com_let */



/* Process indexing portion of a let command. On entry, s is the address
 * of the first byte after the first opening index bracket */
static int find_indices(char *s, const struct dvec *vec_dst,
        index_range_t *p_index)
{
    const int v_numdims_dst = vec_dst->v_numdims;
    const int * const v_dims_dst = vec_dst->v_dims;
    int dim_cur = 0; /* current dimension being set */


    /* Can be either comma-separated or individual dimensions */
    if (strchr(s, ',') != 0) { /* has commas */
        char *p_end;
        while ((p_end = strchr(s, ',')) != (char *) NULL) {
            *p_end = '\0';
            if (dim_cur == v_numdims_dst) {
                (void) fprintf(cp_err, "Too many dimensions given.\n");
                return -1;
            }
            if (get_index_values(s, v_dims_dst[dim_cur],
                    p_index + dim_cur) != 0) {
                (void) fprintf(cp_err, "Dimension ranges "
                        "for dimension %d could not be found.\n",
                        dim_cur + 1);
                return -1;
            }
            ++dim_cur;
            s = p_end + 1; /* after (former) comma */
        } /* end of loop over comma-separated indices */

        /* Must be one more index ending with a bracket */
        if ((p_end = strchr(s, ']')) == (char *) NULL) {
            (void) fprintf(cp_err,
                    "Final dimension was not found.\n");
            return -1;
        }

        *p_end = '\0';
        if (dim_cur == v_numdims_dst) {
            (void) fprintf(cp_err,
                    "Final dimension exceeded maximum number.\n");
            return -1;
        }
        if (get_index_values(s, v_dims_dst[dim_cur],
                p_index + dim_cur) != 0) {
            (void) fprintf(cp_err, "Dimension ranges "
                    "for last dimension (%d) could not be found.\n",
                    dim_cur + 1);
            return -1;
        }
        ++dim_cur;
        s = p_end + 1;

        /* Only white space is allowed after closing brace */
        if (*(s = skip_ws(s)) != '\0') {
            (void) fprintf(cp_err, "Invalid text was found "
                    "after dimension data for vector: \"%s\".\n",
                    s);
            return -1;
        }
    } /* end of case x[ , , ] */
    else { /* x[][][] */
        char *p_end;
        while ((p_end = strchr(s, ']')) != (char *) NULL) {
            *p_end = '\0';
            if (dim_cur == v_numdims_dst) {
                (void) fprintf(cp_err, "Too many dimensions given. "
                        "Only %d are present.\n", v_numdims_dst);
                return -1;
            }
            if (get_index_values(s, v_dims_dst[dim_cur],
                    p_index + dim_cur) != 0) {
                (void) fprintf(cp_err, "Dimension ranges "
                        "for dimension %d could not be found.\n",
                        dim_cur + 1);
                return -1;
            }
            ++dim_cur;
            s = p_end + 1; /* after (former) ']' */
            if (*(s = skip_ws(s)) == '\0') { /* reached end */
                break;
            }

            /* Not end of expression, so must be '[' */
            if (*s != '[') {
                (void) fprintf(cp_err, "Dimension bracket '[' "
                        "for dimension %d could not be found.\n",
                        dim_cur + 1);
                return -1;
            }
            s++; /* past '[' */
        } /* end of loop over individual bracketed entries */

        if (dim_cur == 0) {
            /* Did not find a single ']' in the string */
            (void) fprintf(cp_err, "The ']' for dimension 1 "
                    "could not be found.\n");
            return -1;
        }
    } /* end of case x[][][][] */

    /* Finalize dimensions. There must be the same number or one less than
     * the number of dimensions of the vector. For the special case of one
     * less, the final dimension is set to the full range of the last
     * dimension. Note that checks for too many dimensions have already
     * been performed while the index information was found. */
    if (dim_cur != v_numdims_dst) { /* special case or error */
        if (dim_cur == v_numdims_dst - 1) { /* special case */
            index_range_t * const p_index_last = p_index + dim_cur;
            p_index_last->low = 0;
            p_index_last->high = vec_dst->v_dims[dim_cur] - 1;
        }
        else {
            (void) fprintf(cp_err, "Error: Only %d dimensions "
                    "were supplied, but %d are needed. The last dimension "
                    "may be omitted, in which case it will default to the "
                    "full range of that dimension.\n",
                    dim_cur, v_numdims_dst);
        }
    }

    return 0;
} /* end of function find_indices */



/* Convert expresion expr -> low and high ranges equal or
 * expression expr1 : epr2 -> low = expr1 and high = expr2.
 * Values are tested to ensure they are positive and that the low
 * value does not exceed the high value.
 *
 * If expr1 is whitespace or empty, it defaults to 0. For high, the
 * largest possible values is used.
 */
static int get_index_values(char *s, int n_elem_this_dim,
        index_range_t *p_range)
{
    char *p_colon;
    if ((p_colon = strchr(s, ':')) == (char *) NULL) { /* One expression */
        if (get_one_index_value(s, &p_range->low) != 0) {
            (void) fprintf(cp_err, "Error getting index.\n");
            return -1;
        }
        p_range->high = p_range->low;
    }
    else { /* l:h. If l defaults to 0 and h to dim size - 1 */
        *p_colon = '\0';
        {
            const int rc = get_one_index_value(s, &p_range->low);
            if (rc != 0) {
                if (rc < 0) { /* error */
                    (void) fprintf(cp_err, "Error getting low range.\n");
                    return -1;
                }
                /* +1 -> Else use default */
                p_range->low = 0;
            }
        }
        s = p_colon + 1; /* past (former) colon */
        {
            const int rc = get_one_index_value(s, &p_range->high);
            if (rc != 0) {
                if (rc < 0) { /* error */
                    (void) fprintf(cp_err, "Error getting high range.\n");
                    return -1;
                }
                /* +1 -> Else use default */
                p_range->high = n_elem_this_dim - 1;
            }
        }

        /* Ensure ranges given were valid */
        if (p_range->low > p_range->high) {
            (void) fprintf(cp_err, "Error: low range (%d) is greater "
                    "than high range (%d).\n",
                    p_range->low, p_range->high);
            return -1;
        }
        if (p_range->high >= n_elem_this_dim) {
            (void) fprintf(cp_err, "Error: high range (%d) exceeds "
                    "the maximum value (%d).\n",
                    p_range->high, n_elem_this_dim - 1);
            return -1;
        }
    }
    return 0;
} /* end of function get_index_values */



/* Get an index value
 *
 * Return codes
 * +1: String empty or all whitespace
 * 0: Normal
 * -1: Error
 */
int get_one_index_value(const char *s, int *p_index)
{
    /* Test for a string of whitespace */
    if (*(s = skip_ws(s)) == '\0') {
        return +1;
    }

    /* Parse the expression */
    struct pnode * const names = ft_getpnames_from_string(s, TRUE);
    if (names == (struct pnode *) NULL) {
        (void) fprintf(cp_err, "Unable to parse index expression.\n");
        return -1;
    }

    /* Evaluate the parsing */
    struct dvec * const t = ft_evaluate(names);
    if (t == (struct dvec *) NULL) {
        (void) fprintf(cp_err, "Unable to evaluate index expression.\n");
        free_pnode_x(names);
        return -1;
    }

    int xrc = 0;
    if (t->v_link2 || t->v_length != 1 || !t->v_realdata) {
        fprintf(cp_err, "Index expression is not a real scalar.\n");
        xrc = -1;
    }
    else {
        const int index = (int) floor(t->v_realdata[0] + 0.5);
        if (index < 0) {
            printf("Negative index (%d) is not allowed.\n", index);
            xrc = -1;
        }
        else { /* index found ok */
            *p_index = index;
        }
    }

    /* Free resources */
    if (names->pn_value != (struct dvec *) NULL) {
        /* allocated value given to t */
        vec_free_x(t);
    }
    free_pnode_x(names);

    return xrc;
} /* end of function get_one_index_value */



/* Copy vector data and its metadata */
static void copy_vector_data(struct dvec *vec_dst,
        const struct dvec *vec_src)
{
    const size_t length = (size_t) vec_src->v_length;
    int n_dim = vec_dst->v_numdims = vec_src->v_numdims;
    (void) memcpy(vec_dst->v_dims, vec_src->v_dims,
            (size_t) n_dim * sizeof(int));
    if (isreal(vec_src)) {
        (void) memcpy(vec_dst->v_realdata, vec_src->v_realdata,
              length * sizeof(double));
    }
    else {
        (void) memcpy(vec_dst->v_compdata, vec_src->v_compdata,
              length * sizeof(ngcomplex_t));
    }
} /* end of function copy_vector_data */



/* Copy vector data and its metadata using stride info */
static void copy_vector_data_with_stride(struct dvec *vec_dst,
        const struct dvec *vec_src,
        int n_dim, const index_range_t *p_range)
{
    /* Offsets and related expressions at different levels of indexing
     * given in elements
     *
     * Example
     * Dimensions:        4
     * Dimension extents: 10  X   8  X   100    X   5
     * Selected ranges:   2:5 X 3:4  X  20:30  X   3:4
     * Strides:          4000,  500,      5,        1
     * Min offsets:      8000, 1500,    100,        3 -- offset to 1st
     *                                                  element of range
     * Cur cum offsets:  8000, 9500,   9600,     9603 (initial)
     * Cur index:           2,    3,     20,        X (initial)
     *
     * Note that the strides are built from the highest dimension,
     * which always has stride 1, backwards.
     */
    int p_stride_level[MAXDIMS];
                            /* Stride changing index by 1 at each level */
    int p_offset_level_min[MAXDIMS]; /* Offset to 1st elem at level */

    /* Current cumulative offset at each level. A -1 index is created
     * to handle the case of a single dimension more uniformly */
    int p_offset_level_cum_full[MAXDIMS + 1];
    int *p_offset_level_cum = p_offset_level_cum_full + 1;

    int p_index_cur[MAXDIMS]; /* Current range value at each level */

    {
        const int index_max = n_dim - 1;
        p_stride_level[index_max] = 1;
        int *p_dim_ext = vec_dst->v_dims;
        int i;
        for (i = n_dim - 2; i >= 0; --i) {
            const int i1 = i + 1;
            p_stride_level[i] = p_stride_level[i1] * p_dim_ext[i1];
        }
    }

    /* Initialize the minimum offsets, cumulative current offsets, and
     * current index based on ranges and strides */
    {
        const int low_cur = p_index_cur[0] = p_range[0].low;
        p_offset_level_cum[0] = p_offset_level_min[0] =
                low_cur * p_stride_level[0];
    }

    {
        int i;
        for (i = 1; i < n_dim; ++i) {
            const int low_cur = p_index_cur[i] = p_range[i].low;
            p_offset_level_cum[i] = p_offset_level_cum[i - 1] +
                    (p_offset_level_min[i] = low_cur * p_stride_level[i]);
        }
    }

    /* There are three cases to consider:
     *  1) real dst <- real src
     *  2) complex dst <- complex src
     *  3) complex dst <- real src
     *
     * The first two can copy blocks at the highest dimesion and the can
     * be combined by generalizing to the data size (sizeof(double) or
     * sizeof(ngcomplex_t)) and offset of the data array. The third one
     * must be assigned element by element with 0's given to the imaginary
     * part of the data.
     */

    if (isreal(vec_src) && iscomplex(vec_dst)) {
        /* complex dst <- real src */
        int n_elem_topdim; /* # elements copied in top (stride 1) dimension */
        ngcomplex_t *p_vec_data_dst = vec_dst->v_compdata;
                                    /* Location of data in dvec struct */
        double *p_vec_data_src = vec_src->v_realdata;
                                    /* Location of data in dvec struct */

        {
            const int index_max = n_dim - 1;
            const index_range_t * const p_range_max = p_range + index_max;
            n_elem_topdim = p_range_max->high - p_range_max->low + 1;
        }

        /* Copy all data. Each loop iteration copies all of the elements
         * at the highest dimension (which are contiguous). On entry to
         * the loop, the arrays are initialized so that the first element
         * can be copied, and they are updated in each iteration to
         * process the next element. Note that if this function is called,
         * there will always be at least one element to copy, so it
         * is always safe to copy then check for the end of data. */
        {
            const int n_cpy = n_dim - 1; /* index where copying done */
            const double *p_vec_data_src_end = p_vec_data_src +
                    vec_src->v_length; /* end of copying */
            for ( ; ; ) {
                /* Copy the data currently being located by the cumulative
                 * offset and the source location */
                {
                    ngcomplex_t *p_dst_cur = p_vec_data_dst +
                            p_offset_level_cum[n_cpy];
                    ngcomplex_t *p_dst_end = p_dst_cur + n_elem_topdim;
                    for ( ; p_dst_cur < p_dst_end;
                            ++p_dst_cur, ++p_vec_data_src) {
                        p_dst_cur->cx_real = *p_vec_data_src;
                        p_dst_cur->cx_imag = 0.0;
                    }
                }

                /* Test for end of source data and exit if reached */
                if (p_vec_data_src == p_vec_data_src_end) {
                    break; /* Copy is complete */
                }

                /* Move to the next destination location. Since the loop
                 * was not exited yet, it must exist */
                {
                    int level_cur = n_cpy;

                    /* Move back to the first dimension that is not at its
                     * last element */
                    while (p_index_cur[level_cur] ==
                            p_range[level_cur].high) {
                        --level_cur;
                    }

                    /* Now at the first dimension level that is not full.
                     * Increment here and reset the highe ones to their
                     * minimum values to "count up." */
                    ++p_index_cur[level_cur];
                    p_offset_level_cum[level_cur] +=
                            p_stride_level[level_cur];
                    for (++level_cur; level_cur <= n_cpy; ++level_cur) {
                        p_index_cur[level_cur] = p_range[level_cur].low;
                        p_offset_level_cum[level_cur] =
                                p_offset_level_cum[level_cur - 1] +
                                p_offset_level_min[level_cur];
                    }
                } /* end of block updating destination */
            } /* end of loop copying from source to destination */
        } /* end of block */
    } /* end of case both real or complex */
    else { /* Both real or complex (complex src and real dst not allowed) */
        int n_byte_elem; /* Size of element */
        int n_elem_topdim; /* # elements copied in top (stride 1) dimension */
        int n_byte_topdim; /* contiguous bytes */
        void *p_vec_data_dst; /* Location of data in dvec struct */
        void *p_vec_data_src; /* Location of data in dvec struct */

        {
            const int index_max = n_dim - 1;
            const index_range_t * const p_range_max = p_range + index_max;
            n_elem_topdim = p_range_max->high - p_range_max->low + 1;
        }

        if (isreal(vec_src)) { /* Both real */
            n_byte_elem = (int) sizeof(double);
            n_byte_topdim = n_elem_topdim * (int) sizeof(double);
            p_vec_data_dst = vec_dst->v_realdata;
            p_vec_data_src = vec_src->v_realdata;
        }
        else {
            n_byte_elem = (int) sizeof(ngcomplex_t);
            n_byte_topdim = n_elem_topdim * (int) sizeof(ngcomplex_t);
            p_vec_data_dst = vec_dst->v_compdata;
            p_vec_data_src = vec_src->v_compdata;
        }

        /* Add the offset of the top dimension to all of the lower ones
         * since it will always be added when copying */
        {
            int i;
            const int n_max = n_dim - 1;
            int offset_top = p_range[n_max].low;
            p_offset_level_cum[-1] = offset_top;
            for (i = 0; i < n_max; ++i) {
                p_offset_level_cum[i] += offset_top;
            }
        }

        /* Because the copies are being done in terms of bytes rather
         * than complex data elements or real data elements, convert
         * the strides and offsets from elements to bytes */
        {
            p_offset_level_cum[-1] *= n_byte_elem;
            int i;
            const int n_max = n_dim - 1;
            for (i = 0; i < n_max; i++) {
                p_stride_level[i] *= n_byte_elem;
                p_offset_level_min[i] *= n_byte_elem;
                p_offset_level_cum[i] *= n_byte_elem;
            }
        }

        /* Copy all data. Each loop iteration copies all of the elements
         * at the highest dimension (which are contiguous). On entry to
         * the loop, the arrays are initialized so that the first element
         * can be copied, and they are updated in each iteration to
         * process the next element. Note that if this function is called,
         * there will always be at least one element to copy, so it
         * is always safe to copy then check for the end of data. */
        {
            const int n_cpy = n_dim - 2; /* index where copying done */
            const void *p_vec_data_src_end = (char *) p_vec_data_src +
                    (size_t) (vec_src->v_length * n_byte_elem);
                                                        /* end of copying */
            for ( ; ; ) {
                /* Copy the data currently being located by the cumulative
                 * offset and the source location */
                (void) memcpy(
                        (char *) p_vec_data_dst + p_offset_level_cum[n_cpy],
                        p_vec_data_src,
                        (size_t) n_byte_topdim);

                /* Move to the next source data and exit the loop if
                 * the end is reached.
                 * NOTE: EXITING BEFORE UPDATING THE DESTINATION WILL
                 * PREVENT OVERRUNNING BUFFERS */
                if ((p_vec_data_src = (char *) p_vec_data_src +
                        n_byte_topdim) == p_vec_data_src_end) {
                    break; /* Copy is complete */
                }

                /* Move to the next destination location. Since the loop
                 * was not exited yet, it must exist */
                {
                    int level_cur = n_cpy;

                    /* Move back to the first dimension that is not at its
                     * last element */
                    while (p_index_cur[level_cur] ==
                            p_range[level_cur].high) {
                        --level_cur;
                    }

                    /* Now at the first dimension level that is not full.
                     * Increment here and reset the highe ones to their
                     * minimum values to "count up." */
                    ++p_index_cur[level_cur];
                    p_offset_level_cum[level_cur] +=
                            p_stride_level[level_cur];
                    for (++level_cur; level_cur <= n_cpy; ++level_cur) {
                        p_index_cur[level_cur] = p_range[level_cur].low;
                        p_offset_level_cum[level_cur] =
                                p_offset_level_cum[level_cur - 1] +
                                p_offset_level_min[level_cur];
                    }
                } /* end of block updating destination */
            } /* end of loop copying from source to destination */
        } /* end of block */
    } /* end of case both real or complex */
} /* end of function copy_vector_data_with_stride */

/* KiCad special vectors: set "" around node name 
   v(/out1) -> v("/out1") */
static char* kivec(char* rhs) {
    char *str1, *str2, *cont, *next, *newstr = NULL, *newstrc = NULL;
    next = cont = rhs;
    size_t rhslen = strlen(rhs);
    size_t ii = 0;

    /* How many "v(/" do we have in the line? */
    while ((str1 = strstr(cont, "v(/"))) {
        ii++;
        cont = str1 + 1;
    }

    cont = rhs;

    while ((str1 = strstr(cont, "v(/"))) {
        str2 = strchr(str1, ')');
        if (str2) {
            rhslen = rhslen + 2 * ii + 1;
            cont = str2;
            if (!newstr) {
                newstrc = newstr = TMALLOC(char, rhslen);
            }
            /* copy */
            while (next < str1 + 2)
                *newstrc++ = *next++;
            *newstrc++ = '\"';
            while (next < str2)
                *newstrc++ = *next++;
            *newstrc++ = '\"';
        }
        else {
            fprintf(stderr, "Error: Bad right hand side %s\n", rhs);
            tfree(newstr);
            return NULL;
        }
    }
    if (newstrc) {
        while (*next != '\0')
            *newstrc++ = *next++;
        *newstrc = '\0';
    }
    return newstr;
}

