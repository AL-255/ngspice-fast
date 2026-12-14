/**********
Copyright 1990 Regents of the University of California.  All rights reserved.
Author: 1985 Wayne A. Christopher, U. C. Berkeley CAD Group
Modified: 2000 AlansFixes
**********/

/*------------------------------------------------------------------------------
 * encapsulated string assembly in translate() and finishLine()
 *   this string facility (bxx_buffer) mainly abstracts away buffer allocation.
 *   this fixes a buffer overflow in finishLine, caused by lengthy descriptions
 *   of the kind:
 *     B1  1 2  I=v(1)+v(2)+v(3)+...
 * Larice, 22nd Aug 2009
 *----------------------------------------------------------------------------*/

/*------------------------------------------------------------------------------
 * Added changes supplied by by H.Tanaka with some tidy up of comments, debug
 * statements, and variables. This fixes a problem with nested .subsck elements
 * that accessed .model lines. Code not ideal, but it seems to work okay.
 * Also took opportunity to tidy a few other items (unused variables etc.), plus
 * fix a few spelling errors in the comments, and a memory leak.
 * SJB 25th March 2005
 *----------------------------------------------------------------------------*/

/*------------------------------------------------------------------------------
 * re-written by SDB during 4.2003 to enable SPICE2 POLY statements to be processed
 * properly.  This is particularly important for dependent sources, whose argument
 * list changes when POLY is used.
 * Major changes include:
 * -- Added lots of comments which (hopefully) elucidate the steps taken
 *    by the program during its processing.
 * -- Re-wrote translate, which does the processing of each card.
 * Please direct comments/questions/complaints to Stuart Brorson:
 * mailto:sdb@cloud9.net
 *-----------------------------------------------------------------------------*/

/*
 * Expand subcircuits. This is very spice-dependent. Bug fixes by Norbert
 * Jeske on 10/5/85.
 */

/*======================================================================*
 * Expand all subcircuits in the deck. This handles imbedded .subckt
 * definitions. The variables substart, subend, and subinvoke can be used
 * to redefine the controls used. The syntax is invariant though.
 * NOTE: the deck must be passed without the title line.
 * What we do is as follows: first make one pass through the circuit
 * and collect all of the subcircuits. Then, whenever a line that starts
 * with 'x' is found, copy the subcircuit associated with that name and
 * splice it in. A few of the problems: the nodes in the spliced-in
 * stuff must be unique, so when we copy it, append "subcktname:" to
 * each node. If we are in a nested subcircuit, use foo:bar:...:node.
 * Then we have to systematically change all references to the renamed
 * nodes. On top of that, we have to know how many args BJT's have,
 * so we have to keep track of model names.
 *======================================================================*/
/*#define TRACE*/
#include "ngspice/ngspice.h"
#include "ngspice/cpdefs.h"
#include "ngspice/ftedefs.h"
#include "ngspice/fteinp.h"
#include "ngspice/stringskip.h"
#include "ngspice/compatmode.h"
#include "ngspice/hash.h"

#include <stdarg.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef XSPICE
/* gtri - add - wbk - 11/9/90 - include MIF function prototypes */
#include "ngspice/mifproto.h"
/* gtri - end - wbk - 11/9/90 */
#endif

#include "subckt.h"
#include "variable.h"

#include "numparam/numpaif.h"

extern void line_free_x(struct card *deck, bool recurse);
extern int get_number_terminals(char* c);
extern void tprint(struct card* deck);

#define line_free(line, flag)                   \
    do {                                        \
        line_free_x(line, flag);                \
        line = NULL;                            \
    } while(0)



extern bool ft_batchmode;
struct subs;
struct bxx_buffer;
static struct card *doit(struct card *deck, wordlist *modnames);
static int translate(struct card *deck, struct subs *sss_invoked, char *formal, int flen,
		char *actual, char *scname, const char *subname, struct subs *subs,
		NGHASHPTR subs_hash, struct bxx_buffer *shared_buf,
		wordlist const *modnames);
static void finishLine(struct bxx_buffer *dst, char *src, char *scname);
static int settrans(struct subs *sss, char *formal, int flen, char *actual, const char *subname);
static int numnodes(const char* line, struct subs* subs, NGHASHPTR subs_hash);
static int  numdevs(char *s);
static wordlist *modtranslate(struct card *deck, char *subname, wordlist *new_modnames);
static void devmodtranslate(struct card *deck, char *subname, wordlist * const orig_modnames);
static struct card *inp_deckcopy_tail(struct card *deck, struct card **out_tail);

/* hash table to store the global nodes
 * For now its use is limited to avoid double entries in global_nodes[] */
static NGHASHPTR glonodes = NULL;
#define DUMMYDATA ((void *)42)

/*---------------------------------------------------------------------
 * table is used in settrans and translate_node_name -- it holds the netnames
 * used in the .subckt definition (t_old), and in the subcircuit invocation
 * (t_new).  The table ends when t_old is NULL.
 *--------------------------------------------------------------------*/
static __thread struct tab {
    const char *t_old;
    size_t t_old_len;
    char *t_new;
    size_t t_new_len;
    bool t_old_owned;
    bool t_new_owned;
} *table = NULL;
static __thread int table_cap = 0;


/*---------------------------------------------------------------------
 *  subs is the linked list which holds the .subckt definitions
 *  found during processing.
 *--------------------------------------------------------------------*/
struct subs {
    char *su_name;          /* The .subckt name. */
    char *su_args;          /* The .subckt arguments, space separated. */
    int su_numargs;
    char **su_formal;       /* Pre-tokenized formal netnames [0..su_numargs-1] */
    size_t *su_formal_len;  /* Lengths of su_formal[i] */
    bool su_has_models;     /* True if su_def contains any .model card */
    struct card *su_def;    /* Pointer to the .subckt definition. */
    struct subs *su_next;
};


/* orig_modnames is the list of original model names, modnames is the
 * list of translated names (i.e. after subckt expansion)
 */

static char start[32], sbend[32], invoke[32], model[32];

static void
collect_global_nodes(struct card *c)
{
    int num_global_nodes;

    /* hash table for global nodes */
    glonodes = nghash_init(NGHASH_MIN_SIZE);

    /* add 0 and null as global nodes */
    nghash_insert(glonodes, "0", DUMMYDATA);
#ifdef XSPICE
    nghash_insert(glonodes, "null", DUMMYDATA);
#endif
    num_global_nodes = 2; /* already two in hash table*/
    for (; c; c = c->nextcard)
        if (ciprefix(".global", c->line)) {
            char *s = c->line;
            s = nexttok(s);
            while (*s) {
                char *t = skip_non_ws(s);
                /* global node name */
                char *gnode =  copy_substring(s, t);
                /* insert only if not yet found in table */
                if (gnode && *gnode != '\0' && nghash_find(glonodes, gnode) == NULL) {
                    nghash_insert(glonodes, gnode, DUMMYDATA);
                }
                tfree(gnode);
                s = skip_ws(t);
            }
            num_global_nodes++;
#ifdef TRACE
            if (num_global_nodes == 3)
                fprintf(stderr, "***Global node option has been found.***\n");
            fprintf(stderr, "***Global node no.%d is %s.***\n", num_global_nodes, c->line);
#endif
            c->line[0] = '*'; /* comment it out */
        }
}


static void
free_global_nodes(void)
{
    nghash_free(glonodes, NULL, NULL);
}


/*-------------------------------------------------------------------
  inp_subcktexpand is the top level function which translates
  .subckts into mainlined code.   Note that there are several things
  we need to do:  1. Find all .subckt definitions & stick them
  into a list.  2. Find all subcircuit invocations (refdes X)
  and replace them with the .subckt definition stored earlier.
  3. Do parameter substitution.

  The algorithm is as follows:
  1.  Define some aliases for .subckt, .ends, etc.
  2.  First numparam pass: substitute paramterized tokens by
  intermediate values 1000000001 etc.
  3.  Make a list global_nodes[] of global nodes
  4.  Clean up parens around netnames
  5.  Call doit, which does the actual translation.
  6.  Second numparam pass: Do final substitution
  7.  Check the results & return.
  inp_subcktexpand takes as argument a pointer to deck, and
  it returns a pointer to the same deck after the new subcircuits
  are spliced in.
  -------------------------------------------------------------------*/
struct card *
inp_subcktexpand(struct card *deck) {
    extern double seconds(void);
    struct card *c;
    wordlist *modnames = NULL;

    if (!cp_getvar("substart", CP_STRING, start, sizeof(start)))
        strcpy(start, ".subckt");
    if (!cp_getvar("subend", CP_STRING, sbend, sizeof(sbend)))
        strcpy(sbend, ".ends");
    if (!cp_getvar("subinvoke", CP_STRING, invoke, sizeof(invoke)))
        strcpy(invoke, "x");
    if (!cp_getvar("modelcard", CP_STRING, model, sizeof(model)))
        strcpy(model, ".model");
    if (!cp_getvar("modelline", CP_STRING, model, sizeof(model)))
        strcpy(model, ".model");

//    tprint(deck);
    /*  deck has .control sections already removed, but not comments */
#ifdef TRACE
    fprintf(stderr, "Numparams is processing this deck:\n");
    for (c = deck; c; c = c->nextcard) {
        if (ciprefix("*", c->line))
            continue;
        fprintf(stderr, "%3d:%s\n", c->linenum, c->line);
    }
#endif

    nupa_signal(NUPADECKCOPY);
    if (newcompat.spe) {
        /* Make Spectre circuit temperature (`temp` -> `temper`) available inside
         * numparam subcircuit call parameter expressions (leaf devices/models
         * still evaluate `temper` dynamically via inp_parse_temper). */
        double sim_temp = 27.0;
        if (!cp_getvar("temp", CP_REAL, &sim_temp, 0))
            sim_temp = 27.0;
        for (c = deck; c; c = c->nextcard) {
            if (ciprefix(".temp", c->line)) {
                char *ts = skip_ws(c->line + 5);
                if (*ts == '=')
                    ts = skip_ws(ts + 1);
                char *endp = NULL;
                double v = strtod(ts, &endp);
                if (endp && endp != ts)
                    sim_temp = v;
            }
        }
        char temper_name[] = "temper";
        nupa_add_param(temper_name, sim_temp);
    }
    static int s_sub_prof = -1;
    if (s_sub_prof < 0)
        s_sub_prof = (getenv("NGSPICE_SETUP_PROF") != NULL) ? 1 : 0;
    double t_nc0 = s_sub_prof ? seconds() : 0.0;
    /* get the subckt names from the deck */
    for (c = deck; c; c = c->nextcard) {    /* first Numparam pass */
        if (ciprefix(".subckt", c->line)) {
                nupa_scan(c);
        }
    }

    /* now copy instances */
    for (c = deck; c; c = c->nextcard) {  /* first Numparam pass */
        if (*(c->line) == '*') {
            continue;
        }
        c->line = nupa_copy(c);
    }
    double t_nc1 = s_sub_prof ? seconds() : 0.0;

#ifdef TRACE
    fprintf(stderr, "Numparams transformed deck:\n");
    for (c = deck; c; c = c->nextcard) {
        if (ciprefix("*", c->line))
            continue;
        fprintf(stderr, "%3d:%s\n", c->linenum, c->line);
    }
#endif

    /* Get all the model names so we can deal with BJTs, etc.
     *  Stick all the model names into the doubly-linked wordlist modnames.
     */
    {
        int nest = 0;
        for (c = deck; c; c = c->nextcard) {

            if (ciprefix(".subckt", c->line))
                nest++;
            else if (ciprefix(".ends", c->line))
                nest--;
            else if (nest > 0)
                continue;

            if (ciprefix(model, c->line)) {
                char *s = nexttok(c->line);
                modnames = wl_cons(gettok(&s), modnames);
            }
        }
    }

#ifdef TRACE
    {
        wordlist *w;
        printf("Models found:\n");
        for (w = modnames; w; w = w->wl_next)
            printf("%s\n", w->wl_word);
    }
#endif

    /* Added by H.Tanaka to find global nodes */
    collect_global_nodes(deck);

    /* Let's do a few cleanup things... Get rid of ( ) around node lists... */
    for (c = deck; c; c = c->nextcard) {    /* iterate on lines in deck */

        char *s = c->line;

        if (*s == '*')           /* skip comment */
            continue;

        if (ciprefix(start, s)) {   /* if we find .subckt . . . */
#ifdef TRACE
            /* SDB debug statement */
            printf("In inp_subcktexpand, found a .subckt: %s\n", s);
#endif
            while (*s && *s != '(') /* search opening paren */
                s++;

            if (*s == '(') {
                int level = 0;
                do {
                    /* strip outer parens '(' ')', just the first pair */
                    if (*s == '('  &&  level++ == 0) {
                        *s = ' ';
                    }
                    if (*s == ')'  &&  --level == 0) {
                        *s = ' ';
                        break;
                    }
                } while(*s++);
            }
        } else if  (*s == '.') {
            continue;   /* skip .commands */
        } else {        /* any other line . . . */
            s = skip_non_ws(s);
            s = skip_ws(s);

            if (*s == '(') {
                int level = 0;
                do {
                    /* strip outer parens '(' ')', just the first pair, why ? */
                    if (*s == '('  &&  level++ == 0) {
                        *s = ' ';
                    }
                    if (*s == ')'  &&  --level == 0) {
                        *s = ' ';
                        break;
                    }
                } while(*s++);
            } /* if (*s == '(' . . . */
        } /* any other line */
    }   /*  for (c = deck . . . */

#ifdef TRACE
    /* SDB debug statement */
    printf("In inp_subcktexpand, about to call doit.\n");
#endif

    double t_do0 = s_sub_prof ? seconds() : 0.0;
    /* doit does the actual splicing in of the .subckt . . .  */
    deck = doit(deck, modnames);
    double t_do1 = s_sub_prof ? seconds() : 0.0;

    free_global_nodes();
    wl_free(modnames);

    /* Single pass: count lines in deck after expansion, verify no undefined
     * subckt invocations remain, and detect 'a' codemodels or '.meas ... param'. */
    bool has_a_dev = FALSE;
    bool has_meas_param = FALSE;
    dynMaxckt = 0;
    for (c = deck; c; c = c->nextcard) {
        dynMaxckt++;
        char c0 = c->line[0];
        if (c0 == '*')
            continue;
        if (ciprefix(invoke, c->line)) {
            fprintf(cp_err, "Error: unknown subckt: %s\n", c->line);
            fprintf(cp_err, "    in line no. %d from file %s\n", c->linenum_orig, c->linesource);

            nupa_signal(NUPAEVALDONE);
            FREE(table);
            table = NULL;
            table_cap = 0;
            return NULL;
        }
        if (c0 == 'a' || c0 == 'A')
            has_a_dev = TRUE;
        else if (c0 == '.' && ciprefix(".meas", c->line) && strstr(c->line, "param") != NULL)
            has_meas_param = TRUE;
    }

    bool is_inter = cp_getvar("interactive", CP_BOOL, NULL, 0);
    nupa_set_need_inst_symbols(!ft_batchmode || is_inter || has_a_dev || has_meas_param);

    double t_ev0 = s_sub_prof ? seconds() : 0.0;
    /* the NUMPARAM final line translation pass (compacting dead X/.ends/local-.param/* cards) */
    nupa_signal(NUPASUBDONE);
    {
        struct card *prev_c = NULL;
        struct card *next_c;
        bool allow_drop = !ft_ngdebug;
        for (c = deck; c; c = next_c) {
            next_c = c->nextcard;
            if (has_meas_param && c->line[0] == '.' &&
                ciprefix(".meas", c->line) && strstr(c->line, "param")) {
                prev_c = c;
                continue;
            }
            char cat = nupa_get_category(c->linenum);
            if (c->line[0] != '*' && cat != 'P' && cat != 'B' && cat != 'X' && cat != 'U') {
                prev_c = c;
                continue;
            }
            bool can_drop = FALSE;
            nupa_eval_and_check_drop(c, &can_drop);
            if (allow_drop && can_drop && (prev_c != NULL || next_c != NULL)) {
                if (prev_c)
                    prev_c->nextcard = next_c;
                else
                    deck = next_c;
                line_free_x(c, FALSE);
                dynMaxckt--;
            } else {
                prev_c = c;
            }
        }
    }
    double t_ev1 = s_sub_prof ? seconds() : 0.0;
    if (s_sub_prof)
        fprintf(stderr, "[SETUP_PROF] subckt_detail: nupa_copy=%.4fs pre_doit=%.4fs doit=%.4fs post_check=%.4fs nupa_eval=%.4fs\n",
                t_nc1 - t_nc0, t_do0 - t_nc1, t_do1 - t_do0, t_ev0 - t_do1, t_ev1 - t_ev0);

#ifdef TRACE
    fprintf(stderr, "Numparams converted deck:\n");
    for (c = deck; c; c = c->nextcard) {
        if (ciprefix("*", c->line))
            continue;
        fprintf(stderr, "%3d:%s\n", c->linenum, c->line);
    }
#endif

    /*nupa_list_params(stdout);*/
    nupa_copy_inst_dico();
    nupa_signal(NUPAEVALDONE);

    FREE(table);
    table = NULL;
    table_cap = 0;

    return (deck);  /* return the spliced deck.  */
}


static struct card *
find_ends(struct card *l)
{
    int nest = 1;

    while (l->nextcard) {

        if (ciprefix(sbend, l->nextcard->line)) /* found a .ends */
            nest--;
        else if (ciprefix(start, l->nextcard->line))  /* found a .subckt */
            nest++;

        if (!nest)
            break;

        l = l->nextcard;
    }

    return l;
}


#define MAXNEST 21
/*-------------------------------------------------------------------*/
/*  doit does the actual substitution of .subckts.                   */
/*  It takes two passes:  the first extracts .subckts                */
/*  and sticks pointer to them into the linked list sss.  It does    */
/*  the extraction recursively.  Then, it look for subcircuit        */
/*  invocations and substitutes the stored .subckt into              */
/*  the main circuit file.                                           */
/*  It takes as argument a pointer to the deck, and returns a        */
/*  pointer to the deck after the subcircuit has been spliced in.    */
/*-------------------------------------------------------------------*/
static struct card *
doit(struct card *deck, wordlist *modnames) {
    struct subs *sss = NULL;   /*  *sss temporarily hold decks to substitute  */
    int numpasses = MAXNEST;
    bool gotone;
    int error;

    /* Save all the old stuff... */
    struct subs *subs = NULL;
    wordlist *xmodnames = modnames;

#ifdef TRACE
    /* SDB debug statement */
    {
        struct card *c;
        printf("In doit, about to start first pass through deck.\n");
        for (c = deck; c; c = c->nextcard) {
            if (ciprefix("*", c->line))
                continue;
            printf("   %s\n", c->line);
        }
    }
#endif

    {
        /* First pass: xtract all the .subckts and stick pointers to them into sss.  */

        struct card *c = deck;
        struct card *prev_of_c = NULL;

        while (c) {
            if (ciprefix(sbend, c->line)) {  /* if line == .ends  */
                fprintf(cp_err, "Error: misplaced %s line: %s\n", sbend,
                        c->line);
                fprintf(cp_err, "    line no. %d from file %s \n",
                        c->linenum_orig, c->linesource);
                return (NULL);
            }

            if (ciprefix(start, c->line)) {  /* if line == .subckt  */

                struct card *prev_of_ends = find_ends(c);
                struct card *ends = prev_of_ends->nextcard;

                if (!ends) {
                    fprintf(cp_err, "Error: no %s line.\n", sbend);
                    fprintf(cp_err, "    in file %s \n",
                        c->linesource);
                    return (NULL);
                }

                /* c     points to the opening .subckt card */
                /* ends  points to the terminating .ends card */


                /*  Now put the .subckt definition found into sss  */

                {
                    char *s = c->line;

                    sss = TMALLOC(struct subs, 1);

                    s = nexttok(s);

                    sss->su_name = gettok(&s);
                    sss->su_args = copy(s);
                    sss->su_def = c->nextcard;

                    /* Pre-tokenize formal node arguments once using gettok() */
                    int fcap = 8;
                    int fn = 0;
                    char *fp = sss->su_args;
                    sss->su_formal = TMALLOC(char *, fcap);
                    sss->su_formal_len = TMALLOC(size_t, fcap);
                    for (;;) {
                        char *ftok = gettok(&fp);
                        if (!ftok)
                            break;
                        if (fn == fcap) {
                            fcap *= 2;
                            sss->su_formal = TREALLOC(char *, sss->su_formal, fcap);
                            sss->su_formal_len = TREALLOC(size_t, sss->su_formal_len, fcap);
                        }
                        sss->su_formal[fn] = ftok;
                        sss->su_formal_len[fn] = strlen(ftok);
                        fn++;
                    }
                    sss->su_numargs = fn;
                    sss->su_has_models = FALSE;
                }

                /* push `sss' onto the `subs' list */
                sss->su_next = subs;
                subs = sss;

                /* cut the whole .subckt ... .ends sequence from the deck chain */

                line_free_x(c, FALSE); /* drop the .subckt card */
                c = ends->nextcard;

                if (prev_of_c)
                    prev_of_c->nextcard = c;
                else
                    deck = c;

                ends->line[0] = '*'; /* comment the .ends card */
                ends->nextcard = NULL;

            } else {

                prev_of_c = c;
                c = c->nextcard;
            }
        }
    }


    /* At this point, sss holds the .subckt definition found, subs holds
     * all .subckt defs found, including this one
     */

    if (!subs)            /* we have found no subckts.  Just return.  */
        return (deck);

    /* Otherwise, expand sub-subcircuits recursively. */
    int n_subs = 0;
    for (sss = subs; sss; sss = sss->su_next) { /* iterate through the list of subcircuits */
        if ((sss->su_def = doit(sss->su_def, modnames)) == NULL)
            return (NULL);
        /* Strip pure comment cards once and detect whether su_def has any .model card */
        bool has_mod = FALSE;
        if (!ft_ngdebug) {
            struct card * prev_sc = NULL;
            struct card * sc = sss->su_def;
            while (sc) {
                struct card * next_sc = sc->nextcard;
                if (sc->line[0] == '*' && next_sc != NULL) {
                    char cat = nupa_get_category(sc->linenum);
                    if (cat == '?' || cat == '*') {
                        if (prev_sc)
                            prev_sc->nextcard = next_sc;
                        else
                            sss->su_def = next_sc;
                        line_free_x(sc, FALSE);
                        sc = next_sc;
                        continue;
                    }
                } else if (sc->line[0] == '.' && ciprefix(".model", sc->line)) {
                    has_mod = TRUE;
                }
                prev_sc = sc;
                sc = next_sc;
            }
        } else {
            for (struct card *sc = sss->su_def; sc; sc = sc->nextcard) {
                if (sc->line[0] == '.' && ciprefix(".model", sc->line)) {
                    has_mod = TRUE;
                    break;
                }
            }
        }
        sss->su_has_models = has_mod;
        n_subs++;
    }

    /* Build O(1) subcircuit lookup hash when many .subckts exist in scope */
    NGHASHPTR subs_hash = NULL;
    if (n_subs >= 8) {
        subs_hash = nghash_init((unsigned int)((n_subs * 4) / 3 + 16));
        for (sss = subs; sss; sss = sss->su_next) {
            if (nghash_find(subs_hash, sss->su_name) == NULL)
                nghash_insert(subs_hash, sss->su_name, sss);
        }
    }

#ifdef TRACE
    /* SDB debug statement */
    {
        struct card *c;
        printf("In doit, about to start second pass through deck.\n");
        for (c = deck; c; c = c->nextcard) {
            if (ciprefix("*", c->line))
                continue;
            printf("   %s\n", c->line);
        }
    }
#endif

    double scale;
    if (!cp_getvar("scale", CP_REAL, &scale, 0))
        scale = 1;

    error = 0;
    /* Second pass: do the replacements. */
    do {                    /*  while (!error && numpasses-- && gotone)  */
        struct card *c = deck;
        struct card *prev_of_c = NULL;
        gotone = FALSE;
        for (; c; prev_of_c = c, c = c->nextcard) {
            if (ciprefix(invoke, c->line)) {  /* found reference to .subckt (i.e. component with refdes X)  */

                /* Check if we have a contiguous run of X cards to expand in parallel */
                struct card *probe = c;
                int run_len = 0;
                while (probe && ciprefix(invoke, probe->line)) {
                    run_len++;
                    probe = probe->nextcard;
                }

                if (run_len >= 64) {
                    struct card **x_batch = TMALLOC(struct card *, run_len);
                    struct card *p = c;
                    for (int k = 0; k < run_len; k++, p = p->nextcard)
                        x_batch[k] = p;
                    struct card *after_run = p;

                    struct card **out_head = TMALLOC(struct card *, run_len);
                    struct card **out_tail = TMALLOC(struct card *, run_len);
                    ZERO(out_head, run_len * sizeof(struct card *));
                    ZERO(out_tail, run_len * sizeof(struct card *));
                    int *out_error = TMALLOC(int, run_len);
                    ZERO(out_error, run_len * sizeof(int));

                    gotone = TRUE;

#ifdef _OPENMP
                    int sub_nt = omp_get_max_threads();
#if defined(__aarch64__) && defined(__linux__)
                    if (sub_nt > 1 && run_len >= 512) {
                        extern void ngspice_arm64_ensure_big_first(void) __attribute__((weak));
                        extern int  ngspice_arm64_big_core_count(void) __attribute__((weak));
                        if (ngspice_arm64_ensure_big_first)
                            ngspice_arm64_ensure_big_first();
                        int big_cap = ngspice_arm64_big_core_count ? ngspice_arm64_big_core_count() : 10;
                        if (big_cap > 0 && sub_nt > big_cap) sub_nt = big_cap;
                    }
#endif
                    if (sub_nt > 16) sub_nt = 16;
                    if (run_len < 4096 && sub_nt > 8) sub_nt = 8;
#if defined(__aarch64__) && defined(__linux__)
                    #pragma omp parallel num_threads(sub_nt) if(sub_nt > 1 && run_len >= 512)
                    {
                        extern void ngspice_arm64_heal_thread_affinity(void) __attribute__((weak));
                        if (ngspice_arm64_heal_thread_affinity)
                            ngspice_arm64_heal_thread_affinity();
                        #pragma omp for schedule(guided, 64)
#else
                    #pragma omp parallel for num_threads(sub_nt) schedule(static, 256) if(sub_nt > 1 && run_len >= 512)
#endif
#endif
                    for (int k = 0; k < run_len; k++) {
                        struct card *xc = x_batch[k];
                        char *tofree, *tofree2 = NULL, *s_ptr, *args_start_ptr;
                        char scbuf_local[256];
                        char *scname_local;
                        tofree = s_ptr = copy(xc->line);

                        s_ptr = skip_ws(s_ptr);
                        {
                            const char *tok_s = s_ptr;
                            int paren = 0;
                            char ch;
                            while ((ch = *s_ptr) != '\0' && !isspace_c(ch)) {
                                if (ch == '(') paren++;
                                else if (ch == ')') paren--;
                                else if (ch == ',' && paren < 1) break;
                                s_ptr++;
                            }
                            size_t rlen = (size_t)(s_ptr - tok_s);
                            while (isspace_c(*s_ptr) || *s_ptr == ',')
                                s_ptr++;
                            args_start_ptr = s_ptr;
                            if (rlen < sizeof(scbuf_local)) {
                                memcpy(scbuf_local, tok_s, rlen);
                                scbuf_local[rlen] = '\0';
                                scname_local = scbuf_local;
                            } else {
                                tofree2 = scname_local = copy_substring(tok_s, tok_s + rlen);
                            }
                        }
                        while ((*scname_local == ' ') || (*scname_local == '\t') || (*scname_local == ':'))
                            scname_local++;

                        s_ptr = args_start_ptr + strlen(args_start_ptr);
                        if (s_ptr > args_start_ptr) {
                            s_ptr--;
                            while (s_ptr >= args_start_ptr && ((*s_ptr == ' ') || (*s_ptr == '\t')))
                                *s_ptr-- = '\0';
                            while (s_ptr >= args_start_ptr && (*s_ptr != ' ') && (*s_ptr != '\t'))
                                s_ptr--;
                            s_ptr++;
                        }

                        struct subs *call_sss = NULL;
                        if (subs_hash) {
                            call_sss = (struct subs *)nghash_find(subs_hash, s_ptr);
                        } else {
                            for (struct subs *cur_sss = subs; cur_sss; cur_sss = cur_sss->su_next) {
                                if (eq(cur_sss->su_name, s_ptr)) {
                                    call_sss = cur_sss;
                                    break;
                                }
                            }
                        }

                        if (call_sss && !call_sss->su_has_models) {
                            struct card *su_tail_local = NULL;
                            struct card *su_deck_local = inp_deckcopy_tail(call_sss->su_def, &su_tail_local);
                            if (!translate(su_deck_local, call_sss, call_sss->su_args, call_sss->su_numargs,
                                           args_start_ptr, scname_local, call_sss->su_name, subs, subs_hash, NULL, modnames))
                                out_error[k] = 1;

                            out_head[k] = su_deck_local;
                            out_tail[k] = su_tail_local;
                        }

                        tfree(tofree);
                        if (tofree2)
                            tfree(tofree2);
                    }
#if defined(_OPENMP) && defined(__aarch64__) && defined(__linux__)
                    }
#endif

                    struct card *link_curr = prev_of_c;
                    for (int k = 0; k < run_len; k++) {
                        struct card *xc = x_batch[k];
                        if (out_error[k])
                            error = 1;

                        if (out_head[k]) {
                            xc->line[0] = '*';
                            xc->nextcard = out_head[k];
                            if (link_curr)
                                link_curr->nextcard = xc;
                            else
                                deck = xc;
                            link_curr = out_tail[k];
                        } else {
                            /* Fallback: expand serially */
                            char *tofree, *tofree2 = NULL, *s_ptr, *args_start_ptr;
                            char scbuf_local[256];
                            char *scname_local;
                            tofree = s_ptr = copy(xc->line);
                            s_ptr = skip_ws(s_ptr);
                            {
                                const char *tok_s = s_ptr;
                                int paren = 0;
                                char ch;
                                while ((ch = *s_ptr) != '\0' && !isspace_c(ch)) {
                                    if (ch == '(') paren++;
                                    else if (ch == ')') paren--;
                                    else if (ch == ',' && paren < 1) break;
                                    s_ptr++;
                                }
                                size_t rlen = (size_t)(s_ptr - tok_s);
                                while (isspace_c(*s_ptr) || *s_ptr == ',')
                                    s_ptr++;
                                args_start_ptr = s_ptr;
                                if (rlen < sizeof(scbuf_local)) {
                                    memcpy(scbuf_local, tok_s, rlen);
                                    scbuf_local[rlen] = '\0';
                                    scname_local = scbuf_local;
                                } else {
                                    tofree2 = scname_local = copy_substring(tok_s, tok_s + rlen);
                                }
                            }
                            while ((*scname_local == ' ') || (*scname_local == '\t') || (*scname_local == ':'))
                                scname_local++;
                            s_ptr = args_start_ptr + strlen(args_start_ptr);
                            if (s_ptr > args_start_ptr) {
                                s_ptr--;
                                while (s_ptr >= args_start_ptr && ((*s_ptr == ' ') || (*s_ptr == '\t')))
                                    *s_ptr-- = '\0';
                                while (s_ptr >= args_start_ptr && (*s_ptr != ' ') && (*s_ptr != '\t'))
                                    s_ptr--;
                                s_ptr++;
                            }

                            struct subs *call_sss = subs_hash ? (struct subs *)nghash_find(subs_hash, s_ptr) : NULL;
                            if (!call_sss) {
                                for (call_sss = subs; call_sss; call_sss = call_sss->su_next) {
                                    if (eq(call_sss->su_name, s_ptr)) break;
                                }
                            }

                            if (call_sss) {
                                struct card *su_tail_local = NULL;
                                struct card *su_deck_local = inp_deckcopy_tail(call_sss->su_def, &su_tail_local);
                                if (call_sss->su_has_models)
                                    modnames = modtranslate(su_deck_local, scname_local, modnames);
                                if (!translate(su_deck_local, call_sss, call_sss->su_args, call_sss->su_numargs,
                                               args_start_ptr, scname_local, call_sss->su_name, subs, subs_hash, NULL, modnames))
                                    error = 1;
                                xc->line[0] = '*';
                                xc->nextcard = su_deck_local;
                                if (link_curr)
                                    link_curr->nextcard = xc;
                                else
                                    deck = xc;
                                link_curr = su_tail_local;
                            } else {
                                if (link_curr)
                                    link_curr->nextcard = xc;
                                else
                                    deck = xc;
                                link_curr = xc;
                            }
                            tfree(tofree);
                            if (tofree2)
                                tfree(tofree2);
                        }
                    }

                    if (link_curr)
                        link_curr->nextcard = after_run;
                    c = link_curr ? link_curr : deck;
                    prev_of_c = link_curr;

                    FREE(x_batch);
                    FREE(out_head);
                    FREE(out_tail);
                    FREE(out_error);
                    continue;
                }

                char *tofree, *tofree2 = NULL, *s, *args_start;
                char scbuf[256];
                char *scname;

                gotone = TRUE;
                tofree = s = copy(c->line);       /*  s holds copy of component line  */

                /* Extract refdes token into scbuf (or heap if >= 256) and save args_start */
                s = skip_ws(s);
                {
                    const char *tok_s = s;
                    int paren = 0;
                    char ch;
                    while ((ch = *s) != '\0' && !isspace_c(ch)) {
                        if (ch == '(') paren++;
                        else if (ch == ')') paren--;
                        else if (ch == ',' && paren < 1) break;
                        s++;
                    }
                    size_t rlen = (size_t)(s - tok_s);
                    while (isspace_c(*s) || *s == ',')
                        s++;
                    args_start = s;
                    if (rlen < sizeof(scbuf)) {
                        memcpy(scbuf, tok_s, rlen);
                        scbuf[rlen] = '\0';
                        scname = scbuf;
                    } else {
                        tofree2 = scname = copy_substring(tok_s, tok_s + rlen);
                    }
                }
                while ((*scname == ' ') || (*scname == '\t') || (*scname == ':'))
                    scname++;

                /*  Now set s to point to last non-space chars in line (i.e.
                 *   the name of the model invoked
                 */
                s = args_start + strlen(args_start);
                if (s > args_start) {
                    s--;
                    while (s >= args_start && ((*s == ' ') || (*s == '\t')))
                        *s-- = '\0';
                    while (s >= args_start && (*s != ' ') && (*s != '\t'))
                        s--;
                    s++;
                }

                /* Look up .subckt name invoked */
                if (subs_hash) {
                    sss = (struct subs *)nghash_find(subs_hash, s);
                } else {
                    for (sss = subs; sss; sss = sss->su_next)
                        if (eq(sss->su_name, s))
                            break;
                }


                /* At this point, sss points to the .subckt invoked,
                 * and scname points to the netnames
                 * involved.
                 */


                /* If no .subckt is found, don't complain -- this might be an
                 * instance of a subckt that is defined above at higher level.
                 */
                if (sss) {
                    struct card *su_tail = NULL;
                    struct card *su_deck = inp_deckcopy_tail(sss->su_def, &su_tail);
                    bool binned = FALSE;
                    /* If we have modern PDKs, we have to reduce the amount of memory required.
                       We try to reduce the models to the one really used.
                       Otherwise su_deck is full of unused binning models.*/
                    if (sss->su_has_models && (newcompat.hs || newcompat.spe) && c->w > 0 && c->l > 0) {
                        binned = TRUE;
                        /* extract wmin, wmax, lmin, lmax */
                        struct card* new_deck = su_deck;
                        struct card* prev = NULL;
                        while (su_deck) {
                            if (!ciprefix(".model", su_deck->line)) {
                                prev = su_deck;
                                su_deck = su_deck->nextcard;
                                    continue;
                            }

                            char* curr_line = su_deck->line;
                            float fwmin, fwmax, flmin, flmax;
                            char *wmin = strstr(curr_line, " wmin=");
                            if (wmin) {
                                int err;
                                wmin = wmin + 6;
                                fwmin = (float)INPevaluate(&wmin, &err, 0);
                                if (err) {
                                    prev = su_deck;
                                    su_deck = su_deck->nextcard;
                                    continue;
                                }
                            }
                            else {
                                prev = su_deck;
                                su_deck = su_deck->nextcard;
                                continue;
                            }
                            char *wmax = strstr(curr_line, " wmax=");
                            if (wmax) {
                                int err;
                                wmax = wmax + 6;
                                fwmax = (float)INPevaluate(&wmax, &err, 0);
                                if (err) {
                                    prev = su_deck;
                                    su_deck = su_deck->nextcard;
                                    continue;
                                }
                            }
                            else {
                                prev = su_deck;
                                su_deck = su_deck->nextcard;
                                continue;
                            }

                            char* lmin = strstr(curr_line, " lmin=");
                            if (lmin) {
                                int err;
                                lmin = lmin + 6;
                                flmin = (float)INPevaluate(&lmin, &err, 0);
                                if (err) {
                                    prev = su_deck;
                                    su_deck = su_deck->nextcard;
                                    continue;
                                }
                            }
                            else {
                                prev = su_deck;
                                su_deck = su_deck->nextcard;
                                continue;
                            }
                            char* lmax = strstr(curr_line, " lmax=");
                            if (lmax) {
                                int err;
                                lmax = lmax + 6;
                                flmax = (float)INPevaluate(&lmax, &err, 0);
                                if (err) {
                                    prev = su_deck;
                                    su_deck = su_deck->nextcard;
                                    continue;
                                }
                            }
                            else {
                                prev = su_deck;
                                su_deck = su_deck->nextcard;
                                continue;
                            }

                            float csl = (float)scale * c->l;
                            /* scale by nf */
                            float csw = (float)scale * c->w / c->nf;
                            /*fprintf(stdout, "Debug: nf = %f\n", c->nf);*/
                            if (csl >= flmin && csl < flmax && csw >= fwmin && csw < fwmax) {
                                /* use the current .model card */
                                prev = su_deck;
                                su_deck = su_deck->nextcard;
                                continue;
                            }
                            else {
                                struct card* tmpcard = su_deck->nextcard;
                                line_free_x(prev->nextcard, FALSE);
                                su_deck = prev->nextcard = tmpcard;
                            }
                        }
                        su_deck = new_deck;
                    }

                    if (!su_deck) {
                        fprintf(stderr, "\nError: Could not find a model for device %s in subcircuit %s\n",
                            scname, sss->su_name);
                        controlled_exit(1);
                    }

                    struct card *rest_of_c = c->nextcard;

                    /* Now we have to replace this line with the
                     * macro definition.
                     */

                    /* Change the names of .models found in .subckts . . .  */
                    /* prepend the translated model names to the list `modnames' */
                    if (sss->su_has_models)
                        modnames = modtranslate(su_deck, scname, modnames);

                    /* now invoke translate, which handles the remainder of the
                     * translation.
                     */
                    if (!translate(su_deck, sss, sss->su_args, sss->su_numargs, args_start, scname, sss->su_name, subs, subs_hash, NULL, modnames))
                        error = 1;

                    /* Now splice the decks together. */
                    c->line[0] = '*'; /* comment the invocation */
                    c->nextcard = su_deck;
                    if (!binned && su_tail) {
                        c = su_tail;
                    } else {
                        c = su_deck;
                        while (c->nextcard)
                            c = c->nextcard;
                    }

                    c->nextcard = rest_of_c;
                }

                tfree(tofree);
                if (tofree2)
                    tfree(tofree2);
            }
        }
    } while (!error && numpasses-- && gotone);


    if (!numpasses) {
        fprintf(cp_err, "Error: infinite subckt recursion\n");
        error = 1;
    }

#ifdef TRACE
    /* Added by H.Tanaka to display converted deck */
    {
        struct card *c = deck;
        printf("Converted deck\n");
        for (; c; c = c->nextcard) {
            if (ciprefix("*", c->line))
                continue;
            printf("%s\n", c->line);
        }
    }
    {
        wordlist *w = modnames;
        printf("Models:\n");
        for (; w; w = w->wl_next)
            printf("%s\n", w->wl_word);
    }
#endif

    wl_delete_slice(modnames, xmodnames);

    if (subs_hash)
        nghash_free(subs_hash, NULL, NULL);

    if (error)
        return NULL;    /* error message already reported; should free() */


    while (subs) {
        struct subs *rest = subs->su_next;
        int fi;

        for (fi = 0; fi < subs->su_numargs; fi++)
            tfree(subs->su_formal[fi]);
        FREE(subs->su_formal);
        FREE(subs->su_formal_len);
        tfree(subs->su_name);
        tfree(subs->su_args);
        line_free(subs->su_def, TRUE);
        tfree(subs);

        subs = rest;
    }

    return (deck);
}


/*-------------------------------------------------------------------*/
/* Copy a deck, including the actual lines, returning tail in *out_tail */
/*-------------------------------------------------------------------*/
static struct card *
inp_deckcopy_tail(struct card *deck, struct card **out_tail)
{
    struct card *d = NULL, *nd = NULL;

    while (deck) {
        if (nd) {
            d->nextcard = TMALLOC(struct card, 1);
            d = d->nextcard;
        } else {
            nd = d = TMALLOC(struct card, 1);
        }
        d->linenum = deck->linenum;
        d->linenum_orig = deck->linenum_orig;
        d->compmod = deck->compmod;
        d->linesource = deck->linesource;
        d->w = deck->w;
        d->l = deck->l;
        d->nf = deck->nf;
        if (deck->line) {
            size_t llen = strlen(deck->line) + 1;
            d->line = TMALLOC(char, llen);
            memcpy(d->line, deck->line, llen);
        }
        if (deck->error)
            d->error = copy(deck->error);
        if (deck->actualLine)
            d->actualLine = inp_deckcopy_tail(deck->actualLine, NULL);
        deck = deck->nextcard;
    }
    if (out_tail)
        *out_tail = d;
    return (nd);
}

struct card * inp_deckcopy(struct card *deck) {
    return inp_deckcopy_tail(deck, NULL);
}

/*
 * Copy a deck, without the ->actualLine lines, without comment lines, and
 * without .control section(s).
 * First line is always copied (except being .control).
 */
struct card *inp_deckcopy_oc(struct card * deck)
{
    struct card *d = NULL, *nd = NULL;
    int skip_control = 0, i = 0;

    while (deck) {
        /* exclude any command inside .control ... .endc */
        if (ciprefix(".control", deck->line)) {
            skip_control++;
            deck = deck->nextcard;
            continue;
        }
        else if (ciprefix(".endc", deck->line)) {
            skip_control--;
            deck = deck->nextcard;
            continue;
        }
        else if (skip_control > 0) {
            deck = deck->nextcard;
            continue;
        }
        if (nd) { /* First card already found */
            /* d is the card at the end of the deck */
            d = d->nextcard = TMALLOC(struct card, 1);
        }
        else { /* This is the first card */
            nd = d = TMALLOC(struct card, 1);
        }
        d->w = deck->w;
        d->l = deck->l;
        d->nf = deck->nf;
        d->linenum_orig = deck->linenum_orig;
        d->compmod = deck->compmod;
        d->linesource = deck->linesource;
        d->linenum = i++;
        d->line = copy(deck->line);
        if (deck->error) {
            d->error = copy(deck->error);
        }
        d->actualLine = NULL;
        deck = deck->nextcard;
        while (deck && *(deck->line) == '*') { /* skip comments */
            deck = deck->nextcard;
        }
    } /* end of loop over cards in the source deck */

    return nd;
} /* end of function inp_deckcopy_oc */

/*
 * Copy a deck, without the ->actualLine lines, without comment lines, and
 * without .control section(s).
 * Keep the line numbers.
 */
struct card* inp_deckcopy_ln(struct card* deck)
{
    struct card* d = NULL, * nd = NULL;
    int skip_control = 0;

    while (deck) {
        /* exclude any command inside .control ... .endc */
        if (ciprefix(".control", deck->line)) {
            skip_control++;
            deck = deck->nextcard;
            continue;
        }
        else if (ciprefix(".endc", deck->line)) {
            skip_control--;
            deck = deck->nextcard;
            continue;
        }
        else if (skip_control > 0) {
            deck = deck->nextcard;
            continue;
        }
        else if (*(deck->line) == '*') {
            deck = deck->nextcard;
            continue;
        }

        if (nd) { /* First card already found */
            /* d is the card at the end of the deck */
            d = d->nextcard = TMALLOC(struct card, 1);
        }
        else { /* This is the first card */
            nd = d = TMALLOC(struct card, 1);
        }
        d->w = deck->w;
        d->l = deck->l;
        d->nf = deck->nf;
        d->linenum_orig = deck->linenum_orig;
        d->linesource = deck->linesource;
        d->linenum = deck->linenum;
        d->compmod = deck->compmod;
        d->line = copy(deck->line);
        if (deck->error) {
            d->error = copy(deck->error);
        }
        d->actualLine = NULL;
        deck = deck->nextcard;
    } /* end of loop over cards in the source deck */

    return nd;
} /* end of function inp_deckcopy_ln */


/*-------------------------------------------------------------------
 * struct bxx_buffer,
 *   a string assembly facility.
 *
 * usage:
 *
 *   struct bxx_buffer thing;
 *   bxx_init(&thing);
 *   ...
 *   while (...) {
 *     bxx_rewind(&thing);
 *     ...
 *     bxx_putc(&thing, ...)
 *     bxx_printf(&thing, ...)
 *     bxx_put_cstring(&thing, ...)
 *     bxx_put_substring(&thing, ...)
 *     ...
 *     strcpy(bxx_buffer(&thing)
 *   }
 *   ..
 *   bxx_free(&thing)
 *
 * main aspect:
 *   reallocates/extends its buffer itself.
 *
 * note:
 *   during asssembly the internal buffer is
 *   not necessarily '\0' terminated.
 *   but will be when bxx_buffer() is invoked
 */

struct bxx_buffer {
    char *dst;
    char *limit;
    char *buffer;
};

/* must be a power of 2 */
static const int bxx_chunksize = 1024;

static void
bxx_init(struct bxx_buffer *t)
{
    /* assert(0 == (bxx_chunksize & (bxx_chunksize - 1))); */

    t->buffer = TMALLOC(char, bxx_chunksize);

    t->dst   = t->buffer;
    t->limit = t->buffer + bxx_chunksize;
}


static void
bxx_free(struct bxx_buffer *t)
{
    tfree(t->buffer);
}


static void
bxx_rewind(struct bxx_buffer *t)
{
    t->dst = t->buffer;
}


static void
bxx_extend(struct bxx_buffer *t, int howmuch)
{
    int pos = (int)(t->dst   - t->buffer);
    int len = (int)(t->limit - t->buffer);

    /* round up */
    howmuch +=  (bxx_chunksize - 1);
    howmuch &= ~(bxx_chunksize - 1);

    len += howmuch;

    t->buffer = TREALLOC(char, t->buffer, len);

    t->dst   = t->buffer + pos;
    t->limit = t->buffer + len;
}


static void
bxx_printf(struct bxx_buffer *t, const char *fmt, ...)
{
    va_list ap;

    for (;;) {
        int ret;
        int size = (int)(t->limit - t->dst);
        va_start(ap, fmt);
        ret = vsnprintf(t->dst, (size_t) size, fmt, ap);
        va_end(ap);
        if (ret == -1) {
            bxx_extend(t, bxx_chunksize);
        } else if (ret >= size) {
            bxx_extend(t, ret - size + 1);
        } else {
            t->dst += ret;
            break;
        }
    }

    va_end(ap);
}


static inline char
bxx_putc(struct bxx_buffer *t, char c)
{
    if (t->dst >= t->limit)
        bxx_extend(t, 1);
    return *(t->dst)++ = c;
}


static inline void
bxx_put_len(struct bxx_buffer *t, const char *str, size_t n)
{
    if ((size_t)(t->limit - t->dst) < n)
        bxx_extend(t, (int)n);
    if (n > 0) {
        memcpy(t->dst, str, n);
        t->dst += n;
    }
}


static void
bxx_put_cstring(struct bxx_buffer *t, const char *cstring)
{
    bxx_put_len(t, cstring, strlen(cstring));
}


static void
bxx_put_substring(struct bxx_buffer *t, const char *str, const char *end)
{
    if (end > str)
        bxx_put_len(t, str, (size_t)(end - str));
}


static char *
bxx_buffer(struct bxx_buffer *t)
{
    if ((t->dst == t->buffer) || (t->dst[-1] != '\0'))
        bxx_putc(t, '\0');
    return t->buffer;
}

static __thread struct bxx_buffer shared_trans_buf = { NULL, NULL, NULL };


/*------------------------------------------------------------------------------------------*
 * Translate all of the device names and node names in the .subckt deck. They are
 * pre-pended with subname:, unless they are in the formal list, in which case
 * they are replaced with the corresponding entry in the actual list.
 * The one special case is node 0 -- this is always ground and we don't
 * touch it.
 *
 * Variable name meanings:
 * *deck = pointer to subcircuit definition (lcc) (struct card)
 * formal = copy of the .subckt definition line (e.g. ".subckt subcircuitname 1 2 3") (string)
 * actual = copy of the .subcircuit invocation line (e.g. "Xexample 4 5 6 subcircuitname") (string)
 * scname = refdes (- first letter) used at invocation (e.g. "example") (string)
 * subname = copy of the subcircuit name
 *-------------------------------------------------------------------------------------------*/

static void
translate_node_name_len(struct bxx_buffer *buffer, const char *scname, size_t scname_len,
                        const char *name, const char *name_e)
{
    int i;
    if (!name_e)
        name_e = strchr(name, '\0');
    size_t nlen = (size_t)(name_e - name);

    /* Fast path for ground node "0" and global nodes without heap allocation */
    if (nlen == 1 && name[0] == '0') {
        bxx_putc(buffer, '0');
        return;
    }
    if (glonodes) {
        char glbuf[256];
        char *glkey = glbuf;
        if (nlen < sizeof(glbuf)) {
            memcpy(glbuf, name, nlen);
            glbuf[nlen] = '\0';
        } else {
            glkey = copy_substring(name, name_e);
        }
        bool is_gl = (nghash_find(glonodes, glkey) != NULL);
        if (glkey != glbuf)
            tfree(glkey);
        if (is_gl) {
            bxx_put_len(buffer, name, nlen);
            return;
        }
    }

    for (i = 0; table[i].t_old; i++) {
        if (table[i].t_old_len == nlen && memcmp(name, table[i].t_old, nlen) == 0) {
            bxx_put_len(buffer, table[i].t_new, table[i].t_new_len);
            return;
        }
    }

    bxx_put_len(buffer, scname, scname_len);
    bxx_putc(buffer, '.');
    bxx_put_len(buffer, name, nlen);
}

static void
translate_node_name(struct bxx_buffer *buffer, const char *scname, const char *name, const char *name_e)
{
    translate_node_name_len(buffer, scname, strlen(scname), name, name_e);
}


static void
translate_inst_name_len(struct bxx_buffer *buffer, const char *scname, size_t scname_len,
                        const char *name, const char *name_e)
{
    if (!name_e)
        name_e = strchr(name, '\0');

    if (tolower_c(*name) != 'x') {
        bxx_putc(buffer, *name);
        bxx_putc(buffer, '.');
    }
    bxx_put_len(buffer, scname, scname_len);
    bxx_putc(buffer, '.');
    bxx_put_len(buffer, name, (size_t)(name_e - name));
}

static void
translate_inst_name(struct bxx_buffer *buffer, const char *scname, const char *name, const char *name_e)
{
    translate_inst_name_len(buffer, scname, strlen(scname), name, name_e);
}

/* Zero-allocation slice equivalent of gettok_node() */
static inline bool
next_node_slice(char **s, const char **tok, const char **tok_e)
{
    char *p = *s;
    char c;
    if (!p)
        return FALSE;
    while ((c = *p) != '\0' && (isspace_c(c) || c == '(' || c == ')' || c == ','))
        p++;
    if (!*p) {
        *s = p;
        return FALSE;
    }
    *tok = p;
    while ((c = *p) != '\0' && !isspace_c(c) && c != '(' && c != ')' && c != ',')
        p++;
    *tok_e = p;
    while ((c = *p) != '\0' && (isspace_c(c) || c == '(' || c == ')' || c == ','))
        p++;
    *s = p;
    return TRUE;
}


static int
translate(struct card *deck, struct subs *sss_invoked, char *formal, int flen,
          char *actual, char *scname, const char *subname, struct subs *subs,
          NGHASHPTR subs_hash, struct bxx_buffer *shared_buf,
          wordlist const *modnames)
{

    struct card *c;
    struct bxx_buffer *bufp = shared_buf ? shared_buf : &shared_trans_buf;
    char *next_name, *name, *t, *nametofree, *paren_ptr;
    const char *sl_s, *sl_e;
    size_t scname_len = strlen(scname);
    int nnodes, i, dim;
    int rtn = 0;

    NG_IGNORE(modnames);

#ifdef XSPICE
    bool got_vnam = FALSE;
#endif
    if (!bufp->buffer)
        bxx_init(bufp);

    /* settrans builds the table holding the translated netnames.  */
    i = settrans(sss_invoked, formal, flen, actual, subname);
    if (i < 0) {
        fprintf(stderr,
                "Too few parameters for subcircuit type \"%s\" (instance: x%s)\n",
                subname, scname);
        goto quit;
    } else if (i > 0) {
        fprintf(stderr,
                "Too many parameters for subcircuit type \"%s\" (instance: x%s)\n",
                subname, scname);
        goto quit;
    }

    for (c = deck; c; c = c->nextcard) {
        char *s = c->line;
        char dev_type = tolower_c(s[0]);

        bxx_rewind(bufp);

#ifdef TRACE
        printf("\nIn translate, examining line (dev_type: %c, subname: %s, instance: %s) %s \n", dev_type, subname, scname, s);
#endif

        switch (dev_type) {

        case '.':
            if (ciprefix(".save", s)) {
                while ((paren_ptr = strchr(s, '(')) != NULL) {
                    bool curr = FALSE;
                    char* comma_ptr = NULL;

                    if (ciprefix(" i(", paren_ptr - 2))
                        curr = TRUE;

                    name = paren_ptr + 1;

                    if ((paren_ptr = strchr(name, ')')) == NULL) {
                        fprintf(cp_err, "Error: missing closing ')' for .save statement %s\n", c->line);
                        fprintf(cp_err, "    line no. %d from file %s\n", c->linenum_orig, c->linesource);
                        goto quit;
                    }

                    comma_ptr = strchr(s, ',');

                    bxx_put_substring(bufp, s, name);
                    /* i(Vxx) */
                    if (curr) {
                        translate_inst_name_len(bufp, scname, scname_len, name, paren_ptr);
                        s = paren_ptr;
                    }
                    /* V(a,b) */
                    else if (comma_ptr && comma_ptr < paren_ptr) {
                        translate_node_name_len(bufp, scname, scname_len, name, comma_ptr);
                        bxx_putc(bufp, ',');
                        name = comma_ptr + 1;
                        translate_node_name_len(bufp, scname, scname_len, name, paren_ptr);
                        s = paren_ptr;
                    }
                    /* V(a) */
                    else {
                        translate_node_name_len(bufp, scname, scname_len, name, paren_ptr);
                        s = paren_ptr;
                    }
                }
                bxx_put_cstring(bufp, s); /* rest of line */
                break;
            }
            else if (ciprefix(".ic", s) || ciprefix(".nodeset", s)) {
                while ((paren_ptr = strchr(s, '(')) != NULL) {
                    name = paren_ptr + 1;

                    if ((paren_ptr = strchr(name, ')')) == NULL) {
                        fprintf(cp_err, "Error: missing closing ')' for .ic|.nodeset statement %s\n", c->line);
                        fprintf(cp_err, "    line no. %d from file %s\n", c->linenum_orig, c->linesource);
                        goto quit;
                    }

                    bxx_put_substring(bufp, s, name);
                    translate_node_name_len(bufp, scname, scname_len, name, paren_ptr);

                    s = paren_ptr;
                }
                bxx_put_cstring(bufp, s); /* rest of line */
                break;
            } else {
                continue;
            }

        case '\0':
        case '*':
        case '$':
            continue;


#ifdef XSPICE
            /*===================  case A  ====================*/
            /* gtri - add - wbk - 10/23/90 - process A devices specially */
            /* since they have a more involved and variable length node syntax */

        case 'a':

            /* translate the instance name according to normal rules */
            name = MIFgettok(&s);

            translate_inst_name_len(bufp, scname, scname_len, name, NULL);
            bxx_putc(bufp, ' ');

            /* Now translate the nodes, looking ahead one token to recognize */
            /* when we reach the model name which should not be translated   */
            /* here.                                                         */

            next_name = MIFgettok(&s);

            for (;;) {
                /* rotate the tokens and get the the next one */
                if (name)
                    tfree(name);
                name = next_name;
                next_name = MIFgettok(&s);

                /* if next token is NULL, name holds the model name, so exit */
                if (next_name == NULL)
                    break;

                /* Process the token in name.  If it is special, then don't */
                /* translate it.                                            */
                switch (*name) {
                case '[':
                case ']':
                case '~':
                    bxx_put_cstring(bufp, name);
                    break;

                case '%':
                    bxx_putc(bufp, '%');
                    /* don't translate the port type identifier */
                    if (name)
                        tfree(name);
                    name = next_name;
                    /* vname requires instance translation of token following */
                    if (eq(name, "vnam"))
                        got_vnam = TRUE;
                    next_name = MIFgettok(&s);
                    bxx_put_cstring(bufp, name);
                    break;

                default:
                    if (got_vnam) {
                        /* after %vnam an instance name is following */
                        translate_inst_name_len(bufp, scname, scname_len, name, NULL);
                        got_vnam = FALSE;
                    }
                    else if (cieq(name, "null")) {
                        bxx_put_cstring(bufp, "null");
                    }
                    else {
                        /* must be a node name at this point, so translate it */
                        translate_node_name_len(bufp, scname, scname_len, name, NULL);
                    }
                    break;

                }
                bxx_putc(bufp, ' ');
            }

            /* copy in the last token, which is the model name */
            if (name) {
                bxx_put_cstring(bufp, name);
                tfree(name);
            }

            break; /* case 'a' */

            /* gtri - end - wbk - 10/23/90 */
#endif

            /*================   case E, F, G, H  ================*/
            /* This section handles controlled sources and allows for SPICE2 POLY attributes.
             * This is a new section, added by SDB to handle POLYs in sources.  Significant
             * changes were made in here.
             * 4.21.2003 -- SDB.  mailto:sdb@cloud9.net
             */
        case 'e':
        case 'f':
        case 'g':
        case 'h':

            name = gettok(&s);    /* name points to the refdes  */
            if (!name)
                continue;
            if (!*name) {
                tfree(name);
                continue;
            }

            /* Here's where we translate the refdes to e.g. F:subcircuitname:57
             * and stick the translated name into buffer.
             */
            translate_inst_name_len(bufp, scname, scname_len, name, NULL);
            tfree(name);
            bxx_putc(bufp, ' ');

            /* Next iterate over all nodes (netnames) found and translate them.
             * Ignore controlling nodes as they get special treatment for POLY.
             */

            nnodes = numnodes(c->line, subs, subs_hash);
            while (--nnodes >= 0) {
                if (!next_node_slice(&s, &sl_s, &sl_e)) {
                    fprintf(cp_err, "Error: too few nodes: %s\n",
                            c->line);
                    fprintf(cp_err, "    line no. %d from file %s\n", c->linenum_orig, c->linesource);
                    goto quit;
                }

                translate_node_name_len(bufp, scname, scname_len, sl_s, sl_e);
                bxx_putc(bufp, ' ');
            }

            /* Next we handle the POLY (if any) */
            /* get next token */
            t = s;
            next_name = gettok_noparens(&t);
            if ((strcmp(next_name, "POLY") == 0) ||
                (strcmp(next_name, "poly") == 0)) {

#ifdef TRACE
                printf("In translate, looking at e, f, g, h found poly\n");
#endif

                /* move pointer ahead of '(' */
                if (get_l_paren(&s) == 1) {
                    fprintf(cp_err, "Error: no left paren after POLY %s\n",
                            c->line);
                    fprintf(cp_err, "    line no. %d from file %s\n", c->linenum_orig, c->linesource);
                    tfree(next_name);
                    goto quit;
                }

                nametofree = gettok_noparens(&s);
                dim = atoi(nametofree);  /* convert returned string to int */
                tfree(nametofree);

                /* move pointer ahead of ')' */
                if (get_r_paren(&s) == 1) {
                    fprintf(cp_err, "Error: no right paren after POLY %s\n",
                            c->line);
                    fprintf(cp_err, "    line no. %d from file %s\n", c->linenum_orig, c->linesource);
                    tfree(next_name);
                    goto quit;
                }

                /* Write POLY(dim) into buffer */
                bxx_printf(bufp, "POLY( %d ) ", dim);
            }
            else
                dim = 1;    /* only one controlling source . . . */
            tfree(next_name);

            /* Now translate the controlling source/nodes */
            nnodes = dim * numdevs(c->line);
            while (--nnodes >= 0) {
                if (!next_node_slice(&s, &sl_s, &sl_e)) {
                    fprintf(cp_err, "Error: too few devs: %s\n", c->line);
                    fprintf(cp_err, "    line no. %d from file %s\n", c->linenum_orig, c->linesource);
                    goto quit;
                }

                if ((dev_type == 'f') || (dev_type == 'h'))
                    translate_inst_name_len(bufp, scname, scname_len, sl_s, sl_e);
                else
                    translate_node_name_len(bufp, scname, scname_len, sl_s, sl_e);
                bxx_putc(bufp, ' ');
            }

            /* Now write out remainder of line (polynomial coeffs) */
            finishLine(bufp, s, scname);
            break;

        default:            /* this section handles ordinary components */
            if (!next_node_slice(&s, &sl_s, &sl_e) || sl_s == sl_e)
                continue;

            translate_inst_name_len(bufp, scname, scname_len, sl_s, sl_e);
            bxx_putc(bufp, ' ');

            nnodes = numnodes(c->line, subs, subs_hash);
            while (--nnodes >= 0) {
                if (!next_node_slice(&s, &sl_s, &sl_e)) {
                    fprintf(cp_err, "Error: too few nodes: %s\n", c->line);
                    fprintf(cp_err, "    line no. %d from file %s\n", c->linenum_orig, c->linesource);
                    goto quit;
                }

                translate_node_name_len(bufp, scname, scname_len, sl_s, sl_e);
                bxx_putc(bufp, ' ');
            }

            /* Now translate any devices (i.e. controlling sources).
             * This may be superfluous because we handle dependent
             * source devices above . . . .
             */
            nnodes = numdevs(c->line);
            while (--nnodes >= 0) {
                if (!next_node_slice(&s, &sl_s, &sl_e)) {
                    fprintf(cp_err, "Error: too few devs: %s\n", c->line);
                    fprintf(cp_err, "    line no. %d from file %s\n", c->linenum_orig, c->linesource);
                    goto quit;
                }

                translate_inst_name_len(bufp, scname, scname_len, sl_s, sl_e);
                bxx_putc(bufp, ' ');
            }

            /* Now we finish off the line.  For most components (R, C, etc),
             * this involves adding the component value to the buffer.
             * We also scan through the line for v(something) and
             * i(something)...
             */
            finishLine(bufp, s, scname);
            break;
        }

        {
            size_t new_len = (size_t)(bufp->dst - bufp->buffer);
            if (new_len > 0 && bufp->buffer[new_len - 1] == '\0')
                new_len--;
            else
                bxx_putc(bufp, '\0');
            size_t old_len = strlen(c->line);
            if (new_len <= old_len) {
                memcpy(c->line, bufp->buffer, new_len + 1);
            } else {
                tfree(c->line);
                c->line = TMALLOC(char, new_len + 1);
                memcpy(c->line, bufp->buffer, new_len + 1);
            }
        }

#ifdef TRACE
        printf("In translate, translated line = %s \n", c->line);
#endif
    }
    rtn = 1;
 quit:
    for (i = 0; ; i++) {
        if (!table[i].t_old && !table[i].t_new)
            break;
        if (table[i].t_old_owned) {
            char *tmp_old = (char *)table[i].t_old;
            tfree(tmp_old);
        }
        if (table[i].t_new_owned)
            tfree(table[i].t_new);
    }

    return rtn;
}


/*-------------------------------------------------------------------*
 * finishLine now doesn't handle current or voltage sources.
 * Therefore, it just writes out the final netnames, if required.
 * Changes made by SDB on 4.29.2003.
 *-------------------------------------------------------------------*/
static void
finishLine(struct bxx_buffer *t, char *src, char *scname)
{
    char *buf, *buf_end, which;
    char *s;
    int lastwasalpha;

    /* Fast path: if no '(' exists in remainder of line, no v(...) or i(...) can occur */
    if (strchr(src, '(') == NULL) {
        bxx_put_cstring(t, src);
        return;
    }

    lastwasalpha = 0;
    while (*src) {
        /* Find the next instance of "<non-alpha>[vi]<opt spaces>(" in
         * this string.
         */
        if (((*src != 'v') && (*src != 'V') &&
             (*src != 'i') && (*src != 'I')) ||
            lastwasalpha) {
            lastwasalpha = isalpha_c(*src);
            bxx_putc(t, *src++);
            continue;
        }
        which = *src;
        s = skip_ws(src + 1);
        if (*s != '(') {
            lastwasalpha = isalpha_c(*src);
            bxx_putc(t, *src++);
            continue;
        }
        src = skip_ws(s + 1);
        lastwasalpha = 0;
        bxx_putc(t, which);
        bxx_putc(t, '(');
        for (buf = src; *src && !isspace_c(*src) && *src != ',' && *src != ')'; )
            src++;
        buf_end = src;

        if ((which == 'v') || (which == 'V')) {
            translate_node_name(t, scname, buf, buf_end);

            /* translate the reference node, as in the "2" in "v(4,2)" */
            while (*src && (isspace_c(*src) || *src == ','))
                src++;

            if (*src && *src != ')') {
                for (buf = src; *src && !isspace_c(*src) && (*src != ')'); )
                    src++;
                bxx_putc(t, ',');
                translate_node_name(t, scname, buf, buf_end = src);
            }
        } else {
            /*
             * i(instance_name) --> i(instance_name[0].subckt.instance_name)
             */
            translate_inst_name(t, scname, buf, buf_end);
        }
    }
}


/*------------------------------------------------------------------------------*
 * settrans builds the table which holds the old and new netnames.
 * it also compares the number of nets present in the .subckt definition against
 * the number of nets present in the subcircuit invocation.  It returns 0 if they
 * match, otherwise, it returns an error.
 *------------------------------------------------------------------------------*/
static int
settrans(struct subs *sss, char *formal, int flen, char *actual, const char *subname)
{
    int i;
    int need = flen + 2;
    if (need > table_cap) {
        int ncap = table_cap ? table_cap * 2 : 64;
        if (ncap < need)
            ncap = need + 16;
        table = TREALLOC(struct tab, table, ncap);
        table_cap = ncap;
    }

    for (i = 0; i <= flen; i++) {
        if (i < flen && sss && sss->su_formal) {
            table[i].t_old = sss->su_formal[i];
            table[i].t_old_len = sss->su_formal_len[i];
            table[i].t_old_owned = FALSE;
        } else if (i < flen) {
            char *fo = gettok(&formal);
            table[i].t_old = fo;
            table[i].t_old_len = fo ? strlen(fo) : 0;
            table[i].t_old_owned = TRUE;
        } else {
            table[i].t_old = NULL;
            table[i].t_old_len = 0;
            table[i].t_old_owned = FALSE;
        }

        /* Extract next actual token in-place from mutable `actual` buffer */
        char *ac_tok = NULL;
        size_t ac_len = 0;
        if (actual) {
            actual = skip_ws(actual);
            if (*actual) {
                int paren = 0;
                char ch;
                ac_tok = actual;
                while ((ch = *actual) != '\0' && !isspace_c(ch)) {
                    if (ch == '(') paren++;
                    else if (ch == ')') paren--;
                    else if (ch == ',' && paren < 1) break;
                    actual++;
                }
                char *ac_end = actual;
                ac_len = (size_t)(ac_end - ac_tok);
                while (isspace_c(*actual) || *actual == ',')
                    actual++;
                *ac_end = '\0';
            }
        }
        table[i].t_new = ac_tok;
        table[i].t_new_len = ac_len;
        table[i].t_new_owned = FALSE;

        if (ac_tok == NULL) {
            table[i + 1].t_old = NULL;
            table[i + 1].t_new = NULL;
            table[i + 1].t_old_owned = FALSE;
            table[i + 1].t_new_owned = FALSE;
            return -1;          /* Too few actual / too many formal */
        } else if (table[i].t_old == NULL) {
            table[i + 1].t_old = NULL;
            table[i + 1].t_new = NULL;
            table[i + 1].t_old_owned = FALSE;
            table[i + 1].t_new_owned = FALSE;
            if (eq(ac_tok, subname))
                break;
            else
                return 1;       /* Too many actual / too few formal */
        }
    }

    return 0;
}


/* compare a substring, with a '\0' terminated string
 *   the substring itself is required to be free of a '\0'
 */

static int
eq_substr(const char *str, const char *end, const char *cstring)
{
    while (str < end)
        if (*str++ != *cstring++)
            return 0;
    return (*cstring == '\0');
}


/* Control nodes for E and G sources are not counted as they vary in
 * the case of POLY. The count returned by get_number_terminals() includes
 * devices for K (mutual inductors) and W (current-controlled switch).
 * x lines are special, when nested and containing parameters.
 * Therefore the old code is kept.*/
static int
numnodes(const char* line, struct subs* subs, NGHASHPTR subs_hash)
{
    switch (*line) {
        case 'e':
        case 'g':
        case 'w':
            return 2;
        case 'k':
            return 0;
        case 'x':
        {
            const char* xname_e = skip_back_ws(strchr(line, '\0'), line);
            const char* xname = skip_back_non_ws(xname_e, line);
            if (subs_hash) {
                size_t xlen = (size_t)(xname_e - xname);
                char xbuf[256];
                char *xkey = xbuf;
                if (xlen < sizeof(xbuf)) {
                    memcpy(xbuf, xname, xlen);
                    xbuf[xlen] = '\0';
                } else {
                    xkey = copy_substring(xname, xname_e);
                }
                struct subs *found = (struct subs *)nghash_find(subs_hash, xkey);
                if (xkey != xbuf)
                    tfree(xkey);
                if (found)
                    return found->su_numargs;
                return get_number_terminals((char *)line);
            }
            for (; subs; subs = subs->su_next)
                if (eq_substr(xname, xname_e, subs->su_name))
                    return subs->su_numargs;
        }
    }
    return get_number_terminals((char *)line);
}


/*-------------------------------------------------------------------*
 *  This function returns the number of controlling voltage sources
 *  (for F, H) or controlling nodes (for G, E)  attached to a dependent
 *  source.
 *-------------------------------------------------------------------*/
static int
numdevs(char *s)
{

    s = skip_ws(s);
    switch (*s) {
    case 'K':
    case 'k':
        return (2);

        /* two nodes per voltage controlled source */
    case 'G':
    case 'g':
    case 'E':
    case 'e':
        return (2);

        /* one source per current controlled source */
    case 'F':
    case 'f':
    case 'H':
    case 'h':
        /* 2 lines here added to fix w bug, NCF 1/31/95 */
    case 'W':
    case 'w':
        return (1);

    default:
        return (0);
    }
}


/*----------------------------------------------------------------------*
 *  modtranslate --  translates .model lines found in subckt definitions.
 *  Calling arguments are:
 *  *c = pointer to the .subckt definition (linked list)
 *  *subname = pointer to the subcircuit name used at the subcircuit invocation (string)
 *  modtranslate returns the list of model names which have been translated
 *----------------------------------------------------------------------*/
static wordlist *
modtranslate(struct card *c, char *subname, wordlist *new_modnames)
{
    wordlist *orig_modnames = NULL;
    struct card *lcc = c;

    for (; c; c = c->nextcard)
        if (ciprefix(".model", c->line)) {
            char *model_name, *new_model_name;
            char *t = c->line;

#ifdef TRACE
            printf("modtranslate(), translating:\n"
                   "  \"%s\" -->\n", t);
#endif

            /* swallow ".model" */
            t = nexttok(t);

            model_name = gettok(&t);

            new_model_name = tprintf("%s:%s", subname, model_name);

            /* remember the translation */
            orig_modnames = wl_cons(model_name, orig_modnames);
            new_modnames = wl_cons(new_model_name, new_modnames);

            /* perform the actual translation of this .model line */
            t = tprintf(".model %s %s", new_model_name, t);
            tfree(c->line);
            c->line = t;

#ifdef TRACE
            printf("  \"%s\"\n", t);
            printf("  mapped modelname \"%s\" --> \"%s\"\n",
                   model_name, new_model_name);
#endif

        }

    if (orig_modnames) {
        devmodtranslate(lcc, subname, orig_modnames);
        wl_free(orig_modnames);
    }

    return new_modnames;
}


/*-------------------------------------------------------------------*
 *  Devmodtranslate scans through the deck, and translates the
 *  name of the model in a line held in a .subckt.  For example:
 *  before:   .subckt U1 . . . .
 *            Q1 c b e 2N3904
 *  after:    Q1 c b e U1:2N3904
 *-------------------------------------------------------------------*/

static void
translate_mod_name(struct bxx_buffer *buffer, char *modname, char *subname, struct wordlist *orig_modnames)
{
    /*
     *  Note that we compare against orig_modnames,
     *    which is the list of untranslated names of models.
     */
    wordlist *wlsub = wl_find(modname, orig_modnames);

    if (!wlsub)
        bxx_printf(buffer, "%s", modname);
    else
        bxx_printf(buffer, "%s:%s", subname, modname);
}


static void
devmodtranslate(struct card *s, char *subname, wordlist * const orig_modnames)
{
    int found;

    struct bxx_buffer buffer;
    bxx_init(&buffer);


    for (; s; s = s->nextcard) {

        char *t, c, *name, *next_name;
        wordlist *wlsub;

        bxx_rewind(&buffer);

        t = s->line;

#ifdef TRACE
        /* SDB debug stuff */
        printf("In devmodtranslate, examining line %s.\n", t);
#endif

        t = skip_ws(t);
        c = *t;                           /* set c to first char in line. . . . */
        if (isupper_c(c))
            c = tolower_c(c);

        switch (c) {

#ifdef XSPICE

        case 'a':
            /*  Code for codemodels (dev prefix "A") added by SDB on 6.10.2004.
             *  The algorithm is simple.  We don't know how many nodes or sources are attached,
             *  but the name of the model is always last.  Therefore, just iterate through all
             *  tokens until the last one is reached.  Then translate it.
             */

#ifdef TRACE
            /* SDB debug statement */
            printf("In devmodtranslate, found codemodel, line= %s\n", t);
#endif

            /* first do refdes. */
            name = gettok(&t);  /* get refdes */
            bxx_printf(&buffer, "%s ", name);
            tfree(name);

            /* now do remainder of line. */
            next_name = gettok(&t);
            for (;;) {
                name = next_name;
                next_name = gettok(&t);

                if (next_name == NULL) {
                    /* if next_name is NULL, we are at the line end.
                     * name holds the model name.  Therefore, break */
                    break;

                } else {
                    /* next_name holds something.  Write name into the buffer and continue. */
                    bxx_printf(&buffer, "%s ", name);
                    tfree(name);
                }
            }  /* while  */

            translate_mod_name(&buffer, name, subname, orig_modnames);
            tfree(name);
            bxx_putc(&buffer, ' ');

#ifdef TRACE
            /* SDB debug statement */
            printf("In devmodtranslate, translated codemodel line= %s\n", buffer);
#endif

            bxx_put_cstring(&buffer, t);
            tfree(s->line);
            s->line = copy(bxx_buffer(&buffer));
            break;

#endif /* XSPICE */

        case 'r':
        case 'c':
        case 'l':
            name = gettok(&t);  /* get refdes */
            bxx_printf(&buffer, "%s ", name);
            tfree(name);
            name = gettok_node(&t);  /* get first netname */
            bxx_printf(&buffer, "%s ", name);
            tfree(name);
            name = gettok_node(&t);  /* get second netname */
            bxx_printf(&buffer, "%s ", name);
            tfree(name);

            if (*t) {    /* if there is a model, process it. . . . */
                name = gettok(&t);
                translate_mod_name(&buffer, name, subname, orig_modnames);
                tfree(name);
                bxx_putc(&buffer, ' ');
            }

            if (*t) {
                name = gettok(&t);
                translate_mod_name(&buffer, name, subname, orig_modnames);
                tfree(name);
                bxx_putc(&buffer, ' ');
            }

            bxx_put_cstring(&buffer, t);
            tfree(s->line);
            s->line = copy(bxx_buffer(&buffer));
            break;

           /* 2 or 3 (temp) terminals for diode d */
        case 'd':
            name = gettok(&t);  /* get refdes */
            bxx_printf(&buffer, "%s ", name);
            tfree(name);
            name = gettok_node(&t);  /* get first attached netname */
            bxx_printf(&buffer, "%s ", name);
            tfree(name);
            name = gettok_node(&t);  /* get second attached netname */
            bxx_printf(&buffer, "%s ", name);
            tfree(name);
            name = gettok_node(&t);  /* this can be either a model name or a node name. */
            if (name == NULL) {
                name = copy(""); /* allow 'tfree' */
            } else {
                for (;;) {
                    wlsub = wl_find(name, orig_modnames);
                    if (wlsub) {
                        break;
                    } else {
                        bxx_printf(&buffer, "%s ", name);
                        tfree(name);
                        name = gettok(&t);
                        if (name == NULL) {  /* No token anymore - leave */
                            name = copy(""); /* allow 'tfree' */
                            break;
                        }
                    }
                }  /* while  */
            }

            translate_mod_name(&buffer, name, subname, orig_modnames);

            tfree(name);
            bxx_putc(&buffer, ' ');
            bxx_put_cstring(&buffer, t);
            tfree(s->line);
            s->line = copy(bxx_buffer(&buffer));
            break;

#ifdef OSDI
        /* 1 or more terinals for OSDI devices*/
        case 'n':
            name = gettok(&t);  /* get refdes */
            bxx_printf(&buffer, "%s ", name);
            tfree(name);
            name = gettok_node(&t);  /* get first attached netname */
            bxx_printf(&buffer, "%s ", name);
            tfree(name);
            name = gettok_node(&t);  /* this can be either a model name or a node name. */
            if (name == NULL) {
                name = copy(""); /* allow 'tfree' */
            }
            else {
                for (;;) {
                    wlsub = wl_find(name, orig_modnames);
                    if (wlsub) {
                        break;
                    }
                    else {
                        bxx_printf(&buffer, "%s ", name);
                        tfree(name);
                        name = gettok(&t);
                        if (name == NULL) {  /* No token anymore - leave */
                            name = copy(""); /* allow 'tfree' */
                            break;
                        }
                    }
                }  /* while  */
            }

            translate_mod_name(&buffer, name, subname, orig_modnames);

            tfree(name);
            bxx_putc(&buffer, ' ');
            bxx_put_cstring(&buffer, t);
            tfree(s->line);
            s->line = copy(bxx_buffer(&buffer));
            break;
#endif
        /* 3 terminal devices */
        case 'u': /* urc transmissionline */
        case 'w': /* current controlled switch */
        case 'j': /* jfet */
        case 'z': /* hfet, mesa */
            name = gettok(&t);
            bxx_printf(&buffer, "%s ", name);
            tfree(name);
            name = gettok(&t);
            bxx_printf(&buffer, "%s ", name);
            tfree(name);
            name = gettok(&t);
            bxx_printf(&buffer, "%s ", name);
            tfree(name);
            name = gettok(&t);
            bxx_printf(&buffer, "%s ", name);
            tfree(name);
            name = gettok(&t);

            translate_mod_name(&buffer, name, subname, orig_modnames);
            tfree(name);
            bxx_putc(&buffer, ' ');
            bxx_put_cstring(&buffer, t);
            tfree(s->line);
            s->line = copy(bxx_buffer(&buffer));
            break;

            /* 4 terminal devices */
        case 'o':    /* ltra */
        case 's':    /* vc switch */
        case 'y':    /* txl */
            /*  Changed gettok() to gettok_node() on 12.2.2003 by SDB
                to enable parsing lines like "S1 10 11 (80,51) SLATCH1"
                which occur in real Analog Devices SPICE models.
            */
            name = gettok(&t);  /* get refdes */
            bxx_printf(&buffer, "%s ", name);
            tfree(name);
            name = gettok_node(&t);  /* get first attached netname */
            bxx_printf(&buffer, "%s ", name);
            tfree(name);
            name = gettok_node(&t);  /* get second attached netname */
            bxx_printf(&buffer, "%s ", name);
            tfree(name);
            name = gettok_node(&t);  /* get third attached netname */
            bxx_printf(&buffer, "%s ", name);
            tfree(name);
            name = gettok_node(&t);  /* get fourth attached netname */
            bxx_printf(&buffer, "%s ", name);
            tfree(name);
            name = gettok(&t);

            translate_mod_name(&buffer, name, subname, orig_modnames);
            bxx_putc(&buffer, ' ');
            bxx_put_cstring(&buffer, t);
            tfree(s->line);
            s->line = copy(bxx_buffer(&buffer));
            tfree(name);
            break;

            /* 3-7 terminal mos devices */
        case 'm':
            name = gettok(&t);  /* get refdes */
            bxx_printf(&buffer, "%s ", name);
            tfree(name);
            name = gettok_node(&t);  /* get first attached netname */
            bxx_printf(&buffer, "%s ", name);
            tfree(name);
            name = gettok_node(&t);  /* get second attached netname */
            bxx_printf(&buffer, "%s ", name);
            tfree(name);
            name = gettok_node(&t);  /* get third attached netname */
            bxx_printf(&buffer, "%s ", name);
            tfree(name);
            name = gettok_node(&t);

            if (!name) {
                break;
            }

            found = 0;
            while (!found) {
                /* Now, is this a subcircuit model? */
                for (wlsub = orig_modnames; wlsub; wlsub = wlsub->wl_next)
                    if (model_name_match(name, wlsub->wl_word)) {
                        found = 1;
                        break;
                    }
                if (!found) { /* name was not a model - was a netname */
                    bxx_printf(&buffer, "%s ", name);
                    tfree(name);
                    name = gettok_node(&t);
                    if (name == NULL) {
                        name = copy(""); /* allow 'tfree' */
                        break;
                    }
                }
            }  /* while  */

            if (!found)
                bxx_printf(&buffer, "%s", name);
            else
                bxx_printf(&buffer, "%s:%s", subname, name);
            bxx_putc(&buffer, ' ');

            bxx_put_cstring(&buffer, t);
            tfree(s->line);
            s->line = copy(bxx_buffer(&buffer));
            tfree(name);
            break;

            /* 3-5 terminal bjt devices */
        case 'q':
            name = gettok(&t);  /* get refdes */
            bxx_printf(&buffer, "%s ", name);
            tfree(name);
            name = gettok_node(&t);  /* get first attached netname */
            bxx_printf(&buffer, "%s ", name);
            tfree(name);
            name = gettok_node(&t);  /* get second attached netname */
            bxx_printf(&buffer, "%s ", name);
            tfree(name);
            name = gettok_node(&t);  /* get third attached netname */
            bxx_printf(&buffer, "%s ", name);
            tfree(name);
            name = gettok_node(&t);  /* this can be either a model name or a node name. */

            if (name == NULL) {
                name = copy(""); /* allow 'tfree' */
            } else {
                for (;;) {
                    wlsub = wl_find(name, orig_modnames);
                    if (wlsub) {
                        break;
                    } else {
                        bxx_printf(&buffer, "%s ", name);
                        tfree(name);
                        name = gettok(&t);
                        if (name == NULL) {  /* No token anymore - leave */
                            name = copy(""); /* allow 'tfree' */
                            break;
                        }
                    }
                }  /* while  */
            }

            translate_mod_name(&buffer, name, subname, orig_modnames);
            tfree(name);
            bxx_putc(&buffer, ' ');

            bxx_put_cstring(&buffer, t);
            tfree(s->line);
            s->line = copy(bxx_buffer(&buffer));
            break;

            /* 4-18 terminal devices */
        case 'p': /* cpl */
            name = gettok(&t);  /* get refdes */
            bxx_printf(&buffer, "%s ", name);
            tfree(name);

            /* now do remainder of line. */
            next_name = gettok(&t);
            for (;;) {
                name = next_name;
                next_name = gettok(&t);
                if (!next_name || strstr(next_name, "len")) {
                    /* if next_name is NULL or len or length, we are at the line end.
                     * name holds the model name.  Therefore, break */
                    break;
                } else {
                    /* next_name holds something.  Write name into the buffer and continue. */
                    bxx_printf(&buffer, "%s ", name);
                    tfree(name);
                }
            }  /* while  */

            translate_mod_name(&buffer, name, subname, orig_modnames);
            tfree(name);
            bxx_putc(&buffer, ' ');

            bxx_put_cstring(&buffer, t);
            tfree(s->line);
            s->line = copy(bxx_buffer(&buffer));
            break;

        default:
            break;
        }
    }

    bxx_free(&buffer);
}
