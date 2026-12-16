/*
 * lat_partition.c -- FastSPICE-Style Circuit Partitioner & Dependency Graph
 *
 * Implements the partitioning subsystem declared in ngspice/latency_engine.h:
 *   - Power/ground DC rail tearing (including 0V/DC rail propagation through
 *     series measurement Vsources) and high-degree conducting hub tearing.
 *   - Voltage-stiff grounded time-varying VSRC driver isolation.
 *   - O(N + E) Channel-Connected Component (CCC) extraction via Union-Find
 *     across conducting paths (MOSFET D-S + private internal nodes, R, C, D,
 *     floating VSRC/ISRC) while keeping MOSFET gates as directed signal ports.
 *   - Linear-time BFS splitting of oversized CCCs (> max_part_size) while
 *     preserving atomic device internal groups.
 *   - Adaptive coarsening: small feedback SCC merging (latches/SRAM cells),
 *     tiny passive RC absorption, and 1-to-1 linear chain coarsening up to
 *     min_part_size while preserving standard-cell isomorphism.
 *   - Clean single/boundary device ownership (LAT_DEV_FLAG_PRIMARY/BOUNDARY),
 *     deduplicated external ports, directed fanout/fanin CSR, and node-fanout CSR.
 *   - Iterative Tarjan SCC + condensed DAG topological leveling + analog/mixed/
 *     digital/driver classification.
 *   - 2-round WL canonical local node ordering + 128-bit dual structural
 *     hashing for exact isomorphic template sharing (shared KLU symbolic LU).
 */

#include "ngspice/ngspice.h"
#include "ngspice/opt_config.h"
#include "ngspice/latency_engine.h"

#if NGSPICE_OPT_LATENCY

#include "ngspice/devdefs.h"
#include "bsim4v5/bsim4v5def.h"
#include "bsim4v6/bsim4v6def.h"
#include "cap/capdefs.h"
#include "res/resdefs.h"
#include "dio/diodefs.h"
#include "vsrc/vsrcdefs.h"
#include "isrc/isrcdefs.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include <time.h>

/* =========================================================================
 * Timing & Hashing Helpers
 * ========================================================================= */

static double
lat_now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1.0e-9 * (double)ts.tv_nsec;
}

static inline uint64_t
lat_splitmix64(uint64_t x)
{
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t
lat_hash_mix(uint64_t h, uint64_t v)
{
    return lat_splitmix64(h ^ lat_splitmix64(v));
}

static inline uint64_t
lat_hash_mix2(uint64_t h, uint64_t v)
{
    h ^= v + 0x517cc1b727220a95ULL + (h << 6) + (h >> 2);
    return h * 0x100000001b3ULL;
}

/* =========================================================================
 * Disjoint-Set Union (Union-Find with Path Halving & Union by Size)
 * ========================================================================= */

typedef struct {
    int  n;
    int *parent;
    int *size;
} LatUF;

static int
uf_init(LatUF *uf, int n)
{
    uf->n = n;
    uf->parent = (int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    uf->size   = (int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    if (!uf->parent || !uf->size) {
        free(uf->parent);
        free(uf->size);
        uf->parent = NULL;
        uf->size = NULL;
        return 0;
    }
    for (int i = 0; i < n; i++) {
        uf->parent[i] = i;
        uf->size[i] = 1;
    }
    return 1;
}

static void
uf_free(LatUF *uf)
{
    free(uf->parent);
    free(uf->size);
    uf->parent = NULL;
    uf->size = NULL;
    uf->n = 0;
}

static inline int
uf_find(LatUF *uf, int x)
{
    int *p = uf->parent;
    while (p[x] != x) {
        p[x] = p[p[x]];
        x = p[x];
    }
    return x;
}

static inline int
uf_union(LatUF *uf, int a, int b)
{
    int ra = uf_find(uf, a);
    int rb = uf_find(uf, b);
    if (ra == rb)
        return ra;
    if (uf->size[ra] < uf->size[rb]) {
        int tmp = ra;
        ra = rb;
        rb = tmp;
    }
    uf->parent[rb] = ra;
    uf->size[ra] += uf->size[rb];
    return ra;
}

/* =========================================================================
 * Device Type Codes & Node Extraction Helpers
 * ========================================================================= */

typedef struct {
    int t_b4v5;
    int t_b4v6;
    int t_cap;
    int t_res;
    int t_dio;
    int t_vsrc;
    int t_isrc;
} LatDevCodes;

static void
lat_lookup_dev_codes(LatDevCodes *dc)
{
    dc->t_b4v5 = CKTtypelook("BSIM4v5");
    dc->t_b4v6 = CKTtypelook("BSIM4v6");
    dc->t_cap  = CKTtypelook("Capacitor");
    dc->t_res  = CKTtypelook("Resistor");
    dc->t_dio  = CKTtypelook("Diode");
    dc->t_vsrc = CKTtypelook("Vsource");
    dc->t_isrc = CKTtypelook("Isource");
}

/* Strong floating capacitor threshold (F): caps >= 10 fF (e.g., MIM CDAC,
 * switched-cap, Miller comp) merge in CCC Union-Find for exact simultaneous
 * charge conservation; tiny parasitic SPEF crosstalk caps (< 10 fF) stay as
 * boundary-stamped coupling devices without gluing unrelated digital cells. */
#define LAT_STRONG_CAP_THRESH 1.0e-14

static inline double
lat_cap_eff_val(const CAPinstance *h)
{
    double m = (h->CAPm > 0.0) ? h->CAPm : 1.0;
    return fabs(h->CAPcapac) * m;
}

static inline int
lat_vsrc_is_dc(const VSRCinstance *h)
{
    return (h->VSRCfunctionType == 0 &&
            h->VSRCtrnoise_state == NULL &&
            h->VSRCtrrandom_state == NULL);
}

static inline int
lat_isrc_is_dc(const ISRCinstance *h)
{
    return (h->ISRCfunctionType == 0 &&
            h->ISRCtrnoise_state == NULL &&
            h->ISRCtrrandom_state == NULL);
}

/* Extract up to 12 conducting+private nodes of a BSIM4v5 instance (excluding gExt/bNode) */
static inline int
lat_b4v5_channel_nodes(const BSIM4v5instance *h, int out[10])
{
    int k = 0;
    if (h->BSIM4v5dNode > 0) out[k++] = h->BSIM4v5dNode;
    if (h->BSIM4v5sNode > 0 && h->BSIM4v5sNode != h->BSIM4v5dNode)
        out[k++] = h->BSIM4v5sNode;
    if (h->BSIM4v5dNodePrime > 0 && h->BSIM4v5dNodePrime != h->BSIM4v5dNode)
        out[k++] = h->BSIM4v5dNodePrime;
    if (h->BSIM4v5sNodePrime > 0 && h->BSIM4v5sNodePrime != h->BSIM4v5sNode)
        out[k++] = h->BSIM4v5sNodePrime;
    if (h->BSIM4v5gNodePrime > 0 && h->BSIM4v5gNodePrime != h->BSIM4v5gNodeExt)
        out[k++] = h->BSIM4v5gNodePrime;
    if (h->BSIM4v5gNodeMid > 0 && h->BSIM4v5gNodeMid != h->BSIM4v5gNodeExt)
        out[k++] = h->BSIM4v5gNodeMid;
    if (h->BSIM4v5bNodePrime > 0 && h->BSIM4v5bNodePrime != h->BSIM4v5bNode)
        out[k++] = h->BSIM4v5bNodePrime;
    if (h->BSIM4v5dbNode > 0 && h->BSIM4v5dbNode != h->BSIM4v5bNode)
        out[k++] = h->BSIM4v5dbNode;
    if (h->BSIM4v5sbNode > 0 && h->BSIM4v5sbNode != h->BSIM4v5bNode)
        out[k++] = h->BSIM4v5sbNode;
    if (h->BSIM4v5qNode > 0)
        out[k++] = h->BSIM4v5qNode;
    return k;
}

static inline int
lat_b4v6_channel_nodes(const BSIM4v6instance *h, int out[10])
{
    int k = 0;
    if (h->BSIM4v6dNode > 0) out[k++] = h->BSIM4v6dNode;
    if (h->BSIM4v6sNode > 0 && h->BSIM4v6sNode != h->BSIM4v6dNode)
        out[k++] = h->BSIM4v6sNode;
    if (h->BSIM4v6dNodePrime > 0 && h->BSIM4v6dNodePrime != h->BSIM4v6dNode)
        out[k++] = h->BSIM4v6dNodePrime;
    if (h->BSIM4v6sNodePrime > 0 && h->BSIM4v6sNodePrime != h->BSIM4v6sNode)
        out[k++] = h->BSIM4v6sNodePrime;
    if (h->BSIM4v6gNodePrime > 0 && h->BSIM4v6gNodePrime != h->BSIM4v6gNodeExt)
        out[k++] = h->BSIM4v6gNodePrime;
    if (h->BSIM4v6gNodeMid > 0 && h->BSIM4v6gNodeMid != h->BSIM4v6gNodeExt)
        out[k++] = h->BSIM4v6gNodeMid;
    if (h->BSIM4v6bNodePrime > 0 && h->BSIM4v6bNodePrime != h->BSIM4v6bNode)
        out[k++] = h->BSIM4v6bNodePrime;
    if (h->BSIM4v6dbNode > 0 && h->BSIM4v6dbNode != h->BSIM4v6bNode)
        out[k++] = h->BSIM4v6dbNode;
    if (h->BSIM4v6sbNode > 0 && h->BSIM4v6sbNode != h->BSIM4v6bNode)
        out[k++] = h->BSIM4v6sbNode;
    if (h->BSIM4v6qNode > 0)
        out[k++] = h->BSIM4v6qNode;
    return k;
}

static inline int
lat_dio_nodes(const DIOinstance *h, int out[6])
{
    int k = 0;
    if (h->DIOposNode > 0)        out[k++] = h->DIOposNode;
    if (h->DIOnegNode > 0)        out[k++] = h->DIOnegNode;
    if (h->DIOposPrimeNode > 0)   out[k++] = h->DIOposPrimeNode;
    if (h->DIOposSwPrimeNode > 0) out[k++] = h->DIOposSwPrimeNode;
    if (h->DIOqpNode > 0)         out[k++] = h->DIOqpNode;
    if (h->DIOtempNode > 0)       out[k++] = h->DIOtempNode;
    return k;
}

/* Extract ALL terminal nodes (including gate/bulk/branch) of any LatDevRef */
static int
lat_devref_all_nodes(const LatDevRef *d, int out[12])
{
    int k = 0;
    switch (d->kind) {
    case LAT_DEV_BSIM4V5: {
        const BSIM4v5instance *h = (const BSIM4v5instance *)d->inst;
        int raw[12] = {
            h->BSIM4v5dNode, h->BSIM4v5gNodeExt, h->BSIM4v5sNode, h->BSIM4v5bNode,
            h->BSIM4v5dNodePrime, h->BSIM4v5gNodePrime, h->BSIM4v5gNodeMid,
            h->BSIM4v5sNodePrime, h->BSIM4v5bNodePrime, h->BSIM4v5dbNode,
            h->BSIM4v5sbNode, h->BSIM4v5qNode
        };
        for (int i = 0; i < 12; i++)
            if (raw[i] > 0) out[k++] = raw[i];
        break;
    }
    case LAT_DEV_BSIM4V6: {
        const BSIM4v6instance *h = (const BSIM4v6instance *)d->inst;
        int raw[12] = {
            h->BSIM4v6dNode, h->BSIM4v6gNodeExt, h->BSIM4v6sNode, h->BSIM4v6bNode,
            h->BSIM4v6dNodePrime, h->BSIM4v6gNodePrime, h->BSIM4v6gNodeMid,
            h->BSIM4v6sNodePrime, h->BSIM4v6bNodePrime, h->BSIM4v6dbNode,
            h->BSIM4v6sbNode, h->BSIM4v6qNode
        };
        for (int i = 0; i < 12; i++)
            if (raw[i] > 0) out[k++] = raw[i];
        break;
    }
    case LAT_DEV_CAP: {
        const CAPinstance *h = (const CAPinstance *)d->inst;
        if (h->CAPposNode > 0) out[k++] = h->CAPposNode;
        if (h->CAPnegNode > 0) out[k++] = h->CAPnegNode;
        break;
    }
    case LAT_DEV_RES: {
        const RESinstance *h = (const RESinstance *)d->inst;
        if (h->RESposNode > 0) out[k++] = h->RESposNode;
        if (h->RESnegNode > 0) out[k++] = h->RESnegNode;
        break;
    }
    case LAT_DEV_DIO: {
        const DIOinstance *h = (const DIOinstance *)d->inst;
        k = lat_dio_nodes(h, out);
        break;
    }
    case LAT_DEV_VSRC: {
        const VSRCinstance *h = (const VSRCinstance *)d->inst;
        if (h->VSRCposNode > 0) out[k++] = h->VSRCposNode;
        if (h->VSRCnegNode > 0) out[k++] = h->VSRCnegNode;
        if (h->VSRCbranch > 0)  out[k++] = h->VSRCbranch;
        break;
    }
    case LAT_DEV_ISRC: {
        const ISRCinstance *h = (const ISRCinstance *)d->inst;
        if (h->ISRCposNode > 0) out[k++] = h->ISRCposNode;
        if (h->ISRCnegNode > 0) out[k++] = h->ISRCnegNode;
        break;
    }
    default:
        break;
    }
    return k;
}

/* =========================================================================
 * Iterative Tarjan SCC on Directed CSR Graph (O(V + E), Zero Recursion)
 * ========================================================================= */

static int
lat_tarjan_scc(int n, const int *ptr, const int *idx,
               int *scc_id_out, int *n_scc_out)
{
    if (n <= 0) {
        *n_scc_out = 0;
        return 1;
    }

    int *disc     = (int *)malloc((size_t)n * sizeof(int));
    int *low      = (int *)malloc((size_t)n * sizeof(int));
    int *tarj_stk = (int *)malloc((size_t)n * sizeof(int));
    int *dfs_node = (int *)malloc((size_t)n * sizeof(int));
    int *dfs_edge = (int *)malloc((size_t)n * sizeof(int));
    unsigned char *on_stk = (unsigned char *)calloc((size_t)n, 1);

    if (!disc || !low || !tarj_stk || !dfs_node || !dfs_edge || !on_stk) {
        free(disc); free(low); free(tarj_stk);
        free(dfs_node); free(dfs_edge); free(on_stk);
        return 0;
    }

    for (int i = 0; i < n; i++) {
        disc[i] = -1;
        scc_id_out[i] = -1;
    }

    int timer = 0;
    int ttop = 0;
    int n_scc = 0;

    for (int start = 0; start < n; start++) {
        if (disc[start] >= 0)
            continue;

        int dtop = 0;
        dfs_node[dtop] = start;
        dfs_edge[dtop] = ptr[start];
        dtop++;
        disc[start] = low[start] = timer++;
        tarj_stk[ttop++] = start;
        on_stk[start] = 1;

        while (dtop > 0) {
            int u = dfs_node[dtop - 1];
            int ei = dfs_edge[dtop - 1];

            if (ei < ptr[u + 1]) {
                int v = idx[ei];
                dfs_edge[dtop - 1] = ei + 1;
                if (disc[v] < 0) {
                    disc[v] = low[v] = timer++;
                    tarj_stk[ttop++] = v;
                    on_stk[v] = 1;
                    dfs_node[dtop] = v;
                    dfs_edge[dtop] = ptr[v];
                    dtop++;
                } else if (on_stk[v]) {
                    if (disc[v] < low[u])
                        low[u] = disc[v];
                }
            } else {
                dtop--;
                if (low[u] == disc[u]) {
                    int sid = n_scc++;
                    for (;;) {
                        int w = tarj_stk[--ttop];
                        on_stk[w] = 0;
                        scc_id_out[w] = sid;
                        if (w == u)
                            break;
                    }
                }
                if (dtop > 0) {
                    int par = dfs_node[dtop - 1];
                    if (low[u] < low[par])
                        low[par] = low[u];
                }
            }
        }
    }

    free(disc); free(low); free(tarj_stk);
    free(dfs_node); free(dfs_edge); free(on_stk);
    *n_scc_out = n_scc;
    return 1;
}

/* =========================================================================
 * Dynamic Edge Buffer for Building CSR Graphs
 * ========================================================================= */

typedef struct {
    int *src;
    int *dst;
    int  len;
    int  cap;
} LatEdgeBuf;

static int
ebuf_push(LatEdgeBuf *eb, int u, int v)
{
    if (eb->len >= eb->cap) {
        int ncap = (eb->cap == 0) ? 1024 : (eb->cap * 2);
        int *ns = (int *)realloc(eb->src, (size_t)ncap * sizeof(int));
        int *nd = (int *)realloc(eb->dst, (size_t)ncap * sizeof(int));
        if (!ns || !nd) {
            if (ns) eb->src = ns;
            if (nd) eb->dst = nd;
            return 0;
        }
        eb->src = ns;
        eb->dst = nd;
        eb->cap = ncap;
    }
    eb->src[eb->len] = u;
    eb->dst[eb->len] = v;
    eb->len++;
    return 1;
}

static void
ebuf_free(LatEdgeBuf *eb)
{
    free(eb->src);
    free(eb->dst);
    eb->src = NULL;
    eb->dst = NULL;
    eb->len = 0;
    eb->cap = 0;
}

static int
lat_cmp_int(const void *a, const void *b)
{
    int ia = *(const int *)a;
    int ib = *(const int *)b;
    return (ia > ib) - (ia < ib);
}

static int
lat_cmp_u64(const void *a, const void *b)
{
    uint64_t ua = *(const uint64_t *)a;
    uint64_t ub = *(const uint64_t *)b;
    return (ua > ub) - (ua < ub);
}

/* Build deduplicated, per-row-sorted CSR from directed edge list (u -> v) */
static int
lat_build_csr_dedup(int n_rows, int n_cols, const int *u_arr, const int *v_arr, int n_edges,
                    int **ptr_out, int **idx_out, int *nnz_out)
{
    int *cnt = (int *)calloc((size_t)(n_rows + 1), sizeof(int));
    if (!cnt)
        return 0;
    for (int e = 0; e < n_edges; e++) {
        int u = u_arr[e];
        if (u >= 0 && u < n_rows)
            cnt[u + 1]++;
    }
    for (int r = 0; r < n_rows; r++)
        cnt[r + 1] += cnt[r];

    int total = cnt[n_rows];
    int *tmp = (int *)malloc((size_t)(total > 0 ? total : 1) * sizeof(int));
    int *cur = (int *)malloc((size_t)(n_rows > 0 ? n_rows : 1) * sizeof(int));
    int *seen = (int *)malloc((size_t)(n_cols > 0 ? n_cols : 1) * sizeof(int));
    int *ptr = (int *)malloc((size_t)(n_rows + 1) * sizeof(int));
    if (!tmp || !cur || !seen || !ptr) {
        free(cnt); free(tmp); free(cur); free(seen); free(ptr);
        return 0;
    }

    memcpy(cur, cnt, (size_t)n_rows * sizeof(int));
    for (int e = 0; e < n_edges; e++) {
        int u = u_arr[e];
        int v = v_arr[e];
        if (u >= 0 && u < n_rows && v >= 0 && v < n_cols)
            tmp[cur[u]++] = v;
    }
    free(cur);

    for (int c = 0; c < n_cols; c++)
        seen[c] = -1;

    int w = 0;
    ptr[0] = 0;
    for (int r = 0; r < n_rows; r++) {
        int row_start = w;
        for (int p = cnt[r]; p < cnt[r + 1]; p++) {
            int v = tmp[p];
            if (seen[v] != r) {
                seen[v] = r;
                tmp[w++] = v;
            }
        }
        int row_len = w - row_start;
        if (row_len > 1) {
            if (row_len <= 16) {
                for (int i = 1; i < row_len; i++) {
                    int key = tmp[row_start + i];
                    int j = i - 1;
                    while (j >= 0 && tmp[row_start + j] > key) {
                        tmp[row_start + j + 1] = tmp[row_start + j];
                        j--;
                    }
                    tmp[row_start + j + 1] = key;
                }
            } else {
                qsort(&tmp[row_start], (size_t)row_len, sizeof(int), lat_cmp_int);
            }
        }
        ptr[r + 1] = w;
    }

    free(cnt);
    free(seen);

    int *idx = (int *)realloc(tmp, (size_t)(w > 0 ? w : 1) * sizeof(int));
    if (idx)
        tmp = idx;

    *ptr_out = ptr;
    *idx_out = tmp;
    *nnz_out = w;
    return 1;
}

/* =========================================================================
 * Phase 3 Helper: Split Oversized CCCs (> max_part_size) in O(|V| + |E|)
 * ========================================================================= */

/*
 * Keep atomic internal device nodes (BSIM4 private nodes, floating VSRC triples)
 * glued to a single representative node inside an oversized CCC before BFS
 * level-chunking so we never tear a VSRC branch from its terminals or a MOSFET
 * dNodePrime/sNodePrime/gNodePrime from its channel.
 */
static int
lat_split_oversized_cccs(CKTcircuit *ckt,
                         const LatDevCodes *dc,
                         int n_rhs,
                         const unsigned char *is_torn,
                         int max_part_size,
                         int *node_comp,
                         int *n_comps_io)
{
    int n_comps = *n_comps_io;
    if (n_comps <= 0 || max_part_size <= 0)
        return 1;

    int *comp_sz = (int *)calloc((size_t)n_comps, sizeof(int));
    if (!comp_sz)
        return 0;
    for (int u = 1; u < n_rhs; u++) {
        int c = node_comp[u];
        if (c >= 0 && c < n_comps)
            comp_sz[c]++;
    }

    int n_oversized_nodes = 0;
    for (int c = 0; c < n_comps; c++) {
        if (comp_sz[c] > max_part_size)
            n_oversized_nodes += comp_sz[c];
    }
    if (n_oversized_nodes == 0) {
        free(comp_sz);
        return 1;
    }

    /* Map oversized nodes to compact indices 0 .. n_oversized_nodes - 1 */
    int *ov_idx  = (int *)malloc((size_t)n_rhs * sizeof(int));
    int *ov_node = (int *)malloc((size_t)n_oversized_nodes * sizeof(int));
    if (!ov_idx || !ov_node) {
        free(comp_sz); free(ov_idx); free(ov_node);
        return 0;
    }
    for (int u = 0; u < n_rhs; u++)
        ov_idx[u] = -1;

    int k = 0;
    for (int u = 1; u < n_rhs; u++) {
        int c = node_comp[u];
        if (c >= 0 && comp_sz[c] > max_part_size) {
            ov_idx[u] = k;
            ov_node[k] = u;
            k++;
        }
    }

    /* Build atomic-group UF (keeps floating VSRC & BSIM4 private nodes intact) */
    LatUF atom_uf;
    if (!uf_init(&atom_uf, n_oversized_nodes)) {
        free(comp_sz); free(ov_idx); free(ov_node);
        return 0;
    }

    /* Collect undirected conducting edges among oversized nodes */
    LatEdgeBuf eb = {NULL, NULL, 0, 0};

    /* BSIM4v5 */
    if (dc->t_b4v5 >= 0 && ckt->CKThead[dc->t_b4v5]) {
        for (BSIM4v5model *m = (BSIM4v5model *)ckt->CKThead[dc->t_b4v5]; m; m = BSIM4v5nextModel(m)) {
            for (BSIM4v5instance *h = BSIM4v5instances(m); h; h = BSIM4v5nextInstance(h)) {
                int cn[10];
                int nc = lat_b4v5_channel_nodes(h, cn);
                int anchor = -1;
                for (int i = 0; i < nc; i++) {
                    int u = cn[i];
                    if (u > 0 && u < n_rhs && !is_torn[u] && ov_idx[u] >= 0) {
                        int iu = ov_idx[u];
                        if (anchor < 0) {
                            anchor = iu;
                        } else {
                            if (!ebuf_push(&eb, anchor, iu) || !ebuf_push(&eb, iu, anchor))
                                goto oom;
                            /* Keep private internal nodes glued atomically to anchor */
                            if (u != h->BSIM4v5dNode && u != h->BSIM4v5sNode)
                                uf_union(&atom_uf, anchor, iu);
                        }
                    }
                }
            }
        }
    }
    /* BSIM4v6 */
    if (dc->t_b4v6 >= 0 && ckt->CKThead[dc->t_b4v6]) {
        for (BSIM4v6model *m = (BSIM4v6model *)ckt->CKThead[dc->t_b4v6]; m; m = BSIM4v6nextModel(m)) {
            for (BSIM4v6instance *h = BSIM4v6instances(m); h; h = BSIM4v6nextInstance(h)) {
                int cn[10];
                int nc = lat_b4v6_channel_nodes(h, cn);
                int anchor = -1;
                for (int i = 0; i < nc; i++) {
                    int u = cn[i];
                    if (u > 0 && u < n_rhs && !is_torn[u] && ov_idx[u] >= 0) {
                        int iu = ov_idx[u];
                        if (anchor < 0) {
                            anchor = iu;
                        } else {
                            if (!ebuf_push(&eb, anchor, iu) || !ebuf_push(&eb, iu, anchor))
                                goto oom;
                            if (u != h->BSIM4v6dNode && u != h->BSIM4v6sNode)
                                uf_union(&atom_uf, anchor, iu);
                        }
                    }
                }
            }
        }
    }
    /* Resistors */
    if (dc->t_res >= 0 && ckt->CKThead[dc->t_res]) {
        for (RESmodel *m = (RESmodel *)ckt->CKThead[dc->t_res]; m; m = RESnextModel(m)) {
            for (RESinstance *h = RESinstances(m); h; h = RESnextInstance(h)) {
                int p = h->RESposNode, n = h->RESnegNode;
                if (p > 0 && p < n_rhs && n > 0 && n < n_rhs &&
                    !is_torn[p] && !is_torn[n] && ov_idx[p] >= 0 && ov_idx[n] >= 0 &&
                    ov_idx[p] != ov_idx[n]) {
                    if (!ebuf_push(&eb, ov_idx[p], ov_idx[n]) ||
                        !ebuf_push(&eb, ov_idx[n], ov_idx[p]))
                        goto oom;
                }
            }
        }
    }
    /* Strong Capacitors (>= 10 fF) */
    if (dc->t_cap >= 0 && ckt->CKThead[dc->t_cap]) {
        for (CAPmodel *m = (CAPmodel *)ckt->CKThead[dc->t_cap]; m; m = CAPnextModel(m)) {
            for (CAPinstance *h = CAPinstances(m); h; h = CAPnextInstance(h)) {
                if (lat_cap_eff_val(h) < LAT_STRONG_CAP_THRESH)
                    continue;
                int p = h->CAPposNode, n = h->CAPnegNode;
                if (p > 0 && p < n_rhs && n > 0 && n < n_rhs &&
                    !is_torn[p] && !is_torn[n] && ov_idx[p] >= 0 && ov_idx[n] >= 0 &&
                    ov_idx[p] != ov_idx[n]) {
                    if (!ebuf_push(&eb, ov_idx[p], ov_idx[n]) ||
                        !ebuf_push(&eb, ov_idx[n], ov_idx[p]))
                        goto oom;
                }
            }
        }
    }
    /* Diodes */
    if (dc->t_dio >= 0 && ckt->CKThead[dc->t_dio]) {
        for (DIOmodel *m = (DIOmodel *)ckt->CKThead[dc->t_dio]; m; m = DIOnextModel(m)) {
            for (DIOinstance *h = DIOinstances(m); h; h = DIOnextInstance(h)) {
                int dn[6];
                int nd = lat_dio_nodes(h, dn);
                int anchor = -1;
                for (int i = 0; i < nd; i++) {
                    int u = dn[i];
                    if (u > 0 && u < n_rhs && !is_torn[u] && ov_idx[u] >= 0) {
                        int iu = ov_idx[u];
                        if (anchor < 0) anchor = iu;
                        else {
                            if (!ebuf_push(&eb, anchor, iu) || !ebuf_push(&eb, iu, anchor))
                                goto oom;
                            if (u != h->DIOposNode && u != h->DIOnegNode)
                                uf_union(&atom_uf, anchor, iu);
                        }
                    }
                }
            }
        }
    }
    /* Floating Vsources: keep {pos, neg, br} atomic */
    if (dc->t_vsrc >= 0 && ckt->CKThead[dc->t_vsrc]) {
        for (VSRCmodel *m = (VSRCmodel *)ckt->CKThead[dc->t_vsrc]; m; m = VSRCnextModel(m)) {
            for (VSRCinstance *h = VSRCinstances(m); h; h = VSRCnextInstance(h)) {
                int vn[3] = { h->VSRCposNode, h->VSRCnegNode, h->VSRCbranch };
                int anchor = -1;
                for (int i = 0; i < 3; i++) {
                    int u = vn[i];
                    if (u > 0 && u < n_rhs && !is_torn[u] && ov_idx[u] >= 0) {
                        int iu = ov_idx[u];
                        if (anchor < 0) anchor = iu;
                        else {
                            uf_union(&atom_uf, anchor, iu);
                            if (!ebuf_push(&eb, anchor, iu) || !ebuf_push(&eb, iu, anchor))
                                goto oom;
                        }
                    }
                }
            }
        }
    }
    /* Floating Isources */
    if (dc->t_isrc >= 0 && ckt->CKThead[dc->t_isrc]) {
        for (ISRCmodel *m = (ISRCmodel *)ckt->CKThead[dc->t_isrc]; m; m = ISRCnextModel(m)) {
            for (ISRCinstance *h = ISRCinstances(m); h; h = ISRCnextInstance(h)) {
                int p = h->ISRCposNode, n = h->ISRCnegNode;
                if (p > 0 && p < n_rhs && n > 0 && n < n_rhs &&
                    !is_torn[p] && !is_torn[n] && ov_idx[p] >= 0 && ov_idx[n] >= 0 &&
                    ov_idx[p] != ov_idx[n]) {
                    if (!ebuf_push(&eb, ov_idx[p], ov_idx[n]) ||
                        !ebuf_push(&eb, ov_idx[n], ov_idx[p]))
                        goto oom;
                }
            }
        }
    }

    /* Contract oversized nodes into atomic supernodes */
    int *atom_id = (int *)malloc((size_t)n_oversized_nodes * sizeof(int));
    int *atom_sz = (int *)calloc((size_t)n_oversized_nodes, sizeof(int));
    if (!atom_id || !atom_sz) {
        free(atom_id); free(atom_sz);
        goto oom;
    }
    int n_atoms = 0;
    for (int i = 0; i < n_oversized_nodes; i++)
        atom_id[i] = -1;
    for (int i = 0; i < n_oversized_nodes; i++) {
        int r = uf_find(&atom_uf, i);
        if (atom_id[r] < 0)
            atom_id[r] = n_atoms++;
        atom_id[i] = atom_id[r];
        atom_sz[atom_id[i]]++;
    }

    /* Map edges onto atom IDs */
    for (int e = 0; e < eb.len; e++) {
        eb.src[e] = atom_id[eb.src[e]];
        eb.dst[e] = atom_id[eb.dst[e]];
    }

    int *ap = NULL, *ai = NULL, anz = 0;
    if (!lat_build_csr_dedup(n_atoms, n_atoms, eb.src, eb.dst, eb.len, &ap, &ai, &anz)) {
        free(atom_id); free(atom_sz);
        goto oom;
    }
    ebuf_free(&eb);

    /* BFS chunking over atoms into balanced chunks <= max_part_size */
    int *atom_new_comp = (int *)malloc((size_t)n_atoms * sizeof(int));
    int *queue = (int *)malloc((size_t)n_atoms * sizeof(int));
    int *vis = (int *)calloc((size_t)n_atoms, sizeof(int));
    if (!atom_new_comp || !queue || !vis) {
        free(atom_id); free(atom_sz); free(ap); free(ai);
        free(atom_new_comp); free(queue); free(vis);
        goto oom;
    }
    for (int a = 0; a < n_atoms; a++)
        atom_new_comp[a] = -1;

    /* Group atoms by their original oversized component ID via a single pass */
    int *atom_orig_comp = (int *)malloc((size_t)n_atoms * sizeof(int));
    if (!atom_orig_comp) {
        free(atom_id); free(atom_sz); free(ap); free(ai);
        free(atom_new_comp); free(queue); free(vis);
        goto oom;
    }
    for (int i = 0; i < n_oversized_nodes; i++)
        atom_orig_comp[atom_id[i]] = node_comp[ov_node[i]];

    int next_comp = n_comps;
    int vis_tag = 1;

    for (int start = 0; start < n_atoms; start++) {
        while (atom_new_comp[start] < 0) {
            int oc = atom_orig_comp[start];
            int total_sz = comp_sz[oc];
            int n_chunks = (total_sz + max_part_size - 1) / max_part_size;
            if (n_chunks < 2) n_chunks = 2;
            int target_sz = (total_sz + n_chunks - 1) / n_chunks;
            if (target_sz > max_part_size) target_sz = max_part_size;
            if (target_sz < 1) target_sz = 1;

            /* Find a peripheral seed in the unassigned portion of oc via 2-pass BFS */
            int seed = start;
            for (int pass = 0; pass < 2; pass++) {
                vis_tag++;
                int qh = 0, qt = 0;
                queue[qt++] = seed;
                vis[seed] = vis_tag;
                while (qh < qt) {
                    int u = queue[qh++];
                    for (int p = ap[u]; p < ap[u + 1]; p++) {
                        int v = ai[p];
                        if (atom_orig_comp[v] == oc && atom_new_comp[v] < 0 && vis[v] != vis_tag) {
                            vis[v] = vis_tag;
                            queue[qt++] = v;
                        }
                    }
                }
                if (qt > 0)
                    seed = queue[qt - 1];
            }

            /* Grow BFS chunk from seed up to target_sz nodes */
            int cid = next_comp++;
            int cur_sz = 0;
            int qh = 0, qt = 0;
            queue[qt++] = seed;
            atom_new_comp[seed] = cid;
            cur_sz += atom_sz[seed];

            while (qh < qt && cur_sz < target_sz) {
                int u = queue[qh++];
                for (int p = ap[u]; p < ap[u + 1]; p++) {
                    int v = ai[p];
                    if (atom_orig_comp[v] == oc && atom_new_comp[v] < 0) {
                        if (cur_sz + atom_sz[v] <= max_part_size || cur_sz == 0) {
                            atom_new_comp[v] = cid;
                            cur_sz += atom_sz[v];
                            queue[qt++] = v;
                            if (cur_sz >= target_sz)
                                break;
                        }
                    }
                }
            }
        }
    }

    /* Write split component IDs back to node_comp */
    for (int i = 0; i < n_oversized_nodes; i++) {
        node_comp[ov_node[i]] = atom_new_comp[atom_id[i]];
    }

    *n_comps_io = next_comp;

    free(atom_orig_comp);
    free(atom_new_comp);
    free(queue);
    free(vis);
    free(ap);
    free(ai);
    free(atom_id);
    free(atom_sz);
    uf_free(&atom_uf);
    free(comp_sz);
    free(ov_idx);
    free(ov_node);
    return 1;

oom:
    ebuf_free(&eb);
    uf_free(&atom_uf);
    free(comp_sz);
    free(ov_idx);
    free(ov_node);
    return 0;
}

/* =========================================================================
 * Phase 6 Helper: 2-Round WL Canonical Local Node Ordering per Partition
 * ========================================================================= */

typedef struct {
    int      node;
    uint64_t k1;
    uint64_t k0;
} LatNodeSortItem;

static int
lat_cmp_node_sort(const void *a, const void *b)
{
    const LatNodeSortItem *xa = (const LatNodeSortItem *)a;
    const LatNodeSortItem *xb = (const LatNodeSortItem *)b;
    if (xa->k1 != xb->k1) return (xa->k1 > xb->k1) ? 1 : -1;
    if (xa->k0 != xb->k0) return (xa->k0 > xb->k0) ? 1 : -1;
    return (xa->node > xb->node) - (xa->node < xb->node);
}

static void
lat_canonicalize_part_nodes(LatPartitionGraph *g, LatPartition *part,
                            uint64_t *k0_buf, uint64_t *k1_buf,
                            LatNodeSortItem *sort_buf)
{
    const int n_int = part->n_int;
    if (n_int <= 1)
        return;

    const int pid = part->id;
    const int n_rhs = g->n_rhs;
    const int *n2p = g->node_to_part;
    const int *n2l = g->node_to_local;

    for (int i = 0; i < n_int; i++)
        k0_buf[i] = 0;

    /* Round 0: Local device-role signature per internal node (order-independent sums) */
    for (int d = 0; d < part->n_devs; d++) {
        const LatDevRef *dr = &part->devs[d];
        switch (dr->kind) {
        case LAT_DEV_BSIM4V5: {
            const BSIM4v5instance *h = (const BSIM4v5instance *)dr->inst;
            const BSIM4v5model *m = BSIM4v5modPtr(h);
            uint64_t pol = (m && m->BSIM4v5type < 0) ? 0x100ULL : 0x200ULL;
            int nodes[10] = {
                h->BSIM4v5dNode, h->BSIM4v5sNode, h->BSIM4v5gNodeExt, h->BSIM4v5bNode,
                h->BSIM4v5dNodePrime, h->BSIM4v5sNodePrime, h->BSIM4v5gNodePrime,
                h->BSIM4v5gNodeMid, h->BSIM4v5bNodePrime, h->BSIM4v5qNode
            };
            for (int r = 0; r < 10; r++) {
                int u = nodes[r];
                if (u > 0 && u < n_rhs && n2p[u] == pid) {
                    int li = n2l[u];
                    k0_buf[li] += lat_splitmix64(pol + (uint64_t)r * 17ULL + 1ULL);
                }
            }
            break;
        }
        case LAT_DEV_BSIM4V6: {
            const BSIM4v6instance *h = (const BSIM4v6instance *)dr->inst;
            const BSIM4v6model *m = BSIM4v6modPtr(h);
            uint64_t pol = (m && m->BSIM4v6type < 0) ? 0x300ULL : 0x400ULL;
            int nodes[10] = {
                h->BSIM4v6dNode, h->BSIM4v6sNode, h->BSIM4v6gNodeExt, h->BSIM4v6bNode,
                h->BSIM4v6dNodePrime, h->BSIM4v6sNodePrime, h->BSIM4v6gNodePrime,
                h->BSIM4v6gNodeMid, h->BSIM4v6bNodePrime, h->BSIM4v6qNode
            };
            for (int r = 0; r < 10; r++) {
                int u = nodes[r];
                if (u > 0 && u < n_rhs && n2p[u] == pid) {
                    int li = n2l[u];
                    k0_buf[li] += lat_splitmix64(pol + (uint64_t)r * 17ULL + 1ULL);
                }
            }
            break;
        }
        case LAT_DEV_CAP: {
            const CAPinstance *h = (const CAPinstance *)dr->inst;
            int p = h->CAPposNode, n = h->CAPnegNode;
            int inp = (p > 0 && p < n_rhs && n2p[p] == pid);
            int inn = (n > 0 && n < n_rhs && n2p[n] == pid);
            uint64_t tag = (inp && inn) ? 0x501ULL : 0x502ULL;
            if (inp) k0_buf[n2l[p]] += lat_splitmix64(tag);
            if (inn) k0_buf[n2l[n]] += lat_splitmix64(tag);
            break;
        }
        case LAT_DEV_RES: {
            const RESinstance *h = (const RESinstance *)dr->inst;
            int p = h->RESposNode, n = h->RESnegNode;
            int inp = (p > 0 && p < n_rhs && n2p[p] == pid);
            int inn = (n > 0 && n < n_rhs && n2p[n] == pid);
            uint64_t tag = (inp && inn) ? 0x601ULL : 0x602ULL;
            if (inp) k0_buf[n2l[p]] += lat_splitmix64(tag);
            if (inn) k0_buf[n2l[n]] += lat_splitmix64(tag);
            break;
        }
        case LAT_DEV_DIO: {
            const DIOinstance *h = (const DIOinstance *)dr->inst;
            int dn[6] = { h->DIOposNode, h->DIOnegNode, h->DIOposPrimeNode,
                          h->DIOposSwPrimeNode, h->DIOqpNode, h->DIOtempNode };
            for (int r = 0; r < 6; r++) {
                int u = dn[r];
                if (u > 0 && u < n_rhs && n2p[u] == pid)
                    k0_buf[n2l[u]] += lat_splitmix64(0x700ULL + (uint64_t)r);
            }
            break;
        }
        case LAT_DEV_VSRC: {
            const VSRCinstance *h = (const VSRCinstance *)dr->inst;
            int vn[3] = { h->VSRCposNode, h->VSRCnegNode, h->VSRCbranch };
            for (int r = 0; r < 3; r++) {
                int u = vn[r];
                if (u > 0 && u < n_rhs && n2p[u] == pid)
                    k0_buf[n2l[u]] += lat_splitmix64(0x800ULL + (uint64_t)r);
            }
            break;
        }
        case LAT_DEV_ISRC: {
            const ISRCinstance *h = (const ISRCinstance *)dr->inst;
            int in[2] = { h->ISRCposNode, h->ISRCnegNode };
            for (int r = 0; r < 2; r++) {
                int u = in[r];
                if (u > 0 && u < n_rhs && n2p[u] == pid)
                    k0_buf[n2l[u]] += lat_splitmix64(0x900ULL + (uint64_t)r);
            }
            break;
        }
        default:
            break;
        }
    }

    /* Round 1: 1-hop WL neighbor color aggregation across devices */
    for (int i = 0; i < n_int; i++)
        k1_buf[i] = lat_splitmix64(k0_buf[i]);

    for (int d = 0; d < part->n_devs; d++) {
        const LatDevRef *dr = &part->devs[d];
        int nodes[12];
        int nn = lat_devref_all_nodes(dr, nodes);
        int locs[12];
        int nl = 0;
        for (int i = 0; i < nn; i++) {
            int u = nodes[i];
            if (u > 0 && u < n_rhs && n2p[u] == pid) {
                int li = n2l[u];
                int dup = 0;
                for (int j = 0; j < nl; j++) {
                    if (locs[j] == li) { dup = 1; break; }
                }
                if (!dup) locs[nl++] = li;
            }
        }
        uint64_t dtag = (uint64_t)(dr->kind + 1) * 0x10001ULL;
        for (int i = 0; i < nl; i++) {
            int li = locs[i];
            for (int j = 0; j < nl; j++) {
                if (i == j) continue;
                k1_buf[li] += lat_splitmix64(k0_buf[locs[j]] ^ dtag);
            }
        }
    }

    for (int i = 0; i < n_int; i++) {
        sort_buf[i].node = part->int_nodes[i];
        sort_buf[i].k1   = k1_buf[i];
        sort_buf[i].k0   = k0_buf[i];
    }

    if (n_int <= 16) {
        for (int i = 1; i < n_int; i++) {
            LatNodeSortItem key = sort_buf[i];
            int j = i - 1;
            while (j >= 0 && lat_cmp_node_sort(&sort_buf[j], &key) > 0) {
                sort_buf[j + 1] = sort_buf[j];
                j--;
            }
            sort_buf[j + 1] = key;
        }
    } else {
        qsort(sort_buf, (size_t)n_int, sizeof(LatNodeSortItem), lat_cmp_node_sort);
    }

    for (int i = 0; i < n_int; i++) {
        int u = sort_buf[i].node;
        part->int_nodes[i] = u;
        g->node_to_local[u] = i;
    }
}

/* =========================================================================
 * Phase 9 Helper: Exact Isomorphic Structural Hash & Template Table
 * ========================================================================= */

static inline int
lat_enc_term(const LatPartitionGraph *g, int pid, int u)
{
    if (u <= 0 || u >= g->n_rhs)
        return -1; /* Ground */
    if (g->node_to_part[u] == pid)
        return g->node_to_local[u]; /* 0 .. n_int - 1 */
    if (g->is_rail[u])
        return -2; /* Grounded DC rail */
    return -3;     /* External signal / hub port */
}

static uint64_t
lat_hash_devref(const LatPartitionGraph *g, int pid, const LatDevRef *dr)
{
    uint64_t h = lat_splitmix64(((uint64_t)dr->kind << 8) |
                                (uint64_t)(dr->flags & (LAT_DEV_FLAG_INTERNAL |
                                                        LAT_DEV_FLAG_BOUNDARY |
                                                        LAT_DEV_FLAG_TIMEVAR)));
    switch (dr->kind) {
    case LAT_DEV_BSIM4V5: {
        const BSIM4v5instance *ins = (const BSIM4v5instance *)dr->inst;
        const BSIM4v5model *mod = BSIM4v5modPtr(ins);
        uint64_t meta = ((mod && mod->BSIM4v5type < 0) ? 1ULL : 0ULL) |
                        ((ins->BSIM4v5rgateMod > 0) ? 2ULL : 0ULL) |
                        ((ins->BSIM4v5rbodyMod > 0) ? 4ULL : 0ULL) |
                        ((ins->BSIM4v5trnqsMod > 0) ? 8ULL : 0ULL);
        h = lat_hash_mix(h, meta);
        int terms[12] = {
            ins->BSIM4v5dNode, ins->BSIM4v5gNodeExt, ins->BSIM4v5sNode, ins->BSIM4v5bNode,
            ins->BSIM4v5dNodePrime, ins->BSIM4v5gNodePrime, ins->BSIM4v5gNodeMid,
            ins->BSIM4v5sNodePrime, ins->BSIM4v5bNodePrime, ins->BSIM4v5dbNode,
            ins->BSIM4v5sbNode, ins->BSIM4v5qNode
        };
        for (int i = 0; i < 12; i++) {
            int e = lat_enc_term(g, pid, terms[i]);
            h = lat_hash_mix(h, ((uint64_t)(uint32_t)(e + 4) << 4) | (uint64_t)i);
        }
        break;
    }
    case LAT_DEV_BSIM4V6: {
        const BSIM4v6instance *ins = (const BSIM4v6instance *)dr->inst;
        const BSIM4v6model *mod = BSIM4v6modPtr(ins);
        uint64_t meta = ((mod && mod->BSIM4v6type < 0) ? 1ULL : 0ULL) |
                        ((ins->BSIM4v6rgateMod > 0) ? 2ULL : 0ULL) |
                        ((ins->BSIM4v6rbodyMod > 0) ? 4ULL : 0ULL) |
                        ((ins->BSIM4v6trnqsMod > 0) ? 8ULL : 0ULL);
        h = lat_hash_mix(h, meta);
        int terms[12] = {
            ins->BSIM4v6dNode, ins->BSIM4v6gNodeExt, ins->BSIM4v6sNode, ins->BSIM4v6bNode,
            ins->BSIM4v6dNodePrime, ins->BSIM4v6gNodePrime, ins->BSIM4v6gNodeMid,
            ins->BSIM4v6sNodePrime, ins->BSIM4v6bNodePrime, ins->BSIM4v6dbNode,
            ins->BSIM4v6sbNode, ins->BSIM4v6qNode
        };
        for (int i = 0; i < 12; i++) {
            int e = lat_enc_term(g, pid, terms[i]);
            h = lat_hash_mix(h, ((uint64_t)(uint32_t)(e + 4) << 4) | (uint64_t)i);
        }
        break;
    }
    case LAT_DEV_CAP: {
        const CAPinstance *ins = (const CAPinstance *)dr->inst;
        int e0 = lat_enc_term(g, pid, ins->CAPposNode);
        int e1 = lat_enc_term(g, pid, ins->CAPnegNode);
        if (e0 > e1) { int t = e0; e0 = e1; e1 = t; }
        h = lat_hash_mix(h, ((uint64_t)(uint32_t)(e0 + 4) << 32) | (uint32_t)(e1 + 4));
        break;
    }
    case LAT_DEV_RES: {
        const RESinstance *ins = (const RESinstance *)dr->inst;
        int e0 = lat_enc_term(g, pid, ins->RESposNode);
        int e1 = lat_enc_term(g, pid, ins->RESnegNode);
        if (e0 > e1) { int t = e0; e0 = e1; e1 = t; }
        h = lat_hash_mix(h, ((uint64_t)(uint32_t)(e0 + 4) << 32) | (uint32_t)(e1 + 4));
        break;
    }
    case LAT_DEV_DIO: {
        const DIOinstance *ins = (const DIOinstance *)dr->inst;
        int terms[6] = { ins->DIOposNode, ins->DIOnegNode, ins->DIOposPrimeNode,
                         ins->DIOposSwPrimeNode, ins->DIOqpNode, ins->DIOtempNode };
        for (int i = 0; i < 6; i++) {
            int e = lat_enc_term(g, pid, terms[i]);
            h = lat_hash_mix(h, ((uint64_t)(uint32_t)(e + 4) << 4) | (uint64_t)i);
        }
        break;
    }
    case LAT_DEV_VSRC: {
        const VSRCinstance *ins = (const VSRCinstance *)dr->inst;
        int e0 = lat_enc_term(g, pid, ins->VSRCposNode);
        int e1 = lat_enc_term(g, pid, ins->VSRCnegNode);
        int eb = lat_enc_term(g, pid, ins->VSRCbranch);
        h = lat_hash_mix(h, (uint64_t)(uint32_t)(e0 + 4));
        h = lat_hash_mix(h, (uint64_t)(uint32_t)(e1 + 4));
        h = lat_hash_mix(h, (uint64_t)(uint32_t)(eb + 4));
        break;
    }
    case LAT_DEV_ISRC: {
        const ISRCinstance *ins = (const ISRCinstance *)dr->inst;
        int e0 = lat_enc_term(g, pid, ins->ISRCposNode);
        int e1 = lat_enc_term(g, pid, ins->ISRCnegNode);
        h = lat_hash_mix(h, ((uint64_t)(uint32_t)(e0 + 4) << 32) | (uint32_t)(e1 + 4));
        break;
    }
    default:
        break;
    }
    return h;
}

typedef struct {
    uint64_t h1;
    uint64_t h2;
    int      n_int;
    int      n_ports;
    int      n_devs;
    int      tpl_id;
} LatTplHashSlot;

/* =========================================================================
 * Public API: lat_graph_destroy
 * ========================================================================= */

void
lat_graph_destroy(LatPartitionGraph *g)
{
    if (!g)
        return;

    free(g->node_to_part);
    free(g->node_to_local);
    free(g->is_rail);
    free(g->is_hub);
    free(g->is_timevar_node);

    free(g->rail_nodes);
    free(g->rail_branches);
    free(g->rail_dc_val);

    /*
     * Note: templates[t].klu_sym is freed by lat_subsolver_destroy() (which
     * owns klu_common). Free any leftover Ap/Ai only if still non-NULL.
     */
    if (g->templates) {
        for (int t = 0; t < g->n_templates; t++) {
            free(g->templates[t].Ap);
            free(g->templates[t].Ai);
        }
        free(g->templates);
    }

    free(g->parts);
    free(g->int_node_pool);
    free(g->port_node_pool);
    free(g->port_driver_pool);
    free(g->port_rail_pool);
    free(g->dev_pool);

    free(g->fanout_ptr);
    free(g->fanout_idx);
    free(g->fanin_ptr);
    free(g->fanin_idx);
    free(g->node_fanout_ptr);
    free(g->node_fanout_part);

    free(g);
}

/* =========================================================================
 * Public API: lat_graph_print_summary
 * ========================================================================= */

void
lat_graph_print_summary(const LatPartitionGraph *g, FILE *fp)
{
    if (!g)
        return;
    FILE *out = fp ? fp : stderr;
    double reuse = (g->n_templates > 0)
                 ? ((double)g->n_parts / (double)g->n_templates)
                 : 0.0;
    fprintf(out,
            "[LAT_PART] N=%d parts=%d templates=%d (reuse=%.1fx) rails=%d hubs=%d "
            "unsup=%d eligible=%d build=%.3fms\n",
            (g->n_rhs > 0) ? (g->n_rhs - 1) : 0,
            g->n_parts, g->n_templates, reuse,
            g->n_rails, g->n_hubs, g->n_unsupported,
            g->eligible, g->build_time_s * 1000.0);
    fprintf(out,
            "[LAT_PART]   classes(dig=%d mix=%d ana=%d drv=%d) max_n_int=%d "
            "int_nodes=%d ports=%d devs=%d fanout_edges=%d\n",
            g->n_digital_parts, g->n_mixed_parts, g->n_analog_parts, g->n_driver_parts,
            g->max_part_n_int, g->total_int_nodes, g->total_port_nodes,
            g->total_dev_refs, g->fanout_nnz);
    if (!g->eligible && g->ineligible_reason[0]) {
        fprintf(out, "[LAT_PART]   ineligible: %s\n", g->ineligible_reason);
    }
}

/* =========================================================================
 * Public API: lat_graph_build
 * ========================================================================= */

LatPartitionGraph *
lat_graph_build(CKTcircuit *ckt, const LatConfig *cfg)
{
    if (!ckt)
        return NULL;

    const double t0 = lat_now_sec();

    /* Effective configuration with defensive defaults */
    int    min_nodes       = (cfg && cfg->min_nodes > 0) ? cfg->min_nodes : 64;
    int    min_part_size   = (cfg && cfg->min_part_size > 0) ? cfg->min_part_size : 4;
    int    max_part_size   = (cfg && cfg->max_part_size > 0) ? cfg->max_part_size : 256;
    int    hub_deg_thresh  = (cfg && cfg->hub_degree_thresh > 0) ? cfg->hub_degree_thresh : 32;
    double max_analog_frac = (cfg && cfg->max_analog_frac > 0.0) ? cfg->max_analog_frac : 0.85;
    if (min_part_size > max_part_size)
        min_part_size = max_part_size;

    const int n_rhs = ckt->CKTmaxEqNum;
    if (n_rhs <= 1)
        return NULL;

    LatPartitionGraph *g = (LatPartitionGraph *)calloc(1, sizeof(LatPartitionGraph));
    if (!g)
        return NULL;

    g->n_rhs = n_rhs;
    g->node_to_part    = (int *)malloc((size_t)(n_rhs + 1) * sizeof(int));
    g->node_to_local   = (int *)malloc((size_t)(n_rhs + 1) * sizeof(int));
    g->is_rail         = (unsigned char *)calloc((size_t)(n_rhs + 1), 1);
    g->is_hub          = (unsigned char *)calloc((size_t)(n_rhs + 1), 1);
    g->is_timevar_node = (unsigned char *)calloc((size_t)(n_rhs + 1), 1);
    if (!g->node_to_part || !g->node_to_local || !g->is_rail ||
        !g->is_hub || !g->is_timevar_node) {
        lat_graph_destroy(g);
        return NULL;
    }
    for (int i = 0; i <= n_rhs; i++) {
        g->node_to_part[i]  = -1;
        g->node_to_local[i] = -1;
    }

    LatDevCodes dc;
    lat_lookup_dev_codes(&dc);

    /* ---------------------------------------------------------------------
     * Phase 0: Preflight -- Check Unsupported Device Types & Minimum Size
     * --------------------------------------------------------------------- */
    char first_unsup_name[64];
    first_unsup_name[0] = '\0';
    int n_unsup = 0;

    for (int t = 0; t < DEVmaxnum; t++) {
        if (!ckt->CKThead[t])
            continue;
        if (t == dc.t_b4v5 || t == dc.t_b4v6 || t == dc.t_cap ||
            t == dc.t_res  || t == dc.t_dio  || t == dc.t_vsrc ||
            t == dc.t_isrc)
            continue;

        int inst_cnt = 0;
        for (GENmodel *m = ckt->CKThead[t]; m; m = m->GENnextModel) {
            for (GENinstance *inst = m->GENinstances; inst; inst = inst->GENnextInstance)
                inst_cnt++;
        }
        if (inst_cnt > 0) {
            if (n_unsup == 0 && DEVices[t] && DEVices[t]->DEVpublic.name) {
                snprintf(first_unsup_name, sizeof(first_unsup_name),
                         "%s", DEVices[t]->DEVpublic.name);
            }
            n_unsup += inst_cnt;
        }
    }

    g->n_unsupported = n_unsup;
    if (n_unsup > 0) {
        g->eligible = 0;
        snprintf(g->ineligible_reason, sizeof(g->ineligible_reason),
                 "unsupported devices (%d instances, e.g. %s)",
                 n_unsup, first_unsup_name[0] ? first_unsup_name : "unknown");
        g->build_time_s = lat_now_sec() - t0;
        return g;
    }

    if ((n_rhs - 1) < min_nodes) {
        g->eligible = 0;
        snprintf(g->ineligible_reason, sizeof(g->ineligible_reason),
                 "circuit too small (N=%d < min_nodes=%d)", n_rhs - 1, min_nodes);
        g->build_time_s = lat_now_sec() - t0;
        return g;
    }

    /* ---------------------------------------------------------------------
     * Phase 1: Power/Ground Rail Tearing, Time-Varying Drivers & Degrees
     * --------------------------------------------------------------------- */
    unsigned char *is_gnd_tv_vsrc = (unsigned char *)calloc((size_t)(n_rhs + 1), 1);
    unsigned char *node_touched   = (unsigned char *)calloc((size_t)(n_rhs + 1), 1);
    int           *cond_deg       = (int *)calloc((size_t)(n_rhs + 1), sizeof(int));
    double        *rail_v_map     = (double *)calloc((size_t)(n_rhs + 1), sizeof(double));
    unsigned char *is_torn        = (unsigned char *)calloc((size_t)(n_rhs + 1), 1);
    if (!is_gnd_tv_vsrc || !node_touched || !cond_deg || !rail_v_map || !is_torn) {
        free(is_gnd_tv_vsrc); free(node_touched); free(cond_deg);
        free(rail_v_map); free(is_torn);
        lat_graph_destroy(g);
        return NULL;
    }

    int rail_cap = 16;
    g->rail_nodes    = (int *)malloc((size_t)rail_cap * sizeof(int));
    g->rail_branches = (int *)malloc((size_t)rail_cap * sizeof(int));
    g->rail_dc_val   = (double *)malloc((size_t)rail_cap * sizeof(double));
    if (!g->rail_nodes || !g->rail_branches || !g->rail_dc_val) {
        free(is_gnd_tv_vsrc); free(node_touched); free(cond_deg);
        free(rail_v_map); free(is_torn);
        lat_graph_destroy(g);
        return NULL;
    }

    /* 1a. Detect grounded DC rails and grounded time-varying VSRCs */
    if (dc.t_vsrc >= 0 && ckt->CKThead[dc.t_vsrc]) {
        for (VSRCmodel *m = (VSRCmodel *)ckt->CKThead[dc.t_vsrc]; m; m = VSRCnextModel(m)) {
            for (VSRCinstance *h = VSRCinstances(m); h; h = VSRCnextInstance(h)) {
                int p  = h->VSRCposNode;
                int n  = h->VSRCnegNode;
                int br = h->VSRCbranch;
                int is_dc = lat_vsrc_is_dc(h);

                if (p > 0 && p < n_rhs)   node_touched[p]  = 1;
                if (n > 0 && n < n_rhs)   node_touched[n]  = 1;
                if (br > 0 && br < n_rhs) node_touched[br] = 1;

                if (is_dc && ((p > 0 && n == 0) || (n > 0 && p == 0))) {
                    int u = (p > 0) ? p : n;
                    double val = (p > 0) ? h->VSRCdcValue : -h->VSRCdcValue;
                    if (u > 0 && u < n_rhs && !g->is_rail[u]) {
                        g->is_rail[u] = 1;
                        rail_v_map[u] = val;
                        if (br > 0 && br < n_rhs)
                            g->is_rail[br] = 1;
                        if (g->n_rails >= rail_cap) {
                            rail_cap *= 2;
                            int *rn = (int *)realloc(g->rail_nodes, (size_t)rail_cap * sizeof(int));
                            int *rb = (int *)realloc(g->rail_branches, (size_t)rail_cap * sizeof(int));
                            double *rv = (double *)realloc(g->rail_dc_val, (size_t)rail_cap * sizeof(double));
                            if (!rn || !rb || !rv) {
                                if (rn) g->rail_nodes = rn;
                                if (rb) g->rail_branches = rb;
                                if (rv) g->rail_dc_val = rv;
                                free(is_gnd_tv_vsrc); free(node_touched); free(cond_deg);
                                free(rail_v_map); free(is_torn);
                                lat_graph_destroy(g);
                                return NULL;
                            }
                            g->rail_nodes = rn;
                            g->rail_branches = rb;
                            g->rail_dc_val = rv;
                        }
                        g->rail_nodes[g->n_rails]    = u;
                        g->rail_branches[g->n_rails] = (br > 0 && br < n_rhs) ? br : -1;
                        g->rail_dc_val[g->n_rails]   = val;
                        g->n_rails++;
                    } else if (br > 0 && br < n_rhs) {
                        g->is_rail[br] = 1;
                    }
                } else if (!is_dc) {
                    if (p > 0 && p < n_rhs)   g->is_timevar_node[p]  = 1;
                    if (n > 0 && n < n_rhs)   g->is_timevar_node[n]  = 1;
                    if (br > 0 && br < n_rhs) g->is_timevar_node[br] = 1;
                    if ((p > 0 && n == 0) || (n > 0 && p == 0)) {
                        int u = (p > 0) ? p : n;
                        if (u > 0 && u < n_rhs)
                            is_gnd_tv_vsrc[u] = 1;
                    }
                }
            }
        }

        /* Propagate ideal DC rails across series DC Vsources (e.g., 0V Vmeas) */
        for (int pass = 0; pass < 4; pass++) {
            int added = 0;
            for (VSRCmodel *m = (VSRCmodel *)ckt->CKThead[dc.t_vsrc]; m; m = VSRCnextModel(m)) {
                for (VSRCinstance *h = VSRCinstances(m); h; h = VSRCnextInstance(h)) {
                    if (!lat_vsrc_is_dc(h))
                        continue;
                    int p  = h->VSRCposNode;
                    int n  = h->VSRCnegNode;
                    int br = h->VSRCbranch;
                    if (p > 0 && p < n_rhs && n > 0 && n < n_rhs) {
                        int rp = g->is_rail[p];
                        int rn = g->is_rail[n];
                        if (rp ^ rn) {
                            int u = rp ? n : p;
                            double val = rp ? (rail_v_map[p] - h->VSRCdcValue)
                                            : (rail_v_map[n] + h->VSRCdcValue);
                            g->is_rail[u] = 1;
                            rail_v_map[u] = val;
                            if (br > 0 && br < n_rhs)
                                g->is_rail[br] = 1;
                            if (g->n_rails >= rail_cap) {
                                rail_cap *= 2;
                                int *rnodes = (int *)realloc(g->rail_nodes, (size_t)rail_cap * sizeof(int));
                                int *rbr    = (int *)realloc(g->rail_branches, (size_t)rail_cap * sizeof(int));
                                double *rv  = (double *)realloc(g->rail_dc_val, (size_t)rail_cap * sizeof(double));
                                if (!rnodes || !rbr || !rv) {
                                    if (rnodes) g->rail_nodes = rnodes;
                                    if (rbr) g->rail_branches = rbr;
                                    if (rv) g->rail_dc_val = rv;
                                    free(is_gnd_tv_vsrc); free(node_touched); free(cond_deg);
                                    free(rail_v_map); free(is_torn);
                                    lat_graph_destroy(g);
                                    return NULL;
                                }
                                g->rail_nodes = rnodes;
                                g->rail_branches = rbr;
                                g->rail_dc_val = rv;
                            }
                            g->rail_nodes[g->n_rails]    = u;
                            g->rail_branches[g->n_rails] = (br > 0 && br < n_rhs) ? br : -1;
                            g->rail_dc_val[g->n_rails]   = val;
                            g->n_rails++;
                            added++;
                        }
                    }
                }
            }
            if (added == 0)
                break;
        }
    }

    /* 1b. Scan Isources for time-varying nodes and conducting degree */
    if (dc.t_isrc >= 0 && ckt->CKThead[dc.t_isrc]) {
        for (ISRCmodel *m = (ISRCmodel *)ckt->CKThead[dc.t_isrc]; m; m = ISRCnextModel(m)) {
            for (ISRCinstance *h = ISRCinstances(m); h; h = ISRCnextInstance(h)) {
                int p = h->ISRCposNode, n = h->ISRCnegNode;
                if (p > 0 && p < n_rhs) { node_touched[p] = 1; cond_deg[p]++; }
                if (n > 0 && n < n_rhs) { node_touched[n] = 1; cond_deg[n]++; }
                if (!lat_isrc_is_dc(h)) {
                    if (p > 0 && p < n_rhs) g->is_timevar_node[p] = 1;
                    if (n > 0 && n < n_rhs) g->is_timevar_node[n] = 1;
                }
            }
        }
    }

    /* 1c. Count conducting degree (NEVER counting MOSFET gate/bulk!) */
    if (dc.t_b4v5 >= 0 && ckt->CKThead[dc.t_b4v5]) {
        for (BSIM4v5model *m = (BSIM4v5model *)ckt->CKThead[dc.t_b4v5]; m; m = BSIM4v5nextModel(m)) {
            for (BSIM4v5instance *h = BSIM4v5instances(m); h; h = BSIM4v5nextInstance(h)) {
                if (h->BSIM4v5dNode > 0 && h->BSIM4v5dNode < n_rhs) {
                    node_touched[h->BSIM4v5dNode] = 1;
                    cond_deg[h->BSIM4v5dNode]++;
                }
                if (h->BSIM4v5sNode > 0 && h->BSIM4v5sNode < n_rhs) {
                    node_touched[h->BSIM4v5sNode] = 1;
                    cond_deg[h->BSIM4v5sNode]++;
                }
                if (h->BSIM4v5gNodeExt > 0 && h->BSIM4v5gNodeExt < n_rhs)
                    node_touched[h->BSIM4v5gNodeExt] = 1;
                if (h->BSIM4v5bNode > 0 && h->BSIM4v5bNode < n_rhs)
                    node_touched[h->BSIM4v5bNode] = 1;
                int cn[10];
                int nc = lat_b4v5_channel_nodes(h, cn);
                for (int i = 0; i < nc; i++) {
                    if (cn[i] > 0 && cn[i] < n_rhs)
                        node_touched[cn[i]] = 1;
                }
            }
        }
    }
    if (dc.t_b4v6 >= 0 && ckt->CKThead[dc.t_b4v6]) {
        for (BSIM4v6model *m = (BSIM4v6model *)ckt->CKThead[dc.t_b4v6]; m; m = BSIM4v6nextModel(m)) {
            for (BSIM4v6instance *h = BSIM4v6instances(m); h; h = BSIM4v6nextInstance(h)) {
                if (h->BSIM4v6dNode > 0 && h->BSIM4v6dNode < n_rhs) {
                    node_touched[h->BSIM4v6dNode] = 1;
                    cond_deg[h->BSIM4v6dNode]++;
                }
                if (h->BSIM4v6sNode > 0 && h->BSIM4v6sNode < n_rhs) {
                    node_touched[h->BSIM4v6sNode] = 1;
                    cond_deg[h->BSIM4v6sNode]++;
                }
                if (h->BSIM4v6gNodeExt > 0 && h->BSIM4v6gNodeExt < n_rhs)
                    node_touched[h->BSIM4v6gNodeExt] = 1;
                if (h->BSIM4v6bNode > 0 && h->BSIM4v6bNode < n_rhs)
                    node_touched[h->BSIM4v6bNode] = 1;
                int cn[10];
                int nc = lat_b4v6_channel_nodes(h, cn);
                for (int i = 0; i < nc; i++) {
                    if (cn[i] > 0 && cn[i] < n_rhs)
                        node_touched[cn[i]] = 1;
                }
            }
        }
    }
    if (dc.t_res >= 0 && ckt->CKThead[dc.t_res]) {
        for (RESmodel *m = (RESmodel *)ckt->CKThead[dc.t_res]; m; m = RESnextModel(m)) {
            for (RESinstance *h = RESinstances(m); h; h = RESnextInstance(h)) {
                int p = h->RESposNode, n = h->RESnegNode;
                if (p > 0 && p < n_rhs) { node_touched[p] = 1; cond_deg[p]++; }
                if (n > 0 && n < n_rhs) { node_touched[n] = 1; cond_deg[n]++; }
            }
        }
    }
    if (dc.t_cap >= 0 && ckt->CKThead[dc.t_cap]) {
        for (CAPmodel *m = (CAPmodel *)ckt->CKThead[dc.t_cap]; m; m = CAPnextModel(m)) {
            for (CAPinstance *h = CAPinstances(m); h; h = CAPnextInstance(h)) {
                int p = h->CAPposNode, n = h->CAPnegNode;
                int is_strong = (lat_cap_eff_val(h) >= LAT_STRONG_CAP_THRESH);
                if (p > 0 && p < n_rhs) { node_touched[p] = 1; if (is_strong) cond_deg[p]++; }
                if (n > 0 && n < n_rhs) { node_touched[n] = 1; if (is_strong) cond_deg[n]++; }
            }
        }
    }
    if (dc.t_dio >= 0 && ckt->CKThead[dc.t_dio]) {
        for (DIOmodel *m = (DIOmodel *)ckt->CKThead[dc.t_dio]; m; m = DIOnextModel(m)) {
            for (DIOinstance *h = DIOinstances(m); h; h = DIOnextInstance(h)) {
                int dn[6];
                int nd = lat_dio_nodes(h, dn);
                for (int i = 0; i < nd; i++) {
                    if (dn[i] > 0 && dn[i] < n_rhs) {
                        node_touched[dn[i]] = 1;
                        cond_deg[dn[i]]++;
                    }
                }
            }
        }
    }

    /* Tear ONLY true voltage-stiff DC rails and grounded time-varying VSRCs.
     * High-degree dynamic circuit nodes (CDAC top-plates, buses, RC hubs) are
     * recorded in g->is_hub for diagnostics/classification, but MUST remain
     * owned by a solved partition (node_to_part[u] >= 0) so KCL/charge
     * conservation is never broken by frozen unowned nodes! */
    g->n_hubs = 0;
    for (int u = 1; u < n_rhs; u++) {
        if (g->is_rail[u]) {
            is_torn[u] = 1;
        } else if (is_gnd_tv_vsrc[u]) {
            /* Voltage-stiff grounded timevar VSRC: torn from loads, kept in own driver part */
            is_torn[u] = 1;
        } else if (cond_deg[u] >= hub_deg_thresh) {
            g->is_hub[u] = 1;
            g->n_hubs++;
        }
    }

    free(cond_deg);
    free(rail_v_map);

    /* ---------------------------------------------------------------------
     * Phase 2: Channel-Connected Component (CCC) Extraction via Union-Find
     * --------------------------------------------------------------------- */
    LatUF uf;
    if (!uf_init(&uf, n_rhs)) {
        free(is_gnd_tv_vsrc); free(node_touched); free(is_torn);
        lat_graph_destroy(g);
        return NULL;
    }

    /* Merge BSIM4v5 channel + private internal nodes */
    if (dc.t_b4v5 >= 0 && ckt->CKThead[dc.t_b4v5]) {
        for (BSIM4v5model *m = (BSIM4v5model *)ckt->CKThead[dc.t_b4v5]; m; m = BSIM4v5nextModel(m)) {
            for (BSIM4v5instance *h = BSIM4v5instances(m); h; h = BSIM4v5nextInstance(h)) {
                int cn[10];
                int nc = lat_b4v5_channel_nodes(h, cn);
                int first = -1;
                for (int i = 0; i < nc; i++) {
                    int u = cn[i];
                    if (u > 0 && u < n_rhs && !is_torn[u]) {
                        if (first < 0) first = u;
                        else uf_union(&uf, first, u);
                    }
                }
            }
        }
    }
    /* Merge BSIM4v6 channel + private internal nodes */
    if (dc.t_b4v6 >= 0 && ckt->CKThead[dc.t_b4v6]) {
        for (BSIM4v6model *m = (BSIM4v6model *)ckt->CKThead[dc.t_b4v6]; m; m = BSIM4v6nextModel(m)) {
            for (BSIM4v6instance *h = BSIM4v6instances(m); h; h = BSIM4v6nextInstance(h)) {
                int cn[10];
                int nc = lat_b4v6_channel_nodes(h, cn);
                int first = -1;
                for (int i = 0; i < nc; i++) {
                    int u = cn[i];
                    if (u > 0 && u < n_rhs && !is_torn[u]) {
                        if (first < 0) first = u;
                        else uf_union(&uf, first, u);
                    }
                }
            }
        }
    }
    /* Merge Resistors */
    if (dc.t_res >= 0 && ckt->CKThead[dc.t_res]) {
        for (RESmodel *m = (RESmodel *)ckt->CKThead[dc.t_res]; m; m = RESnextModel(m)) {
            for (RESinstance *h = RESinstances(m); h; h = RESnextInstance(h)) {
                int p = h->RESposNode, n = h->RESnegNode;
                if (p > 0 && p < n_rhs && n > 0 && n < n_rhs && !is_torn[p] && !is_torn[n])
                    uf_union(&uf, p, n);
            }
        }
    }
    /* Merge Strong Floating Capacitors (>= 10 fF; e.g., CDAC MIM / switched-cap) */
    if (dc.t_cap >= 0 && ckt->CKThead[dc.t_cap]) {
        for (CAPmodel *m = (CAPmodel *)ckt->CKThead[dc.t_cap]; m; m = CAPnextModel(m)) {
            for (CAPinstance *h = CAPinstances(m); h; h = CAPnextInstance(h)) {
                if (lat_cap_eff_val(h) < LAT_STRONG_CAP_THRESH)
                    continue;
                int p = h->CAPposNode, n = h->CAPnegNode;
                if (p > 0 && p < n_rhs && n > 0 && n < n_rhs && !is_torn[p] && !is_torn[n])
                    uf_union(&uf, p, n);
            }
        }
    }
    /* Merge Diodes */
    if (dc.t_dio >= 0 && ckt->CKThead[dc.t_dio]) {
        for (DIOmodel *m = (DIOmodel *)ckt->CKThead[dc.t_dio]; m; m = DIOnextModel(m)) {
            for (DIOinstance *h = DIOinstances(m); h; h = DIOnextInstance(h)) {
                int dn[6];
                int nd = lat_dio_nodes(h, dn);
                int first = -1;
                for (int i = 0; i < nd; i++) {
                    int u = dn[i];
                    if (u > 0 && u < n_rhs && !is_torn[u]) {
                        if (first < 0) first = u;
                        else uf_union(&uf, first, u);
                    }
                }
            }
        }
    }
    /* Merge Vsources */
    if (dc.t_vsrc >= 0 && ckt->CKThead[dc.t_vsrc]) {
        for (VSRCmodel *m = (VSRCmodel *)ckt->CKThead[dc.t_vsrc]; m; m = VSRCnextModel(m)) {
            for (VSRCinstance *h = VSRCinstances(m); h; h = VSRCnextInstance(h)) {
                int p  = h->VSRCposNode;
                int n  = h->VSRCnegNode;
                int br = h->VSRCbranch;
                if (g->is_rail[p] && n == 0) continue;
                if (g->is_rail[n] && p == 0) continue;
                if (p > 0 && n > 0 && g->is_rail[p] && g->is_rail[n]) continue;

                if (!lat_vsrc_is_dc(h) && ((p > 0 && n == 0) || (n > 0 && p == 0))) {
                    /* Grounded time-varying VSRC: pair {u, br} into own driver CCC */
                    int u = (p > 0) ? p : n;
                    if (u > 0 && u < n_rhs && br > 0 && br < n_rhs)
                        uf_union(&uf, u, br);
                } else {
                    int vn[3] = { p, n, br };
                    int first = -1;
                    for (int i = 0; i < 3; i++) {
                        int u = vn[i];
                        if (u > 0 && u < n_rhs && !is_torn[u]) {
                            if (first < 0) first = u;
                            else uf_union(&uf, first, u);
                        }
                    }
                }
            }
        }
    }
    /* Merge Floating Isources */
    if (dc.t_isrc >= 0 && ckt->CKThead[dc.t_isrc]) {
        for (ISRCmodel *m = (ISRCmodel *)ckt->CKThead[dc.t_isrc]; m; m = ISRCnextModel(m)) {
            for (ISRCinstance *h = ISRCinstances(m); h; h = ISRCnextInstance(h)) {
                int p = h->ISRCposNode, n = h->ISRCnegNode;
                if (p > 0 && p < n_rhs && n > 0 && n < n_rhs && !is_torn[p] && !is_torn[n])
                    uf_union(&uf, p, n);
            }
        }
    }

    /* Assign initial dense component IDs to all non-rail, non-hub touched nodes */
    int *root_to_comp = (int *)malloc((size_t)n_rhs * sizeof(int));
    int *node_comp    = (int *)malloc((size_t)n_rhs * sizeof(int));
    if (!root_to_comp || !node_comp) {
        free(root_to_comp); free(node_comp);
        uf_free(&uf);
        free(is_gnd_tv_vsrc); free(node_touched); free(is_torn);
        lat_graph_destroy(g);
        return NULL;
    }
    for (int u = 0; u < n_rhs; u++) {
        root_to_comp[u] = -1;
        node_comp[u] = -1;
    }

    int n_comps = 0;
    for (int u = 1; u < n_rhs; u++) {
        if (!node_touched[u] || g->is_rail[u])
            continue;
        int r = uf_find(&uf, u);
        if (root_to_comp[r] < 0)
            root_to_comp[r] = n_comps++;
        node_comp[u] = root_to_comp[r];
    }

    free(root_to_comp);
    uf_free(&uf);
    free(node_touched);

    /* ---------------------------------------------------------------------
     * Phase 3: Split Any Oversized CCCs (> max_part_size)
     * --------------------------------------------------------------------- */
    if (!lat_split_oversized_cccs(ckt, &dc, n_rhs, is_torn, max_part_size,
                                  node_comp, &n_comps)) {
        free(node_comp); free(is_gnd_tv_vsrc); free(is_torn);
        lat_graph_destroy(g);
        return NULL;
    }
    free(is_torn);

    /* Compact component IDs after splitting (some original oversized IDs are now empty) */
    int *remap = (int *)malloc((size_t)(n_comps > 0 ? n_comps : 1) * sizeof(int));
    if (!remap) {
        free(node_comp); free(is_gnd_tv_vsrc);
        lat_graph_destroy(g);
        return NULL;
    }
    for (int i = 0; i < n_comps; i++)
        remap[i] = -1;
    int n_init = 0;
    for (int u = 1; u < n_rhs; u++) {
        int c = node_comp[u];
        if (c >= 0) {
            if (remap[c] < 0)
                remap[c] = n_init++;
            node_comp[u] = remap[c];
        }
    }
    free(remap);

    if (n_init <= 0) {
        free(node_comp); free(is_gnd_tv_vsrc);
        g->eligible = 0;
        snprintf(g->ineligible_reason, sizeof(g->ineligible_reason),
                 "no partitions formed");
        g->build_time_s = lat_now_sec() - t0;
        return g;
    }

    /* ---------------------------------------------------------------------
     * Phase 4: Adaptive Coarsening (Small Feedback SCCs, Passive RC, Chains)
     * --------------------------------------------------------------------- */
    int           *init_sz      = (int *)calloc((size_t)n_init, sizeof(int));
    unsigned char *init_driver  = (unsigned char *)calloc((size_t)n_init, 1);
    unsigned char *init_active  = (unsigned char *)calloc((size_t)n_init, 1); /* has MOS/DIO/VSRC/ISRC */
    if (!init_sz || !init_driver || !init_active) {
        free(init_sz); free(init_driver); free(init_active);
        free(node_comp); free(is_gnd_tv_vsrc);
        lat_graph_destroy(g);
        return NULL;
    }

    for (int u = 1; u < n_rhs; u++) {
        int c = node_comp[u];
        if (c >= 0) {
            init_sz[c]++;
            if (g->is_timevar_node[u] || is_gnd_tv_vsrc[u])
                init_driver[c] = 1;
        }
    }

    /* Build directed signal/boundary graph on initial partitions for coarsening */
    LatEdgeBuf init_eb = {NULL, NULL, 0, 0};

    if (dc.t_b4v5 >= 0 && ckt->CKThead[dc.t_b4v5]) {
        for (BSIM4v5model *m = (BSIM4v5model *)ckt->CKThead[dc.t_b4v5]; m; m = BSIM4v5nextModel(m)) {
            for (BSIM4v5instance *h = BSIM4v5instances(m); h; h = BSIM4v5nextInstance(h)) {
                int cn[10];
                int nc = lat_b4v5_channel_nodes(h, cn);
                int dst = -1;
                for (int i = 0; i < nc; i++) {
                    if (cn[i] > 0 && cn[i] < n_rhs && node_comp[cn[i]] >= 0) {
                        dst = node_comp[cn[i]];
                        init_active[dst] = 1;
                        break;
                    }
                }
                if (dst < 0 && h->BSIM4v5gNodeExt > 0 && h->BSIM4v5gNodeExt < n_rhs &&
                    node_comp[h->BSIM4v5gNodeExt] >= 0) {
                    dst = node_comp[h->BSIM4v5gNodeExt];
                    init_active[dst] = 1;
                }
                if (dst >= 0) {
                    int ge = h->BSIM4v5gNodeExt;
                    if (ge > 0 && ge < n_rhs) {
                        int src = node_comp[ge];
                        if (src >= 0 && src != dst)
                            ebuf_push(&init_eb, src, dst);
                    }
                }
            }
        }
    }
    if (dc.t_b4v6 >= 0 && ckt->CKThead[dc.t_b4v6]) {
        for (BSIM4v6model *m = (BSIM4v6model *)ckt->CKThead[dc.t_b4v6]; m; m = BSIM4v6nextModel(m)) {
            for (BSIM4v6instance *h = BSIM4v6instances(m); h; h = BSIM4v6nextInstance(h)) {
                int cn[10];
                int nc = lat_b4v6_channel_nodes(h, cn);
                int dst = -1;
                for (int i = 0; i < nc; i++) {
                    if (cn[i] > 0 && cn[i] < n_rhs && node_comp[cn[i]] >= 0) {
                        dst = node_comp[cn[i]];
                        init_active[dst] = 1;
                        break;
                    }
                }
                if (dst < 0 && h->BSIM4v6gNodeExt > 0 && h->BSIM4v6gNodeExt < n_rhs &&
                    node_comp[h->BSIM4v6gNodeExt] >= 0) {
                    dst = node_comp[h->BSIM4v6gNodeExt];
                    init_active[dst] = 1;
                }
                if (dst >= 0) {
                    int ge = h->BSIM4v6gNodeExt;
                    if (ge > 0 && ge < n_rhs) {
                        int src = node_comp[ge];
                        if (src >= 0 && src != dst)
                            ebuf_push(&init_eb, src, dst);
                    }
                }
            }
        }
    }
    if (dc.t_dio >= 0 && ckt->CKThead[dc.t_dio]) {
        for (DIOmodel *m = (DIOmodel *)ckt->CKThead[dc.t_dio]; m; m = DIOnextModel(m)) {
            for (DIOinstance *h = DIOinstances(m); h; h = DIOnextInstance(h)) {
                int dn[6];
                int nd = lat_dio_nodes(h, dn);
                for (int i = 0; i < nd; i++) {
                    if (dn[i] > 0 && dn[i] < n_rhs && node_comp[dn[i]] >= 0)
                        init_active[node_comp[dn[i]]] = 1;
                }
            }
        }
    }
    if (dc.t_vsrc >= 0 && ckt->CKThead[dc.t_vsrc]) {
        for (VSRCmodel *m = (VSRCmodel *)ckt->CKThead[dc.t_vsrc]; m; m = VSRCnextModel(m)) {
            for (VSRCinstance *h = VSRCinstances(m); h; h = VSRCnextInstance(h)) {
                int vn[3] = { h->VSRCposNode, h->VSRCnegNode, h->VSRCbranch };
                for (int i = 0; i < 3; i++) {
                    if (vn[i] > 0 && vn[i] < n_rhs && node_comp[vn[i]] >= 0)
                        init_active[node_comp[vn[i]]] = 1;
                }
            }
        }
    }
    if (dc.t_isrc >= 0 && ckt->CKThead[dc.t_isrc]) {
        for (ISRCmodel *m = (ISRCmodel *)ckt->CKThead[dc.t_isrc]; m; m = ISRCnextModel(m)) {
            for (ISRCinstance *h = ISRCinstances(m); h; h = ISRCnextInstance(h)) {
                int p = h->ISRCposNode, n = h->ISRCnegNode;
                if (p > 0 && p < n_rhs && node_comp[p] >= 0) init_active[node_comp[p]] = 1;
                if (n > 0 && n < n_rhs && node_comp[n] >= 0) init_active[node_comp[n]] = 1;
            }
        }
    }
    /* Cross-boundary R/C edges (directed only from voltage-stiff drivers to loads) */
    if (dc.t_res >= 0 && ckt->CKThead[dc.t_res]) {
        for (RESmodel *m = (RESmodel *)ckt->CKThead[dc.t_res]; m; m = RESnextModel(m)) {
            for (RESinstance *h = RESinstances(m); h; h = RESnextInstance(h)) {
                int p = h->RESposNode, n = h->RESnegNode;
                if (p > 0 && p < n_rhs && n > 0 && n < n_rhs) {
                    int cp = node_comp[p], cn = node_comp[n];
                    if (cp >= 0 && cn >= 0 && cp != cn) {
                        if (!is_gnd_tv_vsrc[n]) ebuf_push(&init_eb, cp, cn);
                        if (!is_gnd_tv_vsrc[p]) ebuf_push(&init_eb, cn, cp);
                    }
                }
            }
        }
    }
    if (dc.t_cap >= 0 && ckt->CKThead[dc.t_cap]) {
        for (CAPmodel *m = (CAPmodel *)ckt->CKThead[dc.t_cap]; m; m = CAPnextModel(m)) {
            for (CAPinstance *h = CAPinstances(m); h; h = CAPnextInstance(h)) {
                if (lat_cap_eff_val(h) < LAT_STRONG_CAP_THRESH)
                    continue;
                int p = h->CAPposNode, n = h->CAPnegNode;
                if (p > 0 && p < n_rhs && n > 0 && n < n_rhs) {
                    int cp = node_comp[p], cn = node_comp[n];
                    if (cp >= 0 && cn >= 0 && cp != cn) {
                        if (!is_gnd_tv_vsrc[n]) ebuf_push(&init_eb, cp, cn);
                        if (!is_gnd_tv_vsrc[p]) ebuf_push(&init_eb, cn, cp);
                    }
                }
            }
        }
    }

    int *i_fout_p = NULL, *i_fout_i = NULL, i_fout_nnz = 0;
    int *i_fin_p  = NULL, *i_fin_i  = NULL, i_fin_nnz  = 0;
    LatUF puf;
    if (!lat_build_csr_dedup(n_init, n_init, init_eb.src, init_eb.dst, init_eb.len,
                             &i_fout_p, &i_fout_i, &i_fout_nnz) ||
        !lat_build_csr_dedup(n_init, n_init, init_eb.dst, init_eb.src, init_eb.len,
                             &i_fin_p, &i_fin_i, &i_fin_nnz) ||
        !uf_init(&puf, n_init)) {
        ebuf_free(&init_eb);
        free(i_fout_p); free(i_fout_i); free(i_fin_p); free(i_fin_i);
        uf_free(&puf);
        free(init_sz); free(init_driver); free(init_active);
        free(node_comp); free(is_gnd_tv_vsrc);
        lat_graph_destroy(g);
        return NULL;
    }
    ebuf_free(&init_eb);

    /* Initialize puf sizes with internal node counts */
    for (int c = 0; c < n_init; c++)
        puf.size[c] = init_sz[c];

    /* 4a. Merge small strongly-coupled feedback SCCs (latches, SRAM cells, small loops) */
    int *i_scc = (int *)malloc((size_t)n_init * sizeof(int));
    int  i_nscc = 0;
    if (i_scc && lat_tarjan_scc(n_init, i_fout_p, i_fout_i, i_scc, &i_nscc)) {
        int *scc_cnt   = (int *)calloc((size_t)(i_nscc > 0 ? i_nscc : 1), sizeof(int));
        int *scc_nodes = (int *)calloc((size_t)(i_nscc > 0 ? i_nscc : 1), sizeof(int));
        int *scc_first = (int *)malloc((size_t)(i_nscc > 0 ? i_nscc : 1) * sizeof(int));
        unsigned char *scc_has_drv = (unsigned char *)calloc((size_t)(i_nscc > 0 ? i_nscc : 1), 1);

        if (scc_cnt && scc_nodes && scc_first && scc_has_drv) {
            for (int s = 0; s < i_nscc; s++)
                scc_first[s] = -1;
            for (int c = 0; c < n_init; c++) {
                int s = i_scc[c];
                scc_cnt[s]++;
                scc_nodes[s] += init_sz[c];
                if (init_driver[c]) scc_has_drv[s] = 1;
                if (scc_first[s] < 0) scc_first[s] = c;
            }
            int max_fb_nodes = (max_part_size < 32) ? max_part_size : 32;
            for (int c = 0; c < n_init; c++) {
                int s = i_scc[c];
                if (scc_cnt[s] >= 2 && scc_cnt[s] <= 8 &&
                    !scc_has_drv[s] && scc_nodes[s] <= max_fb_nodes) {
                    int rep = scc_first[s];
                    if (rep >= 0 && rep != c)
                        uf_union(&puf, rep, c);
                }
            }
        }
        free(scc_cnt); free(scc_nodes); free(scc_first); free(scc_has_drv);
    }
    free(i_scc);

    /* 4b. Absorb tiny passive-only RC partitions (< min_part_size) into a neighbor */
    for (int c = 0; c < n_init; c++) {
        if (init_driver[c] || init_active[c])
            continue;
        int rc = uf_find(&puf, c);
        if (puf.size[rc] >= min_part_size)
            continue;

        int best_nb = -1;
        int best_sz = max_part_size + 1;
        for (int e = i_fout_p[c]; e < i_fout_p[c + 1]; e++) {
            int nb = i_fout_i[e];
            if (init_driver[nb]) continue;
            int rnb = uf_find(&puf, nb);
            if (rnb != rc && puf.size[rc] + puf.size[rnb] <= max_part_size &&
                puf.size[rnb] < best_sz) {
                best_sz = puf.size[rnb];
                best_nb = rnb;
            }
        }
        if (best_nb < 0) {
            for (int e = i_fin_p[c]; e < i_fin_p[c + 1]; e++) {
                int nb = i_fin_i[e];
                if (init_driver[nb]) continue;
                int rnb = uf_find(&puf, nb);
                if (rnb != rc && puf.size[rc] + puf.size[rnb] <= max_part_size &&
                    puf.size[rnb] < best_sz) {
                    best_sz = puf.size[rnb];
                    best_nb = rnb;
                }
            }
        }
        if (best_nb >= 0)
            uf_union(&puf, rc, best_nb);
    }

    /* 4c. Deterministic 1-to-1 linear chain coarsening up to min_part_size */
    if (min_part_size > 1) {
        for (int c = 0; c < n_init; c++) {
            if (init_driver[c])
                continue;
            int out_d = i_fout_p[c + 1] - i_fout_p[c];
            if (out_d != 1)
                continue;
            int nb = i_fout_i[i_fout_p[c]];
            if (init_driver[nb])
                continue;
            int in_d = i_fin_p[nb + 1] - i_fin_p[nb];
            /* Strict 1-to-1 chain always preserves cell isomorphism; if user
             * explicitly raised min_part_size > 4, also merge single-fanout cells */
            if (in_d == 1 || min_part_size > 4) {
                int ra = uf_find(&puf, c);
                int rb = uf_find(&puf, nb);
                if (ra != rb && puf.size[ra] + puf.size[rb] <= min_part_size &&
                    puf.size[ra] + puf.size[rb] <= max_part_size) {
                    uf_union(&puf, ra, rb);
                }
            }
        }
    }

    free(i_fout_p); free(i_fout_i);
    free(i_fin_p);  free(i_fin_i);
    free(init_sz);  free(init_driver); free(init_active);

    /* Assign dense final partition IDs 0 .. n_parts - 1 */
    int *puf_to_part = (int *)malloc((size_t)n_init * sizeof(int));
    if (!puf_to_part) {
        uf_free(&puf); free(node_comp); free(is_gnd_tv_vsrc);
        lat_graph_destroy(g);
        return NULL;
    }
    for (int i = 0; i < n_init; i++)
        puf_to_part[i] = -1;

    int n_parts = 0;
    for (int u = 1; u < n_rhs; u++) {
        int c = node_comp[u];
        if (c < 0)
            continue;
        int r = uf_find(&puf, c);
        if (puf_to_part[r] < 0)
            puf_to_part[r] = n_parts++;
        g->node_to_part[u] = puf_to_part[r];
    }

    free(puf_to_part);
    uf_free(&puf);
    free(node_comp);

    g->n_parts = n_parts;
    if (n_parts <= 0) {
        free(is_gnd_tv_vsrc);
        g->eligible = 0;
        snprintf(g->ineligible_reason, sizeof(g->ineligible_reason),
                 "no partitions after coarsening");
        g->build_time_s = lat_now_sec() - t0;
        return g;
    }

    g->parts = (LatPartition *)calloc((size_t)n_parts, sizeof(LatPartition));
    if (!g->parts) {
        free(is_gnd_tv_vsrc);
        lat_graph_destroy(g);
        return NULL;
    }

    /* Populate internal node pools & node_to_local */
    int total_int = 0;
    for (int u = 1; u < n_rhs; u++) {
        int p = g->node_to_part[u];
        if (p >= 0) {
            g->parts[p].n_int++;
            total_int++;
        }
    }
    g->total_int_nodes = total_int;
    g->int_node_pool = (int *)malloc((size_t)(total_int > 0 ? total_int : 1) * sizeof(int));
    int *p_cur = (int *)calloc((size_t)n_parts, sizeof(int));
    if (!g->int_node_pool || !p_cur) {
        free(p_cur); free(is_gnd_tv_vsrc);
        lat_graph_destroy(g);
        return NULL;
    }

    int off = 0;
    int max_n_int = 0;
    for (int p = 0; p < n_parts; p++) {
        g->parts[p].id = p;
        g->parts[p].int_nodes = &g->int_node_pool[off];
        off += g->parts[p].n_int;
        if (g->parts[p].n_int > max_n_int)
            max_n_int = g->parts[p].n_int;
    }
    g->max_part_n_int = max_n_int;

    for (int u = 1; u < n_rhs; u++) {
        int p = g->node_to_part[u];
        if (p >= 0) {
            int li = p_cur[p]++;
            g->parts[p].int_nodes[li] = u;
            g->node_to_local[u] = li;
        }
    }
    free(p_cur);

    /* ---------------------------------------------------------------------
     * Phase 5: Device Ownership Assignment (2-Pass Zero-Waste Pool Fill)
     * --------------------------------------------------------------------- */
    unsigned char *part_has_diode_mos = (unsigned char *)calloc((size_t)n_parts, 1);
    unsigned char *part_has_xcond     = (unsigned char *)calloc((size_t)n_parts, 1);
    if (!part_has_diode_mos || !part_has_xcond) {
        free(part_has_diode_mos); free(part_has_xcond); free(is_gnd_tv_vsrc);
        lat_graph_destroy(g);
        return NULL;
    }

    /*
     * Helper macro to collect distinct owning partitions from a list of nodes
     * into `owners[0..n_own-1]`. When `skip_tv_drv` is 1, voltage-stiff grounded
     * time-varying VSRC nodes are treated purely as read-only Dirichlet ports
     * so loads never pollute the VSRC driver partition.
     */
    #define COLLECT_OWNERS(nodes_arr, n_nodes, owners_arr, n_own_var, skip_tv_drv) do { \
        (n_own_var) = 0; \
        for (int _i = 0; _i < (n_nodes); _i++) { \
            int _u = (nodes_arr)[_i]; \
            if (_u > 0 && _u < n_rhs) { \
                if ((skip_tv_drv) && is_gnd_tv_vsrc[_u]) \
                    continue; \
                int _p = g->node_to_part[_u]; \
                if (_p >= 0) { \
                    int _dup = 0; \
                    for (int _j = 0; _j < (n_own_var); _j++) { \
                        if ((owners_arr)[_j] == _p) { _dup = 1; break; } \
                    } \
                    if (!_dup && (n_own_var) < 12) \
                        (owners_arr)[(n_own_var)++] = _p; \
                } \
            } \
        } \
    } while (0)

    int *dev_cur = NULL;
    for (int pass = 0; pass < 2; pass++) {
        if (pass == 1) {
            int tot_d = 0;
            for (int p = 0; p < n_parts; p++)
                tot_d += g->parts[p].n_devs;
            g->total_dev_refs = tot_d;
            g->dev_pool = (LatDevRef *)malloc((size_t)(tot_d > 0 ? tot_d : 1) * sizeof(LatDevRef));
            dev_cur = (int *)calloc((size_t)n_parts, sizeof(int));
            if (!g->dev_pool || !dev_cur) {
                free(dev_cur); free(part_has_diode_mos); free(part_has_xcond);
                free(is_gnd_tv_vsrc);
                lat_graph_destroy(g);
                return NULL;
            }
            int doff = 0;
            for (int p = 0; p < n_parts; p++) {
                g->parts[p].devs = &g->dev_pool[doff];
                doff += g->parts[p].n_devs;
            }
        }

        /* BSIM4v5 */
        if (dc.t_b4v5 >= 0 && ckt->CKThead[dc.t_b4v5]) {
            for (BSIM4v5model *m = (BSIM4v5model *)ckt->CKThead[dc.t_b4v5]; m; m = BSIM4v5nextModel(m)) {
                for (BSIM4v5instance *h = BSIM4v5instances(m); h; h = BSIM4v5nextInstance(h)) {
                    int cn[10];
                    int nc = lat_b4v5_channel_nodes(h, cn);
                    int owners[12], n_own = 0;
                    COLLECT_OWNERS(cn, nc, owners, n_own, 1);
                    /* MOSCAP fallback: if channel is all rail/gnd/hub, assign to gate or bulk */
                    if (n_own == 0) {
                        int fb[2] = { h->BSIM4v5gNodeExt, h->BSIM4v5bNode };
                        COLLECT_OWNERS(fb, 2, owners, n_own, 1);
                    }
                    if (n_own == 0)
                        continue;

                    int is_diode_conn = (h->BSIM4v5gNodeExt > 0 &&
                                         (h->BSIM4v5gNodeExt == h->BSIM4v5dNode ||
                                          h->BSIM4v5gNodeExt == h->BSIM4v5sNode));

                    for (int oi = 0; oi < n_own; oi++) {
                        int p = owners[oi];
                        if (pass == 0) {
                            g->parts[p].n_devs++;
                            g->parts[p].n_mos++;
                            if (is_diode_conn) part_has_diode_mos[p] = 1;
                            if (n_own > 1) part_has_xcond[p] = 1;
                        } else {
                            int fl = (oi == 0) ? LAT_DEV_FLAG_PRIMARY : 0;
                            int g_in = (h->BSIM4v5gNodeExt == 0 ||
                                        (h->BSIM4v5gNodeExt < n_rhs && g->node_to_part[h->BSIM4v5gNodeExt] == p));
                            int b_in = (h->BSIM4v5bNode == 0 ||
                                        (h->BSIM4v5bNode < n_rhs && g->node_to_part[h->BSIM4v5bNode] == p));
                            int d_in = (h->BSIM4v5dNode == 0 ||
                                        (h->BSIM4v5dNode < n_rhs && g->node_to_part[h->BSIM4v5dNode] == p));
                            int s_in = (h->BSIM4v5sNode == 0 ||
                                        (h->BSIM4v5sNode < n_rhs && g->node_to_part[h->BSIM4v5sNode] == p));
                            if (n_own == 1 && g_in && b_in && d_in && s_in)
                                fl |= LAT_DEV_FLAG_INTERNAL;
                            else
                                fl |= LAT_DEV_FLAG_BOUNDARY;
                            LatDevRef *dr = &g->parts[p].devs[dev_cur[p]++];
                            dr->kind     = LAT_DEV_BSIM4V5;
                            dr->dev_type = dc.t_b4v5;
                            dr->model    = (GENmodel *)m;
                            dr->inst     = (GENinstance *)h;
                            dr->flags    = fl;
                        }
                    }
                }
            }
        }

        /* BSIM4v6 */
        if (dc.t_b4v6 >= 0 && ckt->CKThead[dc.t_b4v6]) {
            for (BSIM4v6model *m = (BSIM4v6model *)ckt->CKThead[dc.t_b4v6]; m; m = BSIM4v6nextModel(m)) {
                for (BSIM4v6instance *h = BSIM4v6instances(m); h; h = BSIM4v6nextInstance(h)) {
                    int cn[10];
                    int nc = lat_b4v6_channel_nodes(h, cn);
                    int owners[12], n_own = 0;
                    COLLECT_OWNERS(cn, nc, owners, n_own, 1);
                    if (n_own == 0) {
                        int fb[2] = { h->BSIM4v6gNodeExt, h->BSIM4v6bNode };
                        COLLECT_OWNERS(fb, 2, owners, n_own, 1);
                    }
                    if (n_own == 0)
                        continue;

                    int is_diode_conn = (h->BSIM4v6gNodeExt > 0 &&
                                         (h->BSIM4v6gNodeExt == h->BSIM4v6dNode ||
                                          h->BSIM4v6gNodeExt == h->BSIM4v6sNode));

                    for (int oi = 0; oi < n_own; oi++) {
                        int p = owners[oi];
                        if (pass == 0) {
                            g->parts[p].n_devs++;
                            g->parts[p].n_mos++;
                            if (is_diode_conn) part_has_diode_mos[p] = 1;
                            if (n_own > 1) part_has_xcond[p] = 1;
                        } else {
                            int fl = (oi == 0) ? LAT_DEV_FLAG_PRIMARY : 0;
                            int g_in = (h->BSIM4v6gNodeExt == 0 ||
                                        (h->BSIM4v6gNodeExt < n_rhs && g->node_to_part[h->BSIM4v6gNodeExt] == p));
                            int b_in = (h->BSIM4v6bNode == 0 ||
                                        (h->BSIM4v6bNode < n_rhs && g->node_to_part[h->BSIM4v6bNode] == p));
                            int d_in = (h->BSIM4v6dNode == 0 ||
                                        (h->BSIM4v6dNode < n_rhs && g->node_to_part[h->BSIM4v6dNode] == p));
                            int s_in = (h->BSIM4v6sNode == 0 ||
                                        (h->BSIM4v6sNode < n_rhs && g->node_to_part[h->BSIM4v6sNode] == p));
                            if (n_own == 1 && g_in && b_in && d_in && s_in)
                                fl |= LAT_DEV_FLAG_INTERNAL;
                            else
                                fl |= LAT_DEV_FLAG_BOUNDARY;
                            LatDevRef *dr = &g->parts[p].devs[dev_cur[p]++];
                            dr->kind     = LAT_DEV_BSIM4V6;
                            dr->dev_type = dc.t_b4v6;
                            dr->model    = (GENmodel *)m;
                            dr->inst     = (GENinstance *)h;
                            dr->flags    = fl;
                        }
                    }
                }
            }
        }

        /* Capacitors */
        if (dc.t_cap >= 0 && ckt->CKThead[dc.t_cap]) {
            for (CAPmodel *m = (CAPmodel *)ckt->CKThead[dc.t_cap]; m; m = CAPnextModel(m)) {
                for (CAPinstance *h = CAPinstances(m); h; h = CAPnextInstance(h)) {
                    int tn[2] = { h->CAPposNode, h->CAPnegNode };
                    int owners[12], n_own = 0;
                    COLLECT_OWNERS(tn, 2, owners, n_own, 1);
                    int is_strong_cap = (lat_cap_eff_val(h) >= LAT_STRONG_CAP_THRESH);
                    for (int oi = 0; oi < n_own; oi++) {
                        int p = owners[oi];
                        if (pass == 0) {
                            g->parts[p].n_devs++;
                            g->parts[p].n_cap++;
                            if (n_own > 1 && is_strong_cap) part_has_xcond[p] = 1;
                        } else {
                            int fl = (oi == 0) ? LAT_DEV_FLAG_PRIMARY : 0;
                            int p_in = (tn[0] == 0 || (tn[0] < n_rhs && g->node_to_part[tn[0]] == p));
                            int n_in = (tn[1] == 0 || (tn[1] < n_rhs && g->node_to_part[tn[1]] == p));
                            fl |= (p_in && n_in) ? LAT_DEV_FLAG_INTERNAL : LAT_DEV_FLAG_BOUNDARY;
                            LatDevRef *dr = &g->parts[p].devs[dev_cur[p]++];
                            dr->kind     = LAT_DEV_CAP;
                            dr->dev_type = dc.t_cap;
                            dr->model    = (GENmodel *)m;
                            dr->inst     = (GENinstance *)h;
                            dr->flags    = fl;
                        }
                    }
                }
            }
        }

        /* Resistors */
        if (dc.t_res >= 0 && ckt->CKThead[dc.t_res]) {
            for (RESmodel *m = (RESmodel *)ckt->CKThead[dc.t_res]; m; m = RESnextModel(m)) {
                for (RESinstance *h = RESinstances(m); h; h = RESnextInstance(h)) {
                    int tn[2] = { h->RESposNode, h->RESnegNode };
                    int owners[12], n_own = 0;
                    COLLECT_OWNERS(tn, 2, owners, n_own, 1);
                    for (int oi = 0; oi < n_own; oi++) {
                        int p = owners[oi];
                        if (pass == 0) {
                            g->parts[p].n_devs++;
                            g->parts[p].n_res++;
                            if (n_own > 1) part_has_xcond[p] = 1;
                        } else {
                            int fl = (oi == 0) ? LAT_DEV_FLAG_PRIMARY : 0;
                            int p_in = (tn[0] == 0 || (tn[0] < n_rhs && g->node_to_part[tn[0]] == p));
                            int n_in = (tn[1] == 0 || (tn[1] < n_rhs && g->node_to_part[tn[1]] == p));
                            fl |= (p_in && n_in) ? LAT_DEV_FLAG_INTERNAL : LAT_DEV_FLAG_BOUNDARY;
                            LatDevRef *dr = &g->parts[p].devs[dev_cur[p]++];
                            dr->kind     = LAT_DEV_RES;
                            dr->dev_type = dc.t_res;
                            dr->model    = (GENmodel *)m;
                            dr->inst     = (GENinstance *)h;
                            dr->flags    = fl;
                        }
                    }
                }
            }
        }

        /* Diodes */
        if (dc.t_dio >= 0 && ckt->CKThead[dc.t_dio]) {
            for (DIOmodel *m = (DIOmodel *)ckt->CKThead[dc.t_dio]; m; m = DIOnextModel(m)) {
                for (DIOinstance *h = DIOinstances(m); h; h = DIOnextInstance(h)) {
                    int dn[6];
                    int nd = lat_dio_nodes(h, dn);
                    int owners[12], n_own = 0;
                    COLLECT_OWNERS(dn, nd, owners, n_own, 1);
                    for (int oi = 0; oi < n_own; oi++) {
                        int p = owners[oi];
                        if (pass == 0) {
                            g->parts[p].n_devs++;
                            g->parts[p].n_dio++;
                            if (n_own > 1) part_has_xcond[p] = 1;
                        } else {
                            int fl = (oi == 0) ? LAT_DEV_FLAG_PRIMARY : 0;
                            int all_in = 1;
                            for (int i = 0; i < nd; i++) {
                                if (dn[i] > 0 && dn[i] < n_rhs && g->node_to_part[dn[i]] != p) {
                                    all_in = 0;
                                    break;
                                }
                            }
                            fl |= all_in ? LAT_DEV_FLAG_INTERNAL : LAT_DEV_FLAG_BOUNDARY;
                            LatDevRef *dr = &g->parts[p].devs[dev_cur[p]++];
                            dr->kind     = LAT_DEV_DIO;
                            dr->dev_type = dc.t_dio;
                            dr->model    = (GENmodel *)m;
                            dr->inst     = (GENinstance *)h;
                            dr->flags    = fl;
                        }
                    }
                }
            }
        }

        /* Vsources (skip torn DC rails; keep grounded timevar & floating VSRCs) */
        if (dc.t_vsrc >= 0 && ckt->CKThead[dc.t_vsrc]) {
            for (VSRCmodel *m = (VSRCmodel *)ckt->CKThead[dc.t_vsrc]; m; m = VSRCnextModel(m)) {
                for (VSRCinstance *h = VSRCinstances(m); h; h = VSRCnextInstance(h)) {
                    int p_nd = h->VSRCposNode;
                    int n_nd = h->VSRCnegNode;
                    int br   = h->VSRCbranch;
                    int tv   = !lat_vsrc_is_dc(h);
                    int is_gnd_tv = (tv && ((p_nd > 0 && n_nd == 0) || (n_nd > 0 && p_nd == 0)));
                    int vn[3] = { p_nd, n_nd, br };
                    int owners[12], n_own = 0;
                    COLLECT_OWNERS(vn, 3, owners, n_own, !is_gnd_tv);
                    if (n_own == 0)
                        continue; /* Torn DC rail VSRC */

                    for (int oi = 0; oi < n_own; oi++) {
                        int p = owners[oi];
                        if (pass == 0) {
                            g->parts[p].n_devs++;
                            g->parts[p].n_vsrc++;
                            if (tv) g->parts[p].has_timevar_src = 1;
                            if (n_own > 1) part_has_xcond[p] = 1;
                        } else {
                            int fl = (oi == 0) ? LAT_DEV_FLAG_PRIMARY : 0;
                            if (tv) fl |= LAT_DEV_FLAG_TIMEVAR;
                            int all_in = 1;
                            for (int i = 0; i < 3; i++) {
                                if (vn[i] > 0 && vn[i] < n_rhs && g->node_to_part[vn[i]] != p) {
                                    all_in = 0;
                                    break;
                                }
                            }
                            fl |= all_in ? LAT_DEV_FLAG_INTERNAL : LAT_DEV_FLAG_BOUNDARY;
                            LatDevRef *dr = &g->parts[p].devs[dev_cur[p]++];
                            dr->kind     = LAT_DEV_VSRC;
                            dr->dev_type = dc.t_vsrc;
                            dr->model    = (GENmodel *)m;
                            dr->inst     = (GENinstance *)h;
                            dr->flags    = fl;
                        }
                    }
                }
            }
        }

        /* Isources */
        if (dc.t_isrc >= 0 && ckt->CKThead[dc.t_isrc]) {
            for (ISRCmodel *m = (ISRCmodel *)ckt->CKThead[dc.t_isrc]; m; m = ISRCnextModel(m)) {
                for (ISRCinstance *h = ISRCinstances(m); h; h = ISRCnextInstance(h)) {
                    int tn[2] = { h->ISRCposNode, h->ISRCnegNode };
                    int owners[12], n_own = 0;
                    COLLECT_OWNERS(tn, 2, owners, n_own, 1);
                    int tv = !lat_isrc_is_dc(h);
                    for (int oi = 0; oi < n_own; oi++) {
                        int p = owners[oi];
                        if (pass == 0) {
                            g->parts[p].n_devs++;
                            g->parts[p].n_isrc++;
                            if (tv) g->parts[p].has_timevar_src = 1;
                            if (n_own > 1) part_has_xcond[p] = 1;
                        } else {
                            int fl = (oi == 0) ? LAT_DEV_FLAG_PRIMARY : 0;
                            if (tv) fl |= LAT_DEV_FLAG_TIMEVAR;
                            int p_in = (tn[0] == 0 || (tn[0] < n_rhs && g->node_to_part[tn[0]] == p));
                            int n_in = (tn[1] == 0 || (tn[1] < n_rhs && g->node_to_part[tn[1]] == p));
                            fl |= (p_in && n_in) ? LAT_DEV_FLAG_INTERNAL : LAT_DEV_FLAG_BOUNDARY;
                            LatDevRef *dr = &g->parts[p].devs[dev_cur[p]++];
                            dr->kind     = LAT_DEV_ISRC;
                            dr->dev_type = dc.t_isrc;
                            dr->model    = (GENmodel *)m;
                            dr->inst     = (GENinstance *)h;
                            dr->flags    = fl;
                        }
                    }
                }
            }
        }
    }
    #undef COLLECT_OWNERS
    free(dev_cur);
    free(is_gnd_tv_vsrc);

    /* ---------------------------------------------------------------------
     * Phase 6: Canonical Local Node Ordering & External Port Extraction
     * --------------------------------------------------------------------- */
    {
        int buf_n = (max_n_int > 0) ? max_n_int : 1;
        uint64_t *k0_buf = (uint64_t *)malloc((size_t)buf_n * sizeof(uint64_t));
        uint64_t *k1_buf = (uint64_t *)malloc((size_t)buf_n * sizeof(uint64_t));
        LatNodeSortItem *sort_buf = (LatNodeSortItem *)malloc((size_t)buf_n * sizeof(LatNodeSortItem));
        if (k0_buf && k1_buf && sort_buf) {
            for (int p = 0; p < n_parts; p++) {
                if (g->parts[p].n_int > 1)
                    lat_canonicalize_part_nodes(g, &g->parts[p], k0_buf, k1_buf, sort_buf);
            }
        }
        free(k0_buf);
        free(k1_buf);
        free(sort_buf);
    }

    /* 2-pass deduplicated external port extraction across all partitions */
    int *port_seen = (int *)malloc((size_t)(n_rhs + 1) * sizeof(int));
    if (!port_seen) {
        free(part_has_diode_mos); free(part_has_xcond);
        lat_graph_destroy(g);
        return NULL;
    }

    /* Pass A: count ports per partition */
    for (int u = 0; u <= n_rhs; u++)
        port_seen[u] = -1;

    int total_ports = 0;
    for (int p = 0; p < n_parts; p++) {
        LatPartition *part = &g->parts[p];
        int cnt = 0;
        for (int d = 0; d < part->n_devs; d++) {
            int nodes[12];
            int nn = lat_devref_all_nodes(&part->devs[d], nodes);
            for (int i = 0; i < nn; i++) {
                int u = nodes[i];
                if (u > 0 && u < n_rhs && g->node_to_part[u] != p && port_seen[u] != p) {
                    port_seen[u] = p;
                    cnt++;
                }
            }
        }
        part->n_ports = cnt;
        total_ports += cnt;
    }

    g->total_port_nodes = total_ports;
    g->port_node_pool   = (int *)malloc((size_t)(total_ports > 0 ? total_ports : 1) * sizeof(int));
    g->port_driver_pool = (int *)malloc((size_t)(total_ports > 0 ? total_ports : 1) * sizeof(int));
    g->port_rail_pool   = (unsigned char *)malloc((size_t)(total_ports > 0 ? total_ports : 1));
    if (!g->port_node_pool || !g->port_driver_pool || !g->port_rail_pool) {
        free(port_seen); free(part_has_diode_mos); free(part_has_xcond);
        lat_graph_destroy(g);
        return NULL;
    }

    /* Pass B: fill & sort port lists per partition */
    for (int u = 0; u <= n_rhs; u++)
        port_seen[u] = -1;

    int poff = 0;
    for (int p = 0; p < n_parts; p++) {
        LatPartition *part = &g->parts[p];
        part->port_nodes   = &g->port_node_pool[poff];
        part->port_driver  = &g->port_driver_pool[poff];
        part->port_is_rail = &g->port_rail_pool[poff];
        poff += part->n_ports;

        int k = 0;
        for (int d = 0; d < part->n_devs; d++) {
            int nodes[12];
            int nn = lat_devref_all_nodes(&part->devs[d], nodes);
            for (int i = 0; i < nn; i++) {
                int u = nodes[i];
                if (u > 0 && u < n_rhs && g->node_to_part[u] != p && port_seen[u] != p) {
                    port_seen[u] = p;
                    part->port_nodes[k++] = u;
                }
            }
        }
        if (k > 1) {
            if (k <= 16) {
                for (int i = 1; i < k; i++) {
                    int key = part->port_nodes[i];
                    int j = i - 1;
                    while (j >= 0 && part->port_nodes[j] > key) {
                        part->port_nodes[j + 1] = part->port_nodes[j];
                        j--;
                    }
                    part->port_nodes[j + 1] = key;
                }
            } else {
                qsort(part->port_nodes, (size_t)k, sizeof(int), lat_cmp_int);
            }
        }
        for (int i = 0; i < k; i++) {
            int u = part->port_nodes[i];
            part->port_driver[i]  = g->node_to_part[u];
            part->port_is_rail[i] = g->is_rail[u];
        }
    }
    free(port_seen);

    /* ---------------------------------------------------------------------
     * Phase 7: Fanout CSR, Fanin CSR, and Node-to-Port-Consumer CSR
     * --------------------------------------------------------------------- */
    LatEdgeBuf peb = {NULL, NULL, 0, 0};
    for (int dst = 0; dst < n_parts; dst++) {
        const LatPartition *part = &g->parts[dst];
        for (int k = 0; k < part->n_ports; k++) {
            int src = part->port_driver[k];
            if (src >= 0 && src != dst) {
                if (!ebuf_push(&peb, src, dst)) {
                    ebuf_free(&peb); free(part_has_diode_mos); free(part_has_xcond);
                    lat_graph_destroy(g);
                    return NULL;
                }
            }
        }
    }

    if (!lat_build_csr_dedup(n_parts, n_parts, peb.src, peb.dst, peb.len,
                             &g->fanout_ptr, &g->fanout_idx, &g->fanout_nnz) ||
        !lat_build_csr_dedup(n_parts, n_parts, peb.dst, peb.src, peb.len,
                             &g->fanin_ptr, &g->fanin_idx, &g->fanin_nnz)) {
        ebuf_free(&peb); free(part_has_diode_mos); free(part_has_xcond);
        lat_graph_destroy(g);
        return NULL;
    }
    ebuf_free(&peb);

    /* Global node-to-port-consumer CSR (sized n_rhs + 2 for 0..n_rhs indexing) */
    g->node_fanout_ptr = (int *)calloc((size_t)(n_rhs + 2), sizeof(int));
    if (!g->node_fanout_ptr) {
        free(part_has_diode_mos); free(part_has_xcond);
        lat_graph_destroy(g);
        return NULL;
    }
    for (int p = 0; p < n_parts; p++) {
        const LatPartition *part = &g->parts[p];
        for (int k = 0; k < part->n_ports; k++) {
            int u = part->port_nodes[k];
            if (u > 0 && u <= n_rhs)
                g->node_fanout_ptr[u + 1]++;
        }
    }
    for (int u = 0; u <= n_rhs; u++)
        g->node_fanout_ptr[u + 1] += g->node_fanout_ptr[u];

    g->node_fanout_nnz = g->node_fanout_ptr[n_rhs + 1];
    g->node_fanout_part = (int *)malloc((size_t)(g->node_fanout_nnz > 0 ? g->node_fanout_nnz : 1) * sizeof(int));
    int *nf_cur = (int *)malloc((size_t)(n_rhs + 1) * sizeof(int));
    if (!g->node_fanout_part || !nf_cur) {
        free(nf_cur); free(part_has_diode_mos); free(part_has_xcond);
        lat_graph_destroy(g);
        return NULL;
    }
    memcpy(nf_cur, g->node_fanout_ptr, (size_t)(n_rhs + 1) * sizeof(int));
    for (int p = 0; p < n_parts; p++) {
        const LatPartition *part = &g->parts[p];
        for (int k = 0; k < part->n_ports; k++) {
            int u = part->port_nodes[k];
            if (u > 0 && u <= n_rhs)
                g->node_fanout_part[nf_cur[u]++] = p;
        }
    }
    free(nf_cur);

    /* ---------------------------------------------------------------------
     * Phase 8: Iterative Tarjan SCC, Topological Leveling & Classification
     * --------------------------------------------------------------------- */
    int *scc_id = (int *)malloc((size_t)n_parts * sizeof(int));
    int  n_scc  = 0;
    if (!scc_id || !lat_tarjan_scc(n_parts, g->fanout_ptr, g->fanout_idx, scc_id, &n_scc)) {
        free(scc_id); free(part_has_diode_mos); free(part_has_xcond);
        lat_graph_destroy(g);
        return NULL;
    }

    int *scc_sz  = (int *)calloc((size_t)(n_scc > 0 ? n_scc : 1), sizeof(int));
    int *scc_lvl = (int *)calloc((size_t)(n_scc > 0 ? n_scc : 1), sizeof(int));
    if (!scc_sz || !scc_lvl) {
        free(scc_id); free(scc_sz); free(scc_lvl);
        free(part_has_diode_mos); free(part_has_xcond);
        lat_graph_destroy(g);
        return NULL;
    }

    for (int p = 0; p < n_parts; p++) {
        g->parts[p].scc_id = scc_id[p];
        scc_sz[scc_id[p]]++;
    }

    /* Group partitions by SCC ID to sweep condensed DAG in reverse Tarjan order */
    int *scc_ptr = (int *)calloc((size_t)(n_scc + 1), sizeof(int));
    int *scc_mem = (int *)malloc((size_t)n_parts * sizeof(int));
    int *scc_cur = (int *)malloc((size_t)(n_scc > 0 ? n_scc : 1) * sizeof(int));
    if (scc_ptr && scc_mem && scc_cur) {
        for (int p = 0; p < n_parts; p++)
            scc_ptr[scc_id[p] + 1]++;
        for (int s = 0; s < n_scc; s++)
            scc_ptr[s + 1] += scc_ptr[s];
        memcpy(scc_cur, scc_ptr, (size_t)n_scc * sizeof(int));
        for (int p = 0; p < n_parts; p++)
            scc_mem[scc_cur[scc_id[p]]++] = p;

        /* Tarjan assigns SCCs in reverse topological order: n_scc - 1 -> 0 */
        for (int s = n_scc - 1; s >= 0; s--) {
            int my_lvl = scc_lvl[s];
            for (int mi = scc_ptr[s]; mi < scc_ptr[s + 1]; mi++) {
                int u = scc_mem[mi];
                for (int e = g->fanout_ptr[u]; e < g->fanout_ptr[u + 1]; e++) {
                    int v = g->fanout_idx[e];
                    int sv = scc_id[v];
                    if (sv != s && my_lvl + 1 > scc_lvl[sv])
                        scc_lvl[sv] = my_lvl + 1;
                }
            }
        }
    }
    free(scc_ptr); free(scc_mem); free(scc_cur);

    /* Classify each partition into DRIVER / ANALOG / MIXED / DIGITAL */
    g->n_digital_parts = 0;
    g->n_mixed_parts   = 0;
    g->n_analog_parts  = 0;
    g->n_driver_parts  = 0;

    for (int p = 0; p < n_parts; p++) {
        LatPartition *part = &g->parts[p];
        int sid = part->scc_id;
        part->is_in_feedback = (scc_sz[sid] > 1) ? 1 : 0;
        part->topo_level     = scc_lvl[sid];

        if (part->has_timevar_src) {
            part->pclass = LAT_CLASS_DRIVER;
            g->n_driver_parts++;
        } else if (part_has_diode_mos[p] ||
                   part->n_isrc > 0 ||
                   part->n_vsrc > 0 ||
                   (part->n_dio > 0 && (part->n_mos >= 4 || part->n_int >= 8)) ||
                   (part->n_int >= 16 && part->n_mos >= 4)) {
            part->pclass = LAT_CLASS_ANALOG;
            g->n_analog_parts++;
        } else if (part_has_xcond[p] ||
                   (part->is_in_feedback && scc_sz[sid] <= 16) ||
                   part->n_dio > 0) {
            part->pclass = LAT_CLASS_MIXED;
            g->n_mixed_parts++;
        } else {
            part->pclass = LAT_CLASS_DIGITAL;
            g->n_digital_parts++;
        }
    }

    free(scc_id);
    free(scc_sz);
    free(scc_lvl);
    free(part_has_diode_mos);
    free(part_has_xcond);

    /* ---------------------------------------------------------------------
     * Phase 9: Isomorphic Structural Template Hashing (128-bit Dual Hash)
     * --------------------------------------------------------------------- */
    size_t ht_cap = 16;
    while (ht_cap < (size_t)n_parts * 2u)
        ht_cap <<= 1;

    LatTplHashSlot *ht = (LatTplHashSlot *)calloc(ht_cap, sizeof(LatTplHashSlot));
    LatTemplate    *tpl_arr = (LatTemplate *)calloc((size_t)n_parts, sizeof(LatTemplate));
    int             max_devs = 0;
    for (int p = 0; p < n_parts; p++) {
        if (g->parts[p].n_devs > max_devs)
            max_devs = g->parts[p].n_devs;
    }
    uint64_t *dsig_buf = (uint64_t *)malloc((size_t)(max_devs > 0 ? max_devs : 1) * sizeof(uint64_t));

    if (!ht || !tpl_arr || !dsig_buf) {
        free(ht); free(tpl_arr); free(dsig_buf);
        lat_graph_destroy(g);
        return NULL;
    }

    int n_templates = 0;
    const size_t ht_mask = ht_cap - 1u;

    for (int p = 0; p < n_parts; p++) {
        LatPartition *part = &g->parts[p];
        const int nd = part->n_devs;

        for (int d = 0; d < nd; d++)
            dsig_buf[d] = lat_hash_devref(g, p, &part->devs[d]);

        if (nd > 1) {
            if (nd <= 16) {
                for (int i = 1; i < nd; i++) {
                    uint64_t key = dsig_buf[i];
                    int j = i - 1;
                    while (j >= 0 && dsig_buf[j] > key) {
                        dsig_buf[j + 1] = dsig_buf[j];
                        j--;
                    }
                    dsig_buf[j + 1] = key;
                }
            } else {
                qsort(dsig_buf, (size_t)nd, sizeof(uint64_t), lat_cmp_u64);
            }
        }

        uint64_t h1 = lat_splitmix64(((uint64_t)part->n_int << 40) ^
                                     ((uint64_t)part->n_ports << 20) ^
                                     (uint64_t)nd);
        uint64_t h2 = 0xcbf29ce484222325ULL;
        h2 = lat_hash_mix2(h2, (uint64_t)part->n_int);
        h2 = lat_hash_mix2(h2, (uint64_t)part->n_ports);
        h2 = lat_hash_mix2(h2, (uint64_t)nd);

        for (int d = 0; d < nd; d++) {
            h1 = lat_hash_mix(h1, dsig_buf[d]);
            h2 = lat_hash_mix2(h2, dsig_buf[d]);
        }
        /* Ensure h1 is non-zero so 0 indicates empty hash slot */
        if (h1 == 0) h1 = 1ULL;
        part->struct_hash = h1;

        size_t pos = (size_t)(h1 ^ (h2 >> 17)) & ht_mask;
        for (;;) {
            if (ht[pos].h1 == 0) {
                int tid = n_templates++;
                ht[pos].h1      = h1;
                ht[pos].h2      = h2;
                ht[pos].n_int   = part->n_int;
                ht[pos].n_ports = part->n_ports;
                ht[pos].n_devs  = nd;
                ht[pos].tpl_id  = tid;

                tpl_arr[tid].id           = tid;
                tpl_arr[tid].struct_hash  = h1;
                tpl_arr[tid].n_int        = part->n_int;
                tpl_arr[tid].n_ports      = part->n_ports;
                tpl_arr[tid].n_devs       = nd;
                tpl_arr[tid].ref_part_id  = p;
                tpl_arr[tid].member_count = 1;
                tpl_arr[tid].nz           = 0;
                tpl_arr[tid].Ap           = NULL;
                tpl_arr[tid].Ai           = NULL;
                tpl_arr[tid].klu_sym      = NULL;

                part->template_id = tid;
                break;
            }
            if (ht[pos].h1 == h1 &&
                ht[pos].h2 == h2 &&
                ht[pos].n_int == part->n_int &&
                ht[pos].n_ports == part->n_ports &&
                ht[pos].n_devs == nd) {
                int tid = ht[pos].tpl_id;
                tpl_arr[tid].member_count++;
                part->template_id = tid;
                break;
            }
            pos = (pos + 1u) & ht_mask;
        }
    }

    free(ht);
    free(dsig_buf);

    g->n_templates = n_templates;
    {
        LatTemplate *shrunk = (LatTemplate *)realloc(
            tpl_arr, (size_t)(n_templates > 0 ? n_templates : 1) * sizeof(LatTemplate));
        g->templates = shrunk ? shrunk : tpl_arr;
    }

    /* ---------------------------------------------------------------------
     * Phase 10: Final Eligibility Check
     * --------------------------------------------------------------------- */
    if (n_parts < 2) {
        g->eligible = 0;
        snprintf(g->ineligible_reason, sizeof(g->ineligible_reason),
                 "single monolithic partition (n_parts=%d)", n_parts);
    } else if (max_analog_frac < 1.0 &&
               ((double)g->n_analog_parts / (double)n_parts) > max_analog_frac) {
        g->eligible = 0;
        snprintf(g->ineligible_reason, sizeof(g->ineligible_reason),
                 "analog partition fraction %.2f > max_analog_frac %.2f",
                 (double)g->n_analog_parts / (double)n_parts, max_analog_frac);
    } else {
        g->eligible = 1;
        g->ineligible_reason[0] = '\0';
    }

    g->build_time_s = lat_now_sec() - t0;
    return g;
}

#else /* !NGSPICE_OPT_LATENCY */

typedef int lat_partition_disabled_translation_unit_t;

#endif /* NGSPICE_OPT_LATENCY */
