/*
 * klu_dd_methods.h -- Additional Domain Decomposition Methods for opt/domain-decomposite:
 *   1. NGSPICE_DD_METHOD=hub_ccc       : Power-Rail / Clock-Hub Torn Channel-Connected
 *                                        Component (CCC) Hierarchical Partitioner + BBD Schur
 *   2. NGSPICE_DD_METHOD=colored_schur : Distance-2 Graph-Colored Probed Sparse Schur
 *                                        (Curtis-Powell-Reid zero-variance off-diagonal + diag)
 *   3. NGSPICE_DD_METHOD=ras           : 2-Level Overlapping Restricted Additive Schwarz (RAS)
 *                                        + Exact Primal-Hub/Branch/Nicolaides Coarse Space
 *   4. NGSPICE_DD_METHOD=tree_klu      : 2-Level Coarse BBD + Direct Parallel Local KLU
 *                                        (handled directly in klu_dd.h via g_klu_dd_sub_threads)
 *
 * Included by klu_dd.h after struct KLUDDContext_s and helper functions.
 */
#ifndef NGSPICE_KLU_DD_METHODS_H
#define NGSPICE_KLU_DD_METHODS_H

/* ========================================================================== */
/* Method 4: Power-Rail / Hub-Torn CCC Hierarchical Partitioner (hub_ccc)     */
/* ========================================================================== */

typedef struct {
    int id;
    int size;
} DDCompSize;

static int
dd_cmp_comp_desc(const void *a, const void *b)
{
    int sa = ((const DDCompSize *)a)->size;
    int sb = ((const DDCompSize *)b)->size;
    return (sb > sa) - (sb < sa);
}

static int
dd_partition_hub_ccc(int n, const int *Ap, const int *Ai, int D_req,
                     int *dom_of_out, int *m_out, int diag)
{
    /* 1. Build symmetrized adjacency graph G = |A| + |A^T| + zero-diag branch detection */
    int *deg = (int *)calloc((size_t)n, sizeof(int));
    unsigned char *has_diag = (unsigned char *)calloc((size_t)n, 1);
    if (!deg || !has_diag) { free(deg); free(has_diag); return 0; }
    for (int j = 0; j < n; j++) {
        for (int p = Ap[j]; p < Ap[j + 1]; p++) {
            int i = Ai[p];
            if (i == j) has_diag[j] = 1;
            else if (i >= 0 && i < n) { deg[j]++; deg[i]++; }
        }
    }
    int *gp = (int *)malloc((size_t)(n + 1) * sizeof(int));
    int *cur = (int *)malloc((size_t)n * sizeof(int));
    if (!gp || !cur) { free(deg); free(has_diag); free(gp); free(cur); return 0; }
    gp[0] = 0;
    for (int i = 0; i < n; i++) { gp[i + 1] = gp[i] + deg[i]; cur[i] = gp[i]; }
    int gnz = gp[n];
    int *gj = (int *)malloc((size_t)(gnz > 0 ? gnz : 1) * sizeof(int));
    if (!gj) { free(deg); free(has_diag); free(gp); free(cur); return 0; }
    for (int j = 0; j < n; j++) {
        for (int p = Ap[j]; p < Ap[j + 1]; p++) {
            int i = Ai[p];
            if (i != j && i >= 0 && i < n) {
                gj[cur[j]++] = i;
                gj[cur[i]++] = j;
            }
        }
    }
    free(cur);

    /* Deduplicate adjacency lists */
    int *seen = (int *)malloc((size_t)n * sizeof(int));
    int *gp2 = (int *)malloc((size_t)(n + 1) * sizeof(int));
    if (!seen || !gp2) { free(deg); free(has_diag); free(gp); free(gj); free(seen); free(gp2); return 0; }
    memset(seen, -1, (size_t)n * sizeof(int));
    int wpos = 0;
    gp2[0] = 0;
    for (int i = 0; i < n; i++) {
        for (int p = gp[i]; p < gp[i + 1]; p++) {
            int nb = gj[p];
            if (seen[nb] != i) { seen[nb] = i; gj[wpos++] = nb; }
        }
        gp2[i + 1] = wpos;
        deg[i] = gp2[i + 1] - gp2[i];
    }
    free(gp);
    gp = gp2;

    /* 2. Aggressive Power-Rail / Clock-Hub Tearing:
     *    Adaptive threshold clamps to [24, 128] so VDD/VSS/CLK/wide buses are cleanly torn
     *    before connected-component extraction! */
    int hub_deg = n / 200;
    if (hub_deg < 24) hub_deg = 24;
    if (hub_deg > 128) hub_deg = 128;
    {
        const char *eh = getenv("NGSPICE_DD_HUB_DEG");
        if (eh && eh[0]) {
            int v = atoi(eh);
            if (v >= 8) hub_deg = v;
        }
    }
    int n_hubs = 0;
    for (int i = 0; i < n; i++) {
        if (deg[i] >= hub_deg) {
            dom_of_out[i] = -1;
            n_hubs++;
        } else {
            dom_of_out[i] = -2; /* unassigned non-hub */
        }
    }

    /* 3. Extract Channel-Connected Components (CCCs) of the hub-torn graph via BFS */
    int *comp_of = (int *)malloc((size_t)n * sizeof(int));
    int *queue   = (int *)malloc((size_t)n * sizeof(int));
    int *vis     = (int *)calloc((size_t)n, sizeof(int));
    int *members = (int *)malloc((size_t)n * sizeof(int));
    if (!comp_of || !queue || !vis || !members) {
        free(deg); free(has_diag); free(gp); free(gj); free(seen);
        free(comp_of); free(queue); free(vis); free(members);
        return 0;
    }
    memset(comp_of, -1, (size_t)n * sizeof(int));

    int n_comps = 0;
    int comp_cap = 1024;
    DDCompSize *comps = (DDCompSize *)malloc((size_t)comp_cap * sizeof(DDCompSize));
    for (int i = 0; i < n; i++) {
        if (dom_of_out[i] != -2 || comp_of[i] >= 0) continue;
        int cid = n_comps++;
        if (n_comps > comp_cap) {
            comp_cap *= 2;
            comps = (DDCompSize *)realloc(comps, (size_t)comp_cap * sizeof(DDCompSize));
        }
        int qh = 0, qt = 0;
        queue[qt++] = i;
        comp_of[i] = cid;
        while (qh < qt) {
            int u = queue[qh++];
            for (int p = gp[u]; p < gp[u + 1]; p++) {
                int v = gj[p];
                if (dom_of_out[v] == -2 && comp_of[v] < 0) {
                    comp_of[v] = cid;
                    queue[qt++] = v;
                }
            }
        }
        comps[cid].id = cid;
        comps[cid].size = qt;
    }

    /* Sort components descending by size (LPT bin-packing order) */
    if (n_comps > 1)
        qsort(comps, (size_t)n_comps, sizeof(DDCompSize), dd_cmp_comp_desc);

    /* 4. Pack intact CCCs (size <= target_cap) with ZERO cut edges!
     *    Only giant monolithic components (> target_cap) get bisected across multiple domains. */
    int non_hub = n - n_hubs;
    int target_per_dom = (non_hub + D_req - 1) / D_req;
    int max_intact = (int)(1.25 * (double)target_per_dom);
    if (max_intact < 64) max_intact = 64;

    int *comp_dom = (int *)malloc((size_t)(n_comps > 0 ? n_comps : 1) * sizeof(int));
    int *dom_load = (int *)calloc((size_t)D_req, sizeof(int));
    int n_giant = 0, n_intact = 0;
    long long intact_nodes = 0;

    for (int k = 0; k < n_comps; k++) {
        int cid = comps[k].id;
        int sz = comps[k].size;
        if (sz > max_intact) {
            comp_dom[cid] = -3; /* mark giant for proportional multi-domain split */
            n_giant++;
        } else {
            /* Pick least-loaded domain */
            int best_d = 0;
            for (int d = 1; d < D_req; d++) {
                if (dom_load[d] < dom_load[best_d]) best_d = d;
            }
            comp_dom[cid] = best_d;
            dom_load[best_d] += sz;
            n_intact++;
            intact_nodes += sz;
        }
    }

    /* Assign intact CCC nodes immediately */
    for (int i = 0; i < n; i++) {
        int cid = comp_of[i];
        if (cid >= 0 && comp_dom[cid] >= 0)
            dom_of_out[i] = comp_dom[cid];
    }

    /* 5. Split any giant monolithic components using George-Liu BFS + FM bisection
     *    into the least-loaded domains proportional to remaining capacity! */
    int vis_tag = 1;
    for (int k = 0; k < n_comps; k++) {
        int cid = comps[k].id;
        if (comp_dom[cid] != -3) continue;

        /* Collect members of this giant component */
        int nm = 0;
        for (int i = 0; i < n; i++) {
            if (comp_of[i] == cid) members[nm++] = i;
        }
        /* Number of domains to split this giant component across */
        int k_doms = (nm + target_per_dom / 2) / (target_per_dom > 0 ? target_per_dom : 1);
        if (k_doms < 2) k_doms = 2;
        if (k_doms > D_req) k_doms = D_req;

        /* Pick k_doms least-loaded domain IDs */
        int picked[KLU_DD_MAX_DOMAINS];
        unsigned char used[KLU_DD_MAX_DOMAINS];
        memset(used, 0, sizeof(used));
        for (int j = 0; j < k_doms; j++) {
            int bd = -1;
            for (int d = 0; d < D_req; d++) {
                if (!used[d] && (bd < 0 || dom_load[d] < dom_load[bd])) bd = d;
            }
            picked[j] = bd;
            used[bd] = 1;
        }

        /* Temporarily assign all members to local partition 0, then bisect into k_doms chunks */
        for (int i = 0; i < nm; i++) dom_of_out[members[i]] = 0;

        /* Iterative split: carve 1/rem slice via pseudo-peripheral BFS + 2-pass FM */
        int rem_nodes = nm;
        for (int sidx = 0; sidx < k_doms - 1; sidx++) {
            int slice_target = rem_nodes / (k_doms - sidx);
            if (slice_target < 8) break;
            int out_dom = picked[sidx];

            /* Gather remaining nodes (tagged 0) */
            int rnm = 0;
            for (int i = 0; i < nm; i++) {
                if (dom_of_out[members[i]] == 0) members[rnm++] = members[i];
            }
            if (rnm <= slice_target) break;

            /* Pseudo-peripheral seed */
            int seed = members[0], min_dg = deg[seed];
            for (int i = 1; i < rnm; i++) {
                if (deg[members[i]] < min_dg) { min_dg = deg[members[i]]; seed = members[i]; }
            }
            for (int pass = 0; pass < 2; pass++) {
                vis_tag++;
                int qh = 0, qt = 0;
                queue[qt++] = seed; vis[seed] = vis_tag;
                while (qh < qt) {
                    int u = queue[qh++];
                    for (int p = gp[u]; p < gp[u + 1]; p++) {
                        int v = gj[p];
                        if (comp_of[v] == cid && dom_of_out[v] == 0 && vis[v] != vis_tag) {
                            vis[v] = vis_tag; queue[qt++] = v;
                        }
                    }
                }
                if (qt > 0) seed = queue[qt - 1];
            }

            /* Balanced BFS slice of size slice_target */
            vis_tag++;
            int qh = 0, qt = 0, got = 0, cursor = 0;
            while (got < slice_target) {
                if (qh == qt) {
                    int ns = -1;
                    if (vis[seed] != vis_tag && dom_of_out[seed] == 0) ns = seed;
                    else {
                        while (cursor < rnm) {
                            int cand = members[cursor++];
                            if (vis[cand] != vis_tag && dom_of_out[cand] == 0) { ns = cand; break; }
                        }
                    }
                    if (ns < 0) break;
                    vis[ns] = vis_tag; queue[qt++] = ns;
                }
                int u = queue[qh++];
                got++;
                for (int p = gp[u]; p < gp[u + 1]; p++) {
                    int v = gj[p];
                    if (comp_of[v] == cid && dom_of_out[v] == 0 && vis[v] != vis_tag) {
                        vis[v] = vis_tag; queue[qt++] = v;
                    }
                }
            }
            /* Tag slice temporarily as -10 - sidx so FM only moves between 0 and slice */
            int stag = -(10 + sidx);
            for (int i = 0; i < got; i++) dom_of_out[queue[i]] = stag;

            /* 2-pass FM boundary smoothing */
            int cnt_s = got, cnt_r = rnm - got;
            int min_s = (int)(0.80 * (double)slice_target);
            int max_s = (int)(1.20 * (double)slice_target);
            for (int fm = 0; fm < 2; fm++) {
                int moved = 0;
                for (int i = 0; i < rnm; i++) {
                    int u = members[i];
                    int my = dom_of_out[u];
                    int oth = (my == stag) ? 0 : stag;
                    int ein = 0, eout = 0;
                    for (int p = gp[u]; p < gp[u + 1]; p++) {
                        int v = gj[p];
                        if (comp_of[v] != cid) continue;
                        if (dom_of_out[v] == my) ein++;
                        else if (dom_of_out[v] == oth) eout++;
                    }
                    if (eout > ein) {
                        if (my == stag && cnt_s > min_s) {
                            dom_of_out[u] = 0; cnt_s--; cnt_r++; moved++;
                        } else if (my == 0 && cnt_s < max_s && cnt_r > 8) {
                            dom_of_out[u] = stag; cnt_s++; cnt_r--; moved++;
                        }
                    }
                }
                if (moved == 0) break;
            }

            /* Finalize slice into picked domain out_dom (offset by +D_req+10 temporarily) */
            for (int i = 0; i < rnm; i++) {
                if (dom_of_out[members[i]] == stag) {
                    dom_of_out[members[i]] = D_req + 10 + out_dom;
                    dom_load[out_dom]++;
                }
            }
            rem_nodes -= cnt_s;
        }
        /* Final remaining slice -> last picked domain */
        int last_dom = picked[k_doms - 1];
        for (int i = 0; i < n; i++) {
            if (comp_of[i] == cid) {
                if (dom_of_out[i] == 0) {
                    dom_of_out[i] = last_dom;
                    dom_load[last_dom]++;
                } else if (dom_of_out[i] >= D_req + 10) {
                    dom_of_out[i] -= (D_req + 10);
                }
            }
        }
    }

    /* 6. Minimum-Vertex-Cover Interface Promotion (guarantee ZERO cross-domain edges) */
    int *xdeg = (int *)calloc((size_t)n, sizeof(int));
    for (int u = 0; u < n; u++) {
        int du = dom_of_out[u];
        if (du < 0) continue;
        for (int p = gp[u]; p < gp[u + 1]; p++) {
            int dv = dom_of_out[gj[p]];
            if (dv >= 0 && dv != du) xdeg[u]++;
        }
    }
    for (int u = 0; u < n; u++) {
        int du = dom_of_out[u];
        if (du < 0 || xdeg[u] == 0) continue;
        for (int p = gp[u]; p < gp[u + 1]; p++) {
            int v = gj[p], dv = dom_of_out[v];
            if (dv >= 0 && dv != du) {
                int victim = (xdeg[u] >= xdeg[v]) ? u : v;
                dom_of_out[victim] = -1;
                if (victim == u) break;
            }
        }
    }

    /* 7. Minimal MNA Zero-Diagonal Branch Rule */
    int n_branch = 0;
    for (int i = 0; i < n; i++) {
        if (has_diag[i]) continue;
        int di = dom_of_out[i];
        int all_same = (di >= 0 && gp[i + 1] > gp[i]);
        if (all_same) {
            for (int p = gp[i]; p < gp[i + 1]; p++) {
                if (dom_of_out[gj[p]] != di) { all_same = 0; break; }
            }
        }
        if (!all_same) {
            if (dom_of_out[i] >= 0) { dom_of_out[i] = -1; n_branch++; }
            for (int p = gp[i]; p < gp[i + 1]; p++) {
                int nb = gj[p];
                if (dom_of_out[nb] >= 0) { dom_of_out[nb] = -1; n_branch++; }
            }
        }
    }

    int m = 0;
    for (int i = 0; i < n; i++) if (dom_of_out[i] < 0) m++;
    *m_out = m;

    if (diag)
        fprintf(stderr,
                "[KLU_DD] hub_ccc partition n=%d D=%d hubs=%d (deg>=%d) cccs=%d (intact=%d/%lld nodes, giant=%d) "
                "branch_sep=%d total_sep=%d (%.2f%%)\n",
                n, D_req, n_hubs, hub_deg, n_comps, n_intact, intact_nodes, n_giant,
                n_branch, m, 100.0 * (double)m / (double)n);

    free(xdeg); free(comp_dom); free(dom_load); free(comps);
    free(comp_of); free(queue); free(vis); free(members);
    free(deg); free(has_diag); free(gp); free(gj); free(seen);
    return 1;
}

/* ========================================================================== */
/* Method 2: Distance-2 Graph-Colored Probed Sparse Schur (colored_schur)     */
/* ========================================================================== */

static int
dd_build_colored_schur_precond(KLUDDContext *ctx)
{
    const int m = ctx->m;
    const int m_pad = ctx->m_pad;

    /* 1. Build CSC pattern M_S = A_SS union diagonal (same ultra-sparse skeleton as MF) */
    int *col_deg = (int *)calloc((size_t)m, sizeof(int));
    for (int p = 0; p < ctx->nz_SS; p++) col_deg[ctx->SS_c[p]]++;
    for (int c = 0; c < m; c++) col_deg[c]++;

    int *Ap_tmp = (int *)malloc((size_t)(m + 1) * sizeof(int));
    int *cur = (int *)malloc((size_t)m * sizeof(int));
    Ap_tmp[0] = 0;
    for (int c = 0; c < m; c++) { Ap_tmp[c + 1] = Ap_tmp[c] + col_deg[c]; cur[c] = Ap_tmp[c]; }
    int *Ai_tmp = (int *)malloc((size_t)(Ap_tmp[m] > 0 ? Ap_tmp[m] : 1) * sizeof(int));
    for (int p = 0; p < ctx->nz_SS; p++) Ai_tmp[cur[ctx->SS_c[p]]++] = ctx->SS_r[p];
    for (int c = 0; c < m; c++) Ai_tmp[cur[c]++] = c;
    free(cur); free(col_deg);

    ctx->M_Ap = (int *)malloc((size_t)(m + 1) * sizeof(int));
    int *seen = (int *)malloc((size_t)m * sizeof(int));
    int *pos_of = (int *)malloc((size_t)m * sizeof(int));
    memset(seen, -1, (size_t)m * sizeof(int));
    int wpos = 0;
    ctx->M_Ap[0] = 0;
    for (int c = 0; c < m; c++) {
        for (int p = Ap_tmp[c]; p < Ap_tmp[c + 1]; p++) {
            int r = Ai_tmp[p];
            if (seen[r] != c) { seen[r] = c; Ai_tmp[wpos++] = r; }
        }
        ctx->M_Ap[c + 1] = wpos;
    }
    ctx->M_nz = wpos;
    ctx->M_Ai = (int *)realloc(Ai_tmp, (size_t)(wpos > 0 ? wpos : 1) * sizeof(int));
    ctx->M_Ax = (double *)calloc((size_t)(wpos > 0 ? wpos : 1), sizeof(double));
    free(Ap_tmp);

    /* Scatter maps SS_to_M_ax & M_diag_pos */
    ctx->SS_to_M_ax = (int *)malloc((size_t)(ctx->nz_SS > 0 ? ctx->nz_SS : 1) * sizeof(int));
    ctx->M_diag_pos = (int *)malloc((size_t)m * sizeof(int));
    int *ss_col_p = (int *)calloc((size_t)(m + 1), sizeof(int));
    for (int p = 0; p < ctx->nz_SS; p++) ss_col_p[ctx->SS_c[p] + 1]++;
    for (int c = 0; c < m; c++) ss_col_p[c + 1] += ss_col_p[c];
    int *ss_by_c = (int *)malloc((size_t)(ctx->nz_SS > 0 ? ctx->nz_SS : 1) * sizeof(int));
    int *ss_cur = (int *)malloc((size_t)m * sizeof(int));
    memcpy(ss_cur, ss_col_p, (size_t)m * sizeof(int));
    for (int p = 0; p < ctx->nz_SS; p++) ss_by_c[ss_cur[ctx->SS_c[p]]++] = p;
    free(ss_cur);

    for (int c = 0; c < m; c++) {
        for (int p = ctx->M_Ap[c]; p < ctx->M_Ap[c + 1]; p++) pos_of[ctx->M_Ai[p]] = p;
        ctx->M_diag_pos[c] = pos_of[c];
        for (int k = ss_col_p[c]; k < ss_col_p[c + 1]; k++) {
            int sp = ss_by_c[k];
            ctx->SS_to_M_ax[sp] = pos_of[ctx->SS_r[sp]];
        }
    }
    free(ss_col_p); free(ss_by_c); free(pos_of);

    /* 2. Build symmetrized adjacency of A_SS for Distance-2 Greedy Coloring */
    int *deg = (int *)calloc((size_t)m, sizeof(int));
    for (int c = 0; c < m; c++) {
        for (int p = ctx->M_Ap[c]; p < ctx->M_Ap[c + 1]; p++) {
            int r = ctx->M_Ai[p];
            if (r != c) { deg[r]++; deg[c]++; }
        }
    }
    int *gp = (int *)malloc((size_t)(m + 1) * sizeof(int));
    cur = (int *)malloc((size_t)m * sizeof(int));
    gp[0] = 0;
    for (int i = 0; i < m; i++) { gp[i + 1] = gp[i] + deg[i]; cur[i] = gp[i]; }
    int *gj = (int *)malloc((size_t)(gp[m] > 0 ? gp[m] : 1) * sizeof(int));
    for (int c = 0; c < m; c++) {
        for (int p = ctx->M_Ap[c]; p < ctx->M_Ap[c + 1]; p++) {
            int r = ctx->M_Ai[p];
            if (r != c) { gj[cur[c]++] = r; gj[cur[r]++] = c; }
        }
    }
    free(cur);
    memset(seen, -1, (size_t)m * sizeof(int));
    int *gp2 = (int *)malloc((size_t)(m + 1) * sizeof(int));
    wpos = 0; gp2[0] = 0;
    for (int i = 0; i < m; i++) {
        for (int p = gp[i]; p < gp[i + 1]; p++) {
            int nb = gj[p];
            if (seen[nb] != i) { seen[nb] = i; gj[wpos++] = nb; }
        }
        gp2[i + 1] = wpos;
        deg[i] = gp2[i + 1] - gp2[i];
    }
    free(gp); gp = gp2;

    int max_colors = 32;
    {
        const char *ec = getenv("NGSPICE_DD_COLORS");
        if (ec && ec[0]) {
            int v = atoi(ec);
            if (v >= 8 && v <= 128) max_colors = (v + 7) & ~7;
        }
    }

    int *color = (int *)malloc((size_t)m * sizeof(int));
    int *forb  = (int *)malloc((size_t)max_colors * sizeof(int));
    memset(color, -1, (size_t)m * sizeof(int));
    memset(forb, -1, (size_t)max_colors * sizeof(int));

    int n_colors = 0;
    for (int u = 0; u < m; u++) {
        /* Forbid distance-1 and distance-2 neighbor colors (skip d2 expansion through dense hubs deg>32) */
        for (int p = gp[u]; p < gp[u + 1]; p++) {
            int v = gj[p];
            if (color[v] >= 0) forb[color[v]] = u;
            if (deg[v] <= 32) {
                for (int q = gp[v]; q < gp[v + 1]; q++) {
                    int w = gj[q];
                    if (w != u && color[w] >= 0) forb[color[w]] = u;
                }
            }
        }
        int chosen = -1;
        for (int c = 0; c < max_colors; c++) {
            if (forb[c] != u) { chosen = c; break; }
        }
        if (chosen < 0) {
            /* Distance-2 saturated max_colors: fall back to distance-1 coloring (always preserves exact diag!) */
            memset(forb, -1, (size_t)max_colors * sizeof(int));
            for (int p = gp[u]; p < gp[u + 1]; p++) {
                int v = gj[p];
                if (color[v] >= 0) forb[color[v]] = u;
            }
            for (int c = 0; c < max_colors; c++) {
                if (forb[c] != u) { chosen = c; break; }
            }
            if (chosen < 0) chosen = u % max_colors;
        }
        color[u] = chosen;
        if (chosen + 1 > n_colors) n_colors = chosen + 1;
    }
    free(forb);

    /* Round n_colors up to multiple of 8 for AVX-512 batched solves */
    int n_batches = (n_colors + 7) / 8;
    if (n_batches < 1) n_batches = 1;
    int n_colors_pad = n_batches * 8;

    /* 3. For every row r of M_S, count how many columns j in row r share each color c.
     *    An entry (r, j) in M_S is exact-unaliased iff count(row r, color[j]) == 1! */
    int *row_p = (int *)calloc((size_t)(m + 1), sizeof(int));
    for (int p = 0; p < ctx->M_nz; p++) row_p[ctx->M_Ai[p] + 1]++;
    for (int r = 0; r < m; r++) row_p[r + 1] += row_p[r];
    int *row_pos = (int *)malloc((size_t)(ctx->M_nz > 0 ? ctx->M_nz : 1) * sizeof(int));
    int *row_col = (int *)malloc((size_t)(ctx->M_nz > 0 ? ctx->M_nz : 1) * sizeof(int));
    int *rcur = (int *)malloc((size_t)m * sizeof(int));
    memcpy(rcur, row_p, (size_t)m * sizeof(int));
    for (int c = 0; c < m; c++) {
        for (int p = ctx->M_Ap[c]; p < ctx->M_Ap[c + 1]; p++) {
            int r = ctx->M_Ai[p];
            int idx = rcur[r]++;
            row_pos[idx] = p;
            row_col[idx] = c;
        }
    }
    free(rcur);

    unsigned char *m_exact = (unsigned char *)calloc((size_t)(ctx->M_nz > 0 ? ctx->M_nz : 1), 1);
    int *ccnt = (int *)calloc((size_t)n_colors_pad, sizeof(int));
    int n_unaliased = 0, n_unaliased_off = 0;
    for (int r = 0; r < m; r++) {
        for (int k = row_p[r]; k < row_p[r + 1]; k++) ccnt[color[row_col[k]]]++;
        for (int k = row_p[r]; k < row_p[r + 1]; k++) {
            int c = row_col[k];
            if (ccnt[color[c]] == 1) {
                m_exact[row_pos[k]] = 1;
                n_unaliased++;
                if (r != c) n_unaliased_off++;
            }
        }
        for (int k = row_p[r]; k < row_p[r + 1]; k++) ccnt[color[row_col[k]]] = 0;
    }
    free(ccnt); free(row_p); free(row_pos); free(row_col);
    free(deg); free(gp); free(gj); free(seen);

    ctx->sep_color = color;
    ctx->M_color_exact = m_exact;
    ctx->n_hutch_batches = n_batches;
    ctx->n_colors = n_colors;
    ctx->S_color_Y = (double *)dd_alloc64((size_t)n_batches * (size_t)m * 8ULL * sizeof(double));
    ctx->S_probe_z = (double *)dd_alloc64((size_t)n_batches * (size_t)m * 8ULL * sizeof(double));
    memset(ctx->S_probe_z, 0, (size_t)n_batches * (size_t)m * 8ULL * sizeof(double));
    for (int i = 0; i < m; i++) {
        int c = color[i];
        int bat = c >> 3;
        int lane = c & 7;
        ctx->S_probe_z[(size_t)bat * (size_t)m * 8ULL + (size_t)i * 8ULL + lane] = 1.0;
    }

    /* Per-domain color output buffers Y_d [n_batches * r_d * 8] (NUMA allocated lazily in factor) */
    for (int d = 0; d < ctx->D; d++) {
        KLUDDSubdomain *s = &ctx->subs[d];
        if (s->r_d > 0) {
            s->Y_color = (double *)dd_alloc64((size_t)n_batches * (size_t)s->r_d * 8ULL * sizeof(double));
            memset(s->Y_color, 0, (size_t)n_batches * (size_t)s->r_d * 8ULL * sizeof(double));
        }
    }

    ctx->gm_V = (double *)dd_alloc64((size_t)(KLU_DD_GMRES_M + 1) * (size_t)m_pad * sizeof(double));
    ctx->gm_Z = (double *)dd_alloc64((size_t)KLU_DD_GMRES_M * (size_t)m_pad * sizeof(double));
    ctx->gm_w = (double *)dd_alloc64((size_t)m_pad * sizeof(double));
    ctx->gm_x = (double *)dd_alloc64((size_t)m_pad * sizeof(double));

    klu_defaults(&ctx->S_common);
    ctx->S_common.ordering = 0;
    ctx->S_common.tol = 0.05;
    ctx->S_Sym = klu_analyze(m, ctx->M_Ap, ctx->M_Ai, &ctx->S_common);
    if (!ctx->S_Sym || ctx->S_common.status != KLU_OK)
        return 0;

    if (ctx->diag)
        fprintf(stderr,
                "[KLU_DD] colored_schur M_S: m=%d M_nz=%d colors=%d (%d AVX-512 batches) "
                "unaliased=%d/%d (offdiag=%d)\n",
                m, ctx->M_nz, n_colors, n_batches, n_unaliased, ctx->M_nz, n_unaliased_off);
    return 1;
}

/* ========================================================================== */
/* Method 3: 2-Level Overlapping Restricted Additive Schwarz (RAS + Coarse)   */
/* ========================================================================== */

typedef struct {
    int n_ext;          /* overlapping subdomain size |\tilde{\Omega}_d| */
    int n_own;          /* owned interior equations |\Omega_d| */
    int nz_A;
    int *ext_nodes;     /* [n_ext] original 0-based equation index */
    int *own_loc;       /* [n_own] local index in 0..n_ext-1 that this domain OWNS */
    int *own_orig;      /* [n_own] original global index of owned equation */
    int *Ap;            /* [n_ext + 1] */
    int *Ai;            /* [nz_A] */
    double *Ax;         /* [nz_A] */
    int *map_A;         /* [nz_A] index into global KLUmatrixAx */
    double *r_loc;      /* [n_ext] scratch */
    klu_common   common;
    klu_symbolic *Sym;
    klu_numeric  *Num;
} KLUDDRasSub;

struct KLUDDRasContext_s {
    KLUmatrix *km;
    int n;
    int nz;
    int D;
    int diag;

    /* Global CSR of A for fast parallel SpMV in GMRES & 2-level coarse correction */
    int *Arp;           /* [n + 1] */
    int *Acj;           /* [nz] */
    int *map_Acsr;      /* [nz] index into global KLUmatrixAx */

    /* 2-Level Coarse Space P_0 (partition-of-unity mapping: each eqn i -> coarse_id[i] in 0..n0-1) */
    int n0;             /* coarse space dimension = n_primal + D */
    int n_primal;
    int *coarse_id;     /* [n] */
    int A0_nz;
    int *A0_Ap;         /* [n0 + 1] */
    int *A0_Ai;         /* [A0_nz] */
    double *A0_Ax;      /* [A0_nz] */
    int *map_A0_src;    /* [nz] -> index into A0_Ax for O(nz) coarse assembly */
    double *c_rhs;      /* [n0] */
    klu_common   c_common;
    klu_symbolic *c_Sym;
    klu_numeric  *c_Num;

    /* Overlapping Subdomains [D] */
    KLUDDRasSub *subs;
    long long total_halo;

    /* GMRES(64) workspace on full R^n */
    int n_pad;
    double *gm_V;       /* [(GMRES_M+1) * n_pad] */
    double *gm_w;       /* [n_pad] */
    double *gm_x;       /* [n_pad] */
    double *gm_tmp;     /* [n_pad] */
    double *gm_r1;      /* [n_pad] */

    /* Telemetry */
    double t_part_s, t_fac_loc_s, t_fac_c_s, t_slv_s;
    long long n_factors, n_refactors, n_solves, n_gmres_iters, n_fallbacks;

    /* Latency-aware subdomain solve skipping in RAS preconditioner */
    int lat_skip_enabled;
    double lat_rhs_tol;
    long long n_dom_solve_skipped;
    long long n_dom_solve_total;
    long long n_lat_fallbacks;
};

static void
dd_ras_free(KLUDDRasContext *rc)
{
    if (!rc) return;
    if (rc->diag && (rc->n_factors > 0 || rc->n_solves > 0)) {
        double comm_kb = (double)(rc->total_halo + 2LL * (long long)rc->n0) * (double)sizeof(double) / 1024.0;
        fprintf(stderr,
                "[KLU_DD] SUMMARY n=%d D=%d m=%d (%.2f%%) mode=ras-2L part=%.3fs | fac=%lld refac=%lld "
                "(loc=%.3fs schur=0.000s sep=%.3fs dom_skip=0/0) | slv=%lld "
                "(loc=%.3fs sep=0.000s gmres_avg=%.1f fb=%lld dom_slv_skip=%lld/%lld lat_fb=%lld comm=%.1f KB/slv)\n",
                rc->n, rc->D, rc->n0, 100.0 * (double)rc->n0 / (double)(rc->n > 0 ? rc->n : 1),
                rc->t_part_s, rc->n_factors, rc->n_refactors,
                rc->t_fac_loc_s, rc->t_fac_c_s,
                rc->n_solves, rc->t_slv_s,
                rc->n_solves > 0 ? (double)rc->n_gmres_iters / (double)rc->n_solves : 0.0,
                rc->n_fallbacks,
                rc->n_dom_solve_skipped, rc->n_dom_solve_total, rc->n_lat_fallbacks, comm_kb);
    }
    if (rc->subs) {
        for (int d = 0; d < rc->D; d++) {
            KLUDDRasSub *s = &rc->subs[d];
            if (s->Num) klu_free_numeric(&s->Num, &s->common);
            if (s->Sym) klu_free_symbolic(&s->Sym, &s->common);
            free(s->ext_nodes); free(s->own_loc); free(s->own_orig);
            free(s->Ap); free(s->Ai); free(s->Ax); free(s->map_A); free(s->r_loc);
        }
        free(rc->subs);
    }
    if (rc->c_Num) klu_free_numeric(&rc->c_Num, &rc->c_common);
    if (rc->c_Sym) klu_free_symbolic(&rc->c_Sym, &rc->c_common);
    free(rc->Arp); free(rc->Acj); free(rc->map_Acsr);
    free(rc->coarse_id); free(rc->A0_Ap); free(rc->A0_Ai); free(rc->A0_Ax);
    free(rc->map_A0_src); free(rc->c_rhs);
    free(rc->gm_V); free(rc->gm_w); free(rc->gm_x); free(rc->gm_tmp); free(rc->gm_r1);
    free(rc);
}

static void
dd_ras_spmv(const KLUDDRasContext *rc, const double * restrict gAx,
            const double * restrict x, double * restrict y)
{
    const int n = rc->n;
    const int * restrict Arp = rc->Arp;
    const int * restrict Acj = rc->Acj;
    const int * restrict mAx = rc->map_Acsr;
    #pragma omp parallel for schedule(static) if(n >= 4096)
    for (int i = 0; i < n; i++) {
        double sum = 0.0;
        for (int p = Arp[i]; p < Arp[i + 1]; p++)
            sum += gAx[mAx[p]] * x[Acj[p]];
        y[i] = sum;
    }
}

/* Hybrid 2-Level RAS preconditioner:
 *   z1 = sum_d R_d^~T A_{\tilde\Omega_d}^{-1} R_d r  (parallel overlapping local KLU)
 *   z  = z1 + P_0 A_0^{-1} P_0^T (r - A z1)          (global hub+branch+Nicolaides coarse) */
static void
dd_ras_apply_precond(KLUDDRasContext *rc, const double * restrict gAx,
                     const double * restrict r, double * restrict z,
                     int allow_lat_skip)
{
    const int D = rc->D;
    const int n = rc->n;
    const int n0 = rc->n0;
    const int do_skip = (allow_lat_skip && rc->lat_skip_enabled) ? 1 : 0;
    double r_thresh = 0.0;
    if (do_skip) {
        double r_inf = 0.0;
        for (int i = 0; i < n; i++) {
            double a = fabs(r[i]);
            if (a > r_inf) r_inf = a;
        }
        r_thresh = rc->lat_rhs_tol * r_inf;
    }

    long long loc_tot = 0, loc_skip = 0;
    /* 1. Parallel local overlapping KLU solves -> write ONLY owned entries (RAS!) */
    #pragma omp parallel for schedule(static) num_threads(D) reduction(+:loc_tot, loc_skip)
    for (int d = 0; d < D; d++) {
        KLUDDRasSub *s = &rc->subs[d];
        if (s->n_ext == 0) continue;
        loc_tot++;
        double loc_max = 0.0;
        for (int k = 0; k < s->n_ext; k++) {
            double v = r[s->ext_nodes[k]];
            s->r_loc[k] = v;
            double a = fabs(v);
            if (a > loc_max) loc_max = a;
        }
        if (do_skip && loc_max <= r_thresh) {
            for (int k = 0; k < s->n_own; k++)
                z[s->own_orig[k]] = 0.0;
            loc_skip++;
            continue;
        }
        int prev_st = g_klu_dd_sub_threads;
        g_klu_dd_sub_threads = 1;
        klu_solve(s->Sym, s->Num, s->n_ext, 1, s->r_loc, &s->common);
        for (int k = 0; k < s->n_own; k++)
            z[s->own_orig[k]] = s->r_loc[s->own_loc[k]];
        g_klu_dd_sub_threads = prev_st;
    }
    rc->n_dom_solve_total   += loc_tot;
    rc->n_dom_solve_skipped += loc_skip;

    /* 2. Multiplicative Coarse Correction: r1 = r - A z1, c = A_0^{-1} P_0^T r1, z += P_0 c */
    dd_ras_spmv(rc, gAx, z, rc->gm_r1);
    memset(rc->c_rhs, 0, (size_t)n0 * sizeof(double));
    for (int i = 0; i < n; i++)
        rc->c_rhs[rc->coarse_id[i]] += (r[i] - rc->gm_r1[i]);

    {
        int prev_st = g_klu_dd_sub_threads;
        g_klu_dd_sub_threads = 1;
        klu_solve(rc->c_Sym, rc->c_Num, n0, 1, rc->c_rhs, &rc->c_common);
        g_klu_dd_sub_threads = prev_st;
    }

    #pragma omp parallel for schedule(static) if(n >= 8192)
    for (int i = 0; i < n; i++)
        z[i] += rc->c_rhs[rc->coarse_id[i]];
}

static int
dd_ras_factor(KLUDDRasContext *rc, int is_refactor)
{
    const double * restrict gAx = rc->km->KLUmatrixAx;
    const int D = rc->D;
    double t0 = dd_now_sec();
    int all_ok = 1;

    /* 1. Parallel Overlapping Subdomain KLU Factor / Refactor (ZERO Schur assembly!) */
    #pragma omp parallel for schedule(dynamic, 1) num_threads(D)
    for (int d = 0; d < D; d++) {
        KLUDDRasSub *s = &rc->subs[d];
        if (s->n_ext == 0) continue;
        int prev_st = g_klu_dd_sub_threads;
        g_klu_dd_sub_threads = 1;
        for (int p = 0; p < s->nz_A; p++)
            s->Ax[p] = gAx[s->map_A[p]];
        int ok = 0;
        if (is_refactor && s->Num != NULL) {
            ok = klu_refactor(s->Ap, s->Ai, s->Ax, s->Sym, s->Num, &s->common);
            if (ok && s->common.status == KLU_OK) {
                if (!klu_rgrowth(s->Ap, s->Ai, s->Ax, s->Sym, s->Num, &s->common) ||
                    s->common.rgrowth < 1.0e-10)
                    ok = 0;
            } else {
                ok = 0;
            }
        }
        if (!ok) {
            if (s->Num) klu_free_numeric(&s->Num, &s->common);
            s->Num = klu_factor(s->Ap, s->Ai, s->Ax, s->Sym, &s->common);
            if (!s->Num || s->common.status != KLU_OK)
                __atomic_store_n(&all_ok, 0, __ATOMIC_RELAXED);
        }
        g_klu_dd_sub_threads = prev_st;
    }
    double t1 = dd_now_sec();
    rc->t_fac_loc_s += (t1 - t0);
    if (!all_ok) return 0;

    /* 2. Assemble & Factor 2-Level Coarse Matrix A_0 = P_0^T A P_0 */
    memset(rc->A0_Ax, 0, (size_t)rc->A0_nz * sizeof(double));
    for (int p = 0; p < rc->nz; p++)
        rc->A0_Ax[rc->map_A0_src[p]] += gAx[p];

    {
        int prev_st = g_klu_dd_sub_threads;
        g_klu_dd_sub_threads = 1;
        int c_ok = 0;
        if (is_refactor && rc->c_Num != NULL) {
            c_ok = klu_refactor(rc->A0_Ap, rc->A0_Ai, rc->A0_Ax, rc->c_Sym, rc->c_Num, &rc->c_common);
            if (!c_ok || rc->c_common.status != KLU_OK) c_ok = 0;
        }
        if (!c_ok) {
            if (rc->c_Num) klu_free_numeric(&rc->c_Num, &rc->c_common);
            rc->c_Num = klu_factor(rc->A0_Ap, rc->A0_Ai, rc->A0_Ax, rc->c_Sym, &rc->c_common);
            if (!rc->c_Num || rc->c_common.status != KLU_OK) {
                g_klu_dd_sub_threads = prev_st;
                return 0;
            }
        }
        g_klu_dd_sub_threads = prev_st;
    }
    double t2 = dd_now_sec();
    rc->t_fac_c_s += (t2 - t1);
    if (is_refactor) rc->n_refactors++;
    else rc->n_factors++;
    return 1;
}

static int
dd_ras_solve_impl(KLUDDRasContext *rc, double * restrict rhs, int allow_lat_skip)
{
    const int n = rc->n;
    const int n_pad = rc->n_pad;
    const int M = KLU_DD_GMRES_M;
    const double * restrict gAx = rc->km->KLUmatrixAx;
    double *V = rc->gm_V;
    double *w = rc->gm_w;
    double *x = rc->gm_x;
    double *tmp = rc->gm_tmp;
    double t0 = dd_now_sec();

    memset(x, 0, (size_t)n * sizeof(double));
    double H[(KLU_DD_GMRES_M + 1) * KLU_DD_GMRES_M];
    double cs[KLU_DD_GMRES_M], sn[KLU_DD_GMRES_M], g[KLU_DD_GMRES_M + 1];

    double bnorm = 0.0, tol = 0.0;
    int max_restarts = 3;
    for (int rest = 0; rest < max_restarts; rest++) {
        int iter_skip = (allow_lat_skip && rest == 0) ? 1 : 0;
        if (rest == 0) {
            dd_ras_apply_precond(rc, gAx, rhs, V, iter_skip);
            bnorm = sqrt(dd_vec_dot(n, V, V));
            if (bnorm == 0.0 || !isfinite(bnorm)) {
                rc->t_slv_s += (dd_now_sec() - t0);
                rc->n_solves++;
                return (bnorm == 0.0) ? 1 : 0;
            }
            tol = 1.0e-10 * bnorm;
        } else {
            dd_ras_spmv(rc, gAx, x, tmp);
            #pragma omp parallel for schedule(static) if(n >= 8192)
            for (int i = 0; i < n; i++) tmp[i] = rhs[i] - tmp[i];
            dd_ras_apply_precond(rc, gAx, tmp, V, 0);
        }
        double beta = sqrt(dd_vec_dot(n, V, V));
        if (!isfinite(beta)) { rc->n_fallbacks++; return 0; }
        if (beta <= tol) {
            memcpy(rhs, x, (size_t)n * sizeof(double));
            rc->t_slv_s += (dd_now_sec() - t0);
            rc->n_solves++;
            return 1;
        }
        double inv_b = 1.0 / beta;
        #pragma omp parallel for schedule(static) if(n >= 16384)
        for (int i = 0; i < n; i++) V[i] *= inv_b;
        memset(g, 0, sizeof(g));
        g[0] = beta;

        int k_done = 0;
        for (int j = 0; j < M; j++) {
            const double *vj = V + (size_t)j * (size_t)n_pad;
            dd_ras_spmv(rc, gAx, vj, tmp);
            dd_ras_apply_precond(rc, gAx, tmp, w, iter_skip);
            rc->n_gmres_iters++;

            for (int i = 0; i <= j; i++) {
                const double *vi = V + (size_t)i * (size_t)n_pad;
                double hij = dd_vec_dot(n, w, vi);
                H[i * M + j] = hij;
                dd_vec_axpy(n, -hij, vi, w);
            }
            double h_next = sqrt(dd_vec_dot(n, w, w));
            H[(j + 1) * M + j] = h_next;
            if (h_next > 1.0e-30) {
                double inv_h = 1.0 / h_next;
                double *vj1 = V + (size_t)(j + 1) * (size_t)n_pad;
                #pragma omp parallel for schedule(static) if(n >= 16384)
                for (int i = 0; i < n; i++) vj1[i] = w[i] * inv_h;
            }
            for (int i = 0; i < j; i++) {
                double t = cs[i] * H[i * M + j] + sn[i] * H[(i + 1) * M + j];
                H[(i + 1) * M + j] = -sn[i] * H[i * M + j] + cs[i] * H[(i + 1) * M + j];
                H[i * M + j] = t;
            }
            double a = H[j * M + j], b = H[(j + 1) * M + j];
            double r = hypot(a, b);
            if (r == 0.0) { cs[j] = 1.0; sn[j] = 0.0; }
            else          { cs[j] = a / r; sn[j] = b / r; }
            H[j * M + j] = r;
            H[(j + 1) * M + j] = 0.0;
            g[j + 1] = -sn[j] * g[j];
            g[j]     =  cs[j] * g[j];
            k_done = j + 1;
            if (fabs(g[j + 1]) <= tol) break;
        }

        double y[KLU_DD_GMRES_M];
        for (int i = k_done - 1; i >= 0; i--) {
            double sum = g[i];
            for (int j = i + 1; j < k_done; j++) sum -= H[i * M + j] * y[j];
            y[i] = (H[i * M + i] != 0.0) ? (sum / H[i * M + i]) : 0.0;
        }
        for (int j = 0; j < k_done; j++)
            dd_vec_axpy(n, y[j], V + (size_t)j * (size_t)n_pad, x);

        if (fabs(g[k_done]) <= tol) {
            memcpy(rhs, x, (size_t)n * sizeof(double));
            rc->t_slv_s += (dd_now_sec() - t0);
            rc->n_solves++;
            return 1;
        }
    }

    /* Strict Voltage-norm convergence verification (ALWAYS exact precond) + exact KLU fallback */
    dd_ras_spmv(rc, gAx, x, tmp);
    for (int i = 0; i < n; i++) tmp[i] = rhs[i] - tmp[i];
    dd_ras_apply_precond(rc, gAx, tmp, w, 0);
    double r2 = 0.0;
    int ok_fin = 1;
    for (int i = 0; i < n; i++) {
        if (!isfinite(x[i]) || !isfinite(w[i])) { ok_fin = 0; break; }
        r2 += w[i] * w[i];
    }
    if (ok_fin && sqrt(r2) <= 1.0e-8 * bnorm) {
        memcpy(rhs, x, (size_t)n * sizeof(double));
        rc->t_slv_s += (dd_now_sec() - t0);
        rc->n_solves++;
        return 1;
    }
    rc->n_fallbacks++;
    return 0;
}

static int
dd_ras_solve(KLUDDRasContext *rc, double * restrict rhs)
{
    if (rc->lat_skip_enabled) {
        if (dd_ras_solve_impl(rc, rhs, 1))
            return 1;
        /* rhs is untouched on failure; retry exact RAS preconditioner before KLU fallback */
        rc->n_lat_fallbacks++;
        return dd_ras_solve_impl(rc, rhs, 0);
    }
    return dd_ras_solve_impl(rc, rhs, 0);
}

static KLUDDRasContext *
dd_ras_build(KLUmatrix *km, int D, int diag)
{
    const int n = (int)km->KLUmatrixN;
    const int nz = (int)km->KLUmatrixNZ;
    const int *Ap = km->KLUmatrixAp;
    const int *Ai = km->KLUmatrixAi;
    double tp0 = dd_now_sec();

    /* 1. Build symmetrized adjacency graph + zero-diagonal branch flags */
    int *deg = (int *)calloc((size_t)n, sizeof(int));
    unsigned char *has_diag = (unsigned char *)calloc((size_t)n, 1);
    for (int j = 0; j < n; j++) {
        for (int p = Ap[j]; p < Ap[j + 1]; p++) {
            int i = Ai[p];
            if (i == j) has_diag[j] = 1;
            else if (i >= 0 && i < n) { deg[j]++; deg[i]++; }
        }
    }
    int *gp = (int *)malloc((size_t)(n + 1) * sizeof(int));
    int *cur = (int *)malloc((size_t)n * sizeof(int));
    gp[0] = 0;
    for (int i = 0; i < n; i++) { gp[i + 1] = gp[i] + deg[i]; cur[i] = gp[i]; }
    int *gj = (int *)malloc((size_t)(gp[n] > 0 ? gp[n] : 1) * sizeof(int));
    for (int j = 0; j < n; j++) {
        for (int p = Ap[j]; p < Ap[j + 1]; p++) {
            int i = Ai[p];
            if (i != j && i >= 0 && i < n) { gj[cur[j]++] = i; gj[cur[i]++] = j; }
        }
    }
    free(cur);
    int *seen = (int *)malloc((size_t)n * sizeof(int));
    memset(seen, -1, (size_t)n * sizeof(int));
    int *gp2 = (int *)malloc((size_t)(n + 1) * sizeof(int));
    int wpos = 0; gp2[0] = 0;
    for (int i = 0; i < n; i++) {
        for (int p = gp[i]; p < gp[i + 1]; p++) {
            int nb = gj[p];
            if (seen[nb] != i) { seen[nb] = i; gj[wpos++] = nb; }
        }
        gp2[i + 1] = wpos;
        deg[i] = gp2[i + 1] - gp2[i];
    }
    free(gp); gp = gp2;

    /* 2. Get initial non-overlapping BBD partition to derive balanced owned sets + hubs */
    int *own_of = (int *)malloc((size_t)n * sizeof(int));
    int m_tmp = 0;
    if (!dd_partition_mna_bbd(n, Ap, Ai, D, own_of, &m_tmp, 0)) {
        free(deg); free(has_diag); free(gp); free(gj); free(seen); free(own_of);
        return NULL;
    }

    int hub_deg = n / 150;
    if (hub_deg < 64) hub_deg = 64;
    unsigned char *is_hub = (unsigned char *)calloc((size_t)n, 1);
    unsigned char *is_primal = (unsigned char *)calloc((size_t)n, 1);
    int n_primal = 0;
    for (int i = 0; i < n; i++) {
        if (deg[i] >= hub_deg) { is_hub[i] = 1; is_primal[i] = 1; n_primal++; }
    }

    /* Assign separator nodes (-1) to the domain of their majority neighbor (or round-robin)
     * so EVERY equation 0..n-1 has a unique owner own_of[i] in 0..D-1! */
    int rr = 0;
    for (int i = 0; i < n; i++) {
        if (own_of[i] >= 0) continue;
        int best_d = -1;
        for (int p = gp[i]; p < gp[i + 1]; p++) {
            int dn = own_of[gj[p]];
            if (dn >= 0) { best_d = dn; break; }
        }
        if (best_d < 0) { best_d = rr; rr = (rr + 1) % D; }
        own_of[i] = best_d;
    }

    /* Mark any zero-diagonal branch equations straddling domain boundaries as primal */
    for (int i = 0; i < n; i++) {
        if (has_diag[i]) continue;
        int di = own_of[i], straddle = 0;
        for (int p = gp[i]; p < gp[i + 1]; p++) {
            if (own_of[gj[p]] != di) { straddle = 1; break; }
        }
        if (straddle && n_primal < 2048) {
            if (!is_primal[i]) { is_primal[i] = 1; n_primal++; }
            for (int p = gp[i]; p < gp[i + 1] && n_primal < 2048; p++) {
                int nb = gj[p];
                if (!is_primal[nb]) { is_primal[nb] = 1; n_primal++; }
            }
        }
    }

    KLUDDRasContext *rc = (KLUDDRasContext *)calloc(1, sizeof(KLUDDRasContext));
    rc->km = km; rc->n = n; rc->nz = nz; rc->D = D; rc->diag = diag;
    rc->n_pad = (n + 7) & ~7;
    rc->n_primal = n_primal;
    rc->n0 = n_primal + D;
    rc->coarse_id = (int *)malloc((size_t)n * sizeof(int));
    int p_idx = 0;
    for (int i = 0; i < n; i++) {
        if (is_primal[i]) rc->coarse_id[i] = p_idx++;
        else              rc->coarse_id[i] = n_primal + own_of[i];
    }

    /* 3. Build Global CSR for parallel SpMV */
    rc->Arp = (int *)calloc((size_t)(n + 1), sizeof(int));
    for (int p = 0; p < nz; p++) rc->Arp[Ai[p] + 1]++;
    for (int i = 0; i < n; i++) rc->Arp[i + 1] += rc->Arp[i];
    rc->Acj = (int *)malloc((size_t)(nz > 0 ? nz : 1) * sizeof(int));
    rc->map_Acsr = (int *)malloc((size_t)(nz > 0 ? nz : 1) * sizeof(int));
    int *rcur = (int *)malloc((size_t)n * sizeof(int));
    memcpy(rcur, rc->Arp, (size_t)n * sizeof(int));
    for (int j = 0; j < n; j++) {
        for (int p = Ap[j]; p < Ap[j + 1]; p++) {
            int r = Ai[p];
            int pos = rcur[r]++;
            rc->Acj[pos] = j;
            rc->map_Acsr[pos] = p;
        }
    }
    free(rcur);

    /* 4. Build 2-Level Coarse CSC A_0 = P_0^T A P_0 */
    {
        int n0 = rc->n0;
        int *cdeg = (int *)calloc((size_t)n0, sizeof(int));
        for (int j = 0; j < n; j++) {
            int cj = rc->coarse_id[j];
            for (int p = Ap[j]; p < Ap[j + 1]; p++) cdeg[cj]++;
        }
        int *a0p = (int *)malloc((size_t)(n0 + 1) * sizeof(int));
        int *a0c = (int *)malloc((size_t)n0 * sizeof(int));
        a0p[0] = 0;
        for (int c = 0; c < n0; c++) { a0p[c + 1] = a0p[c] + cdeg[c]; a0c[c] = a0p[c]; }
        int *a0i = (int *)malloc((size_t)(a0p[n0] > 0 ? a0p[n0] : 1) * sizeof(int));
        for (int j = 0; j < n; j++) {
            int cj = rc->coarse_id[j];
            for (int p = Ap[j]; p < Ap[j + 1]; p++) a0i[a0c[cj]++] = rc->coarse_id[Ai[p]];
        }
        free(cdeg); free(a0c);

        rc->A0_Ap = (int *)malloc((size_t)(n0 + 1) * sizeof(int));
        int *cseen = (int *)malloc((size_t)n0 * sizeof(int));
        int *cpos  = (int *)malloc((size_t)n0 * sizeof(int));
        memset(cseen, -1, (size_t)n0 * sizeof(int));
        int wp = 0; rc->A0_Ap[0] = 0;
        for (int c = 0; c < n0; c++) {
            for (int p = a0p[c]; p < a0p[c + 1]; p++) {
                int r = a0i[p];
                if (cseen[r] != c) { cseen[r] = c; a0i[wp++] = r; }
            }
            rc->A0_Ap[c + 1] = wp;
        }
        rc->A0_nz = wp;
        rc->A0_Ai = (int *)realloc(a0i, (size_t)(wp > 0 ? wp : 1) * sizeof(int));
        rc->A0_Ax = (double *)calloc((size_t)(wp > 0 ? wp : 1), sizeof(double));
        rc->map_A0_src = (int *)malloc((size_t)(nz > 0 ? nz : 1) * sizeof(int));
        rc->c_rhs = (double *)dd_alloc64((size_t)n0 * sizeof(double));
        free(a0p);

        /* Precompute O(1) scatter index map_A0_src[p] for every global nonzero */
        /* Group columns j by coarse_id[j] */
        int *g_col_p = (int *)calloc((size_t)(n0 + 1), sizeof(int));
        for (int j = 0; j < n; j++) g_col_p[rc->coarse_id[j] + 1]++;
        for (int c = 0; c < n0; c++) g_col_p[c + 1] += g_col_p[c];
        int *g_col_list = (int *)malloc((size_t)n * sizeof(int));
        int *g_cur = (int *)malloc((size_t)n0 * sizeof(int));
        memcpy(g_cur, g_col_p, (size_t)n0 * sizeof(int));
        for (int j = 0; j < n; j++) g_col_list[g_cur[rc->coarse_id[j]]++] = j;
        free(g_cur);

        for (int c = 0; c < n0; c++) {
            for (int p = rc->A0_Ap[c]; p < rc->A0_Ap[c + 1]; p++) cpos[rc->A0_Ai[p]] = p;
            for (int k = g_col_p[c]; k < g_col_p[c + 1]; k++) {
                int j = g_col_list[k];
                for (int p = Ap[j]; p < Ap[j + 1]; p++)
                    rc->map_A0_src[p] = cpos[rc->coarse_id[Ai[p]]];
            }
        }
        free(g_col_p); free(g_col_list); free(cseen); free(cpos);

        klu_defaults(&rc->c_common);
        rc->c_common.ordering = 0;
        int prev_st = g_klu_dd_sub_threads;
        g_klu_dd_sub_threads = 1;
        rc->c_Sym = klu_analyze(n0, rc->A0_Ap, rc->A0_Ai, &rc->c_common);
        g_klu_dd_sub_threads = prev_st;
        if (!rc->c_Sym || rc->c_common.status != KLU_OK) {
            dd_ras_free(rc);
            free(deg); free(has_diag); free(gp); free(gj); free(seen); free(own_of); free(is_hub); free(is_primal);
            return NULL;
        }
    }

    /* 5. Build D Overlapping Subdomains (\tilde{\Omega}_d = \Omega_d + 1-hop non-hub overlap + branch closure) */
    rc->subs = (KLUDDRasSub *)calloc((size_t)D, sizeof(KLUDDRasSub));
    int *own_cnt = (int *)calloc((size_t)D, sizeof(int));
    for (int i = 0; i < n; i++) own_cnt[own_of[i]]++;
    int *own_ptr = (int *)malloc((size_t)(D + 1) * sizeof(int));
    own_ptr[0] = 0;
    for (int d = 0; d < D; d++) own_ptr[d + 1] = own_ptr[d] + own_cnt[d];
    int *own_list = (int *)malloc((size_t)n * sizeof(int));
    int *ocur = (int *)malloc((size_t)D * sizeof(int));
    memcpy(ocur, own_ptr, (size_t)D * sizeof(int));
    for (int i = 0; i < n; i++) own_list[ocur[own_of[i]]++] = i;
    free(ocur); free(own_cnt);

    int sym_ok = 1;
    long long tot_halo = 0;
    #pragma omp parallel for schedule(static) num_threads(D) reduction(+:tot_halo)
    for (int d = 0; d < D; d++) {
        KLUDDRasSub *s = &rc->subs[d];
        int prev_st = g_klu_dd_sub_threads;
        g_klu_dd_sub_threads = 1;

        int *lmap = (int *)malloc((size_t)n * sizeof(int));
        memset(lmap, -1, (size_t)n * sizeof(int));

        int cap = (own_ptr[d + 1] - own_ptr[d]) * 2 + 64;
        int *ext = (int *)malloc((size_t)cap * sizeof(int));
        int n_ext = 0;
        int n_own = own_ptr[d + 1] - own_ptr[d];

        /* Owned nodes come first: local indices 0..n_own-1 */
        for (int k = own_ptr[d]; k < own_ptr[d + 1]; k++) {
            int u = own_list[k];
            lmap[u] = n_ext;
            ext[n_ext++] = u;
        }
        /* 1-hop overlap expansion across non-hub neighbors (exclude high-deg hubs to prevent flooding) */
        for (int idx = 0; idx < n_own; idx++) {
            int u = ext[idx];
            if (is_hub[u]) continue;
            for (int p = gp[u]; p < gp[u + 1]; p++) {
                int v = gj[p];
                if (is_hub[v]) continue;
                if (lmap[v] < 0) {
                    if (n_ext == cap) { cap *= 2; ext = (int *)realloc(ext, (size_t)cap * sizeof(int)); }
                    lmap[v] = n_ext;
                    ext[n_ext++] = v;
                }
            }
        }
        /* Zero-diagonal MNA branch closure: if any branch eqn is in \tilde{\Omega}_d, pull all its terminals */
        int cur_ext = n_ext;
        for (int idx = 0; idx < cur_ext; idx++) {
            int u = ext[idx];
            if (has_diag[u]) continue;
            for (int p = gp[u]; p < gp[u + 1]; p++) {
                int v = gj[p];
                if (lmap[v] < 0) {
                    if (n_ext == cap) { cap *= 2; ext = (int *)realloc(ext, (size_t)cap * sizeof(int)); }
                    lmap[v] = n_ext;
                    ext[n_ext++] = v;
                }
            }
        }

        s->n_own = n_own;
        s->n_ext = n_ext;
        tot_halo += (long long)(n_ext - n_own);
        s->ext_nodes = (int *)realloc(ext, (size_t)(n_ext > 0 ? n_ext : 1) * sizeof(int));
        s->own_loc   = (int *)malloc((size_t)(n_own > 0 ? n_own : 1) * sizeof(int));
        s->own_orig  = (int *)malloc((size_t)(n_own > 0 ? n_own : 1) * sizeof(int));
        for (int k = 0; k < n_own; k++) {
            s->own_loc[k] = k;
            s->own_orig[k] = s->ext_nodes[k];
        }

        /* Extract local overlapping CSC A_{\tilde{\Omega}_d} */
        s->Ap = (int *)malloc((size_t)(n_ext + 1) * sizeof(int));
        int nz_loc = 0;
        s->Ap[0] = 0;
        for (int lj = 0; lj < n_ext; lj++) {
            int j = s->ext_nodes[lj];
            for (int p = Ap[j]; p < Ap[j + 1]; p++) {
                if (lmap[Ai[p]] >= 0) nz_loc++;
            }
            s->Ap[lj + 1] = nz_loc;
        }
        s->nz_A = nz_loc;
        s->Ai    = (int *)malloc((size_t)(nz_loc > 0 ? nz_loc : 1) * sizeof(int));
        s->map_A = (int *)malloc((size_t)(nz_loc > 0 ? nz_loc : 1) * sizeof(int));
        s->Ax    = (double *)dd_alloc64((size_t)(nz_loc > 0 ? nz_loc : 1) * sizeof(double));
        s->r_loc = (double *)dd_alloc64((size_t)(n_ext > 0 ? n_ext : 1) * sizeof(double));
        memset(s->Ax, 0, (size_t)(nz_loc > 0 ? nz_loc : 1) * sizeof(double));
        memset(s->r_loc, 0, (size_t)(n_ext > 0 ? n_ext : 1) * sizeof(double));

        int pos = 0;
        for (int lj = 0; lj < n_ext; lj++) {
            int j = s->ext_nodes[lj];
            for (int p = Ap[j]; p < Ap[j + 1]; p++) {
                int li = lmap[Ai[p]];
                if (li >= 0) {
                    s->Ai[pos] = li;
                    s->map_A[pos] = p;
                    pos++;
                }
            }
        }
        free(lmap);

        klu_defaults(&s->common);
        s->common.ordering = 0;
        if (n_ext > 0) {
            s->Sym = klu_analyze(n_ext, s->Ap, s->Ai, &s->common);
            if (!s->Sym || s->common.status != KLU_OK)
                __atomic_store_n(&sym_ok, 0, __ATOMIC_RELAXED);
        }
        g_klu_dd_sub_threads = prev_st;
    }

    free(own_ptr); free(own_list);
    free(deg); free(has_diag); free(gp); free(gj); free(seen);
    free(own_of); free(is_hub); free(is_primal);

    rc->total_halo = tot_halo;
    rc->t_part_s = dd_now_sec() - tp0;
    if (!sym_ok) { dd_ras_free(rc); return NULL; }

    rc->gm_V   = (double *)dd_alloc64((size_t)(KLU_DD_GMRES_M + 1) * (size_t)rc->n_pad * sizeof(double));
    rc->gm_w   = (double *)dd_alloc64((size_t)rc->n_pad * sizeof(double));
    rc->gm_x   = (double *)dd_alloc64((size_t)rc->n_pad * sizeof(double));
    rc->gm_tmp = (double *)dd_alloc64((size_t)rc->n_pad * sizeof(double));
    rc->gm_r1  = (double *)dd_alloc64((size_t)rc->n_pad * sizeof(double));

    if (diag)
        fprintf(stderr,
                "[KLU_DD] built ras-2L D=%d n=%d coarse_n0=%d (primal=%d + %d doms) total_halo=%lld (%.2f%%) part+sym=%.3fs\n",
                D, n, rc->n0, rc->n_primal, D, tot_halo, 100.0 * (double)tot_halo / (double)n, rc->t_part_s);
    return rc;
}

#endif /* NGSPICE_KLU_DD_METHODS_H */
