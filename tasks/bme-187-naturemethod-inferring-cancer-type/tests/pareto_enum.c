#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#define MAX_N 32
#define MAX_K 8
#define MAX_PF 64
#define MAX_WIT 32

typedef struct {
    int N;
    int K;
    int parent[MAX_N];
    int wit_mask[MAX_N];       // bitmask of sites with witnesses attached to clone u (or counts!)
    int wit_count[MAX_N][MAX_K]; // number of witnesses of site k attached to clone u (0 or 1, up to multi)
    int wit_total[MAX_N];      // total witnesses attached to clone u
    int order[MAX_N];          // DFS preorder of clones
    int parent_ord[MAX_N];     // parent clone index (original index) of order[step]
    int fitch[MAX_N][MAX_K];
    int best_child[MAX_N][MAX_K];
    int nonprimary_mask;

    // Incumbent Pareto front
    int pf_cnt;
    int pf_m[MAX_PF];
    int pf_c[MAX_PF];
    int pf_s[MAX_PF];

    // Solutions buffer
    int max_sol;
    int sol_cnt;
    int overflow;
    uint8_t *sol_z;   // sol_cnt * N
    int *sol_m;
    int *sol_c;
    int *sol_s;

    // DFS state
    int z[MAX_N];
    int edge_route[MAX_N];     // route code of (parent[u], u), or -1 if not migration
    int edge_recurred[MAX_N];  // 1 if (parent[u], u) already counted in rec_cur
    int m_upper;
    uint64_t node_visits;
    uint64_t max_visits;
} EnumCtx;

static inline int popcnt64(uint64_t x) {
    return __builtin_popcountll(x);
}
static inline int popcnt32(uint32_t x) {
    return __builtin_popcount(x);
}

static int is_dominated(const EnumCtx *ctx, int m, int c, int s) {
    for (int i = 0; i < ctx->pf_cnt; i++) {
        int pm = ctx->pf_m[i], pc = ctx->pf_c[i], ps = ctx->pf_s[i];
        if (pm <= m && pc <= c && ps <= s && (pm < m || pc < c || ps < s)) {
            return 1;
        }
    }
    return 0;
}

static void add_to_pf(EnumCtx *ctx, int m, int c, int s) {
    if (is_dominated(ctx, m, c, s)) return;
    // Check if already in pf
    for (int i = 0; i < ctx->pf_cnt; i++) {
        if (ctx->pf_m[i] == m && ctx->pf_c[i] == c && ctx->pf_s[i] == s) return;
    }
    // Remove dominated entries from pf
    int w = 0;
    for (int i = 0; i < ctx->pf_cnt; i++) {
        int pm = ctx->pf_m[i], pc = ctx->pf_c[i], ps = ctx->pf_s[i];
        if (!(m <= pm && c <= pc && s <= ps && (m < pm || c < pc || s < ps))) {
            ctx->pf_m[w] = pm;
            ctx->pf_c[w] = pc;
            ctx->pf_s[w] = ps;
            w++;
        }
    }
    ctx->pf_cnt = w;
    if (ctx->pf_cnt < MAX_PF) {
        ctx->pf_m[ctx->pf_cnt] = m;
        ctx->pf_c[ctx->pf_cnt] = c;
        ctx->pf_s[ctx->pf_cnt] = s;
        ctx->pf_cnt++;
    }
}

static void record_solution(EnumCtx *ctx, int m, int c, int s) {
    if (is_dominated(ctx, m, c, s)) return;
    int old_pf_cnt = ctx->pf_cnt;
    int existed = 0;
    for (int i = 0; i < ctx->pf_cnt; i++) {
        if (ctx->pf_m[i] == m && ctx->pf_c[i] == c && ctx->pf_s[i] == s) {
            existed = 1;
            break;
        }
    }
    if (!existed) {
        add_to_pf(ctx, m, c, s);
        // Filter existing solutions that became dominated
        int w = 0;
        for (int i = 0; i < ctx->sol_cnt; i++) {
            if (!is_dominated(ctx, ctx->sol_m[i], ctx->sol_c[i], ctx->sol_s[i])) {
                if (w != i) {
                    memcpy(ctx->sol_z + (size_t)w * ctx->N, ctx->sol_z + (size_t)i * ctx->N, ctx->N);
                    ctx->sol_m[w] = ctx->sol_m[i];
                    ctx->sol_c[w] = ctx->sol_c[i];
                    ctx->sol_s[w] = ctx->sol_s[i];
                }
                w++;
            }
        }
        ctx->sol_cnt = w;
        if (ctx->sol_cnt < ctx->max_sol) {
            // Note: we might have had overflow earlier on dominated solutions!
            // Actually if we track overflow strictly: only set overflow if a non-dominated solution couldn't fit.
        }
    }
    (void)old_pf_cnt;
    if (ctx->sol_cnt < ctx->max_sol) {
        uint8_t *dst = ctx->sol_z + (size_t)ctx->sol_cnt * ctx->N;
        for (int i = 0; i < ctx->N; i++) dst[i] = (uint8_t)ctx->z[i];
        ctx->sol_m[ctx->sol_cnt] = m;
        ctx->sol_c[ctx->sol_cnt] = c;
        ctx->sol_s[ctx->sol_cnt] = s;
        ctx->sol_cnt++;
    } else {
        ctx->overflow = 1;
    }
}

static void dfs(EnumCtx *ctx, int step, int m_lb, uint64_t route_mask,
                int rec_cur, uint32_t seeder_mask, uint32_t dest_mask) {
    if (ctx->overflow) return;
    ctx->node_visits++;
    if (ctx->max_visits && ctx->node_visits > ctx->max_visits) {
        ctx->overflow = 2;
        return;
    }
    if (step == ctx->N) {
        int s = popcnt32(seeder_mask);
        int c = popcnt64(route_mask) + rec_cur;
        record_solution(ctx, m_lb, c, s);
        return;
    }

    int u = ctx->order[step];
    int p = ctx->parent[u];
    int kp = ctx->z[p];
    int K = ctx->K;
    int base_child = ctx->best_child[u][kp];

    // Order candidate sites k by delta_m ascending
    int cand_k[MAX_K];
    int cand_dm[MAX_K];
    int n_cand = 0;
    for (int k = 0; k < K; k++) {
        int dm = ((k != kp) ? 1 : 0) + ctx->fitch[u][k] - base_child;
        if (m_lb + dm > ctx->m_upper) continue;
        // insertion sort
        int pos = n_cand;
        while (pos > 0 && cand_dm[pos - 1] > dm) {
            cand_dm[pos] = cand_dm[pos - 1];
            cand_k[pos] = cand_k[pos - 1];
            pos--;
        }
        cand_dm[pos] = dm;
        cand_k[pos] = k;
        n_cand++;
    }

    int changed_anc[MAX_N];

    for (int ci = 0; ci < n_cand; ci++) {
        int k = cand_k[ci];
        int next_m_lb = m_lb + cand_dm[ci];
        if (next_m_lb > ctx->m_upper) break;

        uint64_t next_rm = route_mask;
        uint32_t next_sm = seeder_mask;
        uint32_t next_dm = dest_mask;
        int next_rec = rec_cur;
        int n_changed = 0;

        ctx->z[u] = k;
        int in_route = -1;
        if (k != kp) {
            in_route = kp * K + k;
            next_rm |= (1ULL << in_route);
            next_sm |= (1U << kp);
            next_dm |= (1U << k);
            // Check ancestors of p (strict ancestors of u whose child is ancestor of u; note child of (anc_p, anc_v) is anc_v, and u is strict descendant of anc_v iff anc_v is p or ancestor of p)
            int cur = p;
            while (cur > 0) {
                if (ctx->edge_route[cur] == in_route && !ctx->edge_recurred[cur]) {
                    ctx->edge_recurred[cur] = 1;
                    changed_anc[n_changed++] = cur;
                    next_rec++;
                }
                cur = ctx->parent[cur];
            }
        }
        ctx->edge_route[u] = in_route;
        ctx->edge_recurred[u] = 0;

        // Process witness edges attached to u
        if (ctx->wit_total[u] > 0) {
            int wm = ctx->wit_mask[u];
            for (int kw = 0; kw < K; kw++) {
                if ((wm & (1 << kw)) && kw != k) {
                    int wr = k * K + kw;
                    next_rm |= (1ULL << wr);
                    next_sm |= (1U << k);
                    next_dm |= (1U << kw);
                    // Witness w is strict descendant of u and all ancestors of u
                    int cur = u;
                    while (cur > 0) {
                        if (ctx->edge_route[cur] == wr && !ctx->edge_recurred[cur]) {
                            ctx->edge_recurred[cur] = 1;
                            changed_anc[n_changed++] = cur;
                            next_rec++;
                        }
                        cur = ctx->parent[cur];
                    }
                }
            }
        }

        int s_lb = popcnt32(next_sm);
        if (s_lb < 1) s_lb = 1;
        int missing_dest = popcnt32(ctx->nonprimary_mask & (~next_dm));
        int c_lb = popcnt64(next_rm) + next_rec + missing_dest;

        if (!is_dominated(ctx, next_m_lb, c_lb, s_lb)) {
            dfs(ctx, step + 1, next_m_lb, next_rm, next_rec, next_sm, next_dm);
        }

        // Undo changed ancestor recurrence flags
        for (int j = 0; j < n_changed; j++) {
            ctx->edge_recurred[changed_anc[j]] = 0;
        }
        ctx->edge_route[u] = -1;
        if (ctx->overflow) return;
    }
}

static void build_dfs_order(int N, const int *parent, int *order) {
    int head[MAX_N], next_sib[MAX_N];
    for (int i = 0; i < N; i++) head[i] = -1;
    // Build adjacency in reverse so children are visited in ascending index order
    for (int i = N - 1; i >= 1; i--) {
        int p = parent[i];
        next_sib[i] = head[p];
        head[p] = i;
    }
    int stack[MAX_N], sp = 0, idx = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        int u = stack[--sp];
        order[idx++] = u;
        // push children in reverse so smallest index popped first
        int ch[MAX_N], nc = 0;
        for (int c = head[u]; c != -1; c = next_sib[c]) ch[nc++] = c;
        for (int j = nc - 1; j >= 0; j--) stack[sp++] = ch[j];
    }
}

// Returns number of Pareto-optimal histories, or -1 if overflow (> max_sol), or -2 if max_visits exceeded.
int enumerate_pareto_histories(
    int N, int K,
    const int *parent,
    const int *wit_counts_flat, // N * K
    int max_sol,
    uint64_t max_visits,
    uint8_t *out_z,   // max_sol * N
    int *out_m,       // max_sol
    int *out_c,       // max_sol
    int *out_s        // max_sol
) {
    EnumCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.N = N;
    ctx.K = K;
    ctx.max_sol = max_sol;
    ctx.max_visits = max_visits;
    ctx.sol_z = out_z;
    ctx.sol_m = out_m;
    ctx.sol_c = out_c;
    ctx.sol_s = out_s;
    ctx.nonprimary_mask = ((1U << K) - 1U) & (~1U);

    for (int i = 0; i < N; i++) {
        ctx.parent[i] = parent[i];
        ctx.wit_mask[i] = 0;
        ctx.wit_total[i] = 0;
        for (int k = 0; k < K; k++) {
            int cnt = wit_counts_flat[i * K + k];
            ctx.wit_count[i][k] = cnt;
            ctx.wit_total[i] += cnt;
            if (cnt > 0) ctx.wit_mask[i] |= (1 << k);
        }
        ctx.edge_route[i] = -1;
        ctx.edge_recurred[i] = 0;
    }

    // Bottom-up Fitch DP (since parent[i] < i, reverse i = N-1..0 is bottom-up)
    for (int i = N - 1; i >= 0; i--) {
        for (int k = 0; k < K; k++) {
            int cost = ctx.wit_total[i] - ctx.wit_count[i][k];
            ctx.fitch[i][k] = cost;
        }
    }
    for (int i = N - 1; i >= 1; i--) {
        int p = ctx.parent[i];
        for (int kp = 0; kp < K; kp++) {
            int best = 1000000000;
            for (int k = 0; k < K; k++) {
                int val = ((k != kp) ? 1 : 0) + ctx.fitch[i][k];
                if (val < best) best = val;
            }
            ctx.best_child[i][kp] = best;
            ctx.fitch[p][kp] += best;
        }
    }

    // Exact s=1 DP: only site 0 can seed! If z[u] = k > 0, all descendants and witnesses must be k.
    // Let pure_site[u] = bitmask of witness sites in subtree u.
    int sub_wit_mask[MAX_N];
    int s1_cost[MAX_N]; // min migrations in subtree u when z[u] = 0 and s=1
    for (int i = 0; i < N; i++) sub_wit_mask[i] = ctx.wit_mask[i];
    for (int i = N - 1; i >= 1; i--) sub_wit_mask[ctx.parent[i]] |= sub_wit_mask[i];
    for (int i = N - 1; i >= 0; i--) {
        int c0 = ctx.wit_total[i] - ctx.wit_count[i][0];
        s1_cost[i] = c0;
    }
    for (int i = N - 1; i >= 1; i--) {
        int p = ctx.parent[i];
        // Either z[i] = 0 (cost s1_cost[i]) or z[i] = k > 0 if sub_wit_mask[i] is subset of {k} (cost 1!)
        int best = s1_cost[i];
        int sm = sub_wit_mask[i];
        // If sm is empty or a single non-zero site, setting entire subtree i to that site costs 1 migration (0->k)!
        if (sm != 0 && (sm & 1) == 0 && (sm & (sm - 1)) == 0) {
            if (1 < best) best = 1;
        }
        s1_cost[p] += best;
    }
    int m_s1 = s1_cost[0];
    ctx.m_upper = m_s1;
    // Seed incumbent PF with (m_s1, K-1, 1)
    add_to_pf(&ctx, m_s1, K - 1, 1);

    // Also find one exact Fitch min-m solution to seed incumbent PF!
    int fz[MAX_N];
    fz[0] = 0;
    for (int i = 1; i < N; i++) {
        int kp = fz[ctx.parent[i]];
        int best = 1000000000, best_k = kp;
        for (int k = 0; k < K; k++) {
            int val = ((k != kp) ? 1 : 0) + ctx.fitch[i][k];
            if (val < best) { best = val; best_k = k; }
        }
        fz[i] = best_k;
    }
    // Evaluate fz's exact (m, c, s)
    {
        uint64_t sub_rm[MAX_N];
        memset(sub_rm, 0, sizeof(sub_rm));
        uint64_t all_rm = 0;
        uint32_t all_sm = 0;
        int fm = 0, frec = 0;
        // Witnesses first
        for (int u = 0; u < N; u++) {
            for (int kw = 0; kw < K; kw++) {
                int cnt = ctx.wit_count[u][kw];
                if (cnt > 0 && kw != fz[u]) {
                    fm += cnt;
                    int r = fz[u] * K + kw;
                    sub_rm[u] |= (1ULL << r);
                    all_rm |= (1ULL << r);
                    all_sm |= (1U << fz[u]);
                }
            }
        }
        for (int u = N - 1; u >= 1; u--) {
            int p = ctx.parent[u];
            if (fz[p] != fz[u]) {
                fm += 1;
                int r = fz[p] * K + fz[u];
                uint64_t bit = 1ULL << r;
                if (sub_rm[u] & bit) frec++;
                sub_rm[p] |= sub_rm[u] | bit;
                all_rm |= bit;
                all_sm |= (1U << fz[p]);
            } else {
                sub_rm[p] |= sub_rm[u];
            }
        }
        add_to_pf(&ctx, fm, popcnt64(all_rm) + frec, popcnt32(all_sm));
    }

    build_dfs_order(N, parent, ctx.order);

    // Initialize root z[0] = 0 and its witness edges
    ctx.z[0] = 0;
    uint64_t rm0 = 0;
    uint32_t sm0 = 0, dm0 = 0;
    for (int kw = 1; kw < K; kw++) {
        if (ctx.wit_mask[0] & (1 << kw)) {
            int wr = 0 * K + kw;
            rm0 |= (1ULL << wr);
            sm0 |= 1U;
            dm0 |= (1U << kw);
        }
    }

    dfs(&ctx, 1, ctx.fitch[0][0], rm0, 0, sm0, dm0);

    if (ctx.overflow == 1) return -1;
    if (ctx.overflow == 2) return -2;

    // Final filter against final pf (just in case)
    int w = 0;
    for (int i = 0; i < ctx.sol_cnt; i++) {
        if (!is_dominated(&ctx, ctx.sol_m[i], ctx.sol_c[i], ctx.sol_s[i])) {
            if (w != i) {
                memcpy(ctx.sol_z + (size_t)w * N, ctx.sol_z + (size_t)i * N, N);
                ctx.sol_m[w] = ctx.sol_m[i];
                ctx.sol_c[w] = ctx.sol_c[i];
                ctx.sol_s[w] = ctx.sol_s[i];
            }
            w++;
        }
    }
    return w;
}
