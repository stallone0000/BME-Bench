// Strong Competent Baseline #3: Exact Bayesian marginals followed by hard MAP decision (argmax).
#include "path.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <vector>

namespace {

struct Factor {
    vector<int> vars;      // sorted variable IDs
    vector<int> dims;      // domain sizes matching vars
    vector<double> logp;   // flattened row-major log-potentials
};

static inline double logsumexp_vec(const vector<double>& v) {
    double m = -numeric_limits<double>::infinity();
    for (double x : v) if (x > m) m = x;
    if (!isfinite(m)) return m;
    double s = 0.0;
    for (double x : v) s += exp(x - m);
    return m + log(s);
}

// Multiply src into dst (dst.vars must be a superset of src.vars, both sorted)
static void multiply_into(Factor& dst, const Factor& src) {
    int nd = (int)dst.vars.size();
    int ns = (int)src.vars.size();
    vector<int> pos(ns);
    int j = 0;
    for (int i = 0; i < ns; ++i) {
        while (dst.vars[j] != src.vars[i]) ++j;
        pos[i] = j;
    }
    vector<int> dst_stride(nd, 1);
    for (int i = nd - 2; i >= 0; --i) dst_stride[i] = dst_stride[i + 1] * dst.dims[i + 1];
    vector<int> src_stride(ns, 1);
    for (int i = ns - 2; i >= 0; --i) src_stride[i] = src_stride[i + 1] * src.dims[i + 1];

    size_t total = dst.logp.size();
    vector<int> idx(nd, 0);
    for (size_t flat = 0; flat < total; ++flat) {
        size_t sflat = 0;
        for (int i = 0; i < ns; ++i) sflat += (size_t)idx[pos[i]] * (size_t)src_stride[i];
        dst.logp[flat] += src.logp[sflat];
        for (int d = nd - 1; d >= 0; --d) {
            if (++idx[d] < dst.dims[d]) break;
            idx[d] = 0;
        }
    }
}

// Marginalize src onto target_vars (subset of src.vars, both sorted)
static Factor marginalize_to(const Factor& src, const vector<int>& target_vars, const vector<int>& var_dim) {
    Factor out;
    out.vars = target_vars;
    int nt = (int)target_vars.size();
    out.dims.resize(nt);
    size_t out_sz = 1;
    for (int i = 0; i < nt; ++i) {
        out.dims[i] = var_dim[target_vars[i]];
        out_sz *= (size_t)out.dims[i];
    }
    int ns = (int)src.vars.size();
    vector<int> map_to_out(ns, -1);
    int ti = 0;
    for (int i = 0; i < ns; ++i) {
        if (ti < nt && src.vars[i] == target_vars[ti]) {
            map_to_out[i] = ti++;
        }
    }
    vector<size_t> out_stride(nt, 1);
    for (int i = nt - 2; i >= 0; --i) out_stride[i] = out_stride[i + 1] * (size_t)out.dims[i + 1];

    vector<double> maxv(out_sz, -numeric_limits<double>::infinity());
    vector<int> idx(ns, 0);
    size_t src_sz = src.logp.size();
    for (size_t flat = 0; flat < src_sz; ++flat) {
        size_t oflat = 0;
        for (int i = 0; i < ns; ++i) {
            if (map_to_out[i] >= 0) oflat += (size_t)idx[i] * out_stride[map_to_out[i]];
        }
        double v = src.logp[flat];
        if (v > maxv[oflat]) maxv[oflat] = v;
        for (int d = ns - 1; d >= 0; --d) {
            if (++idx[d] < src.dims[d]) break;
            idx[d] = 0;
        }
    }
    vector<double> sumv(out_sz, 0.0);
    fill(idx.begin(), idx.end(), 0);
    for (size_t flat = 0; flat < src_sz; ++flat) {
        size_t oflat = 0;
        for (int i = 0; i < ns; ++i) {
            if (map_to_out[i] >= 0) oflat += (size_t)idx[i] * out_stride[map_to_out[i]];
        }
        double m = maxv[oflat];
        if (isfinite(m)) sumv[oflat] += exp(src.logp[flat] - m);
        for (int d = ns - 1; d >= 0; --d) {
            if (++idx[d] < src.dims[d]) break;
            idx[d] = 0;
        }
    }
    out.logp.resize(out_sz);
    for (size_t o = 0; o < out_sz; ++o) {
        out.logp[o] = isfinite(maxv[o]) ? (maxv[o] + log(sumv[o])) : maxv[o];
    }
    return out;
}

static bool is_subset(const vector<int>& a, const vector<int>& b) {
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) { ++i; ++j; }
        else if (a[i] > b[j]) { ++j; }
        else return false;
    }
    return i == a.size();
}

static vector<int> vec_intersect(const vector<int>& a, const vector<int>& b) {
    vector<int> out;
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) { out.push_back(a[i]); ++i; ++j; }
        else if (a[i] < b[j]) ++i;
        else ++j;
    }
    return out;
}

static void solve_component_jt(
    const vector<int>& comp_vars,
    const vector<int>& var_dim,
    const vector<Factor>& comp_factors,
    vector<vector<double>>& marginals
) {
    int n = (int)comp_vars.size();
    unordered_map<int, int> g2l;
    for (int i = 0; i < n; ++i) g2l[comp_vars[i]] = i;

    // Build primal adjacency graph
    vector<vector<bool>> adj(n, vector<bool>(n, false));
    for (const auto& f : comp_factors) {
        for (size_t i = 0; i < f.vars.size(); ++i) {
            int u = g2l[f.vars[i]];
            for (size_t j = i + 1; j < f.vars.size(); ++j) {
                int v = g2l[f.vars[j]];
                adj[u][v] = adj[v][u] = true;
            }
        }
    }

    // Min-weight-clique / min-fill elimination to form maximal cliques
    vector<bool> eliminated(n, false);
    vector<vector<int>> raw_cliques;
    for (int step = 0; step < n; ++step) {
        int best = -1;
        double best_cost = numeric_limits<double>::infinity();
        int best_fill = numeric_limits<int>::max();
        for (int u = 0; u < n; ++u) {
            if (eliminated[u]) continue;
            vector<int> nbrs;
            for (int v = 0; v < n; ++v) if (!eliminated[v] && adj[u][v]) nbrs.push_back(v);
            int fill = 0;
            for (size_t i = 0; i < nbrs.size(); ++i)
                for (size_t j = i + 1; j < nbrs.size(); ++j)
                    if (!adj[nbrs[i]][nbrs[j]]) ++fill;
            double log_w = log((double)var_dim[comp_vars[u]]);
            for (int v : nbrs) log_w += log((double)var_dim[comp_vars[v]]);
            if (log_w < best_cost - 1e-12 || (fabs(log_w - best_cost) <= 1e-12 && fill < best_fill)) {
                best_cost = log_w;
                best_fill = fill;
                best = u;
            }
        }
        vector<int> clique_g;
        clique_g.push_back(comp_vars[best]);
        vector<int> nbrs;
        for (int v = 0; v < n; ++v) if (!eliminated[v] && adj[best][v]) {
            nbrs.push_back(v);
            clique_g.push_back(comp_vars[v]);
        }
        sort(clique_g.begin(), clique_g.end());
        raw_cliques.push_back(move(clique_g));
        // Add fill edges
        for (size_t i = 0; i < nbrs.size(); ++i)
            for (size_t j = i + 1; j < nbrs.size(); ++j)
                adj[nbrs[i]][nbrs[j]] = adj[nbrs[j]][nbrs[i]] = true;
        eliminated[best] = true;
    }

    // Remove non-maximal cliques
    vector<vector<int>> cliques;
    for (size_t i = 0; i < raw_cliques.size(); ++i) {
        bool subsumed = false;
        for (size_t j = 0; j < raw_cliques.size(); ++j) {
            if (i == j) continue;
            if (raw_cliques[j].size() > raw_cliques[i].size() && is_subset(raw_cliques[i], raw_cliques[j])) {
                subsumed = true;
                break;
            }
            if (raw_cliques[j].size() == raw_cliques[i].size() && j < i && raw_cliques[i] == raw_cliques[j]) {
                subsumed = true;
                break;
            }
        }
        if (!subsumed) cliques.push_back(raw_cliques[i]);
    }

    int C = (int)cliques.size();
    // Build maximum spanning tree over cliques weighted by separator size
    struct Edge { int u, v, w; };
    vector<Edge> edges;
    for (int i = 0; i < C; ++i) {
        for (int j = i + 1; j < C; ++j) {
            auto sep = vec_intersect(cliques[i], cliques[j]);
            if (!sep.empty()) edges.push_back({i, j, (int)sep.size()});
        }
    }
    sort(edges.begin(), edges.end(), [](const Edge& a, const Edge& b) {
        if (a.w != b.w) return a.w > b.w;
        if (a.u != b.u) return a.u < b.u;
        return a.v < b.v;
    });
    vector<int> dsu(C);
    iota(dsu.begin(), dsu.end(), 0);
    auto find_p = [&](auto&& self, int x) -> int { return dsu[x] == x ? x : dsu[x] = self(self, dsu[x]); };
    vector<vector<int>> tree(C);
    for (auto& e : edges) {
        int ru = find_p(find_p, e.u), rv = find_p(find_p, e.v);
        if (ru != rv) {
            dsu[ru] = rv;
            tree[e.u].push_back(e.v);
            tree[e.v].push_back(e.u);
        }
    }

    // Initialize clique potentials
    vector<Factor> cpot(C);
    for (int i = 0; i < C; ++i) {
        cpot[i].vars = cliques[i];
        size_t sz = 1;
        for (int v : cliques[i]) {
            cpot[i].dims.push_back(var_dim[v]);
            sz *= (size_t)var_dim[v];
        }
        cpot[i].logp.assign(sz, 0.0);
    }

    // Assign each factor to smallest containing clique
    for (const auto& f : comp_factors) {
        int best_c = -1;
        size_t best_sz = numeric_limits<size_t>::max();
        for (int i = 0; i < C; ++i) {
            if (is_subset(f.vars, cliques[i]) && cpot[i].logp.size() < best_sz) {
                best_sz = cpot[i].logp.size();
                best_c = i;
            }
        }
        multiply_into(cpot[best_c], f);
    }

    // Root tree at 0 and perform Shafer-Shenoy two-pass message passing
    vector<int> parent(C, -1), order;
    order.reserve(C);
    order.push_back(0);
    for (size_t qi = 0; qi < order.size(); ++qi) {
        int u = order[qi];
        for (int v : tree[u]) {
            if (v == parent[u]) continue;
            parent[v] = u;
            order.push_back(v);
        }
    }

    // Messages: up_msg[v] is message from v -> parent[v]; down_msg[v] is message from parent[v] -> v
    vector<Factor> up_msg(C), down_msg(C);
    vector<vector<int>> sep_vars(C);
    for (int i = 1; i < C; ++i) {
        sep_vars[i] = vec_intersect(cliques[i], cliques[parent[i]]);
    }

    // Collect pass (leaves to root)
    vector<Factor> belief_up = cpot;
    for (int oi = C - 1; oi >= 1; --oi) {
        int v = order[oi];
        int p = parent[v];
        up_msg[v] = marginalize_to(belief_up[v], sep_vars[v], var_dim);
        // Normalize message for numerical stability
        double m = logsumexp_vec(up_msg[v].logp);
        if (isfinite(m)) for (double& x : up_msg[v].logp) x -= m;
        multiply_into(belief_up[p], up_msg[v]);
    }

    // Distribute pass (root to leaves) using Shafer-Shenoy (prefix/suffix product without division)
    vector<Factor> belief = cpot;
    for (int oi = 0; oi < C; ++oi) {
        int u = order[oi];
        vector<int> kids;
        for (int v : tree[u]) if (v != parent[u]) kids.push_back(v);
        int K = (int)kids.size();

        // Compute full belief at u
        if (parent[u] >= 0) multiply_into(belief[u], down_msg[u]);
        for (int v : kids) multiply_into(belief[u], up_msg[v]);

        // For each child v, form product of cpot[u], down_msg[u] (if any), and up_msg[w] for w != v
        for (int ki = 0; ki < K; ++ki) {
            int v = kids[ki];
            Factor tmp = cpot[u];
            if (parent[u] >= 0) multiply_into(tmp, down_msg[u]);
            for (int kj = 0; kj < K; ++kj) {
                if (kj == ki) continue;
                multiply_into(tmp, up_msg[kids[kj]]);
            }
            down_msg[v] = marginalize_to(tmp, sep_vars[v], var_dim);
            double m = logsumexp_vec(down_msg[v].logp);
            if (isfinite(m)) for (double& x : down_msg[v].logp) x -= m;
        }
    }

    // Extract marginals for each variable from its smallest containing clique
    for (int v : comp_vars) {
        int best_c = -1;
        size_t best_sz = numeric_limits<size_t>::max();
        for (int i = 0; i < C; ++i) {
            if (binary_search(cliques[i].begin(), cliques[i].end(), v) && belief[i].logp.size() < best_sz) {
                best_sz = belief[i].logp.size();
                best_c = i;
            }
        }
        Factor m = marginalize_to(belief[best_c], {v}, var_dim);
        double lse = logsumexp_vec(m.logp);
        vector<double> probs(var_dim[v], 0.0);
        double s = 0.0;
        for (int d = 0; d < var_dim[v]; ++d) {
            probs[d] = isfinite(lse) ? exp(m.logp[d] - lse) : (1.0 / var_dim[v]);
            if (probs[d] < 0.0) probs[d] = 0.0;
            s += probs[d];
        }
        if (s > 0.0) for (double& x : probs) x /= s;
        marginals[v] = move(probs);
    }
}

} // namespace

static Probabilities infer_exact_inner(const Genome& g) {
    int P = (int)g.paths.size();
    int C = (int)g.chromosomes.size();
    int N = (int)g.intervals.size();
    int W = (int)g.windows.size();
    int V = P + C;

    unordered_map<int, int> chr_to_idx;
    for (int c = 0; c < C; ++c) chr_to_idx[g.chromosomes[c].id] = c;

    // Map each interval to its walk position and direction
    vector<int> iv_path(N, -1), iv_walk_pos(N, -1);
    vector<bool> iv_inc(N, true);
    for (int pid = 0; pid < P; ++pid) {
        const path& p = g.paths[pid];
        int m = (int)p.nodes.size() / 2;
        for (int t = 0; t < m; ++t) {
            int u = p.nodes[2 * t];
            int v = p.nodes[2 * t + 1];
            int iv = u / 2;
            iv_path[iv] = pid;
            iv_walk_pos[iv] = t;
            iv_inc[iv] = (u < v);
        }
    }

    // Group sites by path in original input order
    vector<vector<int>> path_sites(P);
    for (int s = 0; s < (int)g.sites.size(); ++s) {
        int iv = g.sites[s].interval;
        path_sites[iv_path[iv]].push_back(s);
    }

    // Variable domains and priors
    vector<int> var_dim(V, 0);
    vector<vector<double>> var_prior(V);
    vector<int> path_class(P, 0); // 0=bridge, 1=linear_acentric, 2=circle
    for (int pid = 0; pid < P; ++pid) {
        const path& p = g.paths[pid];
        if (p.is_circle) {
            path_class[pid] = 2;
            var_dim[pid] = 3;
            var_prior[pid] = {0.25, 0.5, 0.25};
        } else if (p.n_centromere == 1) {
            path_class[pid] = 0;
            int k = (int)path_sites[pid].size();
            var_dim[pid] = 2 * k;
            double sw = 0.0;
            for (int si : path_sites[pid]) sw += g.sites[si].weight;
            var_prior[pid].resize(2 * k);
            for (int i = 0; i < k; ++i) {
                double pr = 0.5 * g.sites[path_sites[pid][i]].weight / sw;
                var_prior[pid][2 * i] = pr;
                var_prior[pid][2 * i + 1] = pr;
            }
        } else {
            path_class[pid] = 1;
            var_dim[pid] = 2;
            var_prior[pid] = {0.5, 0.5};
        }
    }
    for (int c = 0; c < C; ++c) {
        var_dim[P + c] = 2;
        double fl = g.chromosomes[c].flip;
        var_prior[P + c] = {1.0 - fl, fl};
    }

    // Group intervals by chromosome index for fast window lookup
    vector<vector<int>> chr_ivs(C);
    for (int iv = 0; iv < N; ++iv) {
        chr_ivs[chr_to_idx[g.intervals[iv].chr]].push_back(iv);
    }

    // Collect all factors, merging factors with identical scopes
    vector<Factor> all_factors;
    map<vector<int>, int> scope_to_fidx;

    auto get_or_create_factor = [&](const vector<int>& scope) -> Factor& {
        auto it = scope_to_fidx.find(scope);
        if (it != scope_to_fidx.end()) return all_factors[it->second];
        Factor f;
        f.vars = scope;
        size_t sz = 1;
        for (int v : scope) {
            f.dims.push_back(var_dim[v]);
            sz *= (size_t)var_dim[v];
        }
        f.logp.assign(sz, 0.0);
        int idx = (int)all_factors.size();
        all_factors.push_back(move(f));
        scope_to_fidx[scope] = idx;
        return all_factors[idx];
    };

    // Add unary priors
    for (int v = 0; v < V; ++v) {
        Factor& f = get_or_create_factor({v});
        for (int d = 0; d < var_dim[v]; ++d) {
            f.logp[d] += log(var_prior[v][d]);
        }
    }

    // Add window likelihood factors
    for (int w = 0; w < W; ++w) {
        const Window& win = g.windows[w];
        int c = chr_to_idx[win.chr];
        double L = (double)(win.hi - win.lo + 1);

        // Compute per-path u and v coefficient vectors for this window
        map<int, pair<vector<double>, vector<double>>> p_uv;
        for (int iv : chr_ivs[c]) {
            const Interval& itv = g.intervals[iv];
            int ov_lo = max(win.lo, itv.lo);
            int ov_hi = min(win.hi, itv.hi);
            if (ov_lo > ov_hi) continue;
            int pid = iv_path[iv];
            double frac = (double)(ov_hi - ov_lo + 1) / L;

            auto& uv = p_uv[pid];
            if (uv.first.empty()) {
                uv.first.assign(var_dim[pid], 0.0);
                uv.second.assign(var_dim[pid], 0.0);
            }
            auto& target = (itv.hap == 0) ? uv.first : uv.second;
            if (path_class[pid] == 1) {
                target[0] -= frac;
                target[1] += frac;
            } else if (path_class[pid] == 2) {
                target[0] -= frac;
                target[2] += frac;
            } else {
                int t_iv = iv_walk_pos[iv];
                const auto& ps = path_sites[pid];
                for (int i = 0; i < (int)ps.size(); ++i) {
                    const Site& st = g.sites[ps[i]];
                    int t_s = iv_walk_pos[st.interval];
                    double dfrac = 0.0;
                    if (t_iv > t_s) {
                        dfrac = frac;
                    } else if (t_iv == t_s) {
                        int d_lo, d_hi;
                        if (iv_inc[iv]) {
                            d_lo = st.after + 1;
                            d_hi = itv.hi;
                        } else {
                            d_lo = itv.lo;
                            d_hi = st.after;
                        }
                        int d_ov = min(win.hi, d_hi) - max(win.lo, d_lo) + 1;
                        if (d_ov > 0) dfrac = (double)d_ov / L;
                    }
                    if (dfrac > 0.0) {
                        target[2 * i] -= dfrac;
                        target[2 * i + 1] += dfrac;
                    }
                }
            }
        }

        // Filter out paths whose u and v coefficients are identically zero
        vector<int> active_paths;
        bool has_nonzero_diff = false;
        for (const auto& [pid, uv] : p_uv) {
            bool any_nz = false;
            for (int d = 0; d < var_dim[pid]; ++d) {
                if (uv.first[d] != 0.0 || uv.second[d] != 0.0) any_nz = true;
                if (uv.first[d] != uv.second[d]) has_nonzero_diff = true;
            }
            if (any_nz) active_paths.push_back(pid);
        }
        if (active_paths.empty()) continue;

        vector<int> scope = active_paths;
        if (has_nonzero_diff) scope.push_back(P + c);
        // active_paths are already sorted (< P), and P + c >= P, so scope is sorted!
        Factor& f = get_or_create_factor(scope);

        double inv2st2 = 0.5 / (win.st * win.st);
        double inv2sc2 = 0.5 / (win.sc * win.sc);
        int np = (int)active_paths.size();
        vector<const vector<double>*> pu(np), pv(np);
        for (int i = 0; i < np; ++i) {
            const auto& uv = p_uv[active_paths[i]];
            pu[i] = &uv.first;
            pv[i] = &uv.second;
        }

        int ns = (int)scope.size();
        vector<int> idx(ns, 0);
        size_t total = f.logp.size();
        for (size_t flat = 0; flat < total; ++flat) {
            double u = 0.0, v = 0.0;
            for (int i = 0; i < np; ++i) {
                u += (*pu[i])[idx[i]];
                v += (*pv[i])[idx[i]];
            }
            double dt = win.total - (u + v);
            double diff = u - v;
            if (has_nonzero_diff && idx[np] == 1) diff = -diff;
            double dc = win.contrast - diff;
            f.logp[flat] -= (dt * dt * inv2st2 + dc * dc * inv2sc2);

            for (int d = ns - 1; d >= 0; --d) {
                if (++idx[d] < f.dims[d]) break;
                idx[d] = 0;
            }
        }
    }

    // Connected components over variables 0..V-1
    vector<int> dsu(V);
    iota(dsu.begin(), dsu.end(), 0);
    auto find_p = [&](auto&& self, int x) -> int { return dsu[x] == x ? x : dsu[x] = self(self, dsu[x]); };
    for (const auto& f : all_factors) {
        if (f.vars.size() <= 1) continue;
        int r0 = find_p(find_p, f.vars[0]);
        for (size_t i = 1; i < f.vars.size(); ++i) {
            int ri = find_p(find_p, f.vars[i]);
            if (ri != r0) dsu[ri] = r0;
        }
    }

    unordered_map<int, vector<int>> comp_vars;
    unordered_map<int, vector<Factor>> comp_factors;
    for (int v = 0; v < V; ++v) comp_vars[find_p(find_p, v)].push_back(v);
    for (auto& f : all_factors) {
        int r = find_p(find_p, f.vars[0]);
        comp_factors[r].push_back(move(f));
    }

    Probabilities result(V);
    for (auto& [root, vars] : comp_vars) {
        sort(vars.begin(), vars.end());
        solve_component_jt(vars, var_dim, comp_factors[root], result);
    }
    return result;
}

Probabilities infer(const Genome& g) {
    Probabilities exact = infer_exact_inner(g);
    for (auto& row : exact) {
        int best = 0;
        for (int i = 1; i < (int)row.size(); ++i) {
            if (row[i] > row[best]) best = i;
        }
        fill(row.begin(), row.end(), 0.0);
        row[best] = 1.0;
    }
    return exact;
}
