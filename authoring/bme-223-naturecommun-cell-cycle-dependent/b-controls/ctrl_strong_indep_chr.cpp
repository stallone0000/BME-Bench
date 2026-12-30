#include "path.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <vector>

// Strong Competent Baseline #2: Exact per-chromosome inference, ignoring cross-chromosome
// translocation coupling (solves each chromosome independently with exact junction tree,
// then combines per-chromosome log-posteriors of shared paths independently).
// This represents a competent solver that forgets inter-chromosome phase/path joint coupling!

namespace {
struct Factor {
    vector<int> vars;
    vector<int> dims;
    vector<double> logp;
};
static inline double lse(const vector<double>& v) {
    double m = -numeric_limits<double>::infinity();
    for (double x : v) if (x > m) m = x;
    if (!isfinite(m)) return m;
    double s = 0.0;
    for (double x : v) s += exp(x - m);
    return m + log(s);
}
static void mult_into(Factor& dst, const Factor& src) {
    int nd = (int)dst.vars.size(), ns = (int)src.vars.size();
    vector<int> pos(ns);
    int j = 0;
    for (int i = 0; i < ns; ++i) { while (dst.vars[j] != src.vars[i]) ++j; pos[i] = j; }
    vector<int> ds(nd, 1), ss(ns, 1);
    for (int i = nd - 2; i >= 0; --i) ds[i] = ds[i + 1] * dst.dims[i + 1];
    for (int i = ns - 2; i >= 0; --i) ss[i] = ss[i + 1] * src.dims[i + 1];
    vector<int> idx(nd, 0);
    for (size_t flat = 0; flat < dst.logp.size(); ++flat) {
        size_t sf = 0;
        for (int i = 0; i < ns; ++i) sf += (size_t)idx[pos[i]] * (size_t)ss[i];
        dst.logp[flat] += src.logp[sf];
        for (int d = nd - 1; d >= 0; --d) { if (++idx[d] < dst.dims[d]) break; idx[d] = 0; }
    }
}
static Factor marg_to(const Factor& src, const vector<int>& tv, const vector<int>& vd) {
    Factor out; out.vars = tv;
    int nt = (int)tv.size(); out.dims.resize(nt);
    size_t osz = 1;
    for (int i = 0; i < nt; ++i) { out.dims[i] = vd[tv[i]]; osz *= (size_t)out.dims[i]; }
    int ns = (int)src.vars.size();
    vector<int> m2o(ns, -1);
    int ti = 0;
    for (int i = 0; i < ns; ++i) if (ti < nt && src.vars[i] == tv[ti]) m2o[i] = ti++;
    vector<size_t> ost(nt, 1);
    for (int i = nt - 2; i >= 0; --i) ost[i] = ost[i + 1] * (size_t)out.dims[i + 1];
    vector<double> mv(osz, -numeric_limits<double>::infinity()), sv(osz, 0.0);
    vector<int> idx(ns, 0);
    for (size_t f = 0; f < src.logp.size(); ++f) {
        size_t of = 0;
        for (int i = 0; i < ns; ++i) if (m2o[i] >= 0) of += (size_t)idx[i] * ost[m2o[i]];
        if (src.logp[f] > mv[of]) mv[of] = src.logp[f];
        for (int d = ns - 1; d >= 0; --d) { if (++idx[d] < src.dims[d]) break; idx[d] = 0; }
    }
    fill(idx.begin(), idx.end(), 0);
    for (size_t f = 0; f < src.logp.size(); ++f) {
        size_t of = 0;
        for (int i = 0; i < ns; ++i) if (m2o[i] >= 0) of += (size_t)idx[i] * ost[m2o[i]];
        if (isfinite(mv[of])) sv[of] += exp(src.logp[f] - mv[of]);
        for (int d = ns - 1; d >= 0; --d) { if (++idx[d] < src.dims[d]) break; idx[d] = 0; }
    }
    out.logp.resize(osz);
    for (size_t o = 0; o < osz; ++o) out.logp[o] = isfinite(mv[o]) ? (mv[o] + log(sv[o])) : mv[o];
    return out;
}
static bool is_sub(const vector<int>& a, const vector<int>& b) {
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) { if (a[i] == b[j]) { ++i; ++j; } else if (a[i] > b[j]) ++j; else return false; }
    return i == a.size();
}
static vector<int> vint(const vector<int>& a, const vector<int>& b) {
    vector<int> o; size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) { if (a[i] == b[j]) { o.push_back(a[i]); ++i; ++j; } else if (a[i] < b[j]) ++i; else ++j; }
    return o;
}
static void solve_jt(const vector<int>& cv, const vector<int>& vd, const vector<Factor>& cf, unordered_map<int, vector<double>>& out) {
    int n = (int)cv.size();
    unordered_map<int, int> g2l;
    for (int i = 0; i < n; ++i) g2l[cv[i]] = i;
    vector<vector<bool>> adj(n, vector<bool>(n, false));
    for (const auto& f : cf)
        for (size_t i = 0; i < f.vars.size(); ++i)
            for (size_t j = i + 1; j < f.vars.size(); ++j)
                adj[g2l[f.vars[i]]][g2l[f.vars[j]]] = adj[g2l[f.vars[j]]][g2l[f.vars[i]]] = true;
    vector<bool> elim(n, false);
    vector<vector<int>> rc;
    for (int s = 0; s < n; ++s) {
        int best = -1; double bc = 1e300;
        for (int u = 0; u < n; ++u) {
            if (elim[u]) continue;
            double lw = log((double)vd[cv[u]]);
            for (int v = 0; v < n; ++v) if (!elim[v] && adj[u][v]) lw += log((double)vd[cv[v]]);
            if (lw < bc) { bc = lw; best = u; }
        }
        vector<int> cg = {cv[best]}, nbrs;
        for (int v = 0; v < n; ++v) if (!elim[v] && adj[best][v]) { nbrs.push_back(v); cg.push_back(cv[v]); }
        sort(cg.begin(), cg.end());
        rc.push_back(move(cg));
        for (size_t i = 0; i < nbrs.size(); ++i)
            for (size_t j = i + 1; j < nbrs.size(); ++j)
                adj[nbrs[i]][nbrs[j]] = adj[nbrs[j]][nbrs[i]] = true;
        elim[best] = true;
    }
    vector<vector<int>> cliques;
    for (size_t i = 0; i < rc.size(); ++i) {
        bool sub = false;
        for (size_t j = 0; j < rc.size(); ++j) {
            if (i == j) continue;
            if ((rc[j].size() > rc[i].size() && is_sub(rc[i], rc[j])) || (rc[j] == rc[i] && j < i)) { sub = true; break; }
        }
        if (!sub) cliques.push_back(rc[i]);
    }
    int C = (int)cliques.size();
    struct E { int u, v, w; };
    vector<E> es;
    for (int i = 0; i < C; ++i)
        for (int j = i + 1; j < C; ++j) {
            auto sep = vint(cliques[i], cliques[j]);
            if (!sep.empty()) es.push_back({i, j, (int)sep.size()});
        }
    sort(es.begin(), es.end(), [](const E& a, const E& b) { return a.w > b.w; });
    vector<int> dsu(C); iota(dsu.begin(), dsu.end(), 0);
    auto fp = [&](auto&& self, int x) -> int { return dsu[x] == x ? x : dsu[x] = self(self, dsu[x]); };
    vector<vector<int>> tree(C);
    for (auto& e : es) {
        int ru = fp(fp, e.u), rv = fp(fp, e.v);
        if (ru != rv) { dsu[ru] = rv; tree[e.u].push_back(e.v); tree[e.v].push_back(e.u); }
    }
    vector<Factor> cpot(C);
    for (int i = 0; i < C; ++i) {
        cpot[i].vars = cliques[i];
        size_t sz = 1;
        for (int v : cliques[i]) { cpot[i].dims.push_back(vd[v]); sz *= (size_t)vd[v]; }
        cpot[i].logp.assign(sz, 0.0);
    }
    for (const auto& f : cf) {
        int bc = -1; size_t bsz = numeric_limits<size_t>::max();
        for (int i = 0; i < C; ++i) if (is_sub(f.vars, cliques[i]) && cpot[i].logp.size() < bsz) { bsz = cpot[i].logp.size(); bc = i; }
        mult_into(cpot[bc], f);
    }
    // Handle disconnected clique forest
    vector<bool> vis(C, false);
    vector<Factor> belief = cpot;
    for (int r = 0; r < C; ++r) {
        if (vis[r]) continue;
        vector<int> par(C, -1), ord = {r};
        vis[r] = true;
        for (size_t qi = 0; qi < ord.size(); ++qi) {
            int u = ord[qi];
            for (int v : tree[u]) if (!vis[v]) { vis[v] = true; par[v] = u; ord.push_back(v); }
        }
        vector<Factor> up(C), dn(C);
        vector<vector<int>> sep(C);
        for (size_t oi = 1; oi < ord.size(); ++oi) { int v = ord[oi]; sep[v] = vint(cliques[v], cliques[par[v]]); }
        vector<Factor> bup = cpot;
        for (int oi = (int)ord.size() - 1; oi >= 1; --oi) {
            int v = ord[oi], p = par[v];
            up[v] = marg_to(bup[v], sep[v], vd);
            double m = lse(up[v].logp); if (isfinite(m)) for (double& x : up[v].logp) x -= m;
            mult_into(bup[p], up[v]);
        }
        for (size_t oi = 0; oi < ord.size(); ++oi) {
            int u = ord[oi];
            vector<int> kids;
            for (int v : tree[u]) if (v != par[u]) kids.push_back(v);
            if (par[u] >= 0) mult_into(belief[u], dn[u]);
            for (int v : kids) mult_into(belief[u], up[v]);
            for (size_t ki = 0; ki < kids.size(); ++ki) {
                int v = kids[ki];
                Factor tmp = cpot[u];
                if (par[u] >= 0) mult_into(tmp, dn[u]);
                for (size_t kj = 0; kj < kids.size(); ++kj) if (kj != ki) mult_into(tmp, up[kids[kj]]);
                dn[v] = marg_to(tmp, sep[v], vd);
                double m = lse(dn[v].logp); if (isfinite(m)) for (double& x : dn[v].logp) x -= m;
            }
        }
    }
    for (int v : cv) {
        int bc = -1; size_t bsz = numeric_limits<size_t>::max();
        for (int i = 0; i < C; ++i) if (binary_search(cliques[i].begin(), cliques[i].end(), v) && belief[i].logp.size() < bsz) { bsz = belief[i].logp.size(); bc = i; }
        Factor m = marg_to(belief[bc], {v}, vd);
        double lm = lse(m.logp);
        vector<double> pr(vd[v]);
        double s = 0.0;
        for (int d = 0; d < vd[v]; ++d) { pr[d] = isfinite(lm) ? exp(m.logp[d] - lm) : (1.0 / vd[v]); s += pr[d]; }
        for (double& x : pr) x /= s;
        out[v] = move(pr);
    }
}
} // namespace

Probabilities infer(const Genome& g) {
    int P = (int)g.paths.size();
    int C = (int)g.chromosomes.size();
    int N = (int)g.intervals.size();
    int W = (int)g.windows.size();
    int V = P + C;

    unordered_map<int, int> chr_to_idx;
    for (int c = 0; c < C; ++c) chr_to_idx[g.chromosomes[c].id] = c;

    vector<int> iv_path(N, -1), iv_walk_pos(N, -1);
    vector<bool> iv_inc(N, true);
    for (int pid = 0; pid < P; ++pid) {
        const path& p = g.paths[pid];
        int m = (int)p.nodes.size() / 2;
        for (int t = 0; t < m; ++t) {
            int u = p.nodes[2 * t], v = p.nodes[2 * t + 1];
            int iv = u / 2;
            iv_path[iv] = pid; iv_walk_pos[iv] = t; iv_inc[iv] = (u < v);
        }
    }

    vector<vector<int>> path_sites(P);
    for (int s = 0; s < (int)g.sites.size(); ++s) path_sites[iv_path[g.sites[s].interval]].push_back(s);

    vector<int> vd(V, 0), pc(P, 0);
    vector<vector<double>> vp(V);
    for (int pid = 0; pid < P; ++pid) {
        const path& p = g.paths[pid];
        if (p.is_circle) { pc[pid] = 2; vd[pid] = 3; vp[pid] = {0.25, 0.5, 0.25}; }
        else if (p.n_centromere == 1) {
            pc[pid] = 0; int k = (int)path_sites[pid].size(); vd[pid] = 2 * k;
            double sw = 0.0; for (int si : path_sites[pid]) sw += g.sites[si].weight;
            vp[pid].resize(2 * k);
            for (int i = 0; i < k; ++i) {
                double pr = 0.5 * g.sites[path_sites[pid][i]].weight / sw;
                vp[pid][2 * i] = vp[pid][2 * i + 1] = pr;
            }
        } else { pc[pid] = 1; vd[pid] = 2; vp[pid] = {0.5, 0.5}; }
    }
    for (int c = 0; c < C; ++c) { vd[P + c] = 2; vp[P + c] = {1.0 - g.chromosomes[c].flip, g.chromosomes[c].flip}; }

    vector<vector<int>> chr_ivs(C), chr_ws(C);
    for (int iv = 0; iv < N; ++iv) chr_ivs[chr_to_idx[g.intervals[iv].chr]].push_back(iv);
    for (int w = 0; w < W; ++w) chr_ws[chr_to_idx[g.windows[w].chr]].push_back(w);

    // Solve each chromosome INDEPENDENTLY (ignoring cross-chromosome coupling!)
    vector<vector<double>> log_comb(P);
    for (int pid = 0; pid < P; ++pid) {
        log_comb[pid].resize(vd[pid]);
        for (int d = 0; d < vd[pid]; ++d) log_comb[pid][d] = log(vp[pid][d]);
    }
    Probabilities result(V);

    for (int c = 0; c < C; ++c) {
        vector<Factor> cfacs;
        map<vector<int>, int> s2f;
        auto getf = [&](const vector<int>& sc) -> Factor& {
            auto it = s2f.find(sc);
            if (it != s2f.end()) return cfacs[it->second];
            Factor f; f.vars = sc; size_t sz = 1;
            for (int v : sc) { f.dims.push_back(vd[v]); sz *= (size_t)vd[v]; }
            f.logp.assign(sz, 0.0);
            int id = (int)cfacs.size(); cfacs.push_back(move(f)); s2f[sc] = id;
            return cfacs[id];
        };
        set<int> cvars;
        cvars.insert(P + c);
        {
            Factor& f = getf({P + c});
            for (int d = 0; d < 2; ++d) f.logp[d] += log(vp[P + c][d]);
        }
        for (int w : chr_ws[c]) {
            const Window& win = g.windows[w];
            double L = (double)(win.hi - win.lo + 1);
            map<int, pair<vector<double>, vector<double>>> p_uv;
            for (int iv : chr_ivs[c]) {
                const Interval& itv = g.intervals[iv];
                int ol = max(win.lo, itv.lo), oh = min(win.hi, itv.hi);
                if (ol > oh) continue;
                int pid = iv_path[iv];
                double frac = (double)(oh - ol + 1) / L;
                auto& uv = p_uv[pid];
                if (uv.first.empty()) { uv.first.assign(vd[pid], 0.0); uv.second.assign(vd[pid], 0.0); }
                auto& tgt = (itv.hap == 0) ? uv.first : uv.second;
                if (pc[pid] == 1) { tgt[0] -= frac; tgt[1] += frac; }
                else if (pc[pid] == 2) { tgt[0] -= frac; tgt[2] += frac; }
                else {
                    int t_iv = iv_walk_pos[iv];
                    const auto& ps = path_sites[pid];
                    for (int i = 0; i < (int)ps.size(); ++i) {
                        const Site& st = g.sites[ps[i]];
                        int t_s = iv_walk_pos[st.interval];
                        double df = 0.0;
                        if (t_iv > t_s) df = frac;
                        else if (t_iv == t_s) {
                            int dl = iv_inc[iv] ? (st.after + 1) : itv.lo;
                            int dh = iv_inc[iv] ? itv.hi : st.after;
                            int dov = min(win.hi, dh) - max(win.lo, dl) + 1;
                            if (dov > 0) df = (double)dov / L;
                        }
                        if (df > 0.0) { tgt[2 * i] -= df; tgt[2 * i + 1] += df; }
                    }
                }
            }
            vector<int> ap;
            bool hnd = false;
            for (auto& [pid, uv] : p_uv) {
                bool nz = false;
                for (int d = 0; d < vd[pid]; ++d) {
                    if (uv.first[d] != 0.0 || uv.second[d] != 0.0) nz = true;
                    if (uv.first[d] != uv.second[d]) hnd = true;
                }
                if (nz) ap.push_back(pid);
            }
            if (ap.empty()) continue;
            for (int pid : ap) cvars.insert(pid);
            vector<int> sc = ap;
            if (hnd) sc.push_back(P + c);
            Factor& f = getf(sc);
            double i2t = 0.5 / (win.st * win.st), i2c = 0.5 / (win.sc * win.sc);
            int np = (int)ap.size(), ns = (int)sc.size();
            vector<int> idx(ns, 0);
            for (size_t flat = 0; flat < f.logp.size(); ++flat) {
                double u = 0.0, v = 0.0;
                for (int i = 0; i < np; ++i) {
                    u += p_uv[ap[i]].first[idx[i]];
                    v += p_uv[ap[i]].second[idx[i]];
                }
                double dt = win.total - (u + v);
                double diff = u - v;
                if (hnd && idx[np] == 1) diff = -diff;
                double dc = win.contrast - diff;
                f.logp[flat] -= (dt * dt * i2t + dc * dc * i2c);
                for (int d = ns - 1; d >= 0; --d) { if (++idx[d] < f.dims[d]) break; idx[d] = 0; }
            }
        }
        for (int v : cvars) if (v < P) {
            Factor& f = getf({v});
            for (int d = 0; d < vd[v]; ++d) f.logp[d] += log(vp[v][d]);
        }
        vector<int> cv(cvars.begin(), cvars.end());
        unordered_map<int, vector<double>> loc;
        solve_jt(cv, vd, cfacs, loc);
        result[P + c] = loc[P + c];
        for (int v : cv) if (v < P) {
            // Naive per-chromosome log-likelihood accumulation: log p_loc - log prior
            for (int d = 0; d < vd[v]; ++d) {
                double pl = max(1e-300, loc[v][d]);
                log_comb[v][d] += log(pl) - log(vp[v][d]);
            }
        }
    }

    for (int pid = 0; pid < P; ++pid) {
        double m = *max_element(log_comb[pid].begin(), log_comb[pid].end());
        double s = 0.0;
        result[pid].resize(vd[pid]);
        for (int d = 0; d < vd[pid]; ++d) { result[pid][d] = exp(log_comb[pid][d] - m); s += result[pid][d]; }
        for (double& x : result[pid]) x /= s;
    }
    return result;
}
