#include "path.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <unordered_map>
#include <vector>

// Strong Competent Baseline #4: Damped Sum-Product Loopy Belief Propagation (LBP)
// on the exact factor graph (exact path.hpp traversal, exact base-proportion overlaps,
// exact priors, log-space damped message passing over window factors & variables).
// Fails on tight 4-cycles and bimodal (phase, path) loops where LBP overcounts evidence!

namespace {
static inline double lse(const vector<double>& v) {
    double m = -numeric_limits<double>::infinity();
    for (double x : v) if (x > m) m = x;
    if (!isfinite(m)) return m;
    double s = 0.0;
    for (double x : v) s += exp(x - m);
    return m + log(s);
}
static inline void normalize_log(vector<double>& v) {
    double m = lse(v);
    if (isfinite(m)) for (double& x : v) x -= m;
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

    vector<int> vdim(V, 0), pc(P, 0);
    vector<vector<double>> log_prior(V);
    for (int pid = 0; pid < P; ++pid) {
        const path& p = g.paths[pid];
        if (p.is_circle) { pc[pid] = 2; vdim[pid] = 3; log_prior[pid] = {log(0.25), log(0.5), log(0.25)}; }
        else if (p.n_centromere == 1) {
            pc[pid] = 0; int k = (int)path_sites[pid].size(); vdim[pid] = 2 * k;
            double sw = 0.0; for (int si : path_sites[pid]) sw += g.sites[si].weight;
            log_prior[pid].resize(2 * k);
            for (int i = 0; i < k; ++i) {
                double lp = log(0.5 * g.sites[path_sites[pid][i]].weight / sw);
                log_prior[pid][2 * i] = log_prior[pid][2 * i + 1] = lp;
            }
        } else { pc[pid] = 1; vdim[pid] = 2; log_prior[pid] = {log(0.5), log(0.5)}; }
    }
    for (int c = 0; c < C; ++c) {
        vdim[P + c] = 2;
        log_prior[P + c] = {log(1.0 - g.chromosomes[c].flip), log(g.chromosomes[c].flip)};
    }

    vector<vector<int>> chr_ivs(C);
    for (int iv = 0; iv < N; ++iv) chr_ivs[chr_to_idx[g.intervals[iv].chr]].push_back(iv);

    struct FNode {
        vector<int> vars;
        vector<int> dims;
        vector<double> logp;
    };
    vector<FNode> factors;
    map<vector<int>, int> scope_map;
    auto getf = [&](const vector<int>& sc) -> FNode& {
        auto it = scope_map.find(sc);
        if (it != scope_map.end()) return factors[it->second];
        FNode f; f.vars = sc; size_t sz = 1;
        for (int v : sc) { f.dims.push_back(vdim[v]); sz *= (size_t)vdim[v]; }
        f.logp.assign(sz, 0.0);
        int id = (int)factors.size(); factors.push_back(move(f)); scope_map[sc] = id;
        return factors[id];
    };

    for (int w = 0; w < W; ++w) {
        const Window& win = g.windows[w];
        int c = chr_to_idx[win.chr];
        double L = (double)(win.hi - win.lo + 1);
        map<int, pair<vector<double>, vector<double>>> p_uv;
        for (int iv : chr_ivs[c]) {
            const Interval& itv = g.intervals[iv];
            int ol = max(win.lo, itv.lo), oh = min(win.hi, itv.hi);
            if (ol > oh) continue;
            int pid = iv_path[iv];
            double frac = (double)(oh - ol + 1) / L;
            auto& uv = p_uv[pid];
            if (uv.first.empty()) { uv.first.assign(vdim[pid], 0.0); uv.second.assign(vdim[pid], 0.0); }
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
            for (int d = 0; d < vdim[pid]; ++d) {
                if (uv.first[d] != 0.0 || uv.second[d] != 0.0) nz = true;
                if (uv.first[d] != uv.second[d]) hnd = true;
            }
            if (nz) ap.push_back(pid);
        }
        if (ap.empty()) continue;
        vector<int> sc = ap;
        if (hnd) sc.push_back(P + c);
        FNode& f = getf(sc);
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

    int F = (int)factors.size();
    vector<vector<pair<int, int>>> var_adj(V); // (factor_id, slot_in_factor)
    vector<vector<vector<double>>> f2v(F), v2f(F);
    for (int fi = 0; fi < F; ++fi) {
        int ns = (int)factors[fi].vars.size();
        f2v[fi].resize(ns);
        v2f[fi].resize(ns);
        for (int s = 0; s < ns; ++s) {
            int v = factors[fi].vars[s];
            var_adj[v].push_back({fi, s});
            f2v[fi][s].assign(vdim[v], 0.0);
            v2f[fi][s] = log_prior[v];
        }
    }

    // Damped Loopy Sum-Product BP (40 iterations)
    for (int iter = 0; iter < 40; ++iter) {
        double max_d = 0.0;
        // Factor-to-variable messages
        for (int fi = 0; fi < F; ++fi) {
            const auto& f = factors[fi];
            int ns = (int)f.vars.size();
            vector<int> idx(ns, 0);
            vector<vector<double>> maxv(ns), sumv(ns);
            for (int s = 0; s < ns; ++s) {
                maxv[s].assign(f.dims[s], -numeric_limits<double>::infinity());
                sumv[s].assign(f.dims[s], 0.0);
            }
            // First pass: max for log-sum-exp
            for (size_t flat = 0; flat < f.logp.size(); ++flat) {
                double tot = f.logp[flat];
                for (int s = 0; s < ns; ++s) tot += v2f[fi][s][idx[s]];
                for (int s = 0; s < ns; ++s) {
                    double val = tot - v2f[fi][s][idx[s]];
                    if (val > maxv[s][idx[s]]) maxv[s][idx[s]] = val;
                }
                for (int d = ns - 1; d >= 0; --d) { if (++idx[d] < f.dims[d]) break; idx[d] = 0; }
            }
            fill(idx.begin(), idx.end(), 0);
            for (size_t flat = 0; flat < f.logp.size(); ++flat) {
                double tot = f.logp[flat];
                for (int s = 0; s < ns; ++s) tot += v2f[fi][s][idx[s]];
                for (int s = 0; s < ns; ++s) {
                    double m = maxv[s][idx[s]];
                    if (isfinite(m)) sumv[s][idx[s]] += exp((tot - v2f[fi][s][idx[s]]) - m);
                }
                for (int d = ns - 1; d >= 0; --d) { if (++idx[d] < f.dims[d]) break; idx[d] = 0; }
            }
            for (int s = 0; s < ns; ++s) {
                vector<double> msg(f.dims[s]);
                for (int d = 0; d < f.dims[s]; ++d) {
                    msg[d] = isfinite(maxv[s][d]) ? (maxv[s][d] + log(sumv[s][d])) : -1e9;
                }
                normalize_log(msg);
                for (int d = 0; d < f.dims[s]; ++d) {
                    double upd = 0.5 * msg[d] + 0.5 * f2v[fi][s][d];
                    max_d = max(max_d, fabs(upd - f2v[fi][s][d]));
                    f2v[fi][s][d] = upd;
                }
            }
        }
        // Variable-to-factor messages
        for (int v = 0; v < V; ++v) {
            vector<double> bel = log_prior[v];
            for (auto [fi, s] : var_adj[v])
                for (int d = 0; d < vdim[v]; ++d) bel[d] += f2v[fi][s][d];
            for (auto [fi, s] : var_adj[v]) {
                vector<double> msg(vdim[v]);
                for (int d = 0; d < vdim[v]; ++d) msg[d] = bel[d] - f2v[fi][s][d];
                normalize_log(msg);
                v2f[fi][s] = move(msg);
            }
        }
        if (max_d < 1e-8) break;
    }

    Probabilities out(V);
    for (int v = 0; v < V; ++v) {
        vector<double> bel = log_prior[v];
        for (auto [fi, s] : var_adj[v])
            for (int d = 0; d < vdim[v]; ++d) bel[d] += f2v[fi][s][d];
        normalize_log(bel);
        out[v].resize(vdim[v]);
        double s = 0.0;
        for (int d = 0; d < vdim[v]; ++d) { out[v][d] = exp(bel[d]); s += out[v][d]; }
        for (double& x : out[v]) x /= s;
    }
    return out;
}
