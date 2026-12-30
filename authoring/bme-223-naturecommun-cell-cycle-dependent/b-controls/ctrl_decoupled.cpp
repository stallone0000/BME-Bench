#include "path.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <vector>

// Decoupled / static-phase naive baseline: uses g.paths, exact overlaps and traversal,
// but evaluates each path independently assuming other paths are 0 and phase is normal (z_c = 0).
Probabilities infer(const Genome& g) {
    int P = (int)g.paths.size();
    int C = (int)g.chromosomes.size();
    int N = (int)g.intervals.size();
    int W = (int)g.windows.size();

    unordered_map<int, int> chr_to_idx;
    for (int c = 0; c < C; ++c) chr_to_idx[g.chromosomes[c].id] = c;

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

    vector<vector<int>> path_sites(P);
    for (int s = 0; s < (int)g.sites.size(); ++s) {
        path_sites[iv_path[g.sites[s].interval]].push_back(s);
    }

    vector<int> var_dim(P, 0), path_class(P, 0);
    vector<vector<double>> logp(P);
    for (int pid = 0; pid < P; ++pid) {
        const path& p = g.paths[pid];
        if (p.is_circle) {
            path_class[pid] = 2;
            var_dim[pid] = 3;
            logp[pid] = {log(0.25), log(0.5), log(0.25)};
        } else if (p.n_centromere == 1) {
            path_class[pid] = 0;
            int k = (int)path_sites[pid].size();
            var_dim[pid] = 2 * k;
            double sw = 0.0;
            for (int si : path_sites[pid]) sw += g.sites[si].weight;
            logp[pid].resize(2 * k);
            for (int i = 0; i < k; ++i) {
                double pr = 0.5 * g.sites[path_sites[pid][i]].weight / sw;
                logp[pid][2 * i] = log(pr);
                logp[pid][2 * i + 1] = log(pr);
            }
        } else {
            path_class[pid] = 1;
            var_dim[pid] = 2;
            logp[pid] = {log(0.5), log(0.5)};
        }
    }

    vector<vector<int>> chr_ivs(C);
    for (int iv = 0; iv < N; ++iv) chr_ivs[chr_to_idx[g.intervals[iv].chr]].push_back(iv);

    for (int w = 0; w < W; ++w) {
        const Window& win = g.windows[w];
        int c = chr_to_idx[win.chr];
        double L = (double)(win.hi - win.lo + 1);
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
                target[0] -= frac; target[1] += frac;
            } else if (path_class[pid] == 2) {
                target[0] -= frac; target[2] += frac;
            } else {
                int t_iv = iv_walk_pos[iv];
                const auto& ps = path_sites[pid];
                for (int i = 0; i < (int)ps.size(); ++i) {
                    const Site& st = g.sites[ps[i]];
                    int t_s = iv_walk_pos[st.interval];
                    double dfrac = 0.0;
                    if (t_iv > t_s) dfrac = frac;
                    else if (t_iv == t_s) {
                        int d_lo = iv_inc[iv] ? (st.after + 1) : itv.lo;
                        int d_hi = iv_inc[iv] ? itv.hi : st.after;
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
        double inv2st2 = 0.5 / (win.st * win.st);
        double inv2sc2 = 0.5 / (win.sc * win.sc);
        for (const auto& [pid, uv] : p_uv) {
            for (int d = 0; d < var_dim[pid]; ++d) {
                double u = uv.first[d], v = uv.second[d];
                double dt = win.total - (u + v);
                double dc = win.contrast - (u - v);
                logp[pid][d] -= (dt * dt * inv2st2 + dc * dc * inv2sc2);
            }
        }
    }

    Probabilities out(P + C);
    for (int pid = 0; pid < P; ++pid) {
        double m = *max_element(logp[pid].begin(), logp[pid].end());
        double s = 0.0;
        out[pid].resize(var_dim[pid]);
        for (int d = 0; d < var_dim[pid]; ++d) {
            out[pid][d] = exp(logp[pid][d] - m);
            s += out[pid][d];
        }
        for (double& x : out[pid]) x /= s;
    }
    for (int c = 0; c < C; ++c) {
        double fl = g.chromosomes[c].flip;
        out[P + c] = {1.0 - fl, fl};
    }
    return out;
}
