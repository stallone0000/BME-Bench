// Control 5 (Round 1): Archived Round-0 Winning Strategy adapted to Round-1 output shape!
// In Round 0, the winning strategy (gpt-6.2-sol medium) solved ONLY the 1-division paired early assay (A_1 / B_1)
// using exact graphical model inference over (path_div1_state, e_c) — ignoring late libraries (B_2, A_3),
// recursive 3-division fold-back inversions, and H sample order, propagating division-1 exact marginals
// forward via the exact Markov transition prior to (t=2, t=3) and l|e.
#include "path.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <vector>

namespace {

struct Seg { int chr, hap; int64_t lo, hi; int dir; };

static vector<Seg> apply_fold(const vector<Seg>& arm, int64_t b, int bit) {
    if (arm.empty()) return {};
    vector<Seg> U, V;
    int64_t rem = b;
    for (const auto& s : arm) {
        int64_t len = s.hi - s.lo + 1;
        if (rem >= len) { U.push_back(s); rem -= len; }
        else if (rem > 0) {
            if (s.dir == 1) {
                U.push_back({s.chr, s.hap, s.lo, s.lo + rem - 1, 1});
                V.push_back({s.chr, s.hap, s.lo + rem, s.hi, 1});
            } else {
                U.push_back({s.chr, s.hap, s.hi - rem + 1, s.hi, -1});
                V.push_back({s.chr, s.hap, s.lo, s.hi - rem, -1});
            }
            rem = 0;
        } else V.push_back(s);
    }
    if (bit == 0) return U;
    vector<Seg> out = arm;
    for (int i = (int)V.size() - 1; i >= 0; --i) { Seg s = V[i]; s.dir = -s.dir; out.push_back(s); }
    return out;
}

struct AcState { int n1, n2, n3; double logp; };
static double log_binom(int n, int k) {
    return lgamma(n + 1.0) - lgamma(k + 1.0) - lgamma(n - k + 1.0) - n * log(2.0);
}
static vector<AcState> build_ac(int u) {
    vector<AcState> res; int m0 = 2 / u;
    for (int k1 = 0; k1 <= m0; ++k1) {
        double lp1 = log_binom(m0, k1);
        for (int k2 = 0; k2 <= 2 * k1; ++k2) {
            double lp2 = lp1 + log_binom(2 * k1, k2);
            for (int k3 = 0; k3 <= 2 * k2; ++k3)
                res.push_back({k1 * u, k2 * u, k3 * u, lp2 + log_binom(2 * k2, k3)});
        }
    }
    return res;
}
static double lse(const vector<double>& v) {
    double m = -numeric_limits<double>::infinity();
    for (double x : v) if (x > m) m = x;
    if (!isfinite(m)) return m;
    double s = 0.0; for (double x : v) s += exp(x - m);
    return m + log(s);
}

struct PathModel1 {
    int n1_states = 0; // 2k for bridge, 2 for linear, 3 for circle
    vector<double> log_p1;
    vector<int> touched_wins;
    vector<vector<array<double, 2>>> contrib1; // [lw][s1][h]
};

} // namespace

Probabilities infer(const Genome& g) {
    const int C = (int)g.chromosomes.size();
    const int P = (int)g.paths.size();
    const int W = (int)g.windows.size();
    array<int, 23> chr_to_idx; chr_to_idx.fill(-1);
    for (int i = 0; i < C; ++i) chr_to_idx[g.chromosomes[i].id] = i;

    vector<vector<int>> wins_by_chr(C);
    for (int w = 0; w < W; ++w) wins_by_chr[chr_to_idx[g.windows[w].chr]].push_back(w);
    vector<vector<int>> sites_by_path(P);
    for (int si = 0; si < (int)g.sites.size(); ++si)
        sites_by_path[g.bp[2 * g.sites[si].interval].path_ID].push_back(si);

    static const vector<AcState> lin_states = build_ac(2);
    static const vector<AcState> cir_states = build_ac(1);

    vector<array<double, 2>> base_d(W, {0.0, 0.0});
    vector<PathModel1> pm1(P);
    vector<int> pclass(P);
    vector<vector<int>> win_paths(W);

    for (int pid = 0; pid < P; ++pid) {
        const path& p = g.paths[pid];
        int n_iv = (int)p.nodes.size() / 2;
        if (!p.is_circle && p.n_centromere == 1) {
            pclass[pid] = 0;
            int kc = -1;
            vector<int> iv_ids(n_iv), iv_dirs(n_iv);
            for (int k = 0; k < n_iv; ++k) {
                int u = p.nodes[2 * k], eid = p.edges[2 * k];
                iv_ids[k] = eid; iv_dirs[k] = (u == 2 * eid) ? 1 : -1;
                if (g.edges[eid].is_centromeric) kc = k;
            }
            vector<Seg> prefix, arm0;
            for (int k = 0; k < kc; ++k) { const auto& iv = g.intervals[iv_ids[k]]; prefix.push_back({iv.chr, iv.hap, iv.lo, iv.hi, iv_dirs[k]}); }
            {
                const auto& iv = g.intervals[iv_ids[kc]]; const auto& ch = g.chromosomes[chr_to_idx[iv.chr]];
                if (iv_dirs[kc] == 1) { prefix.push_back({iv.chr, iv.hap, iv.lo, ch.last, 1}); if (iv.hi > ch.last) arm0.push_back({iv.chr, iv.hap, ch.last + 1, iv.hi, 1}); }
                else { prefix.push_back({iv.chr, iv.hap, ch.first, iv.hi, -1}); if (iv.lo < ch.first) arm0.push_back({iv.chr, iv.hap, iv.lo, ch.first - 1, -1}); }
            }
            for (int k = kc + 1; k < n_iv; ++k) { const auto& iv = g.intervals[iv_ids[k]]; arm0.push_back({iv.chr, iv.hap, iv.lo, iv.hi, iv_dirs[k]}); }
            for (const auto& seg : prefix)
                for (int w : wins_by_chr[chr_to_idx[seg.chr]]) {
                    int64_t ol = max<int64_t>(seg.lo, g.windows[w].lo), oh = min<int64_t>(seg.hi, g.windows[w].hi);
                    if (ol <= oh) base_d[w][seg.hap] += (double)(oh - ol + 1) / (double)(g.windows[w].hi - g.windows[w].lo + 1);
                }
            vector<int> w2l(W, -1);
            for (const auto& seg : arm0)
                for (int w : wins_by_chr[chr_to_idx[seg.chr]]) {
                    int64_t ol = max<int64_t>(seg.lo, g.windows[w].lo), oh = min<int64_t>(seg.hi, g.windows[w].hi);
                    if (ol <= oh && w2l[w] == -1) { w2l[w] = (int)pm1[pid].touched_wins.size(); pm1[pid].touched_wins.push_back(w); win_paths[w].push_back(pid); }
                }
            const auto& psites = sites_by_path[pid];
            int ks = (int)psites.size();
            pm1[pid].n1_states = 2 * ks;
            pm1[pid].log_p1.resize(2 * ks);
            double wsum = 0; for (int si : psites) wsum += g.sites[si].weight;
            pm1[pid].contrib1.assign(pm1[pid].touched_wins.size(), vector<array<double, 2>>(2 * ks, {0.0, 0.0}));
            for (int i = 0; i < ks; ++i) {
                const auto& st = g.sites[psites[i]];
                int64_t cum = 0, sb = 0;
                for (int k = kc; k < n_iv; ++k) {
                    int eid = iv_ids[k]; const auto& iv = g.intervals[eid]; const auto& ch = g.chromosomes[chr_to_idx[iv.chr]];
                    if (k == kc) {
                        if (iv_dirs[k] == 1) { if (st.interval == eid) { sb = (int64_t)st.after - ch.last; break; } cum += max<int64_t>(0, (int64_t)iv.hi - ch.last); }
                        else { if (st.interval == eid) { sb = (int64_t)(ch.first - 1) - st.after; break; } cum += max<int64_t>(0, (int64_t)ch.first - iv.lo); }
                    } else {
                        if (st.interval == eid) { sb = cum + (iv_dirs[k] == 1 ? ((int64_t)st.after - iv.lo + 1) : ((int64_t)iv.hi - st.after)); break; }
                        cum += (int64_t)iv.hi - iv.lo + 1;
                    }
                }
                for (int b1 = 0; b1 < 2; ++b1) {
                    int s1 = 2 * i + b1;
                    pm1[pid].log_p1[s1] = log(g.sites[psites[i]].weight / wsum) - log(2.0);
                    auto a1 = apply_fold(arm0, sb, b1);
                    for (const auto& seg : a1)
                        for (int w : wins_by_chr[chr_to_idx[seg.chr]]) {
                            int lw = w2l[w]; if (lw < 0) continue;
                            int64_t ol = max<int64_t>(seg.lo, g.windows[w].lo), oh = min<int64_t>(seg.hi, g.windows[w].hi);
                            if (ol <= oh) pm1[pid].contrib1[lw][s1][seg.hap] += (double)(oh - ol + 1) / (double)(g.windows[w].hi - g.windows[w].lo + 1);
                        }
                }
            }
        } else {
            pclass[pid] = p.is_circle ? 2 : 1;
            int u = p.is_circle ? 1 : 2;
            int m0 = 2 / u;
            pm1[pid].n1_states = m0 + 1;
            pm1[pid].log_p1.resize(m0 + 1);
            for (int k1 = 0; k1 <= m0; ++k1) pm1[pid].log_p1[k1] = log_binom(m0, k1);
            vector<int> w2l(W, -1);
            vector<array<double, 2>> frac;
            for (int k = 0; k < n_iv; ++k) {
                const auto& iv = g.intervals[p.edges[2 * k]];
                for (int w : wins_by_chr[chr_to_idx[iv.chr]]) {
                    int64_t ol = max<int64_t>(iv.lo, g.windows[w].lo), oh = min<int64_t>(iv.hi, g.windows[w].hi);
                    if (ol <= oh) {
                        if (w2l[w] == -1) { w2l[w] = (int)pm1[pid].touched_wins.size(); pm1[pid].touched_wins.push_back(w); win_paths[w].push_back(pid); frac.push_back({0, 0}); }
                        frac[w2l[w]][iv.hap] += (double)(oh - ol + 1) / (double)(g.windows[w].hi - g.windows[w].lo + 1);
                    }
                }
            }
            pm1[pid].contrib1.assign(pm1[pid].touched_wins.size(), vector<array<double, 2>>(m0 + 1));
            for (size_t lw = 0; lw < pm1[pid].touched_wins.size(); ++lw)
                for (int k1 = 0; k1 <= m0; ++k1) {
                    pm1[pid].contrib1[lw][k1][0] = (k1 * u) * frac[lw][0];
                    pm1[pid].contrib1[lw][k1][1] = (k1 * u) * frac[lw][1];
                }
        }
    }

    // Run 1-division belief propagation / mean-field on early assay ONLY (ignoring late slots B2/A3 & H!)
    const int V = P + C;
    vector<vector<double>> q1(V);
    for (int p = 0; p < P; ++p) {
        q1[p].resize(pm1[p].n1_states);
        double lz = lse(pm1[p].log_p1);
        for (int s = 0; s < pm1[p].n1_states; ++s) q1[p][s] = exp(pm1[p].log_p1[s] - lz);
    }
    for (int c = 0; c < C; ++c) q1[P + c] = {1.0 - g.chromosomes[c].flip, g.chromosomes[c].flip};

    vector<unordered_map<int, int>> pw_local(P);
    for (int p = 0; p < P; ++p)
        for (int lw = 0; lw < (int)pm1[p].touched_wins.size(); ++lw)
            pw_local[p][pm1[p].touched_wins[lw]] = lw;

    for (int it = 0; it < 15; ++it) {
        for (int p = 0; p < P; ++p) {
            vector<double> nat = pm1[p].log_p1;
            for (size_t lw = 0; lw < pm1[p].touched_wins.size(); ++lw) {
                int w = pm1[p].touched_wins[lw];
                int ci = chr_to_idx[g.windows[w].chr];
                double pe0 = q1[P + ci][0], pe1 = q1[P + ci][1];
                // Expected other paths
                double o0 = base_d[w][0], o1 = base_d[w][1];
                for (int op : win_paths[w]) {
                    if (op == p) continue;
                    int olw = pw_local[op][w];
                    for (int os = 0; os < pm1[op].n1_states; ++os) {
                        o0 += q1[op][os] * pm1[op].contrib1[olw][os][0];
                        o1 += q1[op][os] * pm1[op].contrib1[olw][os][1];
                    }
                }
                const auto& ew = g.windows[w];
                for (int s = 0; s < pm1[p].n1_states; ++s) {
                    double x = o0 + pm1[p].contrib1[lw][s][0] - 1.0;
                    double y = o1 + pm1[p].contrib1[lw][s][1] - 1.0;
                    double lt = -0.5 * pow((ew.total - (x + y)) / ew.st, 2);
                    double lc0 = -0.5 * pow((ew.contrast - (x - y)) / ew.sc, 2);
                    double lc1 = -0.5 * pow((ew.contrast + (x - y)) / ew.sc, 2);
                    nat[s] += lt + pe0 * lc0 + pe1 * lc1;
                }
            }
            double lz = lse(nat);
            for (int s = 0; s < pm1[p].n1_states; ++s) q1[p][s] = 0.7 * exp(nat[s] - lz) + 0.3 * q1[p][s];
        }
        for (int c = 0; c < C; ++c) {
            double fl = g.chromosomes[c].flip;
            vector<double> nat = {log(1.0 - fl), log(fl)};
            for (int w : wins_by_chr[c]) {
                double d0 = base_d[w][0], d1 = base_d[w][1];
                for (int p : win_paths[w]) {
                    int lw = pw_local[p][w];
                    for (int s = 0; s < pm1[p].n1_states; ++s) {
                        d0 += q1[p][s] * pm1[p].contrib1[lw][s][0];
                        d1 += q1[p][s] * pm1[p].contrib1[lw][s][1];
                    }
                }
                double diff = (d0 - 1.0) - (d1 - 1.0);
                nat[0] += -0.5 * pow((g.windows[w].contrast - diff) / g.windows[w].sc, 2);
                nat[1] += -0.5 * pow((g.windows[w].contrast + diff) / g.windows[w].sc, 2);
            }
            double lz = lse(nat);
            q1[P + c][0] = exp(nat[0] - lz);
            q1[P + c][1] = exp(nat[1] - lz);
        }
    }

    // Lift Division-1 posteriors forward to 3-division output via exact Markov prior
    Probabilities out(V);
    for (int p = 0; p < P; ++p) {
        if (pclass[p] == 0) {
            int ks = pm1[p].n1_states / 2;
            out[p].resize(8 * ks);
            for (int i = 0; i < ks; ++i)
                for (int b1 = 0; b1 < 2; ++b1)
                    for (int b2 = 0; b2 < 2; ++b2)
                        for (int b3 = 0; b3 < 2; ++b3)
                            out[p][8 * i + 4 * b1 + 2 * b2 + b3] = q1[p][2 * i + b1] * 0.25;
        } else {
            const auto& st = (pclass[p] == 2) ? cir_states : lin_states;
            int u = (pclass[p] == 2) ? 1 : 2;
            out[p].resize(st.size());
            // Normalize conditional prob given n1
            vector<double> sum_by_k1(pm1[p].n1_states, 0.0);
            for (const auto& s : st) sum_by_k1[s.n1 / u] += exp(s.logp);
            for (size_t i = 0; i < st.size(); ++i) {
                int k1 = st[i].n1 / u;
                out[p][i] = q1[p][k1] * (exp(st[i].logp) / sum_by_k1[k1]);
            }
        }
    }
    for (int c = 0; c < C; ++c) {
        double p0 = q1[P + c][0], p1 = q1[P + c][1], sw = g.phase_switch;
        out[P + c] = {p0 * (1.0 - sw), p0 * sw, p1 * sw, p1 * (1.0 - sw)};
    }
    return out;
}
