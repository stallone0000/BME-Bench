// Control 3 (Round 1): Decoupled / wrong-physics baseline
// Uses exact junction tree on single-chromosome windows, EXCEPT:
// (a) treats bridge fold-back as tandem duplication (forgets reverse(V) orientation flip!), and
// (b) ignores sample swap H (fixes H = 0 instead of marginalizing over swap_prior).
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

// BUG (intentional for Control 3): tandem duplication U V V instead of fold-back U V reverse(V)!
static vector<Seg> apply_tandem(const vector<Seg>& arm, int64_t b, int bit) {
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
    for (const auto& s : V) out.push_back(s); // NO reverse, NO dir flip!
    return out;
}

static int64_t total_len(const vector<Seg>& v) {
    int64_t s = 0; for (const auto& x : v) s += (x.hi - x.lo + 1); return s;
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

struct PathModel {
    int n_states = 0;
    vector<double> log_prior;
    vector<int> touched_wins;
    vector<vector<array<array<double, 2>, 3>>> contrib;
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
    vector<PathModel> pmodels(P);
    vector<vector<int>> win_paths(W);

    for (int pid = 0; pid < P; ++pid) {
        const path& p = g.paths[pid];
        PathModel& pm = pmodels[pid];
        int n_iv = (int)p.nodes.size() / 2;
        if (!p.is_circle && p.n_centromere == 1) {
            int kc = -1;
            vector<int> iv_ids(n_iv), iv_dirs(n_iv);
            for (int k = 0; k < n_iv; ++k) {
                int u = p.nodes[2 * k], eid = p.edges[2 * k];
                iv_ids[k] = eid; iv_dirs[k] = (u == 2 * eid) ? 1 : -1;
                if (g.edges[eid].is_centromeric) kc = k;
            }
            vector<Seg> prefix, arm0;
            for (int k = 0; k < kc; ++k) {
                const auto& iv = g.intervals[iv_ids[k]];
                prefix.push_back({iv.chr, iv.hap, iv.lo, iv.hi, iv_dirs[k]});
            }
            {
                const auto& iv = g.intervals[iv_ids[kc]];
                const auto& ch = g.chromosomes[chr_to_idx[iv.chr]];
                if (iv_dirs[kc] == 1) {
                    prefix.push_back({iv.chr, iv.hap, iv.lo, ch.last, 1});
                    if (iv.hi > ch.last) arm0.push_back({iv.chr, iv.hap, ch.last + 1, iv.hi, 1});
                } else {
                    prefix.push_back({iv.chr, iv.hap, ch.first, iv.hi, -1});
                    if (iv.lo < ch.first) arm0.push_back({iv.chr, iv.hap, iv.lo, ch.first - 1, -1});
                }
            }
            for (int k = kc + 1; k < n_iv; ++k) {
                const auto& iv = g.intervals[iv_ids[k]];
                arm0.push_back({iv.chr, iv.hap, iv.lo, iv.hi, iv_dirs[k]});
            }
            for (const auto& seg : prefix) {
                for (int w : wins_by_chr[chr_to_idx[seg.chr]]) {
                    int64_t ol = max<int64_t>(seg.lo, g.windows[w].lo), oh = min<int64_t>(seg.hi, g.windows[w].hi);
                    if (ol <= oh) base_d[w][seg.hap] += (double)(oh - ol + 1) / (double)(g.windows[w].hi - g.windows[w].lo + 1);
                }
            }
            vector<int> w2l(W, -1);
            for (const auto& seg : arm0) {
                for (int w : wins_by_chr[chr_to_idx[seg.chr]]) {
                    int64_t ol = max<int64_t>(seg.lo, g.windows[w].lo), oh = min<int64_t>(seg.hi, g.windows[w].hi);
                    if (ol <= oh && w2l[w] == -1) {
                        w2l[w] = (int)pm.touched_wins.size();
                        pm.touched_wins.push_back(w);
                        win_paths[w].push_back(pid);
                    }
                }
            }
            const auto& psites = sites_by_path[pid];
            int ks = (int)psites.size();
            pm.n_states = 8 * ks;
            pm.log_prior.resize(pm.n_states);
            double wsum = 0; for (int si : psites) wsum += g.sites[si].weight;
            vector<int64_t> sb(ks, 0);
            for (int i = 0; i < ks; ++i) {
                const auto& st = g.sites[psites[i]];
                int64_t cum = 0;
                for (int k = kc; k < n_iv; ++k) {
                    int eid = iv_ids[k]; const auto& iv = g.intervals[eid];
                    const auto& ch = g.chromosomes[chr_to_idx[iv.chr]];
                    if (k == kc) {
                        if (iv_dirs[k] == 1) { if (st.interval == eid) { sb[i] = (int64_t)st.after - ch.last; break; } cum += max<int64_t>(0, (int64_t)iv.hi - ch.last); }
                        else { if (st.interval == eid) { sb[i] = (int64_t)(ch.first - 1) - st.after; break; } cum += max<int64_t>(0, (int64_t)ch.first - iv.lo); }
                    } else {
                        if (st.interval == eid) { sb[i] = cum + (iv_dirs[k] == 1 ? ((int64_t)st.after - iv.lo + 1) : ((int64_t)iv.hi - st.after)); break; }
                        cum += (int64_t)iv.hi - iv.lo + 1;
                    }
                }
            }
            pm.contrib.assign(pm.touched_wins.size(), vector<array<array<double, 2>, 3>>(pm.n_states));
            for (auto& a : pm.contrib) for (auto& b : a) for (auto& c : b) c = {0.0, 0.0};
            auto add_arm = [&](const vector<Seg>& arm, int s, int t_idx) {
                for (const auto& seg : arm) {
                    for (int w : wins_by_chr[chr_to_idx[seg.chr]]) {
                        int lw = w2l[w]; if (lw < 0) continue;
                        int64_t ol = max<int64_t>(seg.lo, g.windows[w].lo), oh = min<int64_t>(seg.hi, g.windows[w].hi);
                        if (ol <= oh) pm.contrib[lw][s][t_idx][seg.hap] += (double)(oh - ol + 1) / (double)(g.windows[w].hi - g.windows[w].lo + 1);
                    }
                }
            };
            for (int i = 0; i < ks; ++i) {
                double lp = log(g.sites[psites[i]].weight / wsum) - 3.0 * log(2.0);
                for (int b1 = 0; b1 < 2; ++b1) {
                    auto a1 = apply_tandem(arm0, sb[i], b1);
                    int64_t c2 = (total_len(a1) * g.q2) / 100;
                    for (int b2 = 0; b2 < 2; ++b2) {
                        auto a2 = apply_tandem(a1, c2, b2);
                        int64_t c3 = (total_len(a2) * g.q3) / 100;
                        for (int b3 = 0; b3 < 2; ++b3) {
                            int st = 8 * i + 4 * b1 + 2 * b2 + b3;
                            pm.log_prior[st] = lp;
                            auto a3 = apply_tandem(a2, c3, b3);
                            add_arm(a1, st, 0); add_arm(a2, st, 1); add_arm(a3, st, 2);
                        }
                    }
                }
            }
        } else {
            const auto& states = p.is_circle ? cir_states : lin_states;
            pm.n_states = (int)states.size();
            pm.log_prior.resize(pm.n_states);
            for (int s = 0; s < pm.n_states; ++s) pm.log_prior[s] = states[s].logp;
            vector<int> w2l(W, -1);
            vector<array<double, 2>> frac;
            for (int k = 0; k < n_iv; ++k) {
                const auto& iv = g.intervals[p.edges[2 * k]];
                for (int w : wins_by_chr[chr_to_idx[iv.chr]]) {
                    int64_t ol = max<int64_t>(iv.lo, g.windows[w].lo), oh = min<int64_t>(iv.hi, g.windows[w].hi);
                    if (ol <= oh) {
                        if (w2l[w] == -1) { w2l[w] = (int)pm.touched_wins.size(); pm.touched_wins.push_back(w); win_paths[w].push_back(pid); frac.push_back({0, 0}); }
                        frac[w2l[w]][iv.hap] += (double)(oh - ol + 1) / (double)(g.windows[w].hi - g.windows[w].lo + 1);
                    }
                }
            }
            pm.contrib.assign(pm.touched_wins.size(), vector<array<array<double, 2>, 3>>(pm.n_states));
            for (size_t lw = 0; lw < pm.touched_wins.size(); ++lw)
                for (int s = 0; s < pm.n_states; ++s) {
                    int ns[3] = {states[s].n1, states[s].n2, states[s].n3};
                    for (int t = 0; t < 3; ++t) {
                        pm.contrib[lw][s][t][0] = ns[t] * frac[lw][0];
                        pm.contrib[lw][s][t][1] = ns[t] * frac[lw][1];
                    }
                }
        }
    }

    // Decoupled per-path inference assuming fixed H=0 and expected other-path dosage = prior mean
    int V = P + C;
    Probabilities out(V);
    vector<unordered_map<int, int>> pw_local(P);
    for (int p = 0; p < P; ++p)
        for (int lw = 0; lw < (int)pmodels[p].touched_wins.size(); ++lw)
            pw_local[p][pmodels[p].touched_wins[lw]] = lw;

    // Initialize q(p) to prior, q(c) to prior; run 3 decoupled sweeps with H=0 ONLY!
    for (int p = 0; p < P; ++p) {
        out[p].resize(pmodels[p].n_states);
        double lz = lse(pmodels[p].log_prior);
        for (int s = 0; s < pmodels[p].n_states; ++s) out[p][s] = exp(pmodels[p].log_prior[s] - lz);
    }
    for (int c = 0; c < C; ++c) {
        double fl = g.chromosomes[c].flip, sw = g.phase_switch;
        out[P + c] = {(1 - fl) * (1 - sw), (1 - fl) * sw, fl * sw, fl * (1 - sw)};
    }

    const int H = 0; // BUG: ignores swap_prior!
    for (int it = 0; it < 5; ++it) {
        // Precompute expected dosage per window & path
        vector<array<array<double, 2>, 3>> exp_d(W);
        for (int w = 0; w < W; ++w) for (int t = 0; t < 3; ++t) exp_d[w][t] = base_d[w];
        for (int p = 0; p < P; ++p) {
            for (size_t lw = 0; lw < pmodels[p].touched_wins.size(); ++lw) {
                int w = pmodels[p].touched_wins[lw];
                for (int s = 0; s < pmodels[p].n_states; ++s)
                    for (int t = 0; t < 3; ++t) {
                        exp_d[w][t][0] += out[p][s] * pmodels[p].contrib[lw][s][t][0];
                        exp_d[w][t][1] += out[p][s] * pmodels[p].contrib[lw][s][t][1];
                    }
            }
        }
        // Update each path independently using expected other-path dosage and expected phase signs
        for (int p = 0; p < P; ++p) {
            vector<double> lp = pmodels[p].log_prior;
            for (size_t lw = 0; lw < pmodels[p].touched_wins.size(); ++lw) {
                int w = pmodels[p].touched_wins[lw];
                int ci = chr_to_idx[g.windows[w].chr];
                double pe1 = out[P + ci][2] + out[P + ci][3];
                double pl1 = out[P + ci][1] + out[P + ci][3];
                double se = 1.0 - 2.0 * pe1, sl = 1.0 - 2.0 * pl1;
                array<array<double, 2>, 3> other = exp_d[w];
                for (int s = 0; s < pmodels[p].n_states; ++s)
                    for (int t = 0; t < 3; ++t) {
                        other[t][0] -= out[p][s] * pmodels[p].contrib[lw][s][t][0];
                        other[t][1] -= out[p][s] * pmodels[p].contrib[lw][s][t][1];
                    }
                for (int s = 0; s < pmodels[p].n_states; ++s) {
                    double d10 = other[0][0] + pmodels[p].contrib[lw][s][0][0];
                    double d11 = other[0][1] + pmodels[p].contrib[lw][s][0][1];
                    double d20 = other[1][0] + pmodels[p].contrib[lw][s][1][0];
                    double d21 = other[1][1] + pmodels[p].contrib[lw][s][1][1];
                    double d30 = other[2][0] + pmodels[p].contrib[lw][s][2][0];
                    double d31 = other[2][1] + pmodels[p].contrib[lw][s][2][1];
                    const auto& ew = g.windows[w];
                    double x = d10 - 1.0, y = d11 - 1.0;
                    double rt = (ew.total - (x + y)) / ew.st;
                    double rc = (ew.contrast - se * (x - y)) / ew.sc;
                    lp[s] += -0.5 * (rt * rt + rc * rc);

                    double b20 = 2 * d10 - d20, b21 = 2 * d11 - d21, db = 1 + b20 + b21;
                    const auto& lb = g.late[w][H];
                    double rtb = (lb.total - log(db / 3.0)) / lb.st;
                    double rcb = (lb.contrast - sl * (b20 - b21) / db) / lb.sc;
                    lp[s] += -0.5 * (rtb * rtb + rcb * rcb);

                    double da = 1 + d30 + d31;
                    const auto& la = g.late[w][1 - H];
                    double rta = (la.total - log(da / 3.0)) / la.st;
                    double rca = (la.contrast - sl * (d30 - d31) / da) / la.sc;
                    lp[s] += -0.5 * (rta * rta + rca * rca);
                }
            }
            double lz = lse(lp);
            for (int s = 0; s < pmodels[p].n_states; ++s) out[p][s] = exp(lp[s] - lz);
        }
        // Update phases
        for (int c = 0; c < C; ++c) {
            double fl = g.chromosomes[c].flip, sw = g.phase_switch;
            vector<double> lp = {log((1 - fl) * (1 - sw)), log((1 - fl) * sw), log(fl * sw), log(fl * (1 - sw))};
            for (int w : wins_by_chr[c]) {
                double d10 = exp_d[w][0][0], d11 = exp_d[w][0][1];
                double d20 = exp_d[w][1][0], d21 = exp_d[w][1][1];
                double d30 = exp_d[w][2][0], d31 = exp_d[w][2][1];
                double x = d10 - 1, y = d11 - 1;
                double e0 = -0.5 * pow((g.windows[w].contrast - (x - y)) / g.windows[w].sc, 2);
                double e1 = -0.5 * pow((g.windows[w].contrast + (x - y)) / g.windows[w].sc, 2);
                double b20 = 2 * d10 - d20, b21 = 2 * d11 - d21, db = 1 + b20 + b21;
                double da = 1 + d30 + d31;
                double l0 = -0.5 * pow((g.late[w][H].contrast - (b20 - b21) / db) / g.late[w][H].sc, 2)
                            - 0.5 * pow((g.late[w][1 - H].contrast - (d30 - d31) / da) / g.late[w][1 - H].sc, 2);
                double l1 = -0.5 * pow((g.late[w][H].contrast + (b20 - b21) / db) / g.late[w][H].sc, 2)
                            - 0.5 * pow((g.late[w][1 - H].contrast + (d30 - d31) / da) / g.late[w][1 - H].sc, 2);
                lp[0] += e0 + l0; lp[1] += e0 + l1; lp[2] += e1 + l0; lp[3] += e1 + l1;
            }
            double lz = lse(lp);
            for (int k = 0; k < 4; ++k) out[P + c][k] = exp(lp[k] - lz);
        }
    }
    return out;
}
