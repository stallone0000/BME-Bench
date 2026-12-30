// Control 4 (Round 1): STRONG COMPETENT BASELINE — Exact 3-division physics + Damped Mean-Field VI (CAVI)
// Bug-free, complete C++17 implementation of:
//   - exact bridge fold-back inversions (R + reverse(V), 64-bit safe, increasing & decreasing traversal)
//   - exact u=2 linear acentric (10 states) and u=1 G1 circle (35 states) priors & dosages
//   - exact partial-interval window overlaps
//   - exact early + late (log depth + 1-copy background + phased contrast) Gaussian likelihoods
//   - exact outer global H mixture (ELBO-weighted over H in {0, 1})
// Approximates the coupled joint posterior P(z, phi | Y, H) via 25 iterations of damped
// Mean-Field Variational Inference (exact expectation E_{q_{-i}}[log P(Y | z, phi, H)] over factor scopes!).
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
    out.reserve(arm.size() + V.size());
    for (int i = (int)V.size() - 1; i >= 0; --i) {
        Seg s = V[i]; s.dir = -s.dir; out.push_back(s);
    }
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

struct Factor {
    vector<int> vars; // sorted: path vars..., P + chr
    vector<int> dims;
    vector<double> logp;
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
                    auto a1 = apply_fold(arm0, sb[i], b1);
                    int64_t c2 = (total_len(a1) * g.q2) / 100;
                    for (int b2 = 0; b2 < 2; ++b2) {
                        auto a2 = apply_fold(a1, c2, b2);
                        int64_t c3 = (total_len(a2) * g.q3) / 100;
                        for (int b3 = 0; b3 < 2; ++b3) {
                            int st = 8 * i + 4 * b1 + 2 * b2 + b3;
                            pm.log_prior[st] = lp;
                            auto a3 = apply_fold(a2, c3, b3);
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

    const int V = P + C;
    vector<int> dims(V);
    vector<vector<double>> log_priors(V);
    for (int p = 0; p < P; ++p) { dims[p] = pmodels[p].n_states; log_priors[p] = pmodels[p].log_prior; }
    for (int c = 0; c < C; ++c) {
        dims[P + c] = 4;
        double fl = g.chromosomes[c].flip, sw = g.phase_switch;
        log_priors[P + c] = {log((1 - fl) * (1 - sw)), log((1 - fl) * sw), log(fl * sw), log(fl * (1 - sw))};
    }

    vector<unordered_map<int, int>> pw_local(P);
    for (int p = 0; p < P; ++p)
        for (int lw = 0; lw < (int)pmodels[p].touched_wins.size(); ++lw)
            pw_local[p][pmodels[p].touched_wins[lw]] = lw;

    map<vector<int>, vector<int>> scope_to_wins;
    for (int w = 0; w < W; ++w) {
        if (win_paths[w].empty()) continue;
        vector<int> sc = win_paths[w];
        sort(sc.begin(), sc.end());
        sc.push_back(P + chr_to_idx[g.windows[w].chr]);
        scope_to_wins[sc].push_back(w);
    }

    array<double, 2> elboH = {log(1.0 - g.swap_prior), log(g.swap_prior)};
    array<vector<vector<double>>, 2> qH;

    for (int H = 0; H < 2; ++H) {
        // Build exact factor log-likelihood tables
        vector<Factor> factors;
        vector<vector<int>> var_factors(V);
        for (const auto& [sc, wlist] : scope_to_wins) {
            int k_paths = (int)sc.size() - 1;
            Factor f; f.vars = sc;
            int tot_p = 1;
            for (int v : sc) { f.dims.push_back(dims[v]); if (v < P) tot_p *= dims[v]; }
            f.logp.assign(tot_p * 4, 0.0);
            int nw = (int)wlist.size();
            vector<vector<int>> lws(nw, vector<int>(k_paths));
            for (int wi = 0; wi < nw; ++wi)
                for (int pi = 0; pi < k_paths; ++pi) lws[wi][pi] = pw_local[sc[pi]][wlist[wi]];
            vector<int> pidx(k_paths, 0);
            for (int combo = 0; combo < tot_p; ++combo) {
                double e0 = 0, e1 = 0, l0 = 0, l1 = 0;
                for (int wi = 0; wi < nw; ++wi) {
                    int w = wlist[wi];
                    double d10 = base_d[w][0], d11 = base_d[w][1], d20 = base_d[w][0], d21 = base_d[w][1], d30 = base_d[w][0], d31 = base_d[w][1];
                    for (int pi = 0; pi < k_paths; ++pi) {
                        const auto& arr = pmodels[sc[pi]].contrib[lws[wi][pi]][pidx[pi]];
                        d10 += arr[0][0]; d11 += arr[0][1];
                        d20 += arr[1][0]; d21 += arr[1][1];
                        d30 += arr[2][0]; d31 += arr[2][1];
                    }
                    const auto& ew = g.windows[w];
                    double x = d10 - 1, y = d11 - 1;
                    double lt = -0.5 * pow((ew.total - (x + y)) / ew.st, 2);
                    e0 += lt - 0.5 * pow((ew.contrast - (x - y)) / ew.sc, 2);
                    e1 += lt - 0.5 * pow((ew.contrast + (x - y)) / ew.sc, 2);

                    double b20 = 2 * d10 - d20, b21 = 2 * d11 - d21, db = 1 + b20 + b21;
                    const auto& lb = g.late[w][H];
                    double ltb = -0.5 * pow((lb.total - log(db / 3.0)) / lb.st, 2);
                    l0 += ltb - 0.5 * pow((lb.contrast - (b20 - b21) / db) / lb.sc, 2);
                    l1 += ltb - 0.5 * pow((lb.contrast + (b20 - b21) / db) / lb.sc, 2);

                    double da = 1 + d30 + d31;
                    const auto& la = g.late[w][1 - H];
                    double lta = -0.5 * pow((la.total - log(da / 3.0)) / la.st, 2);
                    l0 += lta - 0.5 * pow((la.contrast - (d30 - d31) / da) / la.sc, 2);
                    l1 += lta - 0.5 * pow((la.contrast + (d30 - d31) / da) / la.sc, 2);
                }
                int base = combo * 4;
                f.logp[base + 0] = e0 + l0; f.logp[base + 1] = e0 + l1;
                f.logp[base + 2] = e1 + l0; f.logp[base + 3] = e1 + l1;
                for (int d = k_paths - 1; d >= 0; --d) { if (++pidx[d] < dims[sc[d]]) break; pidx[d] = 0; }
            }
            int fid = (int)factors.size();
            for (int v : sc) var_factors[v].push_back(fid);
            factors.push_back(std::move(f));
        }

        // Initialize q(v) to prior
        vector<vector<double>> q(V);
        for (int v = 0; v < V; ++v) {
            q[v].resize(dims[v]);
            double lz = lse(log_priors[v]);
            for (int s = 0; s < dims[v]; ++s) q[v][s] = exp(log_priors[v][s] - lz);
        }

        // 25 sweeps of damped Mean-Field Coordinate Ascent VI
        for (int it = 0; it < 25; ++it) {
            double damp = (it < 10) ? 0.6 : 0.85;
            for (int v = 0; v < V; ++v) {
                vector<double> nat = log_priors[v];
                for (int fid : var_factors[v]) {
                    const auto& f = factors[fid];
                    int k = (int)f.vars.size();
                    int vpos = (int)(lower_bound(f.vars.begin(), f.vars.end(), v) - f.vars.begin());
                    vector<int> idx(k, 0);
                    int n_tot = (int)f.logp.size();
                    for (int flat = 0; flat < n_tot; ++flat) {
                        double w = 1.0;
                        for (int d = 0; d < k; ++d) if (d != vpos) w *= q[f.vars[d]][idx[d]];
                        if (w > 0.0) nat[idx[vpos]] += w * f.logp[flat];
                        for (int d = k - 1; d >= 0; --d) { if (++idx[d] < f.dims[d]) break; idx[d] = 0; }
                    }
                }
                double lz = lse(nat);
                double ssum = 0.0;
                for (int s = 0; s < dims[v]; ++s) {
                    double nq = exp(nat[s] - lz);
                    q[v][s] = damp * nq + (1.0 - damp) * q[v][s];
                    ssum += q[v][s];
                }
                for (double& x : q[v]) x /= ssum;
            }
        }

        // Compute exact ELBO for H
        double elbo = 0.0;
        for (int v = 0; v < V; ++v) {
            for (int s = 0; s < dims[v]; ++s) {
                if (q[v][s] > 1e-300) elbo += q[v][s] * (log_priors[v][s] - log(q[v][s]));
            }
        }
        for (const auto& f : factors) {
            int k = (int)f.vars.size();
            vector<int> idx(k, 0);
            int n_tot = (int)f.logp.size();
            for (int flat = 0; flat < n_tot; ++flat) {
                double w = 1.0;
                for (int d = 0; d < k; ++d) w *= q[f.vars[d]][idx[d]];
                if (w > 0.0) elbo += w * f.logp[flat];
                for (int d = k - 1; d >= 0; --d) { if (++idx[d] < f.dims[d]) break; idx[d] = 0; }
            }
        }
        elboH[H] += elbo;
        qH[H] = std::move(q);
    }

    double mW = max(elboH[0], elboH[1]);
    double w0 = exp(elboH[0] - mW), w1 = exp(elboH[1] - mW);
    double pH0 = w0 / (w0 + w1), pH1 = w1 / (w0 + w1);

    Probabilities out(V);
    for (int v = 0; v < V; ++v) {
        out[v].resize(dims[v]);
        double s = 0.0;
        for (int k = 0; k < dims[v]; ++k) {
            out[v][k] = pH0 * qH[0][v][k] + pH1 * qH[1][v][k];
            s += out[v][k];
        }
        for (double& x : out[v]) x /= s;
    }
    return out;
}
