#include "path.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <vector>

// Strong Competent Baseline #1: Full-model Damped Mean-Field Variational Inference (MFVI)
// Implements exact path.hpp traversal, exact base-proportion overlaps, exact site/phase priors,
// exact coupled quadratic expectations E[(T-(u+v))^2] and E[(D-s*(u-v))^2], and multiple restarts
// selecting the highest ELBO solution.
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

    vector<int> dim(P, 0), path_class(P, 0);
    vector<vector<double>> prior_p(P), log_prior_p(P);
    for (int pid = 0; pid < P; ++pid) {
        const path& p = g.paths[pid];
        if (p.is_circle) {
            path_class[pid] = 2; dim[pid] = 3;
            prior_p[pid] = {0.25, 0.5, 0.25};
        } else if (p.n_centromere == 1) {
            path_class[pid] = 0;
            int k = (int)path_sites[pid].size();
            dim[pid] = 2 * k;
            double sw = 0.0;
            for (int si : path_sites[pid]) sw += g.sites[si].weight;
            prior_p[pid].resize(2 * k);
            for (int i = 0; i < k; ++i) {
                double pr = 0.5 * g.sites[path_sites[pid][i]].weight / sw;
                prior_p[pid][2 * i] = pr;
                prior_p[pid][2 * i + 1] = pr;
            }
        } else {
            path_class[pid] = 1; dim[pid] = 2;
            prior_p[pid] = {0.5, 0.5};
        }
        log_prior_p[pid].resize(dim[pid]);
        for (int d = 0; d < dim[pid]; ++d) log_prior_p[pid][d] = log(prior_p[pid][d]);
    }

    vector<vector<int>> chr_ivs(C);
    for (int iv = 0; iv < N; ++iv) chr_ivs[chr_to_idx[g.intervals[iv].chr]].push_back(iv);

    struct WinTerm {
        int pid;
        vector<double> sum_uv;  // u + v
        vector<double> diff_uv; // u - v
    };
    struct WinData {
        int c;
        double total, contrast, w_t, w_c; // w_t = 0.5/st^2, w_c = 0.5/sc^2
        vector<WinTerm> terms;
    };
    vector<WinData> wdata(W);
    vector<vector<pair<int, int>>> path_wins(P);
    vector<vector<int>> chr_wins(C);

    for (int w = 0; w < W; ++w) {
        const Window& win = g.windows[w];
        int c = chr_to_idx[win.chr];
        double L = (double)(win.hi - win.lo + 1);
        wdata[w].c = c;
        wdata[w].total = win.total;
        wdata[w].contrast = win.contrast;
        wdata[w].w_t = 0.5 / (win.st * win.st);
        wdata[w].w_c = 0.5 / (win.sc * win.sc);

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
                uv.first.assign(dim[pid], 0.0);
                uv.second.assign(dim[pid], 0.0);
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
        for (auto& [pid, uv] : p_uv) {
            bool any_nz = false;
            WinTerm wt;
            wt.pid = pid;
            wt.sum_uv.resize(dim[pid]);
            wt.diff_uv.resize(dim[pid]);
            for (int d = 0; d < dim[pid]; ++d) {
                wt.sum_uv[d] = uv.first[d] + uv.second[d];
                wt.diff_uv[d] = uv.first[d] - uv.second[d];
                if (wt.sum_uv[d] != 0.0 || wt.diff_uv[d] != 0.0) any_nz = true;
            }
            if (any_nz) {
                int tidx = (int)wdata[w].terms.size();
                wdata[w].terms.push_back(move(wt));
                path_wins[pid].push_back({w, tidx});
            }
        }
        if (!wdata[w].terms.empty()) chr_wins[c].push_back(w);
    }

    // Run 6 deterministic restarts (prior, all normal, all flipped, alternating phase seeds)
    // and pick the highest ELBO solution!
    double best_elbo = -numeric_limits<double>::infinity();
    vector<vector<double>> best_qp;
    vector<double> best_qf;

    for (int restart = 0; restart < 6; ++restart) {
        vector<vector<double>> qp = prior_p;
        vector<double> qf(C);
        for (int c = 0; c < C; ++c) {
            if (restart == 0) qf[c] = g.chromosomes[c].flip;
            else if (restart == 1) qf[c] = 0.05;
            else if (restart == 2) qf[c] = 0.95;
            else if (restart == 3) qf[c] = (c % 2 == 0) ? 0.1 : 0.9;
            else if (restart == 4) qf[c] = (c % 2 == 0) ? 0.9 : 0.1;
            else qf[c] = ((c / 2) % 2 == 0) ? 0.15 : 0.85;
        }

        // Coordinate ascent MFVI
        for (int iter = 0; iter < 60; ++iter) {
            double max_diff = 0.0;
            // Update each path p
            for (int pid = 0; pid < P; ++pid) {
                vector<double> lp = log_prior_p[pid];
                for (auto [w, tidx] : path_wins[pid]) {
                    const auto& wd = wdata[w];
                    double es = 1.0 - 2.0 * qf[wd.c]; // E[s_c], note s_c^2 == 1
                    double mu_sum_other = 0.0, mu_diff_other = 0.0;
                    for (int j = 0; j < (int)wd.terms.size(); ++j) {
                        if (j == tidx) continue;
                        int op = wd.terms[j].pid;
                        for (int d = 0; d < dim[op]; ++d) {
                            mu_sum_other += qp[op][d] * wd.terms[j].sum_uv[d];
                            mu_diff_other += qp[op][d] * wd.terms[j].diff_uv[d];
                        }
                    }
                    const auto& term = wd.terms[tidx];
                    for (int d = 0; d < dim[pid]; ++d) {
                        double a = term.sum_uv[d];
                        double b = term.diff_uv[d];
                        // E[(T - (a + S_other))^2] up to const = a^2 + 2*a*(mu_sum_other - T)
                        double et = a * a + 2.0 * a * (mu_sum_other - wd.total);
                        // E[(D - s*(b + D_other))^2] up to const = b^2 + 2*b*mu_diff_other - 2*D*es*b
                        double ec = b * b + 2.0 * b * mu_diff_other - 2.0 * wd.contrast * es * b;
                        lp[d] -= (wd.w_t * et + wd.w_c * ec);
                    }
                }
                double m = *max_element(lp.begin(), lp.end());
                double s = 0.0;
                vector<double> np(dim[pid]);
                for (int d = 0; d < dim[pid]; ++d) { np[d] = exp(lp[d] - m); s += np[d]; }
                for (int d = 0; d < dim[pid]; ++d) {
                    np[d] /= s;
                    double upd = 0.6 * np[d] + 0.4 * qp[pid][d];
                    max_diff = max(max_diff, fabs(upd - qp[pid][d]));
                    qp[pid][d] = upd;
                }
            }
            // Update each chromosome phase c
            for (int c = 0; c < C; ++c) {
                double fl = g.chromosomes[c].flip;
                double ll0 = log(1.0 - fl);
                double ll1 = log(fl);
                for (int w : chr_wins[c]) {
                    const auto& wd = wdata[w];
                    double mu_diff = 0.0;
                    for (const auto& term : wd.terms) {
                        int op = term.pid;
                        for (int d = 0; d < dim[op]; ++d) mu_diff += qp[op][d] * term.diff_uv[d];
                    }
                    // Linear term in s_c: +2 * w_c * contrast * s_c * mu_diff
                    ll0 += 2.0 * wd.w_c * wd.contrast * mu_diff;
                    ll1 -= 2.0 * wd.w_c * wd.contrast * mu_diff;
                }
                double m = max(ll0, ll1);
                double p1 = exp(ll1 - m) / (exp(ll0 - m) + exp(ll1 - m));
                double upd = 0.6 * p1 + 0.4 * qf[c];
                max_diff = max(max_diff, fabs(upd - qf[c]));
                qf[c] = upd;
            }
            if (max_diff < 1e-9) break;
        }

        // Compute ELBO
        double elbo = 0.0;
        for (int pid = 0; pid < P; ++pid) {
            for (int d = 0; d < dim[pid]; ++d) {
                if (qp[pid][d] > 1e-300) elbo += qp[pid][d] * (log_prior_p[pid][d] - log(qp[pid][d]));
            }
        }
        for (int c = 0; c < C; ++c) {
            double fl = g.chromosomes[c].flip;
            double q0 = 1.0 - qf[c], q1 = qf[c];
            if (q0 > 1e-300) elbo += q0 * (log(1.0 - fl) - log(q0));
            if (q1 > 1e-300) elbo += q1 * (log(fl) - log(q1));
        }
        for (int w = 0; w < W; ++w) {
            const auto& wd = wdata[w];
            if (wd.terms.empty()) continue;
            double es = 1.0 - 2.0 * qf[wd.c];
            double mu_s = 0.0, var_s = 0.0, mu_d = 0.0, var_d = 0.0;
            for (const auto& term : wd.terms) {
                int op = term.pid;
                double m1 = 0.0, m2 = 0.0, d1 = 0.0, d2 = 0.0;
                for (int d = 0; d < dim[op]; ++d) {
                    m1 += qp[op][d] * term.sum_uv[d];
                    m2 += qp[op][d] * term.sum_uv[d] * term.sum_uv[d];
                    d1 += qp[op][d] * term.diff_uv[d];
                    d2 += qp[op][d] * term.diff_uv[d] * term.diff_uv[d];
                }
                mu_s += m1; var_s += max(0.0, m2 - m1 * m1);
                mu_d += d1; var_d += max(0.0, d2 - d1 * d1);
            }
            double et = (wd.total - mu_s) * (wd.total - mu_s) + var_s;
            double ec = wd.contrast * wd.contrast - 2.0 * wd.contrast * es * mu_d + mu_d * mu_d + var_d;
            elbo -= (wd.w_t * et + wd.w_c * ec);
        }
        if (elbo > best_elbo) {
            best_elbo = elbo;
            best_qp = move(qp);
            best_qf = move(qf);
        }
    }

    Probabilities out(P + C);
    for (int pid = 0; pid < P; ++pid) out[pid] = move(best_qp[pid]);
    for (int c = 0; c < C; ++c) out[P + c] = {1.0 - best_qf[c], best_qf[c]};
    return out;
}
