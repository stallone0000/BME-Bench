#include "clean_path.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace verifier {

struct Seg {
    int chr, hap;
    int64_t lo, hi;
    int dir;
};

static vector<Seg> apply_fold(const vector<Seg>& arm, int64_t b, int bit) {
    if (arm.empty()) return {};
    vector<Seg> U, V;
    int64_t rem = b;
    for (const auto& s : arm) {
        int64_t len = s.hi - s.lo + 1;
        if (rem >= len) {
            U.push_back(s);
            rem -= len;
        } else if (rem > 0) {
            if (s.dir == 1) {
                U.push_back({s.chr, s.hap, s.lo, s.lo + rem - 1, 1});
                V.push_back({s.chr, s.hap, s.lo + rem, s.hi, 1});
            } else {
                U.push_back({s.chr, s.hap, s.hi - rem + 1, s.hi, -1});
                V.push_back({s.chr, s.hap, s.lo, s.hi - rem, -1});
            }
            rem = 0;
        } else {
            V.push_back(s);
        }
    }
    if (bit == 0) return U;
    vector<Seg> out = arm;
    out.reserve(arm.size() + V.size());
    for (int i = (int)V.size() - 1; i >= 0; --i) {
        Seg s = V[i];
        s.dir = -s.dir;
        out.push_back(s);
    }
    return out;
}

static int64_t total_len(const vector<Seg>& v) {
    int64_t s = 0;
    for (const auto& x : v) s += (x.hi - x.lo + 1);
    return s;
}

struct AcState {
    int n1, n2, n3;
    double prob;
};

static double binom_p(int n, int k) {
    return exp(lgamma(n + 1.0) - lgamma(k + 1.0) - lgamma(n - k + 1.0) - n * log(2.0));
}

static vector<AcState> make_ac_states(int u) {
    vector<AcState> res;
    int m0 = 2 / u;
    for (int k1 = 0; k1 <= m0; ++k1) {
        double p1 = binom_p(m0, k1);
        for (int k2 = 0; k2 <= 2 * k1; ++k2) {
            double p2 = p1 * binom_p(2 * k1, k2);
            for (int k3 = 0; k3 <= 2 * k2; ++k3) {
                double p3 = p2 * binom_p(2 * k2, k3);
                res.push_back({k1 * u, k2 * u, k3 * u, p3});
            }
        }
    }
    return res;
}

using Marks = array<int,3>;
struct CallTruth {
    map<pair<int,int>,vector<Marks>> signal;
    Genome g;
    vector<pair<int, int>> joins;
    vector<int> path_class; // 0=bridge, 1=linear, 2=circle
    vector<int> row_sizes;  // expected row sizes (P paths + C chrs)
    vector<int> true_path_state;
    vector<int> true_phase;
    int true_H;
    vector<array<array<double, 2>, 3>> true_d;
    vector<array<double, 2>> base_d;
    vector<vector<int>> touched_wins;
    vector<vector<vector<array<array<double, 2>, 3>>>> contrib;
};

static double randu(mt19937_64& rng, double a, double b) {
    return uniform_real_distribution<double>(a, b)(rng);
}
static int randi(mt19937_64& rng, int a, int b) {
    return uniform_int_distribution<int>(a, b)(rng);
}
static double randn(mt19937_64& rng) {
    return normal_distribution<double>(0.0, 1.0)(rng);
}
static int sample_cat(mt19937_64& rng, const vector<double>& probs) {
    double u = randu(rng, 0.0, 1.0);
    double acc = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (u <= acc || i + 1 == probs.size()) return (int)i;
    }
    return (int)probs.size() - 1;
}

struct PanelCfg {
    string name;
    string key;
    int c_min, c_max;
    double flip_lo, flip_hi;
    double sw_lo, sw_hi;
    double swap_lo, swap_hi;
    int q_lo, q_hi;
    int sites_lo, sites_hi;
    double b_ste, b_stl;
    double l_ste, l_stl;
    double c_ste, c_stl;
    double sc_e, sc_l;
    int br_wins;
    int mode; // 0=Inversions, 1=Translocation, 2=HomologCancel, 3=Circles, 4=MultiChr, 5=Mixed
};

static const double CEIL[7][5] = {
    {0.5002632, 0.0923321, 0.2532423, 0.1779754, 0.0023776},
    {0.5031826, 0.0898398, 0.2752348, 0.1721304, 0.0030236},
    {0.5701118, 0.1156783, 0.2728509, 0.1275391, 0.0033093},
    {0.4374870, 0.0630870, 0.2156857, 0.2711441, 0.0013540},
    {0.5408919, 0.0901553, 0.3195950, 0.1419491, 0.0033640},
    {0.5079255, 0.1055429, 0.2544186, 0.1841193, 0.0017540},
    {0.4718124, 0.0951938, 0.1967727, 0.1815851, 0.0016012},
};

static const vector<PanelCfg>& get_panel_cfgs() {
    static const vector<PanelCfg> cfgs = {
        {"Inversions", "inversions", 1, 2,  0.22, 0.45,  0.18, 0.38,  0.25, 0.75,  22, 76,  2, 3,
         0.52, 0.215,  0.59, 0.225,  0.70, 0.278,  2.42, 0.83,  2, 0},
        {"Translocation relay", "translocation_relay", 3, 4,  0.20, 0.42,  0.15, 0.35,  0.25, 0.75,  20, 75,  2, 3,
         0.59, 0.26,   0.91, 0.37,   0.68, 0.28,   1.52, 0.42,  1, 1},
        {"Homolog cancellation", "homolog_cancellation", 2, 3,  0.34, 0.50,  0.40, 0.50,  0.20, 0.35,  20, 75,  1, 2,
         0.74, 0.192,  0.94, 0.266,  0.76, 0.218,  2.70, 0.17,  2, 2},
        {"Circles", "circles", 1, 2,  0.22, 0.45,  0.18, 0.38,  0.25, 0.75,  20, 75,  2, 3,
         0.37, 0.15,   0.69, 0.25,   0.64, 0.255,  1.96, 0.63,  2, 3},
        {"Multiple chromosomes", "multiple_chromosomes", 4, 6,  0.24, 0.46,  0.20, 0.42,  0.35, 0.65,  18, 78,  2, 3,
         0.355, 0.152, 0.72, 0.282,  0.78, 0.32,   2.04, 0.66,  2, 4},
        {"Mixed", "mixed", 2, 4,  0.22, 0.44,  0.18, 0.40,  0.25, 0.75,  18, 78,  1, 3,
         0.385, 0.158, 0.66, 0.252,  0.64, 0.269,  2.10, 0.66,  2, 5},
    };
    return cfgs;
}

static uint64_t panel_seed(int panel_idx) {
    return 0xc97324c768ecb472ULL + (uint64_t)panel_idx * 1000003ULL;
}

static void finalize_truth_and_obs(mt19937_64& rng, CallTruth& ct, double outlier_mult = 1.0) {
    Genome& g = ct.g;
    int C = (int)g.chromosomes.size();
    int P = (int)g.paths.size();
    int W = (int)g.windows.size();

    array<int, 23> chr_to_idx;
    chr_to_idx.fill(-1);
    for (int c = 0; c < C; ++c) chr_to_idx[g.chromosomes[c].id] = c;

    vector<vector<int>> wins_by_chr(C);
    for (int w = 0; w < W; ++w) wins_by_chr[chr_to_idx[g.windows[w].chr]].push_back(w);

    vector<vector<int>> sites_by_path(P);
    for (int si = 0; si < (int)g.sites.size(); ++si) {
        int pid = g.bp[2 * g.sites[si].interval].path_ID;
        sites_by_path[pid].push_back(si);
    }

    static const vector<AcState> lin_states = make_ac_states(2);
    static const vector<AcState> cir_states = make_ac_states(1);

    // One tagged arm, one linear product and a third distinct derivative.
    // Pool selection depends on geometry alone. Keep a separate truth table
    // for each probe, including repeated occurrences along reversed walks.
    g.pools.clear();
    vector<array<vector<int>,3>> groups(C);
    for(const path& p:g.paths) {
        int iv=p.nodes[0]/2;
        if(p.n_centromere) for(int k=0;k<(int)p.nodes.size();k+=2)
            if(g.edges[p.nodes[k]/2].is_centromeric) iv=p.nodes[k]/2;
        groups[chr_to_idx[g.intervals[iv].chr]][p.n_centromere?0:p.is_circle?2:1].push_back(p.id);
    }
    ct.signal.clear();
    vector<vector<Probe>> tag(P);
    for(auto& group:groups) {
        for(auto& ids:group) shuffle(ids.begin(),ids.end(),rng);
        if(group[0].size()<2 || group[1].empty()) continue;
        bool duplex=group[1].size()>1 && !group[2].empty() && randi(rng,0,1);
        int third=(group[2].empty() || (!duplex && randi(rng,0,1))) ?group[0][1]:group[2][0];
        array<int,3> ids{group[0][0],group[1][0],third};
        for(int pass=0;pass<=int(duplex);pass++) {
            if(pass) ids={group[0][0],group[1][1],group[0][1]};
            shuffle(ids.begin(),ids.end(),rng);
            Pool pool{};
            for(int j=0;j<3;j++) {
                const auto& path=g.paths[ids[j]];
                vector<Probe> candidates;
                bool arm=!path.n_centromere;
                for(int k=0;k<(int)path.nodes.size();k+=2) {
                    int v=path.nodes[k], i=v/2;
                    auto [c,h,l,r]=g.intervals[i];
                    if(g.edges[i].is_centromeric){
                        arm=true;
                        if(v%2) r=CENT_STARTS[c]-1;
                        else l=CENT_ENDS[c]+1;
                    }
                    if(arm && l<=r) candidates.push_back({i,randi(rng,l,r)});
                }
                pool.probe[j]=candidates.at(randi(rng,0,(int)candidates.size()-1));
                auto& site=pool.probe[j];
                if(!tag[path.id].empty() && tag[path.id][0].interval==site.interval && tag[path.id][0].pos==site.pos) {
                    auto iv=g.intervals[site.interval];
                    int a=iv.lo,b=iv.hi;
                    if(g.edges[site.interval].is_centromeric) {
                        if(site.pos<CENT_STARTS[iv.chr]) b=CENT_STARTS[iv.chr]-1;
                        else a=CENT_ENDS[iv.chr]+1;
                    }
                    site.pos=site.pos==a?b:a;
                }
                tag[path.id].push_back(site);
            }
            g.pools.push_back(pool);
        }
    }
    assert(!g.pools.empty());
    ct.path_class.resize(P);
    ct.row_sizes.resize(P + C);
    ct.base_d.assign(W, {0.0, 0.0});
    ct.touched_wins.assign(P, {});
    ct.contrib.assign(P, {});
    ct.true_path_state.resize(P);

    for (int pid = 0; pid < P; ++pid) {
        const path& p = g.paths[pid];
        int n_iv = (int)p.nodes.size() / 2;
        if (!p.is_circle && p.n_centromere == 1) {
            assert(p.type == PTEL);
            ct.path_class[pid] = 0;
            vector<int> iv_ids(n_iv), iv_dirs(n_iv);
            int kc = -1;
            for (int k = 0; k < n_iv; ++k) {
                int u = p.nodes[2 * k];
                int eid = p.edges[2 * k];
                iv_ids[k] = eid;
                iv_dirs[k] = (u == 2 * eid) ? 1 : -1;
                if (g.edges[eid].is_centromeric) kc = k;
            }
            assert(kc >= 0);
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
                int ci = chr_to_idx[seg.chr];
                for (int w : wins_by_chr[ci]) {
                    int64_t ov_lo = max<int64_t>(seg.lo, g.windows[w].lo);
                    int64_t ov_hi = min<int64_t>(seg.hi, g.windows[w].hi);
                    if (ov_lo <= ov_hi) {
                        double wlen = (double)(g.windows[w].hi - g.windows[w].lo + 1);
                        ct.base_d[w][seg.hap] += (double)(ov_hi - ov_lo + 1) / wlen;
                    }
                }
            }
            vector<int> win_to_local(W, -1);
            for (const auto& seg : arm0) {
                int ci = chr_to_idx[seg.chr];
                for (int w : wins_by_chr[ci]) {
                    int64_t ov_lo = max<int64_t>(seg.lo, g.windows[w].lo);
                    int64_t ov_hi = min<int64_t>(seg.hi, g.windows[w].hi);
                    if (ov_lo <= ov_hi && win_to_local[w] == -1) {
                        win_to_local[w] = (int)ct.touched_wins[pid].size();
                        ct.touched_wins[pid].push_back(w);
                    }
                }
            }

            const auto& psites = sites_by_path[pid];
            int ks = (int)psites.size();
            assert(ks >= 1 && ks <= 4);
            int n_states = 8 * ks;
            ct.row_sizes[pid] = n_states;
            for(auto q:tag[pid]) ct.signal[{q.interval,q.pos}].resize(n_states);
            double wsum = 0.0;
            for (int si : psites) wsum += g.sites[si].weight;
            vector<double> priors(n_states);
            vector<int64_t> site_b(ks, 0);
            for (int i = 0; i < ks; ++i) {
                const auto& st = g.sites[psites[i]];
                int64_t cum = 0;
                bool found = false;
                for (int k = kc; k < n_iv; ++k) {
                    int eid = iv_ids[k];
                    const auto& iv = g.intervals[eid];
                    const auto& ch = g.chromosomes[chr_to_idx[iv.chr]];
                    int d = iv_dirs[k];
                    if (k == kc) {
                        if (d == 1) {
                            if (st.interval == eid) { site_b[i] = (int64_t)st.after - ch.last; found = true; break; }
                            cum += max<int64_t>(0, (int64_t)iv.hi - ch.last);
                        } else {
                            if (st.interval == eid) { site_b[i] = (int64_t)(ch.first - 1) - st.after; found = true; break; }
                            cum += max<int64_t>(0, (int64_t)ch.first - iv.lo);
                        }
                    } else {
                        if (st.interval == eid) {
                            site_b[i] = cum + (d == 1 ? ((int64_t)st.after - iv.lo + 1) : ((int64_t)iv.hi - st.after));
                            found = true;
                            break;
                        }
                        cum += (int64_t)iv.hi - iv.lo + 1;
                    }
                }
                assert(found && site_b[i] >= 0 && site_b[i] <= total_len(arm0));
            }

            int n_tw = (int)ct.touched_wins[pid].size();
            ct.contrib[pid].assign(n_tw, vector<array<array<double, 2>, 3>>(n_states));
            for (int lw = 0; lw < n_tw; ++lw)
                for (int s = 0; s < n_states; ++s)
                    for (int t = 0; t < 3; ++t) ct.contrib[pid][lw][s][t] = {0.0, 0.0};

            auto add_arm = [&](const vector<Seg>& arm, int s, int t_idx) {
                for (const auto& seg : arm) {
                    for(auto probe:tag[pid])
                    if(probe.interval>=0 && seg.lo<=probe.pos && probe.pos<=seg.hi) {
                        auto iv=g.intervals[probe.interval];
                        if(iv.chr==seg.chr && iv.hap==seg.hap) ct.signal[{probe.interval,probe.pos}][s][t_idx]++;
                    }
                    int ci = chr_to_idx[seg.chr];
                    for (int w : wins_by_chr[ci]) {
                        int lw = win_to_local[w];
                        if (lw < 0) continue;
                        int64_t ov_lo = max<int64_t>(seg.lo, g.windows[w].lo);
                        int64_t ov_hi = min<int64_t>(seg.hi, g.windows[w].hi);
                        if (ov_lo <= ov_hi) {
                            double wlen = (double)(g.windows[w].hi - g.windows[w].lo + 1);
                            ct.contrib[pid][lw][s][t_idx][seg.hap] += (double)(ov_hi - ov_lo + 1) / wlen;
                        }
                    }
                }
            };

            for (int i = 0; i < ks; ++i) {
                double p_s = (g.sites[psites[i]].weight / wsum) / 8.0;
                for (int b1 = 0; b1 < 2; ++b1) {
                    auto arm1 = apply_fold(arm0, site_b[i], b1);
                    int64_t L1 = total_len(arm1);
                    int64_t cut2 = (L1 * g.q2) / 100;
                    int64_t old=total_len(arm0);
                    bool healed=b1 && abs(old-cut2)<=L1/4;
                    if(healed) cut2=old;
                    for (int b2 = 0; b2 < 2; ++b2) {
                        auto arm2 = apply_fold(arm1, cut2, b2);
                        int64_t L2 = total_len(arm2);
                        int64_t cut3 = (L2 * g.q3) / 100;
                        vector<int64_t> scars;
                        if(b2) scars.push_back(L1);
                        if(b1 && (b2 || old<cut2)) scars.push_back(old);
                        if(b1 && b2 && old>cut2) scars.push_back(2*L1-old);
                        pair<int64_t,int64_t> best{L2/4+1,0};
                        for(auto j:scars) best=min(best,make_pair(abs(j-cut3),j));
                        if(best.first<=L2/4) cut3=best.second;
                        for (int b3 = 0; b3 < 2; ++b3) {
                            int st_idx = 8 * i + 4 * b1 + 2 * b2 + b3;
                            priors[st_idx] = p_s;
                            auto arm3 = healed ? arm2 : apply_fold(arm2, cut3, b3);
                            add_arm(arm1, st_idx, 0);
                            add_arm(arm2, st_idx, 1);
                            add_arm(arm3, st_idx, 2);
                        }
                    }
                }
            }
            ct.true_path_state[pid] = sample_cat(rng, priors);
        } else {
            bool is_cir = p.is_circle;
            assert(p.n_centromere == 0);
            if (!is_cir) assert(p.type == NONTEL || p.type == PTEL);
            ct.path_class[pid] = is_cir ? 2 : 1;
            const auto& states = is_cir ? cir_states : lin_states;
            int n_states = (int)states.size();
            ct.row_sizes[pid] = n_states;
            for(auto q:tag[pid]) ct.signal[{q.interval,q.pos}].resize(n_states);
            vector<double> priors(n_states);
            for (int s = 0; s < n_states; ++s) {
                priors[s] = states[s].prob;
                for(auto q:tag[pid]) ct.signal[{q.interval,q.pos}][s]={states[s].n1,states[s].n2,states[s].n3};
            }
            ct.true_path_state[pid] = sample_cat(rng, priors);

            vector<int> win_to_local(W, -1);
            vector<array<double, 2>> frac;
            for (int k = 0; k < n_iv; ++k) {
                int eid = p.edges[2 * k];
                const auto& iv = g.intervals[eid];
                int ci = chr_to_idx[iv.chr];
                for (int w : wins_by_chr[ci]) {
                    int64_t ov_lo = max<int64_t>(iv.lo, g.windows[w].lo);
                    int64_t ov_hi = min<int64_t>(iv.hi, g.windows[w].hi);
                    if (ov_lo <= ov_hi) {
                        if (win_to_local[w] == -1) {
                            win_to_local[w] = (int)ct.touched_wins[pid].size();
                            ct.touched_wins[pid].push_back(w);
                            frac.push_back({0.0, 0.0});
                        }
                        double wlen = (double)(g.windows[w].hi - g.windows[w].lo + 1);
                        frac[win_to_local[w]][iv.hap] += (double)(ov_hi - ov_lo + 1) / wlen;
                    }
                }
            }
            int n_tw = (int)ct.touched_wins[pid].size();
            ct.contrib[pid].assign(n_tw, vector<array<array<double, 2>, 3>>(n_states));
            for (int lw = 0; lw < n_tw; ++lw) {
                for (int s = 0; s < n_states; ++s) {
                    int ns[3] = {states[s].n1, states[s].n2, states[s].n3};
                    for (int t = 0; t < 3; ++t) {
                        ct.contrib[pid][lw][s][t][0] = ns[t] * frac[lw][0];
                        ct.contrib[pid][lw][s][t][1] = ns[t] * frac[lw][1];
                    }
                }
            }
        }
    }
    for (int c = 0; c < C; ++c) ct.row_sizes[P + c] = 4;

    ct.true_phase.resize(C);
    for (int c = 0; c < C; ++c) {
        int e = (randu(rng, 0.0, 1.0) < g.chromosomes[c].flip) ? 1 : 0;
        int l = (randu(rng, 0.0, 1.0) < g.phase_switch) ? (1 - e) : e;
        ct.true_phase[c] = 2 * e + l;
    }
    ct.true_H = (randu(rng, 0.0, 1.0) < g.swap_prior) ? 1 : 0;

    for(auto& pool:g.pools) for(auto probe:pool.probe) {
        int id=g.bp[2*probe.interval].path_ID;
        auto x=ct.signal.at({probe.interval,probe.pos})[ct.true_path_state[id]];
        pool.early+=x[0];
        pool.slot[ct.true_H]+=2*x[0]-x[1];
        pool.slot[1-ct.true_H]+=x[2];
    }
    ct.true_d.resize(W);
    for (int w = 0; w < W; ++w)
        for (int t = 0; t < 3; ++t) ct.true_d[w][t] = ct.base_d[w];
    for (int pid = 0; pid < P; ++pid) {
        int s = ct.true_path_state[pid];
        for (size_t lw = 0; lw < ct.touched_wins[pid].size(); ++lw) {
            int w = ct.touched_wins[pid][lw];
            for (int t = 0; t < 3; ++t) {
                ct.true_d[w][t][0] += ct.contrib[pid][lw][s][t][0];
                ct.true_d[w][t][1] += ct.contrib[pid][lw][s][t][1];
            }
        }
    }

    for (int w = 0; w < W; ++w) {
        int ci = chr_to_idx[g.windows[w].chr];
        int e = ct.true_phase[ci] / 2;
        int l = ct.true_phase[ci] % 2;
        double sgn_e = (e == 0) ? 1.0 : -1.0;
        double sgn_l = (l == 0) ? 1.0 : -1.0;

        double x = ct.true_d[w][0][0] - 1.0;
        double y = ct.true_d[w][0][1] - 1.0;
        g.windows[w].total = (x + y) + g.windows[w].st * randn(rng) * outlier_mult;
        g.windows[w].contrast = sgn_e * (x - y) + g.windows[w].sc * randn(rng) * outlier_mult;

        double b20 = 2.0 * ct.true_d[w][0][0] - ct.true_d[w][1][0];
        double b21 = 2.0 * ct.true_d[w][0][1] - ct.true_d[w][1][1];
        double db = 1.0 + b20 + b21;
        auto& sb = g.late[w][ct.true_H];
        sb.total = log(db / 3.0) + sb.st * randn(rng) * outlier_mult;
        sb.contrast = sgn_l * (b20 - b21) / db + sb.sc * randn(rng) * outlier_mult;

        double a30 = ct.true_d[w][2][0];
        double a31 = ct.true_d[w][2][1];
        double da = 1.0 + a30 + a31;
        auto& sa = g.late[w][1 - ct.true_H];
        sa.total = log(da / 3.0) + sa.st * randn(rng) * outlier_mult;
        sa.contrast = sgn_l * (a30 - a31) / da + sa.sc * randn(rng) * outlier_mult;
    }
}

static CallTruth generate_call(mt19937_64& rng, const PanelCfg& cfg, int call_idx) {
    CallTruth ct;
    Genome& g = ct.g;

    int C = randi(rng, cfg.c_min, cfg.c_max);
    vector<int> autosomes(22);
    iota(autosomes.begin(), autosomes.end(), 1);
    shuffle(autosomes.begin(), autosomes.end(), rng);
    autosomes.resize(C);

    bool stress64 = ((cfg.mode == 4 || cfg.mode == 5) && C >= 2 && (call_idx % 20 == 7));
    g.q2 = stress64 ? randi(rng, 15, 22) : randi(rng, cfg.q_lo, cfg.q_hi);
    g.q3 = stress64 ? randi(rng, 15, 22) : randi(rng, cfg.q_lo, cfg.q_hi);
    g.phase_switch = randu(rng, cfg.sw_lo, cfg.sw_hi);
    g.swap_prior = randu(rng, cfg.swap_lo, cfg.swap_hi);

    for (int c = 0; c < C; ++c) {
        int L;
        if (stress64 && c < 2) L = randi(rng, 240, 250) * 1000000;
        else if (cfg.mode == 4 && c < 2) L = randi(rng, 180, 250) * 1000000;
        else if (cfg.mode == 0) L = randi(rng, 100, 230) * 1000000;
        else L = randi(rng, 50, 200) * 1000000;
        int c_lo = stress64 ? (int)(L * 0.12) : (int)(L * randu(rng, 0.28, 0.42));
        int c_hi = c_lo + (int)(L * randu(rng, 0.04, 0.07));
        double flip = randu(rng, cfg.flip_lo, cfg.flip_hi);
        g.chromosomes.push_back({autosomes[c], L, c_lo, c_hi, flip});
    }

    struct HomLayout {
        int dir;
        int cent_iv;
        vector<int> arm_ivs;
        vector<int> mid_ivs;
        int tel_iv;
    };
    vector<array<HomLayout, 2>> hlay(C);

    auto add_iv = [&](int chr_id, int hap, int lo, int hi) -> int {
        int id = (int)g.intervals.size();
        g.intervals.push_back({chr_id, hap, lo, hi});
        return id;
    };

    for (int c = 0; c < C; ++c) {
        const auto& ch = g.chromosomes[c];
        int L = ch.length;
        int dir0 = stress64 ? 1 : ((cfg.mode == 0) ? ((randi(rng, 0, 1) == 0) ? -1 : 1) : ((randi(rng, 0, 2) == 0) ? -1 : 1));
        int dir1 = stress64 ? 1 :
                   (cfg.mode == 2 || cfg.mode == 1) ? dir0 :
                   (cfg.mode == 0) ? ((randi(rng, 0, 2) == 0) ? -dir0 : dir0) :
                   ((randi(rng, 0, 1) == 0) ? dir0 : -dir0);

        for (int h = 0; h < 2; ++h) {
            int dir = (h == 0) ? dir0 : dir1;
            hlay[c][h].dir = dir;
            int n_arm_ext = stress64 ? 1 :
                            (cfg.mode == 0) ? randi(rng, 1, 2) :
                            (cfg.mode == 1) ? 1 :
                            (cfg.mode == 3) ? randi(rng, 0, 1) : randi(rng, 0, 1);
            int n_mid = (cfg.mode == 3) ? randi(rng, 1, 2) :
                        (cfg.mode == 2) ? 1 :
                        (c == 0 && h == 0) ? 1 : randi(rng, 0, 1);

            bool zero_cent_arm = (!stress64 && n_arm_ext >= 1 && (call_idx % 37 == 5) && c == 0 && h == 0);

            if (dir == 1) {
                int start_arm = ch.last + 1;
                int avail = L - start_arm + 1;
                int n_segs = (zero_cent_arm ? 0 : 1) + n_arm_ext + n_mid + 1;
                vector<double> fr(n_segs);
                double fsum = 0.0;
                for (int i = 0; i < n_segs; ++i) {
                    if (stress64 && i <= n_arm_ext) fr[i] = 3.5;
                    else fr[i] = (cfg.mode == 2) ? (1.0 + randu(rng, -0.05, 0.05)) : randu(rng, 0.65, 1.45);
                    fsum += fr[i];
                }
                vector<int> cuts;
                int cur = start_arm;
                for (int i = 0; i < n_segs - 1; ++i) {
                    int seg_len = max(200000, (int)(avail * fr[i] / fsum));
                    int endp = min(L - (n_segs - 1 - i) * 200000, cur + seg_len - 1);
                    cuts.push_back(endp);
                    cur = endp + 1;
                }
                int ci = 0;
                int prev_hi;
                if (zero_cent_arm) {
                    hlay[c][h].cent_iv = add_iv(ch.id, h, 1, ch.last);
                    prev_hi = ch.last;
                } else {
                    hlay[c][h].cent_iv = add_iv(ch.id, h, 1, cuts[ci]);
                    prev_hi = cuts[ci++];
                }
                for (int i = 0; i < n_arm_ext; ++i) {
                    hlay[c][h].arm_ivs.push_back(add_iv(ch.id, h, prev_hi + 1, cuts[ci]));
                    prev_hi = cuts[ci++];
                }
                for (int i = 0; i < n_mid; ++i) {
                    hlay[c][h].mid_ivs.push_back(add_iv(ch.id, h, prev_hi + 1, cuts[ci]));
                    prev_hi = cuts[ci++];
                }
                hlay[c][h].tel_iv = add_iv(ch.id, h, prev_hi + 1, L);
            } else {
                int end_arm = ch.first - 1;
                int avail = end_arm;
                int n_segs = (zero_cent_arm ? 0 : 1) + n_arm_ext + n_mid + 1;
                vector<double> fr(n_segs);
                double fsum = 0.0;
                for (int i = 0; i < n_segs; ++i) {
                    fr[i] = (cfg.mode == 2) ? (1.0 + randu(rng, -0.05, 0.05)) : randu(rng, 0.65, 1.45);
                    fsum += fr[i];
                }
                vector<int> cuts;
                int cur = 1;
                for (int i = 0; i < n_segs - 1; ++i) {
                    int seg_len = max(200000, (int)(avail * fr[i] / fsum));
                    int endp = min(end_arm - (n_segs - 1 - i) * 200000, cur + seg_len - 1);
                    cuts.push_back(endp);
                    cur = endp + 1;
                }
                int ci = 0;
                hlay[c][h].tel_iv = add_iv(ch.id, h, 1, cuts[ci]);
                int prev_hi = cuts[ci++];
                vector<int> tmp_mid, tmp_arm;
                for (int i = 0; i < n_mid; ++i) {
                    tmp_mid.push_back(add_iv(ch.id, h, prev_hi + 1, cuts[ci]));
                    prev_hi = cuts[ci++];
                }
                for (int i = 0; i < n_arm_ext; ++i) {
                    int hi_v = (zero_cent_arm && i == n_arm_ext - 1) ? end_arm : cuts[ci++];
                    tmp_arm.push_back(add_iv(ch.id, h, prev_hi + 1, hi_v));
                    prev_hi = hi_v;
                }
                reverse(tmp_arm.begin(), tmp_arm.end());
                reverse(tmp_mid.begin(), tmp_mid.end());
                hlay[c][h].arm_ivs = tmp_arm;
                hlay[c][h].mid_ivs = tmp_mid;
                hlay[c][h].cent_iv = add_iv(ch.id, h, prev_hi + 1, L);
            }
        }
    }

    auto entry_node = [](int iv, int dir) { return dir == 1 ? 2 * iv : 2 * iv + 1; };
    auto exit_node = [](int iv, int dir) { return dir == 1 ? 2 * iv + 1 : 2 * iv; };

    vector<pair<int, int>>& joins = ct.joins;
    vector<char> node_used(g.intervals.size() * 2, 0);
    auto add_join = [&](int u, int v) {
        assert(u != v && !node_used[u] && !node_used[v]);
        node_used[u] = node_used[v] = 1;
        joins.push_back({u, v});
    };

    vector<int> circle_pool;

    if (cfg.mode == 1 && C >= 2) {
        for (int c = 0; c < C; ++c) {
            if (c < C - 1) {
                int b_exit = exit_node(hlay[c][0].cent_iv, hlay[c][0].dir);
                int target_iv = hlay[c + 1][0].arm_ivs[0];
                int t_dir = (randi(rng, 0, 1) == 0) ? 1 : -1;
                add_join(b_exit, entry_node(target_iv, t_dir));
            }
            if (!hlay[c][1].arm_ivs.empty()) {
                int b_exit = exit_node(hlay[c][1].cent_iv, hlay[c][1].dir);
                int target_iv = hlay[c][1].arm_ivs[0];
                int t_dir = -hlay[c][1].dir;
                add_join(b_exit, entry_node(target_iv, t_dir));
            }
        }
        circle_pool.push_back(hlay[0][0].arm_ivs[0]);
        for (int c = 0; c < C; ++c)
            for (int h = 0; h < 2; ++h)
                for (int iv : hlay[c][h].mid_ivs) circle_pool.push_back(iv);
    } else if (stress64 && C >= 2) {
        int cur_exit = exit_node(hlay[0][0].cent_iv, hlay[0][0].dir);
        for (int iv : hlay[0][0].arm_ivs) {
            add_join(cur_exit, entry_node(iv, 1));
            cur_exit = exit_node(iv, 1);
        }
        for (int iv : hlay[1][0].arm_ivs) {
            add_join(cur_exit, entry_node(iv, -1));
            cur_exit = exit_node(iv, -1);
        }
        for (int c = 0; c < C; ++c) {
            for (int h = 0; h < 2; ++h) {
                if (!((c == 0 || c == 1) && h == 0)) {
                    int ex = exit_node(hlay[c][h].cent_iv, hlay[c][h].dir);
                    for (int iv : hlay[c][h].arm_ivs) {
                        add_join(ex, entry_node(iv, -hlay[c][h].dir));
                        ex = exit_node(iv, -hlay[c][h].dir);
                    }
                }
                for (int iv : hlay[c][h].mid_ivs) circle_pool.push_back(iv);
            }
        }
    } else {
        for (int c = 0; c < C; ++c) {
            for (int h = 0; h < 2; ++h) {
                int cur_exit = exit_node(hlay[c][h].cent_iv, hlay[c][h].dir);
                for (int iv : hlay[c][h].arm_ivs) {
                    int seg_dir = (cfg.mode == 0) ? -hlay[c][h].dir :
                                  (randi(rng, 0, 1) == 0 ? hlay[c][h].dir : -hlay[c][h].dir);
                    add_join(cur_exit, entry_node(iv, seg_dir));
                    cur_exit = exit_node(iv, seg_dir);
                }
                for (int iv : hlay[c][h].mid_ivs) circle_pool.push_back(iv);
            }
        }
        if ((cfg.mode == 4 || cfg.mode == 5) && C >= 2 && (int)circle_pool.size() >= 2) {
            int chosen_idx = -1;
            for (size_t i = 0; i < circle_pool.size(); ++i) {
                if (g.intervals[circle_pool[i]].chr == g.chromosomes[1].id) { chosen_idx = (int)i; break; }
            }
            if (chosen_idx >= 0) {
                int iv = circle_pool[chosen_idx];
                circle_pool.erase(circle_pool.begin() + chosen_idx);
                int th = randi(rng, 0, 1);
                int t_free = entry_node(hlay[0][th].tel_iv, hlay[0][th].dir);
                add_join(t_free, entry_node(iv, randi(rng, 0, 1) ? 1 : -1));
            }
        }
    }

    assert(!circle_pool.empty());
    vector<vector<int>> cpool_by_chr(C);
    array<int, 23> chr_to_idx;
    chr_to_idx.fill(-1);
    for (int c = 0; c < C; ++c) chr_to_idx[g.chromosomes[c].id] = c;
    for (int iv : circle_pool) cpool_by_chr[chr_to_idx[g.intervals[iv].chr]].push_back(iv);

    bool made_circle = false;
    for (int c = 0; c < C; ++c) {
        auto& pool = cpool_by_chr[c];
        size_t i = 0;
        while (i < pool.size()) {
            int rem = (int)(pool.size() - i);
            bool make_two = (rem >= 2) && (cfg.mode == 3 || (cfg.mode == 5 && randi(rng, 0, 1) == 0));
            bool make_zero_tel = made_circle && (cfg.mode != 3) && (randi(rng, 0, 3) == 0);
            if (make_zero_tel) { i += 1; continue; }
            if (make_two && (!made_circle || randi(rng, 0, 1) == 0)) {
                int iv1 = pool[i], iv2 = pool[i + 1];
                int d1 = 1, d2 = (randi(rng, 0, 1) == 0) ? 1 : -1;
                add_join(exit_node(iv1, d1), entry_node(iv2, d2));
                add_join(exit_node(iv2, d2), entry_node(iv1, d1));
                i += 2;
                made_circle = true;
            } else {
                int iv = pool[i];
                add_join(2 * iv, 2 * iv + 1);
                i += 1;
                made_circle = true;
            }
        }
    }
    assert(made_circle);

    g.get_derivative_genome(joins);

    int P = (int)g.paths.size();
    vector<int> pclass(P);
    vector<vector<int>> bridge_iv_ids(P), bridge_iv_dirs(P);
    vector<int> bridge_kcent(P, -1);
    int n_br = 0, n_lin = 0, n_cir = 0;

    for (int pid = 0; pid < P; ++pid) {
        const path& p = g.paths[pid];
        if (!p.is_circle && p.n_centromere == 1) {
            pclass[pid] = 0;
            ++n_br;
            int n_iv = (int)p.nodes.size() / 2;
            bridge_iv_ids[pid].resize(n_iv);
            bridge_iv_dirs[pid].resize(n_iv);
            for (int k = 0; k < n_iv; ++k) {
                int u = p.nodes[2 * k];
                int eid = p.edges[2 * k];
                bridge_iv_ids[pid][k] = eid;
                bridge_iv_dirs[pid][k] = (u == 2 * eid) ? 1 : -1;
                if (g.edges[eid].is_centromeric) bridge_kcent[pid] = k;
            }
        } else if (!p.is_circle && p.n_centromere == 0) {
            pclass[pid] = 1;
            ++n_lin;
        } else {
            pclass[pid] = 2;
            ++n_cir;
        }
    }
    assert(n_br >= 1 && n_lin >= 1 && n_cir >= 1);

    int total_sites = 0;
    for (int pid = 0; pid < P; ++pid) {
        if (pclass[pid] != 0) continue;
        int ks = randi(rng, cfg.sites_lo, cfg.sites_hi);
        if (total_sites + ks > 80) ks = max(1, 80 - total_sites);
        struct Cand { int eid, lo_a, hi_a; };
        vector<Cand> cands;
        int kc = bridge_kcent[pid];
        int n_iv = (int)bridge_iv_ids[pid].size();
        for (int k = kc; k < n_iv; ++k) {
            int eid = bridge_iv_ids[pid][k];
            const auto& iv = g.intervals[eid];
            const auto& ch = g.chromosomes[chr_to_idx[iv.chr]];
            int d = bridge_iv_dirs[pid][k];
            if (k == kc) {
                if (d == 1 && iv.hi > ch.last) cands.push_back({eid, ch.last, iv.hi - 1});
                else if (d == -1 && iv.lo < ch.first) cands.push_back({eid, iv.lo, ch.first - 1});
            } else {
                if (iv.lo < iv.hi) cands.push_back({eid, iv.lo, iv.hi - 1});
            }
        }
        vector<pair<int, int>> chosen;
        for (int si = 0; si < ks; ++si) {
            for (int tries = 0; tries < 50; ++tries) {
                const auto& cd = cands[randi(rng, 0, (int)cands.size() - 1)];
                int aft;
                if (si == 0 && tries == 0 && (call_idx % 30 == 0) && cd.eid == bridge_iv_ids[pid][kc]) {
                    const auto& ch = g.chromosomes[chr_to_idx[g.intervals[cd.eid].chr]];
                    aft = (bridge_iv_dirs[pid][kc] == 1) ? ch.last : (ch.first - 1);
                } else {
                    int span = cd.hi_a - cd.lo_a;
                    int pad = span / 8;
                    aft = randi(rng, cd.lo_a + pad, cd.hi_a - pad);
                }
                pair<int, int> key = {cd.eid, aft};
                if (find(chosen.begin(), chosen.end(), key) == chosen.end()) {
                    chosen.push_back(key);
                    g.sites.push_back({cd.eid, aft, randu(rng, 0.25, 1.85)});
                    ++total_sites;
                    break;
                }
            }
        }
    }
    if (call_idx % 3 == 0) shuffle(g.sites.begin(), g.sites.end(), rng);

    for (int c = 0; c < C; ++c) {
        const auto& ch = g.chromosomes[c];
        vector<int> ivs0, ivs1;
        for (int i = 0; i < (int)g.intervals.size(); ++i) {
            if (g.intervals[i].chr == ch.id) {
                if (g.intervals[i].hap == 0) ivs0.push_back(i);
                else ivs1.push_back(i);
            }
        }
        auto by_lo = [&](int a, int b) { return g.intervals[a].lo < g.intervals[b].lo; };
        sort(ivs0.begin(), ivs0.end(), by_lo);
        sort(ivs1.begin(), ivs1.end(), by_lo);

        struct Piece { int lo, hi, iv, pid, pclass; bool active; };
        auto build_pieces = [&](const vector<int>& ivs) {
            vector<Piece> ps;
            for (int iv : ivs) {
                int pid = g.bp[2 * iv].path_ID;
                int pcl = pclass[pid];
                const auto& x = g.intervals[iv];
                if (pcl != 0) {
                    ps.push_back({x.lo, x.hi, iv, pid, pcl, true});
                } else if (g.edges[iv].is_centromeric) {
                    int kc = bridge_kcent[pid];
                    int d = bridge_iv_dirs[pid][kc];
                    if (d == 1) {
                        ps.push_back({x.lo, ch.last, iv, pid, 0, false});
                        if (x.hi > ch.last) ps.push_back({ch.last + 1, x.hi, iv, pid, 0, true});
                    } else {
                        if (x.lo < ch.first) ps.push_back({x.lo, ch.first - 1, iv, pid, 0, true});
                        ps.push_back({ch.first, x.hi, iv, pid, 0, false});
                    }
                } else {
                    bool is_arm = false;
                    int kc = bridge_kcent[pid];
                    for (int k = kc + 1; k < (int)bridge_iv_ids[pid].size(); ++k)
                        if (bridge_iv_ids[pid][k] == iv) is_arm = true;
                    ps.push_back({x.lo, x.hi, iv, pid, 0, is_arm});
                }
            }
            return ps;
        };
        auto ps0 = build_pieces(ivs0);
        auto ps1 = build_pieces(ivs1);

        struct Cell { int lo, hi, p0, p1, c0, c1; bool a0, a1; };
        vector<Cell> cells;
        size_t i0 = 0, i1 = 0;
        while (i0 < ps0.size() && i1 < ps1.size()) {
            int lo = max(ps0[i0].lo, ps1[i1].lo);
            int hi = min(ps0[i0].hi, ps1[i1].hi);
            if (lo <= hi && (ps0[i0].active || ps1[i1].active)) {
                cells.push_back({lo, hi, ps0[i0].pid, ps1[i1].pid, ps0[i0].pclass, ps1[i1].pclass, ps0[i0].active, ps1[i1].active});
            }
            if (ps0[i0].hi == hi) ++i0;
            if (ps1[i1].hi == hi) ++i1;
        }

        if (cfg.mode == 2) {
            int d = hlay[c][0].dir;
            int cent_w = max(1000000, ch.last - ch.first);
            for (int pw = 0; pw < 6; ++pw) {
                if ((int)g.windows.size() >= 195) break;
                int wlo, whi;
                if (d == 1) {
                    if (pw < 5) {
                        wlo = max(1, (ch.first * (pw + 1)) / 7);
                        whi = min(ch.first - 1, (ch.first * (pw + 2)) / 7);
                    } else {
                        wlo = max(1, ch.first - cent_w / 2);
                        whi = min(ch.length, ch.last + cent_w / 2);
                    }
                } else {
                    int qlen = ch.length - ch.last;
                    if (pw < 5) {
                        wlo = ch.last + (qlen * (pw + 1)) / 7;
                        whi = min(ch.length, ch.last + (qlen * (pw + 2)) / 7);
                    } else {
                        wlo = max(1, ch.first - cent_w / 2);
                        whi = min(ch.length, ch.last + cent_w / 2);
                    }
                }
                if (wlo < whi) {
                    double st_e = clamp(cfg.b_ste * randu(rng, 0.80, 1.25), 0.05, 20.0);
                    double sc_e = clamp(cfg.sc_e * randu(rng, 0.80, 1.25), 0.05, 20.0);
                    double st_l0 = clamp(cfg.b_stl * randu(rng, 0.80, 1.25), 0.05, 20.0);
                    double sc_l0 = clamp(cfg.sc_l * randu(rng, 0.80, 1.25), 0.05, 20.0);
                    double st_l1 = clamp(cfg.b_stl * randu(rng, 0.80, 1.25), 0.05, 20.0);
                    double sc_l1 = clamp(cfg.sc_l * randu(rng, 0.80, 1.25), 0.05, 20.0);
                    g.windows.push_back({ch.id, wlo, whi, 0.0, 0.0, st_e, sc_e});
                    array<Window, 2> lw;
                    lw[0] = {ch.id, wlo, whi, 0.0, 0.0, st_l0, sc_l0};
                    lw[1] = {ch.id, wlo, whi, 0.0, 0.0, st_l1, sc_l1};
                    g.late.push_back(lw);
                }
            }
        }

        for (size_t ci_idx = 0; ci_idx < cells.size(); ++ci_idx) {
            const auto& cell = cells[ci_idx];
            int span = cell.hi - cell.lo + 1;
            if (span < 1000000) continue;
            bool has_br = (cell.a0 && cell.c0 == 0) || (cell.a1 && cell.c1 == 0);
            bool has_cir = (cell.a0 && cell.c0 == 2) || (cell.a1 && cell.c1 == 2);
            bool has_lin = (cell.a0 && cell.c0 == 1) || (cell.a1 && cell.c1 == 1);

            int nw = has_br ? cfg.br_wins : 1;
            if (cfg.mode == 1 && has_br) nw = (ci_idx % 2 == 0) ? 2 : 1;

            double base_ste, base_stl;
            if (has_cir && !has_br) { base_ste = cfg.c_ste; base_stl = cfg.c_stl; }
            else if (has_lin && !has_br && !has_cir) { base_ste = cfg.l_ste; base_stl = cfg.l_stl; }
            else { base_ste = cfg.b_ste; base_stl = cfg.b_stl; }

            double chr_sc_mult = (cfg.mode == 1 && (c % 2 == 1)) ? 1.8 : 1.0;

            for (int wi = 0; wi < nw; ++wi) {
                if ((int)g.windows.size() >= 195) break;
                int sub_lo = cell.lo + (int)((int64_t)span * wi / nw);
                int sub_hi = (wi == nw - 1) ? cell.hi : (cell.lo + (int)((int64_t)span * (wi + 1) / nw) - 1);
                int sub_span = sub_hi - sub_lo + 1;
                int wlo = sub_lo + randi(rng, 0, max(0, sub_span / 8));
                int whi = sub_hi - randi(rng, 0, max(0, sub_span / 8));
                if (wlo > whi) { wlo = sub_lo; whi = sub_hi; }

                if (wi == 0 && ci_idx == 0 && (call_idx % 4 == 0) && wlo > ch.first + 500000 && cell.lo == ch.last + 1) {
                    wlo = max(1, ch.last - sub_span / 4);
                }
                if (cfg.mode == 2 && wi == 0 && ci_idx == 0 && cell.lo == ch.last + 1 && ch.first > 500000) {
                    wlo = max(1, ch.first - (ch.last - ch.first) / 2);
                }

                double st_e = clamp(base_ste * randu(rng, 0.80, 1.25), 0.05, 20.0);
                double sc_e = clamp(cfg.sc_e * chr_sc_mult * randu(rng, 0.80, 1.25), 0.05, 20.0);
                double st_l0 = clamp(base_stl * randu(rng, 0.80, 1.25), 0.05, 20.0);
                double sc_l0 = clamp(cfg.sc_l * chr_sc_mult * randu(rng, 0.80, 1.25), 0.05, 20.0);
                double st_l1 = clamp(base_stl * randu(rng, 0.80, 1.25), 0.05, 20.0);
                double sc_l1 = clamp(cfg.sc_l * chr_sc_mult * randu(rng, 0.80, 1.25), 0.05, 20.0);

                g.windows.push_back({ch.id, wlo, whi, 0.0, 0.0, st_e, sc_e});
                array<Window, 2> lw;
                lw[0] = {ch.id, wlo, whi, 0.0, 0.0, st_l0, sc_l0};
                lw[1] = {ch.id, wlo, whi, 0.0, 0.0, st_l1, sc_l1};
                g.late.push_back(lw);
            }
        }
    }
    assert(!g.windows.empty() && g.windows.size() <= 200);
    finalize_truth_and_obs(rng, ct, 1.0);
    return ct;
}

// 10-call adversarial boundary/stress panel (panel_idx == 6; verifies shape/range/sum/64-bit/no-crash)
static CallTruth generate_boundary_call(mt19937_64& rng, int idx) {
    CallTruth ct;
    Genome& g = ct.g;
    if (idx == 0) {
        // Minimal domain + exact lower bounds
        g.chromosomes = {{1, 10000000, 4000000, 4500000, 0.1}};
        g.intervals = {
            {1, 0, 1, 6000000}, {1, 0, 6000001, 8000000}, {1, 0, 8000001, 10000000},
            {1, 1, 1, 6000000}, {1, 1, 6000001, 10000000}
        };
        ct.joins = {{2, 3}}; // single-interval circle on int 1
        g.sites = {{0, 4500000, 0.1}, {3, 5200000, 2.0}}; // exact proximal boundary b=0 on int 0!
        g.q2 = 15; g.q3 = 15; g.phase_switch = 0.1; g.swap_prior = 0.2;
        g.windows = {{1, 5000001, 7000000, 0, 0, 0.05, 0.05}};
        g.late = {{{Window{1, 5000001, 7000000, 0, 0, 0.05, 0.05}, Window{1, 5000001, 7000000, 0, 0, 0.05, 0.05}}}};
        g.get_derivative_genome(ct.joins);
        finalize_truth_and_obs(rng, ct, 1.0);
        return ct;
    } else if (idx == 1) {
        // Upper parameter bounds + decreasing centromeric proximal boundary b=0
        g.chromosomes = {{22, 10000000, 5500000, 6000000, 0.5}};
        g.intervals = {
            {22, 0, 1, 2000000}, {22, 0, 2000001, 4000000}, {22, 0, 4000001, 10000000},
            {22, 1, 1, 3000000}, {22, 1, 3000001, 10000000}
        };
        ct.joins = {{2, 3}};
        g.sites = {{2, 5499999, 2.0}, {4, 4200000, 0.1}}; // after == first-1 -> b=0 decreasing!
        g.q2 = 80; g.q3 = 80; g.phase_switch = 0.5; g.swap_prior = 0.8;
        g.windows = {{22, 1500000, 5500000, 0, 0, 20.0, 20.0}};
        g.late = {{{Window{22, 1500000, 5500000, 0, 0, 20.0, 20.0}, Window{22, 1500000, 5500000, 0, 0, 20.0, 20.0}}}};
        g.get_derivative_genome(ct.joins);
        finalize_truth_and_obs(rng, ct, 1.0);
        return ct;
    } else if (idx == 2) {
        // Empty centromeric arm piece (hi == last increasing AND lo == first decreasing)
        g.chromosomes = {{7, 20000000, 9000000, 10000000, 0.3}};
        g.intervals = {
            {7, 0, 1, 10000000}, {7, 0, 10000001, 14000000}, {7, 0, 14000001, 17000000}, {7, 0, 17000001, 20000000},
            {7, 1, 1, 3000000}, {7, 1, 3000001, 9000000}, {7, 1, 9000001, 20000000}
        };
        // Bridge 0: int 0 [1, 10M] (hi==last!) -> int 1 (inv)
        // Circle: int 2 (4,5)
        // Bridge 1 traverses int 6 from 20M to 9M.
        g.intervals[5] = {7, 1, 3000001, 8999999};
        g.intervals[6] = {7, 1, 9000000, 20000000};
        ct.joins = {{1, 3}, {4, 5}, {12, 11}}; // int 0 exit(1)->int1 rev(3); int2 circle(4,5); int6 exit(12)->int5 exit(11)
        g.sites = {{1, 12000000, 1.0}, {5, 6000000, 1.0}};
        g.q2 = 35; g.q3 = 55; g.phase_switch = 0.25; g.swap_prior = 0.5;
        g.windows = {
            {7, 4000000, 8000000, 0, 0, 0.3, 0.4},
            {7, 11000000, 16000000, 0, 0, 0.3, 0.4}
        };
        for (const auto& w : g.windows) g.late.push_back({w, w});
        g.get_derivative_genome(ct.joins);
        finalize_truth_and_obs(rng, ct, 1.0);
        return ct;
    } else if (idx == 3) {
        // Multi-interval bridge prefix (2 intervals BEFORE centromere, k_cent = 1!)
        g.chromosomes = {{3, 20000000, 10000000, 11000000, 0.25}};
        g.intervals = {
            {3, 0, 1, 5000000}, {3, 0, 5000001, 15000000}, {3, 0, 15000001, 17500000}, {3, 0, 17500001, 20000000},
            {3, 1, 1, 14000000}, {3, 1, 14000001, 20000000}
        };
        // Bridge 0: int 0 (nodes 0,1) -> junction (1, 2) -> int 1 (nodes 2,3, centromeric!) -> broken at node 3!
        // Circle: int 2 (4,5)
        ct.joins = {{1, 2}, {4, 5}};
        g.sites = {{1, 13000000, 1.0}, {4, 12500000, 1.0}};
        g.q2 = 40; g.q3 = 50; g.phase_switch = 0.2; g.swap_prior = 0.4;
        g.windows = {
            {3, 2000000, 14000000, 0, 0, 0.4, 0.5},
            {3, 14500000, 19000000, 0, 0, 0.4, 0.5}
        };
        for (const auto& w : g.windows) g.late.push_back({w, w});
        g.get_derivative_genome(ct.joins);
        finalize_truth_and_obs(rng, ct, 1.0);
        return ct;
    } else if (idx == 4) {
        // Explicit 64-bit arm length > 2^31 after 3 fold-backs (250M + 250M translocated arm!)
        g.chromosomes = {
            {2, 250000000, 10000000, 15000000, 0.3},
            {1, 250000000, 10000000, 15000000, 0.4}
        };
        g.intervals = {
            {2, 0, 1, 220000000}, {2, 0, 220000001, 235000000}, {2, 0, 235000001, 250000000},
            {2, 1, 1, 180000000}, {2, 1, 180000001, 250000000},
            {1, 0, 1, 30000000}, {1, 0, 30000001, 230000000}, {1, 0, 230000001, 250000000},
            {1, 1, 1, 180000000}, {1, 1, 180000001, 250000000}
        };
        // Bridge (chr2,h0): int 0 [1,220M] (arm 205M) -> int 6 [30M+1,230M] (len 200M) => L0 = 405M!
        // With site b=10M, bit1=1 => L1=800M, q2=15 => L2=1480M, q3=15 => L3=2555M (snap to 405M) > 2^31-1!!
        ct.joins = {{1, 13}, {2, 3}}; // int0 exit(1)->int6 rev(13); int1 circle(2,3)
        g.sites = {{0, 25000000, 1.0}, {3, 100000000, 1.0}, {5, 22000000, 1.0}, {8, 100000000, 1.0}};
        g.q2 = 15; g.q3 = 15; g.phase_switch = 0.25; g.swap_prior = 0.5;
        g.windows = {
            {2, 50000000, 150000000, 0, 0, 0.3, 0.4},
            {2, 221000000, 234000000, 0, 0, 0.3, 0.4},
            {1, 50000000, 150000000, 0, 0, 0.3, 0.4},
            {1, 190000000, 225000000, 0, 0, 0.3, 0.4}
        };
        for (const auto& w : g.windows) g.late.push_back({w, w});
        g.get_derivative_genome(ct.joins);
        finalize_truth_and_obs(rng, ct, 1.0);
        return ct;
    } else if (idx == 5) {
        // Max chromosomes C=7, 4 sites per bridge (56 sites), non-sorted IDs
        PanelCfg big = get_panel_cfgs()[4];
        big.c_min = 7; big.c_max = 7; big.sites_lo = 4; big.sites_hi = 4;
        return generate_call(rng, big, 999);
    } else if (idx == 6) {
        // Seven chromosomes and max windows (W = 200) and 4 sites/bridge
        PanelCfg big = get_panel_cfgs()[4];
        big.c_min = 7; big.c_max = 7; big.sites_lo = 4; big.sites_hi = 4; big.br_wins = 4;
        CallTruth res = generate_call(rng, big, 1001);
        // Top up windows to exactly 200 if < 200 (overlapping windows are explicitly allowed by CONTRACT.md!)
        while ((int)res.g.windows.size() < 200) {
            Window w = res.g.windows[res.g.windows.size() % res.g.windows.size()];
            w.lo = min(w.hi, w.lo + 1000);
            res.g.windows.push_back(w);
            res.g.late.push_back({w, w});
        }
        finalize_truth_and_obs(rng, res, 1.0);
        return res;
    } else if (idx == 7) {
        // 3-interval inverted circle + 0-telomere linear acentric
        g.chromosomes = {{11, 30000000, 8000000, 9000000, 0.35}};
        g.intervals = {
            {11, 0, 1, 13000000}, {11, 0, 13000001, 17000000}, {11, 0, 17000001, 21000000},
            {11, 0, 21000001, 25000000}, {11, 0, 25000001, 30000000},
            {11, 1, 1, 15000000}, {11, 1, 15000001, 22000000}, {11, 1, 22000001, 30000000}
        };
        // Circle from int 1 (2,3) -> int 2 inv (5,4) -> int 3 (6,7) -> back to 2; int 6 is 0-tel linear acentric!
        ct.joins = {{3, 5}, {4, 6}, {7, 2}};
        g.sites = {{0, 11000000, 0.7}, {5, 12000000, 1.3}};
        g.q2 = 33; g.q3 = 67; g.phase_switch = 0.3; g.swap_prior = 0.6;
        g.windows = {
            {11, 10000000, 12500000, 0, 0, 0.4, 0.5},
            {11, 14000000, 20000000, 0, 0, 0.4, 0.5},
            {11, 23000000, 28000000, 0, 0, 0.4, 0.5}
        };
        for (const auto& w : g.windows) g.late.push_back({w, w});
        g.get_derivative_genome(ct.joins);
        finalize_truth_and_obs(rng, ct, 1.0);
        return ct;
    } else if (idx == 8) {
        // Mixed geometry with a second draw
        CallTruth res = generate_call(rng, get_panel_cfgs()[5], 777);
        finalize_truth_and_obs(rng, res, 1.0);
        return res;
    } else {
        // Translocation relay with 5 chromosomes & 4 sites/bridge
        PanelCfg tr = get_panel_cfgs()[1];
        tr.c_min = 5; tr.c_max = 5; tr.sites_lo = 3; tr.sites_hi = 4;
        return generate_call(rng, tr, 888);
    }
}

static void write_call(ostream& os, const CallTruth& ct) {
    const Genome& g = ct.g;
    os << g.chromosomes.size() << ' ' << g.intervals.size() << ' ' << ct.joins.size()
       << ' ' << g.sites.size() << ' ' << g.windows.size() << '\n';
    for (const auto& c : g.chromosomes)
        os << c.id << ' ' << c.length << ' ' << c.first << ' ' << c.last << ' ' << c.flip << '\n';
    for (const auto& iv : g.intervals)
        os << iv.chr << ' ' << iv.hap << ' ' << iv.lo << ' ' << iv.hi << '\n';
    for (const auto& [u, v] : ct.joins)
        os << u << ' ' << v << '\n';
    for (const auto& s : g.sites)
        os << s.interval << ' ' << s.after << ' ' << s.weight << '\n';
    for (const auto& w : g.windows)
        os << w.chr << ' ' << w.lo << ' ' << w.hi << ' ' << w.total << ' ' << w.contrast << ' ' << w.st << ' ' << w.sc << '\n';
    os << g.q2 << ' ' << g.q3 << ' ' << g.phase_switch << ' ' << g.swap_prior << '\n';
    for (size_t i = 0; i < g.windows.size(); ++i) {
        const auto& a = g.late[i][0];
        const auto& b = g.late[i][1];
        os << a.total << ' ' << a.contrast << ' ' << a.st << ' ' << a.sc << ' '
           << b.total << ' ' << b.contrast << ' ' << b.st << ' ' << b.sc << '\n';
    }
    os << g.pools.size() << '\n';
    for(auto pool:g.pools) {
        for(auto x:pool.probe) os << x.interval << ' ' << x.pos << ' ';
        os << pool.early << ' ' << pool.slot[0] << ' ' << pool.slot[1] << '\n';
    }
}

static vector<CallTruth> generate_panel(int panel_idx) {
    mt19937_64 rng(panel_seed(panel_idx));
    vector<CallTruth> calls;
    if (panel_idx == 6) {
        calls.reserve(10);
        for (int i = 0; i < 10; ++i) calls.push_back(generate_boundary_call(rng, i));
    } else {
        const auto& cfg = get_panel_cfgs()[panel_idx];
        calls.reserve(9000);
        for (int i = 0; i < 9000; ++i) calls.push_back(generate_call(rng, cfg, i));
    }
    return calls;
}

static double residual=0;
static bool parse_and_score_panel(
    int panel_idx,
    const string& out_path,
    array<double, 5>& avg_losses,
    string& err_msg
) {
    auto calls = generate_panel(panel_idx);
    ifstream fin(out_path);
    if (!fin) {
        err_msg = "failed to open candidate output file";
        return false;
    }

    avg_losses = {0.0, 0.0, 0.0, 0.0, 0.0};
    int n_calls = (int)calls.size();
    string line;
    int line_no = 0;

    for (int ci = 0; ci < n_calls; ++ci) {
        const auto& ct = calls[ci];
        int P = (int)ct.g.paths.size();
        int C = (int)ct.g.chromosomes.size();
        int W = (int)ct.g.windows.size();
        int n_rows = P + C;
        Probabilities pred(n_rows);

        for (int r = 0; r < n_rows; ++r) {
            if (!getline(fin, line)) {
                err_msg = "unexpected EOF at call " + to_string(ci) + " row " + to_string(r);
                return false;
            }
            ++line_no;
            istringstream iss(line);
            string tok;
            vector<double> vals;
            vals.reserve(ct.row_sizes[r]);
            while (iss >> tok) {
                char* endp = nullptr;
                double v = strtod(tok.c_str(), &endp);
                if (endp != tok.c_str()+tok.size() || !isfinite(v)) {
                    err_msg = "non-finite or malformed token at line " + to_string(line_no);
                    return false;
                }
                if (v < 0.0 || v > 1.0) {
                    err_msg = "probability out of [0,1] (" + tok + ") at line " + to_string(line_no);
                    return false;
                }
                vals.push_back(v);
            }
            if ((int)vals.size() != ct.row_sizes[r]) {
                err_msg = "row length mismatch at call " + to_string(ci) + " row " + to_string(r) +
                          ": expected " + to_string(ct.row_sizes[r]) + ", got " + to_string(vals.size());
                return false;
            }
            double s = 0.0;
            for (double v : vals) s += v;
            if (fabs(s - 1.0) > 1e-7) {
                err_msg = "row sum out of tolerance (" + to_string(s) + ") at line " + to_string(line_no);
                return false;
            }
            pred[r] = std::move(vals);
        }

        double num=0,den=0;
        vector<pair<double,double>> fit;
        for(auto pool:ct.g.pools) {
            array<double,3> m{};
            for(auto probe:pool.probe) {
                int id=ct.g.bp[2*probe.interval].path_ID;
                for(int s=0;s<ct.row_sizes[id];s++) for(int t=0;t<3;t++)
                    m[t]+=pred[id][s]*ct.signal.at({probe.interval,probe.pos})[s][t];
            }
            residual=max(residual,abs(m[0]-pool.early));
            double delta=pool.slot[1]-pool.slot[0];
            fit.emplace_back(2*m[0]-m[1]-pool.slot[0],delta);
            fit.emplace_back(m[2]-pool.slot[1],-delta);
        }
        for(auto [y,x]:fit) num+=x*y,den+=x*x;
        double alpha=den?clamp(num/den,0.,1.):0;
        for(auto [y,x]:fit) residual=max(residual,abs(y-alpha*x));
        if (panel_idx < 6) {
            array<double, 3> cls_sum = {0.0, 0.0, 0.0};
            array<int, 3> cls_cnt = {0, 0, 0};
            for (int p = 0; p < P; ++p) {
                int ts = ct.true_path_state[p];
                double loss = 0.0;
                for (size_t i = 0; i < pred[p].size(); ++i) {
                    double d = pred[p][i] - ((int)i == ts ? 1.0 : 0.0);
                    loss += d * d;
                }
                cls_sum[ct.path_class[p]] += loss;
                cls_cnt[ct.path_class[p]] += 1;
            }
            double ph_sum = 0.0;
            for (int c = 0; c < C; ++c) {
                int tp = ct.true_phase[c];
                double loss = 0.0;
                for (int i = 0; i < 4; ++i) {
                    double d = pred[P + c][i] - (i == tp ? 1.0 : 0.0);
                    loss += d * d;
                }
                ph_sum += loss;
            }
            vector<array<array<double, 2>, 3>> pred_d(W);
            for (int w = 0; w < W; ++w)
                for (int t = 0; t < 3; ++t) pred_d[w][t] = ct.base_d[w];
            for (int p = 0; p < P; ++p) {
                for (size_t lw = 0; lw < ct.touched_wins[p].size(); ++lw) {
                    int w = ct.touched_wins[p][lw];
                    for (size_t s = 0; s < pred[p].size(); ++s) {
                        double pr = pred[p][s];
                        for (int t = 0; t < 3; ++t) {
                            pred_d[w][t][0] += pr * ct.contrib[p][lw][s][t][0];
                            pred_d[w][t][1] += pr * ct.contrib[p][lw][s][t][1];
                        }
                    }
                }
            }
            double d_sum = 0.0;
            for (int w = 0; w < W; ++w)
                for (int t = 0; t < 3; ++t)
                    for (int h = 0; h < 2; ++h) {
                        double d = pred_d[w][t][h] - ct.true_d[w][t][h];
                        d_sum += ldexp(d*d,-2*t-2);
                    }
            avg_losses[0] += cls_sum[0] / cls_cnt[0];
            avg_losses[1] += cls_sum[1] / cls_cnt[1];
            avg_losses[2] += cls_sum[2] / cls_cnt[2];
            avg_losses[3] += ph_sum / C;
            avg_losses[4] += d_sum / (6.0 * W);
        }
    }

    // Check for any unexpected extra lines
    if (getline(fin, line)) {
        err_msg = "extra trailing output after expected rows at line " + to_string(line_no + 1);
        return false;
    }

    if (panel_idx < 6) {
        for (int k = 0; k < 5; ++k) avg_losses[k] /= n_calls;
    }
    return true;
}

} // namespace verifier

int main(int argc, char** argv) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    if (argc != 4) {
        cerr << "Usage: grader <generate|score> <panel_idx 0..6> <path>\n";
        return 2;
    }
    string cmd = argv[1];
    int pid = stoi(argv[2]);
    string path = argv[3];
    if (pid < 0 || pid > 6) {
        cerr << "Invalid panel_idx\n";
        return 2;
    }
    if (cmd == "generate") {
        auto calls = verifier::generate_panel(pid);
        ofstream fout(path);
        if (!fout) {
            cerr << "Failed to open output file\n";
            return 2;
        }
        fout << setprecision(17);
        fout << calls.size() << '\n';
        for (const auto& ct : calls) verifier::write_call(fout, ct);
        fout.flush();
        if (!fout) return 2;
        return 0;
    } else if (cmd == "score") {
        array<double, 5> losses;
        string err;
        bool ok = verifier::parse_and_score_panel(pid, path, losses, err);
        cout << setprecision(17);
        if (!ok) {
            // Escape quotes in err
            string esc;
            for (char c : err) {
                if (c == '"' || c == '\\') esc.push_back('\\');
                esc.push_back(c);
            }
            cout << "{\"ok\": false, \"error\": \"" << esc << "\"}\n";
            return 0;
        }
        if (pid == 6) {
            cout << "{\"ok\": true, \"residual\": " << verifier::residual << ", \"panel\": \"boundary_stress\", \"calls\": 10}\n";
            return 0;
        }
        const auto& cfg = verifier::get_panel_cfgs()[pid];
        bool all_pass = true;
        for (int k = 0; k < 5; ++k) {
            if (!(losses[k] <= verifier::CEIL[pid + 1][k])) all_pass = false;
        }
        cout << "{\"ok\": true, \"residual\": " << verifier::residual << ", \"panel\": \"" << cfg.key << "\", \"name\": \"" << cfg.name
             << "\", \"calls\": 9000, \"pass\": " << (all_pass ? "true" : "false")
             << ", \"losses\": [" << losses[0] << ", " << losses[1] << ", " << losses[2]
             << ", " << losses[3] << ", " << losses[4] << "]"
             << ", \"ceilings\": [" << verifier::CEIL[pid + 1][0] << ", " << verifier::CEIL[pid + 1][1]
             << ", " << verifier::CEIL[pid + 1][2] << ", " << verifier::CEIL[pid + 1][3]
             << ", " << verifier::CEIL[pid + 1][4] << "]}\n";
        return 0;
    }
    cerr << "Unknown command\n";
    return 2;
}
