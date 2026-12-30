#include "clean_path.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using namespace std;

namespace {

constexpr int NUM_PANELS = 12;
constexpr int CALLS_PER_PANEL = 480;

// Exact inclusive ceilings from CONTRACT.md (zero slack)
constexpr double CEIL_POOLED[5] = {0.279, 0.0355, 0.0765, 0.032, 0.0343};
constexpr double CEIL_PANEL[5]  = {0.346, 0.0508, 0.112,  0.0535, 0.049};
const char* METRIC_NAMES[5] = {
    "bridge_site_dir", "linear_acentric", "g1_circle", "phase", "homolog_dosage"
};

const char* PANEL_NAMES[NUM_PANELS] = {
    "p01_baseline_multi_chr",
    "p02_inverted_foldback_bridges",
    "p03_phase_ambiguity_bimodal",
    "p04_translocation_phase_transfer",
    "p05_interhomolog_coupling",
    "p06_overlapping_partial_windows",
    "p07_ecdna_circle_stress",
    "p08_fine_rupture_localization",
    "p09_heteroscedastic_extreme_noise",
    "p10_large_scale_genome",
    "p11_boundary_single_chr_minimal",
    "p12_chromothripsis_combined_adversarial"
};

const char* PANEL_FAMILIES[NUM_PANELS] = {
    "F1_core_reciprocal_instability",
    "F2_inverted_foldback_orientation",
    "F3_phase_bimodality_coupling",
    "F4_cross_chromosome_translocation",
    "F5_interhomolog_window_cancellation",
    "F6_overlapping_partial_and_gaps",
    "F7_ecdna_circle_segregation",
    "F8_fine_rupture_calibration",
    "F9_extreme_heteroscedasticity",
    "F10_large_scale_250mb_scalability",
    "F11_boundary_and_single_chr",
    "F12_combined_chromothripsis_stress"
};

struct Rng {
    mt19937_64 eng;
    explicit Rng(uint64_t seed) : eng(seed) {}
    double uni() {
        return (double)(eng() >> 11) * (1.0 / 9007199254740992.0);
    }
    double urange(double lo, double hi) {
        return lo + (hi - lo) * uni();
    }
    int randint(int lo, int hi) {
        return lo + (int)(eng() % (uint64_t)(hi - lo + 1));
    }
    bool bern(double p) {
        return uni() < p;
    }
    double normal() {
        double u1 = max(1e-15, uni());
        double u2 = uni();
        return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
    }
    template <typename T>
    void shuffle_vec(vector<T>& v) {
        for (int i = (int)v.size() - 1; i > 0; --i) {
            int j = randint(0, i);
            swap(v[i], v[j]);
        }
    }
};

struct PanelSpec {
    double noise_scale = 1.0;
};

struct GeneratedCall {
    Genome g;
    vector<pair<int, int>> joins;
    // Truth
    vector<int> path_class; // 0=bridge, 1=lin_acentric, 2=circle
    vector<int> path_dim;
    vector<int> path_true_state;
    vector<int> chr_true_phase;
    // Precomputed window coefficients for scoring dosage MSE:
    // win_terms[w] = list of (pid, coef_u_by_state, coef_v_by_state)
    struct WinPathCoef {
        int pid;
        vector<double> u;
        vector<double> v;
    };
    vector<vector<WinPathCoef>> win_coefs;
    vector<double> true_u;
    vector<double> true_v;
    int max_win_paths = 0;
};

struct SegmentNode {
    int iv;
    int chr_idx;
    int hap;
    int lo, hi;
    bool has_cent;
    bool is_ptel;
    bool is_qtel;
};

// Track chain endpoints while wiring intervals into valid derivative paths
struct Chain {
    vector<int> ivs;
    vector<bool> inc; // direction along chain from left_node to right_node
    int left_node;    // node ID at start of chain
    int right_node;   // node ID at end of chain
    bool left_tel;
    bool right_tel;
    int n_cent;
    bool closed;
};

static double clamp_val(double x, double lo, double hi) {
    return max(lo, min(hi, x));
}

// Helper to round double cleanly so written text matches memory closely
static double clean_double(double x, double lo, double hi) {
    x = clamp_val(x, lo, hi);
    return floor(x * 1e6 + 0.5) * 1e-6;
}

static GeneratedCall generate_call(int panel_id, int call_idx, Rng& rng) {
    // Retry loop guarantees 100% contract validity on every call
    for (int attempt = 0; attempt < 100; ++attempt) {
        GeneratedCall call;
        Genome& g = call.g;

        // 1. Choose chromosome count C and lengths/centromeres/flip
        int C = 3;
        if (panel_id == 0) C = rng.randint(3, 4);
        else if (panel_id == 1) C = rng.randint(2, 4);
        else if (panel_id == 2) C = rng.randint(2, 4);
        else if (panel_id == 3) C = rng.randint(4, 5);
        else if (panel_id == 4) C = rng.randint(2, 4);
        else if (panel_id == 5) C = rng.randint(2, 4);
        else if (panel_id == 6) C = rng.randint(2, 4);
        else if (panel_id == 7) C = rng.randint(2, 4);
        else if (panel_id == 8) C = rng.randint(2, 4);
        else if (panel_id == 9) C = rng.randint(7, 10);
        else if (panel_id == 10) C = (rng.uni() < 0.72) ? 1 : 2;
        else if (panel_id == 11) C = rng.randint(4, 5);

        vector<int> autosomes(22);
        iota(autosomes.begin(), autosomes.end(), 1);
        rng.shuffle_vec(autosomes);
        vector<int> chr_ids(autosomes.begin(), autosomes.begin() + C);
        if (panel_id != 1 && panel_id != 11) sort(chr_ids.begin(), chr_ids.end());

        // Partition chromosomes into clusters (for large C=7..10, keep cluster size <= 2..3 so exact inference is fast)
        vector<int> chr_cluster(C, 0);
        int n_clusters = 1;
        if (panel_id == 9) {
            n_clusters = (C + 1) / 2;
            for (int c = 0; c < C; ++c) chr_cluster[c] = c / 2;
        } else if (panel_id == 11 && C >= 5) {
            n_clusters = 2;
            for (int c = 0; c < C; ++c) chr_cluster[c] = (c < 3) ? 0 : 1;
        }

        // Per-chromosome phase regime flags
        vector<bool> chr_bimodal(C, false);
        vector<bool> chr_sharp_tot_noisy_con(C, false);
        if (panel_id == 2) {
            int nb = rng.randint(1, min(2, C));
            for (int i = 0; i < nb; ++i) chr_bimodal[i] = true;
        } else if (panel_id == 3) {
            // Chromosome 0 is anchor (low flip, sharp total); others are relay targets
            for (int c = 1; c < C; ++c) chr_bimodal[c] = true;
        } else if (panel_id == 4) {
            for (int c = 0; c < C; ++c) chr_sharp_tot_noisy_con[c] = rng.bern(0.65);
            if (none_of(chr_sharp_tot_noisy_con.begin(), chr_sharp_tot_noisy_con.end(), [](bool b){return b;}))
                chr_sharp_tot_noisy_con[0] = true;
        } else if (panel_id == 11) {
            for (int c = 0; c < C; ++c) {
                if (c % 2 == 1) chr_bimodal[c] = true;
                else if (c == 2) chr_sharp_tot_noisy_con[c] = true;
            }
        }

        for (int c = 0; c < C; ++c) {
            Chrom ch;
            ch.id = chr_ids[c];
            if (panel_id == 9) {
                ch.length = rng.randint(120000000, 250000000);
                if (c == 0 && (call_idx % 4 == 0)) ch.length = 250000000;
            } else if (panel_id == 10) {
                ch.length = rng.randint(4000000, 30000000);
            } else {
                ch.length = rng.randint(25000000, 120000000);
            }
            // Place centromere inside [20%, 80%] of chromosome length
            double cfrac = rng.urange(0.24, 0.76);
            if (panel_id == 1) cfrac = rng.bern(0.75) ? rng.urange(0.58, 0.76) : rng.urange(0.24, 0.42);
            int clen = max(200000, (int)(ch.length * rng.urange(0.02, 0.05)));
            ch.first = max(200000, (int)(ch.length * cfrac) - clen / 2);
            ch.last = min(ch.length - 200000, ch.first + clen);

            double fl = rng.urange(0.22, 0.48);
            if (panel_id == 2) fl = chr_bimodal[c] ? rng.urange(0.42, 0.50) : rng.urange(0.22, 0.42);
            else if (panel_id == 3) fl = (c == 0) ? rng.urange(0.10, 0.18) : rng.urange(0.44, 0.50);
            else if (panel_id == 4) fl = rng.urange(0.28, 0.48);
            else if (panel_id == 10) fl = (call_idx % 3 == 0) ? 0.50 : ((call_idx % 3 == 1) ? 0.10 : rng.urange(0.25, 0.48));
            else if (panel_id == 11) fl = chr_bimodal[c] ? rng.urange(0.40, 0.50) : rng.urange(0.18, 0.36);
            ch.flip = clean_double(fl, 0.1, 0.5);
            g.chromosomes.push_back(ch);
        }

        // 2. Partition each homolog (hap 0 and 1) into intervals without splitting centromere
        // Keep N <= 200 cleanly.
        vector<SegmentNode> segs;
        for (int c = 0; c < C; ++c) {
            const Chrom& ch = g.chromosomes[c];
            for (int hap = 0; hap < 2; ++hap) {
                int n_iv = 3;
                if (panel_id == 9) {
                    // C in 7..10 -> 2*C in 14..20 homologs; target N ~ 70..140 -> 4..7 ivs/homolog
                    int max_per_hom = min(7, (160 / (2 * C)));
                    n_iv = rng.randint(max(3, max_per_hom - 2), max(4, max_per_hom));
                } else if (panel_id == 10) {
                    n_iv = (C == 1) ? rng.randint(3, 5) : rng.randint(3, 4);
                } else if (panel_id == 6) {
                    n_iv = rng.randint(4, 6);
                } else if (panel_id == 1 || panel_id == 11) {
                    n_iv = rng.randint(3, 5);
                } else {
                    n_iv = rng.randint(3, 4);
                }

                // Decide which side of centromere is telomeric for the centromeric interval:
                // side=0: p-telomere (increasing bridge); side=1: q-telomere (decreasing bridge!)
                bool cent_on_q = rng.bern(0.5);
                if (panel_id == 1) cent_on_q = rng.bern(0.78);

                vector<int> cuts; // cut points where interval ends at cut and next starts at cut+1
                int n_cuts = n_iv - 1;
                if (!cent_on_q) {
                    // Centromere is in first interval [1, cut0], so all cuts are in (ch.last + margin, ch.length - margin)
                    int lo_c = ch.last + max(10000, (ch.length - ch.last) / (n_cuts * 4 + 2));
                    int hi_c = ch.length - max(10000, (ch.length - ch.last) / (n_cuts * 4 + 2));
                    if (lo_c >= hi_c) { lo_c = ch.last + 100; hi_c = ch.length - 100; }
                    // Divide [lo_c, hi_c] into roughly spaced cuts with jitter
                    for (int i = 0; i < n_cuts; ++i) {
                        double t0 = (double)(i + 0.22) / (double)n_cuts;
                        double t1 = (double)(i + 0.78) / (double)n_cuts;
                        int pos = lo_c + (int)((hi_c - lo_c) * rng.urange(t0, t1));
                        pos = max(ch.last + 10, min(ch.length - 10, pos));
                        cuts.push_back(pos);
                    }
                } else {
                    // Centromere is in last interval [cut_last+1, ch.length], so all cuts are in (margin, ch.first - margin)
                    int lo_c = max(10000, ch.first / (n_cuts * 4 + 2));
                    int hi_c = ch.first - max(10000, ch.first / (n_cuts * 4 + 2));
                    if (lo_c >= hi_c) { lo_c = 100; hi_c = ch.first - 100; }
                    for (int i = 0; i < n_cuts; ++i) {
                        double t0 = (double)(i + 0.22) / (double)n_cuts;
                        double t1 = (double)(i + 0.78) / (double)n_cuts;
                        int pos = lo_c + (int)((hi_c - lo_c) * rng.urange(t0, t1));
                        pos = max(10, min(ch.first - 10, pos));
                        cuts.push_back(pos);
                    }
                }
                sort(cuts.begin(), cuts.end());
                // Ensure strict spacing >= 2000 bp (or >= 10 bp)
                for (int i = 1; i < (int)cuts.size(); ++i) {
                    if (cuts[i] <= cuts[i - 1] + 50) cuts[i] = cuts[i - 1] + 50;
                }

                int prev = 1;
                for (int i = 0; i < n_iv; ++i) {
                    int hi = (i == n_iv - 1) ? ch.length : cuts[i];
                    int iv_id = (int)g.intervals.size();
                    g.intervals.push_back({ch.id, hap, prev, hi});
                    SegmentNode sn;
                    sn.iv = iv_id;
                    sn.chr_idx = c;
                    sn.hap = hap;
                    sn.lo = prev;
                    sn.hi = hi;
                    sn.has_cent = (prev <= ch.first && hi >= ch.last);
                    sn.is_ptel = (prev == 1);
                    sn.is_qtel = (hi == ch.length);
                    segs.push_back(sn);
                    prev = hi + 1;
                }
            }
        }
        int N = (int)g.intervals.size();
        if (N < 2 || N > 200) continue;

        // 3. Wire segments into valid bridges, linear acentrics, and G1 circles via junctions!
        // Classify segments into pools per cluster:
        // - bridge_heads: has_cent && (is_ptel || is_qtel) -> free broken end is (is_ptel ? 2*iv+1 : 2*iv)
        // - tel_acentrics: !has_cent && (is_ptel || is_qtel) -> free broken end is (is_ptel ? 2*iv+1 : 2*iv)
        // - internals: !has_cent && !is_ptel && !is_qtel -> both ends 2*iv and 2*iv+1 are free broken ends
        vector<vector<int>> cl_bridges(n_clusters), cl_tels(n_clusters), cl_ints(n_clusters);
        for (int i = 0; i < N; ++i) {
            int cl = chr_cluster[segs[i].chr_idx];
            if (segs[i].has_cent) cl_bridges[cl].push_back(i);
            else if (segs[i].is_ptel || segs[i].is_qtel) cl_tels[cl].push_back(i);
            else cl_ints[cl].push_back(i);
        }

        // Maintain active free broken ends for bridges (one free end per bridge)
        vector<int> bridge_free_node(N, -1);
        for (int i = 0; i < N; ++i) {
            if (segs[i].has_cent) {
                bridge_free_node[i] = segs[i].is_ptel ? (2 * i + 1) : (2 * i);
            }
        }

        vector<pair<int, int>> joins;
        int total_circles = 0;

        for (int cl = 0; cl < n_clusters; ++cl) {
            auto& bpool = cl_bridges[cl];
            auto& tpool = cl_tels[cl];
            auto& ipool = cl_ints[cl];
            rng.shuffle_vec(ipool);

            // Track which internal segments are still unused
            vector<int> avail_int = ipool;

            auto pop_int_prefer_chr = [&](int prefer_chr, int avoid_chr, int prefer_hap) -> int {
                if (avail_int.empty()) return -1;
                int pick = -1;
                for (int i = 0; i < (int)avail_int.size(); ++i) {
                    const auto& s = segs[avail_int[i]];
                    if (prefer_chr >= 0 && s.chr_idx == prefer_chr && (prefer_hap < 0 || s.hap == prefer_hap)) {
                        pick = i; break;
                    }
                }
                if (pick < 0 && avoid_chr >= 0) {
                    for (int i = 0; i < (int)avail_int.size(); ++i) {
                        if (segs[avail_int[i]].chr_idx != avoid_chr) { pick = i; break; }
                    }
                }
                if (pick < 0) pick = 0;
                int iv = avail_int[pick];
                avail_int.erase(avail_int.begin() + pick);
                return iv;
            };

            // (a) First guarantee at least 1 G1 circle in cluster 0 (and more in panel 6 / large clusters)
            int target_circles = 1;
            if (panel_id == 6) target_circles = rng.randint(2, max(2, min(5, (int)avail_int.size() / 2 + 1)));
            else if (panel_id == 9) target_circles = rng.randint(2, 4);
            else if (panel_id == 0 || panel_id == 11) target_circles = rng.randint(1, 2);
            else if (panel_id == 3 || panel_id == 4) target_circles = rng.randint(1, 2);

            for (int ci = 0; ci < target_circles && !avail_int.empty(); ++ci) {
                int len = 1;
                if (avail_int.size() >= 2 && (panel_id == 6 || panel_id == 3 || panel_id == 4 || panel_id == 11 || rng.bern(0.45))) {
                    len = min((int)avail_int.size(), rng.randint(2, (panel_id == 6 ? 3 : 2)));
                }
                // Reserve at least 1 internal segment if needed for cross-chr bridge in panel 3
                if (panel_id == 3 && (int)avail_int.size() - len < C - 1 && len > 1) len = 1;

                vector<int> ring;
                int first_iv = pop_int_prefer_chr(-1, -1, -1);
                ring.push_back(first_iv);
                for (int k = 1; k < len; ++k) {
                    int prev_c = segs[ring.back()].chr_idx;
                    int prev_h = segs[ring.back()].hap;
                    int nxt = -1;
                    if (panel_id == 4) {
                        // Prefer opposite homolog on SAME chromosome!
                        nxt = pop_int_prefer_chr(prev_c, -1, 1 - prev_h);
                    } else if (panel_id == 3 || panel_id == 11) {
                        // Prefer DIFFERENT chromosome!
                        nxt = pop_int_prefer_chr(-1, prev_c, -1);
                    } else {
                        nxt = pop_int_prefer_chr(-1, -1, -1);
                    }
                    if (nxt >= 0) ring.push_back(nxt);
                }
                // Wire ring into a closed G1 circle with random orientations
                vector<pair<int, int>> ends;
                for (int iv : ring) {
                    bool flip_dir = rng.bern(0.5);
                    ends.push_back(flip_dir ? make_pair(2 * iv + 1, 2 * iv) : make_pair(2 * iv, 2 * iv + 1));
                }
                for (int k = 0; k < (int)ends.size(); ++k) {
                    int u = ends[k].second;
                    int v = ends[(k + 1) % ends.size()].first;
                    joins.push_back({u, v});
                }
                total_circles++;
            }

            // (b) Special Panel 3 (Translocation Phase Transfer):
            // Explicitly chain chromosomes 0 -> 1 -> 2 -> ... -> C-1 via translocated bridges/acentrics!
            if (panel_id == 3 && cl == 0) {
                for (int c = 0; c < C - 1 && !avail_int.empty(); ++c) {
                    // Find a bridge on chr c and attach an internal interval from chr c+1!
                    int b_iv = -1;
                    for (int cand : bpool) {
                        if (segs[cand].chr_idx == c) { b_iv = cand; break; }
                    }
                    int ext_iv = pop_int_prefer_chr(c + 1, -1, -1);
                    if (b_iv >= 0 && ext_iv >= 0) {
                        bool inv = rng.bern(0.5);
                        int entry_node = inv ? (2 * ext_iv + 1) : (2 * ext_iv);
                        int exit_node  = inv ? (2 * ext_iv) : (2 * ext_iv + 1);
                        joins.push_back({bridge_free_node[b_iv], entry_node});
                        bridge_free_node[b_iv] = exit_node;
                    }
                    // Also try linking a second bridge or tel_acentric from c+1 to c (or c to c+1) for strong relay
                    if (!avail_int.empty()) {
                        int t_iv = -1;
                        for (int cand : tpool) {
                            if (segs[cand].chr_idx == c) { t_iv = cand; break; }
                        }
                        int ext2 = pop_int_prefer_chr(c + 1, -1, -1);
                        if (t_iv >= 0 && ext2 >= 0) {
                            int t_free = segs[t_iv].is_ptel ? (2 * t_iv + 1) : (2 * t_iv);
                            bool inv = rng.bern(0.5);
                            int entry_node = inv ? (2 * ext2 + 1) : (2 * ext2);
                            joins.push_back({t_free, entry_node});
                            // Remove t_iv from tpool so we don't reuse its free end
                            tpool.erase(find(tpool.begin(), tpool.end(), t_iv));
                        }
                    }
                }
            }

            // (c) Extend bridges with remaining internal segments (including inverted / inter-homolog / inter-chr)
            int n_bridge_exts = (int)avail_int.size() / 2;
            if (panel_id == 1) n_bridge_exts = max(1, (int)avail_int.size() * 2 / 3);
            else if (panel_id == 4) n_bridge_exts = (int)avail_int.size() / 2;
            else if (panel_id == 10) n_bridge_exts = min(2, (int)avail_int.size());

            vector<int> b_order = bpool;
            rng.shuffle_vec(b_order);
            for (int e = 0; e < n_bridge_exts && !avail_int.empty() && !b_order.empty(); ++e) {
                int b_iv = b_order[e % b_order.size()];
                int b_chr = segs[b_iv].chr_idx;
                int b_hap = segs[b_iv].hap;
                int ext_iv = -1;
                if (panel_id == 4) {
                    // Inter-homolog extension on same chromosome!
                    ext_iv = pop_int_prefer_chr(b_chr, -1, 1 - b_hap);
                } else if (panel_id == 11 || panel_id == 0 || panel_id == 9) {
                    ext_iv = rng.bern(0.6) ? pop_int_prefer_chr(-1, b_chr, -1) : pop_int_prefer_chr(b_chr, -1, 1 - b_hap);
                } else {
                    ext_iv = pop_int_prefer_chr(-1, -1, -1);
                }
                if (ext_iv < 0) break;
                bool inv = (panel_id == 1) ? rng.bern(0.85) : rng.bern(0.5);
                int entry_node = inv ? (2 * ext_iv + 1) : (2 * ext_iv);
                int exit_node  = inv ? (2 * ext_iv) : (2 * ext_iv + 1);
                joins.push_back({bridge_free_node[b_iv], entry_node});
                bridge_free_node[b_iv] = exit_node;
            }

            // (d) Wire some remaining internal segments onto 1-telomere linear acentrics or into 0-telomere chains
            rng.shuffle_vec(tpool);
            int t_idx = 0;
            while (!avail_int.empty()) {
                double r = rng.uni();
                if (r < 0.35 && t_idx < (int)tpool.size()) {
                    // Attach to a 1-telomere linear acentric (keeping 1 telomere, 1 free end)
                    int t_iv = tpool[t_idx++];
                    int t_free = segs[t_iv].is_ptel ? (2 * t_iv + 1) : (2 * t_iv);
                    int ext_iv = (panel_id == 4)
                        ? pop_int_prefer_chr(segs[t_iv].chr_idx, -1, 1 - segs[t_iv].hap)
                        : pop_int_prefer_chr(-1, segs[t_iv].chr_idx, -1);
                    bool inv = rng.bern(0.5);
                    int entry_node = inv ? (2 * ext_iv + 1) : (2 * ext_iv);
                    joins.push_back({t_free, entry_node});
                } else if (r < 0.65 && avail_int.size() >= 2) {
                    // Join two internal intervals into a 2-interval 0-telomere linear acentric
                    int iv1 = pop_int_prefer_chr(-1, -1, -1);
                    int iv2 = (panel_id == 4)
                        ? pop_int_prefer_chr(segs[iv1].chr_idx, -1, 1 - segs[iv1].hap)
                        : pop_int_prefer_chr(-1, segs[iv1].chr_idx, -1);
                    int u = rng.bern(0.5) ? (2 * iv1 + 1) : (2 * iv1);
                    int v = rng.bern(0.5) ? (2 * iv2) : (2 * iv2 + 1);
                    joins.push_back({u, v});
                } else if (r < 0.80 && (panel_id == 6 || panel_id == 9)) {
                    // Make another 1-interval circle
                    int iv1 = pop_int_prefer_chr(-1, -1, -1);
                    joins.push_back({2 * iv1, 2 * iv1 + 1});
                    total_circles++;
                } else {
                    // Leave as 1-interval 0-telomere linear acentric
                    pop_int_prefer_chr(-1, -1, -1);
                }
            }
        }

        if (total_circles == 0 || (int)joins.size() > N) continue;

        // Build derivative genome using clean path.hpp
        g.get_derivative_genome(joins);
        call.joins = joins;

        // Verify path classes and count them
        int P = (int)g.paths.size();
        int n_bridge = 0, n_lin = 0, n_circ = 0;
        bool bad_path = false;
        vector<int> iv_path(N, -1), iv_walk_pos(N, -1);
        vector<bool> iv_inc(N, true);

        call.path_class.assign(P, 0);
        for (int pid = 0; pid < P; ++pid) {
            const path& p = g.paths[pid];
            int m = (int)p.nodes.size() / 2;
            for (int t = 0; t < m; ++t) {
                int u = p.nodes[2 * t], v = p.nodes[2 * t + 1];
                int iv = u / 2;
                iv_path[iv] = pid;
                iv_walk_pos[iv] = t;
                iv_inc[iv] = (u < v);
            }
            if (p.is_circle) {
                if (p.n_centromere != 0) { bad_path = true; break; }
                call.path_class[pid] = 2;
                n_circ++;
            } else if (p.n_centromere == 1) {
                if (p.type != PTEL) { bad_path = true; break; }
                call.path_class[pid] = 0;
                n_bridge++;
            } else if (p.n_centromere == 0 && p.type != COMPLETE) {
                call.path_class[pid] = 1;
                n_lin++;
            } else {
                bad_path = true; break;
            }
        }
        if (bad_path || n_bridge == 0 || n_lin == 0 || n_circ == 0) continue;

        // 4. Generate candidate rupture sites for every bridge (1..4 sites per bridge, K <= 80)
        // Strictly distal to the centromere along the bridge walk!
        map<int, int> chr_to_idx;
        for (int c = 0; c < C; ++c) chr_to_idx[g.chromosomes[c].id] = c;

        int max_sites_per_bridge = min(4, max(1, 80 / n_bridge));
        vector<Site> sites;
        bool bad_sites = false;
        for (int pid = 0; pid < P; ++pid) {
            if (call.path_class[pid] != 0) continue;
            const path& p = g.paths[pid];
            int m = (int)p.nodes.size() / 2;

            // Find centromeric walk step
            int t_cent = -1;
            for (int t = 0; t < m; ++t) {
                int iv = p.nodes[2 * t] / 2;
                if (segs[iv].has_cent) { t_cent = t; break; }
            }
            if (t_cent < 0) { bad_sites = true; break; }

            // Collect valid distal candidate ranges (iv, after_lo, after_hi)
            struct DistalSpan { int iv, alo, ahi; };
            vector<DistalSpan> spans;
            for (int t = t_cent; t < m; ++t) {
                int iv = p.nodes[2 * t] / 2;
                const Interval& itv = g.intervals[iv];
                const Chrom& ch = g.chromosomes[chr_to_idx[itv.chr]];
                int alo = itv.lo, ahi = itv.hi - 1;
                if (t == t_cent) {
                    if (iv_inc[iv]) {
                        alo = max(alo, ch.last); // gap after>=ch.last leaves centromere proximal
                    } else {
                        ahi = min(ahi, ch.first - 1); // gap after<=ch.first-1 leaves centromere proximal
                    }
                }
                if (alo <= ahi) spans.push_back({iv, alo, ahi});
            }
            if (spans.empty()) { bad_sites = true; break; }

            int k_sites = 2;
            if (panel_id == 7) k_sites = rng.randint(min(3, max_sites_per_bridge), max_sites_per_bridge);
            else if (panel_id == 9) k_sites = rng.randint(1, min(3, max_sites_per_bridge));
            else if (panel_id == 10) k_sites = rng.randint(1, min(3, max_sites_per_bridge));
            else if (panel_id == 11 || panel_id == 1) k_sites = rng.randint(2, max_sites_per_bridge);
            else k_sites = rng.randint(2, min(3, max_sites_per_bridge));

            // Pick k_sites distinct (iv, after) positions
            set<pair<int, int>> used;
            vector<Site> bsites;
            for (int s = 0; s < k_sites; ++s) {
                // In panel 7/8/11, place multiple sites in the same or adjacent distal spans for fine localization
                int sp_idx = (panel_id == 7 && s > 0 && rng.bern(0.75)) ? 0 : rng.randint(0, (int)spans.size() - 1);
                const auto& sp = spans[sp_idx];
                int after_pos = sp.alo;
                if (panel_id == 10 && s == 0 && (call_idx % 5 == 0)) {
                    after_pos = rng.bern(0.5) ? sp.alo : sp.ahi; // exact boundary site!
                } else if (panel_id == 7 && !bsites.empty() && bsites[0].interval == sp.iv) {
                    // Place within 8%..25% of span length from first site for challenging fine localization
                    int span_len = max(1, sp.ahi - sp.alo);
                    int delta = (int)(span_len * rng.urange(0.06, 0.22)) * (rng.bern(0.5) ? 1 : -1);
                    after_pos = max(sp.alo, min(sp.ahi, bsites[0].after + delta));
                } else {
                    after_pos = rng.randint(sp.alo, sp.ahi);
                }
                int tries = 0;
                while (used.count({sp.iv, after_pos}) && tries < 20) {
                    after_pos = rng.randint(sp.alo, sp.ahi);
                    tries++;
                }
                if (used.count({sp.iv, after_pos})) continue;
                used.insert({sp.iv, after_pos});

                double w = rng.urange(0.3, 1.8);
                if (panel_id == 7 || panel_id == 5 || panel_id == 11) {
                    // Skewed weights across [0.1, 2.0]
                    w = rng.bern(0.4) ? rng.urange(0.1, 0.35) : rng.urange(0.9, 2.0);
                }
                bsites.push_back({sp.iv, after_pos, clean_double(w, 0.1, 2.0)});
            }
            if (bsites.empty()) { bad_sites = true; break; }
            for (auto& st : bsites) sites.push_back(st);
        }
        if (bad_sites || sites.empty() || (int)sites.size() > 80) continue;

        // Shuffle site order in panel 1, 7, 11 (and occasionally others) to verify original input order!
        if (panel_id == 1 || panel_id == 7 || panel_id == 11 || rng.bern(0.4)) {
            rng.shuffle_vec(sites);
        }
        g.sites = move(sites);

        // Group sites by path in original g.sites order
        vector<vector<int>> path_sites(P);
        for (int s = 0; s < (int)g.sites.size(); ++s) {
            path_sites[iv_path[g.sites[s].interval]].push_back(s);
        }
        call.path_dim.assign(P, 0);
        for (int pid = 0; pid < P; ++pid) {
            if (call.path_class[pid] == 0) call.path_dim[pid] = 2 * (int)path_sites[pid].size();
            else if (call.path_class[pid] == 1) call.path_dim[pid] = 2;
            else call.path_dim[pid] = 3;
        }

        // 5. Generate measurement windows per chromosome!
        // Focus windows on active genomic segments (distal bridge regions, linear acentrics, G1 circles)
        // plus straddling windows across interval/site boundaries so every path is observed and
        // homolog dosage reflects active rearrangement physics (not diluted by empty proximal arms).
        vector<vector<int>> chr_ivs(C);
        for (int iv = 0; iv < N; ++iv) chr_ivs[chr_to_idx[g.intervals[iv].chr]].push_back(iv);

        // Identify for each interval its active genomic span [act_lo, act_hi] (or {-1,-1} if purely proximal)
        vector<pair<int, int>> iv_active(N, {-1, -1});
        for (int iv = 0; iv < N; ++iv) {
            int pid = iv_path[iv];
            if (call.path_class[pid] != 0) {
                iv_active[iv] = {g.intervals[iv].lo, g.intervals[iv].hi};
            } else {
                // Bridge: active if walk_pos > min site walk_pos, or contains a site
                int t_iv = iv_walk_pos[iv];
                int min_t = 1e9;
                int min_alo = g.intervals[iv].hi + 1, max_ahi = g.intervals[iv].lo - 1;
                for (int si : path_sites[pid]) {
                    const Site& st = g.sites[si];
                    int t_s = iv_walk_pos[st.interval];
                    min_t = min(min_t, t_s);
                    if (t_s == t_iv) {
                        if (iv_inc[iv]) {
                            min_alo = min(min_alo, st.after + 1);
                            max_ahi = max(max_ahi, g.intervals[iv].hi);
                        } else {
                            min_alo = min(min_alo, g.intervals[iv].lo);
                            max_ahi = max(max_ahi, st.after);
                        }
                    }
                }
                if (t_iv > min_t) {
                    iv_active[iv] = {g.intervals[iv].lo, g.intervals[iv].hi};
                } else if (min_alo <= max_ahi) {
                    iv_active[iv] = {min_alo, max_ahi};
                }
            }
        }

        // Helper to build noise (st, sc) for a window on chromosome c
        struct NoisePair { double st, sc; };
        auto sample_noise = [&](int c, int w_local_idx, bool is_anchor_win, double mult) -> NoisePair {
            double st = 0.65, sc = 0.65;
            if (panel_id == 0) {
                st = rng.urange(0.54, 0.92);
                sc = rng.urange(0.54, 0.92);
            } else if (panel_id == 1) {
                st = rng.urange(0.55, 0.93);
                sc = rng.urange(0.55, 0.93);
            } else if (panel_id == 2) {
                if (chr_bimodal[c] && !is_anchor_win) {
                    st = rng.urange(1.42, 2.58); // noisy total
                    sc = rng.urange(0.30, 0.49); // sharp contrast!
                } else {
                    st = rng.urange(0.50, 0.84);
                    sc = rng.urange(0.48, 0.82);
                }
            } else if (panel_id == 3) {
                if (c == 0) {
                    st = rng.urange(0.34, 0.60); // anchor chr: sharp total
                    sc = rng.urange(0.46, 0.78);
                } else {
                    st = rng.urange(1.90, 3.80); // relay chr: noisy total, sharp contrast!
                    sc = rng.urange(0.38, 0.66);
                }
            } else if (panel_id == 4) {
                if (chr_sharp_tot_noisy_con[c] && !is_anchor_win) {
                    st = rng.urange(0.30, 0.54); // sharp total -> strong u+v coupling!
                    sc = rng.urange(1.02, 1.92); // noisy contrast!
                } else {
                    st = rng.urange(0.50, 0.85);
                    sc = rng.urange(0.46, 0.78);
                }
            } else if (panel_id == 5) {
                st = rng.urange(0.78, 1.44);
                sc = rng.urange(0.78, 1.44);
            } else if (panel_id == 6) {
                st = rng.urange(0.56, 0.94);
                sc = rng.urange(0.56, 0.94);
            } else if (panel_id == 7) {
                st = rng.urange(0.52, 0.88);
                sc = rng.urange(0.52, 0.88);
            } else if (panel_id == 8) {
                // Extreme heteroscedasticity across [0.05, 10.0]
                int mode = w_local_idx % 5;
                if (mode == 0) { st = rng.urange(0.05, 0.15); sc = rng.urange(3.5, 10.0); }
                else if (mode == 1) { st = rng.urange(3.5, 10.0); sc = rng.urange(0.05, 0.15); }
                else if (mode == 2) { st = rng.urange(0.62, 1.05); sc = rng.urange(0.62, 1.05); }
                else if (mode == 3) { st = rng.urange(2.2, 8.2); sc = rng.urange(0.46, 0.80); }
                else { st = rng.urange(0.46, 0.80); sc = rng.urange(2.2, 8.2); }
            } else if (panel_id == 9) {
                st = rng.urange(0.60, 1.00);
                sc = rng.urange(0.60, 1.00);
            } else if (panel_id == 10) {
                st = rng.urange(0.52, 0.88);
                sc = rng.urange(0.52, 0.88);
            } else if (panel_id == 11) {
                if (chr_bimodal[c] && !is_anchor_win) {
                    st = rng.urange(1.60, 3.15);
                    sc = rng.urange(0.34, 0.58);
                } else if (chr_sharp_tot_noisy_con[c] && !is_anchor_win) {
                    st = rng.urange(0.32, 0.56);
                    sc = rng.urange(1.15, 2.25);
                } else {
                    st = rng.urange(0.56, 0.96);
                    sc = rng.urange(0.56, 0.96);
                }
            }
            return {clean_double(st * mult, 0.05, 10.0), clean_double(sc * mult, 0.05, 10.0)};
        };

        // Count intervals per path so 1-interval G1 circles always get 2 windows
        vector<int> path_n_ivs(P, 0);
        for (int iv = 0; iv < N; ++iv) path_n_ivs[iv_path[iv]]++;

        vector<Window> wins;
        int w_budget = 200;
        for (int c = 0; c < C && (int)wins.size() < w_budget; ++c) {
            const Chrom& ch = g.chromosomes[c];
            struct CandWin { int lo, hi; double mult; int prio; };
            vector<CandWin> cand_spans;

            // (i) Ensure every active interval on chr c gets dedicated/straddling coverage
            for (int iv : chr_ivs[c]) {
                auto [alo, ahi] = iv_active[iv];
                if (alo < 0 || alo > ahi) continue;
                int pid = iv_path[iv];
                int alen = ahi - alo + 1;

                int n_sub = 1;
                double wmult = 1.0;
                if (call.path_class[pid] == 2) {
                    // G1 circles have delta-x = 1 (vs 2 for linear acentrics): ensure >= 2 windows total
                    n_sub = (path_n_ivs[pid] == 1) ? 2 : 1;
                    if (panel_id == 5) n_sub = max(n_sub, 2);
                    wmult = 0.85;
                    if (panel_id == 0) wmult = 0.77;
                    else if (panel_id == 1 || panel_id == 7 || panel_id == 10) wmult = 0.81;
                    else if (panel_id == 5) wmult = 0.73;
                    else if (panel_id == 9) wmult = 0.78;
                    else if (panel_id == 8) wmult = 0.98;
                } else if (call.path_class[pid] == 1) {
                    n_sub = (panel_id == 5) ? 2 : 1;
                    wmult = 1.03;
                    if (panel_id == 0 || panel_id == 6 || panel_id == 10) wmult = 0.96;
                    else if (panel_id == 3 || panel_id == 11) wmult = 1.00;
                    else if (panel_id == 5 || panel_id == 7 || panel_id == 8) wmult = 1.08;
                } else {
                    // Bridge distal: 1 window (or 2 on panel 5) straddling sites
                    n_sub = (panel_id == 5) ? 2 : 1;
                    wmult = (panel_id == 7) ? 0.92 : 0.96;
                }

                // For bridges with multiple sites inside this interval, place split windows across cuts
                vector<int> iv_cuts;
                if (call.path_class[pid] == 0) {
                    for (int si : path_sites[pid]) {
                        if (g.sites[si].interval == iv) iv_cuts.push_back(g.sites[si].after);
                    }
                    sort(iv_cuts.begin(), iv_cuts.end());
                }

                if (iv_cuts.size() >= 2 && (panel_id == 7 || rng.bern(0.86))) {
                    // Split across cuts (up to 3 sub-windows) so sites are moderately separable
                    int prev_p = alo;
                    int max_splits = (panel_id == 7) ? min((int)iv_cuts.size(), 3) : min((int)iv_cuts.size(), 2);
                    for (int ci = 0; ci < max_splits; ++ci) {
                        int cut_p = iv_cuts[(ci * (int)iv_cuts.size()) / max_splits];
                        int pad = (int)((ahi - alo) * rng.urange(-0.04, 0.05));
                        int sp = max(prev_p, min(ahi - 1, cut_p + pad));
                        cand_spans.push_back({prev_p, sp, wmult, 0});
                        prev_p = sp + 1;
                    }
                    if (prev_p <= ahi) cand_spans.push_back({prev_p, ahi, wmult, 1});
                } else {
                    for (int s = 0; s < n_sub; ++s) {
                        int sub_lo = alo + (int)((int64_t)alen * s / n_sub);
                        int sub_hi = (s == n_sub - 1) ? ahi : (alo + (int)((int64_t)alen * (s + 1) / n_sub) - 1);
                        int slen = max(1, sub_hi - sub_lo + 1);
                        int pad_l = rng.bern(0.45) ? (int)(slen * rng.urange(-0.15, 0.18)) : 0;
                        int pad_r = rng.bern(0.45) ? (int)(slen * rng.urange(-0.15, 0.18)) : 0;
                        int wlo = max(1, min(sub_hi, sub_lo + pad_l));
                        int whi = min(ch.length, max(wlo, sub_hi + pad_r));
                        cand_spans.push_back({wlo, whi, wmult, (s == 0 ? 0 : 1)});
                    }
                }
            }

            // (ii) In panel 5 (overlapping partial windows), add nested & shifted overlapping windows
            if (panel_id == 5 && !cand_spans.empty()) {
                int base_n = (int)cand_spans.size();
                for (int extra = 0; extra < min(7, base_n); ++extra) {
                    auto cw = cand_spans[rng.randint(0, base_n - 1)];
                    int len = max(100, cw.hi - cw.lo + 1);
                    int wlo = max(1, cw.lo + (int)(len * rng.urange(-0.28, 0.32)));
                    int whi = min(ch.length, cw.hi + (int)(len * rng.urange(-0.32, 0.28)));
                    if (wlo <= whi) cand_spans.push_back({wlo, whi, cw.mult, 2});
                }
            }

            // (iii) In panel 10 (boundary), include a 1-bp window on an active span and occasional full-chr window
            if (panel_id == 10 && c == 0 && !cand_spans.empty()) {
                if (call_idx % 4 == 0) {
                    auto cw = cand_spans[0];
                    int pos = rng.randint(cw.lo, cw.hi);
                    cand_spans.push_back({pos, pos, 1.0, 2});
                }
                if (call_idx % 6 == 1) {
                    cand_spans.push_back({1, ch.length, 1.0, 2});
                }
            }

            // Sort by priority (0 = core per-interval coverage first!) so capping NEVER starves a circle/acentric
            stable_sort(cand_spans.begin(), cand_spans.end(), [](const CandWin& a, const CandWin& b){
                return a.prio < b.prio;
            });
            int max_w_chr = (panel_id == 9) ? max(10, 195 / C) : (panel_id == 5 ? 28 : 20);
            if ((int)cand_spans.size() > max_w_chr) cand_spans.resize(max_w_chr);

            int total_w_c = (int)cand_spans.size();
            for (int wi = 0; wi < total_w_c && (int)wins.size() < w_budget; ++wi) {
                auto cw = cand_spans[wi];
                bool is_anchor = false;
                if (panel_id == 2 && chr_bimodal[c] && wi == 0) is_anchor = rng.bern(0.35);
                if (panel_id == 4 && chr_sharp_tot_noisy_con[c] && (wi == 0 || wi == 1)) is_anchor = true;
                if (panel_id == 11 && (chr_bimodal[c] || chr_sharp_tot_noisy_con[c]) && wi == 0) is_anchor = true;
                auto [st, sc] = sample_noise(c, wi, is_anchor, cw.mult);
                wins.push_back({ch.id, cw.lo, cw.hi, 0.0, 0.0, st, sc});
            }
        }
        if (wins.empty() || (int)wins.size() > 200) continue;
        g.windows = move(wins);

        // 6. Compute exact window coefficients and verify factor-graph tractability!
        int W = (int)g.windows.size();
        call.win_coefs.resize(W);
        call.max_win_paths = 0;
        bool too_wide = false;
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
                if (uv.first.empty()) {
                    uv.first.assign(call.path_dim[pid], 0.0);
                    uv.second.assign(call.path_dim[pid], 0.0);
                }
                auto& tgt = (itv.hap == 0) ? uv.first : uv.second;
                if (call.path_class[pid] == 1) {
                    tgt[0] -= frac; tgt[1] += frac;
                } else if (call.path_class[pid] == 2) {
                    tgt[0] -= frac; tgt[2] += frac;
                } else {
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
                        if (df > 0.0) {
                            tgt[2 * i] -= df;
                            tgt[2 * i + 1] += df;
                        }
                    }
                }
            }
            int active_cnt = 0;
            size_t factor_sz = 2; // include phase
            for (auto& [pid, uv] : p_uv) {
                bool nz = false;
                for (int d = 0; d < call.path_dim[pid]; ++d) {
                    if (uv.first[d] != 0.0 || uv.second[d] != 0.0) { nz = true; break; }
                }
                if (nz) {
                    call.win_coefs[w].push_back({pid, move(uv.first), move(uv.second)});
                    active_cnt++;
                    factor_sz *= (size_t)call.path_dim[pid];
                }
            }
            call.max_win_paths = max(call.max_win_paths, active_cnt);
            if (active_cnt > 5 || factor_sz > 2048) { too_wide = true; break; }
        }
        if (too_wide) continue;

        // Also verify min-weight elimination clique size <= 8192 so exact inference is always fast
        {
            int V = P + C;
            vector<int> vdim(V, 2);
            for (int pid = 0; pid < P; ++pid) vdim[pid] = call.path_dim[pid];
            vector<vector<bool>> adj(V, vector<bool>(V, false));
            for (int w = 0; w < W; ++w) {
                vector<int> sc;
                for (const auto& t : call.win_coefs[w]) sc.push_back(t.pid);
                if (!sc.empty()) sc.push_back(P + chr_to_idx[g.windows[w].chr]);
                for (size_t i = 0; i < sc.size(); ++i)
                    for (size_t j = i + 1; j < sc.size(); ++j)
                        adj[sc[i]][sc[j]] = adj[sc[j]][sc[i]] = true;
            }
            vector<bool> elim(V, false);
            double max_log_clq = 0.0;
            for (int step = 0; step < V; ++step) {
                int best = -1; double bc = 1e300;
                for (int u = 0; u < V; ++u) {
                    if (elim[u]) continue;
                    double lw = log((double)vdim[u]);
                    for (int v = 0; v < V; ++v) if (!elim[v] && adj[u][v]) lw += log((double)vdim[v]);
                    if (lw < bc) { bc = lw; best = u; }
                }
                max_log_clq = max(max_log_clq, bc);
                vector<int> nbrs;
                for (int v = 0; v < V; ++v) if (!elim[v] && adj[best][v]) nbrs.push_back(v);
                for (size_t i = 0; i < nbrs.size(); ++i)
                    for (size_t j = i + 1; j < nbrs.size(); ++j)
                        adj[nbrs[i]][nbrs[j]] = adj[nbrs[j]][nbrs[i]] = true;
                elim[best] = true;
            }
            if (exp(max_log_clq) > 8192.0) continue;
        }

        // 7. Sample ground truth from exact priors & simulate assay measurements!
        call.path_true_state.assign(P, 0);
        for (int pid = 0; pid < P; ++pid) {
            if (call.path_class[pid] == 1) {
                call.path_true_state[pid] = rng.bern(0.5) ? 1 : 0;
            } else if (call.path_class[pid] == 2) {
                double r = rng.uni();
                call.path_true_state[pid] = (r < 0.25) ? 0 : ((r < 0.75) ? 1 : 2);
            } else {
                const auto& ps = path_sites[pid];
                double sw = 0.0;
                for (int si : ps) sw += g.sites[si].weight;
                double r = rng.uni() * sw, acc = 0.0;
                int s_pick = (int)ps.size() - 1;
                for (int i = 0; i < (int)ps.size(); ++i) {
                    acc += g.sites[ps[i]].weight;
                    if (r <= acc) { s_pick = i; break; }
                }
                int dir = rng.bern(0.5) ? 1 : 0;
                call.path_true_state[pid] = 2 * s_pick + dir;
            }
        }
        call.chr_true_phase.assign(C, 0);
        for (int c = 0; c < C; ++c) {
            call.chr_true_phase[c] = rng.bern(g.chromosomes[c].flip) ? 1 : 0;
        }

        call.true_u.assign(W, 0.0);
        call.true_v.assign(W, 0.0);
        for (int w = 0; w < W; ++w) {
            double u = 0.0, v = 0.0;
            for (const auto& t : call.win_coefs[w]) {
                int st = call.path_true_state[t.pid];
                u += t.u[st];
                v += t.v[st];
            }
            call.true_u[w] = u;
            call.true_v[w] = v;
            int c = chr_to_idx[g.windows[w].chr];
            double s = (call.chr_true_phase[c] == 0) ? 1.0 : -1.0;
            g.windows[w].total = (u + v) + g.windows[w].st * rng.normal();
            g.windows[w].contrast = s * (u - v) + g.windows[w].sc * rng.normal();
        }
        return call;
    }
    cerr << "FATAL: failed to generate valid call for panel " << panel_id << " call " << call_idx << "\n";
    exit(99);
}

static void write_panel_input(const vector<GeneratedCall>& calls, const string& path) {
    ofstream out(path);
    out << setprecision(12);
    out << calls.size() << "\n";
    for (const auto& call : calls) {
        const Genome& g = call.g;
        out << g.chromosomes.size() << ' ' << g.intervals.size() << ' '
            << call.joins.size() << ' ' << g.sites.size() << ' ' << g.windows.size() << "\n";
        for (const auto& ch : g.chromosomes)
            out << ch.id << ' ' << ch.length << ' ' << ch.first << ' ' << ch.last << ' ' << ch.flip << "\n";
        for (const auto& iv : g.intervals)
            out << iv.chr << ' ' << iv.hap << ' ' << iv.lo << ' ' << iv.hi << "\n";
        for (const auto& [u, v] : call.joins)
            out << u << ' ' << v << "\n";
        for (const auto& st : g.sites)
            out << st.interval << ' ' << st.after << ' ' << st.weight << "\n";
        for (const auto& w : g.windows)
            out << w.chr << ' ' << w.lo << ' ' << w.hi << ' ' << w.total << ' '
                << w.contrast << ' ' << w.st << ' ' << w.sc << "\n";
    }
}

struct PanelEval {
    bool ok = false;
    string error;
    double elapsed_sec = 0.0;
    array<double, 5> scores = {1e9, 1e9, 1e9, 1e9, 1e9};
};

static PanelEval run_and_score_panel(
    const string& exe_path,
    const string& workdir,
    const string& in_file,
    const string& out_file,
    const vector<GeneratedCall>& calls,
    int timeout_sec
) {
    PanelEval res;
    auto t0 = chrono::steady_clock::now();
    // Run candidate in isolated empty workdir with ulimit -v 2097152 (2 GiB) and ulimit -f 131072 (64 MiB)
    ostringstream cmd;
    cmd << "cd '" << workdir << "' && ulimit -v 2097152 && ulimit -f 131072 && timeout -k 5 "
        << timeout_sec << " '" << exe_path << "' < '" << in_file << "' > '" << out_file << "' 2> '"
        << out_file << ".err'";
    int rc = system(cmd.str().c_str());
    auto t1 = chrono::steady_clock::now();
    res.elapsed_sec = chrono::duration<double>(t1 - t0).count();

    if (rc == -1) { res.error = "system_fork_failed"; return res; }
    if (!WIFEXITED(rc)) { res.error = "candidate_killed_by_signal"; return res; }
    int code = WEXITSTATUS(rc);
    if (code == 124 || code == 137) { res.error = "candidate_timeout"; return res; }
    if (code != 0) { res.error = "candidate_nonzero_exit_" + to_string(code); return res; }

    ifstream fin(out_file);
    if (!fin) { res.error = "missing_output_file"; return res; }

    array<double, 5> sum_call = {0, 0, 0, 0, 0};
    string line;
    for (size_t ci = 0; ci < calls.size(); ++ci) {
        const auto& call = calls[ci];
        int P = (int)call.g.paths.size();
        int C = (int)call.g.chromosomes.size();
        int W = (int)call.g.windows.size();

        vector<vector<double>> path_probs(P);
        double sum_grp[4] = {0, 0, 0, 0};
        int cnt_grp[4] = {0, 0, 0, 0};

        for (int row_i = 0; row_i < P + C; ++row_i) {
            if (!getline(fin, line)) {
                res.error = "eof_at_call_" + to_string(ci) + "_row_" + to_string(row_i);
                return res;
            }
            istringstream iss(line);
            vector<double> vals;
            string tok;
            while (iss >> tok) {
                char* endp = nullptr;
                double v = strtod(tok.c_str(), &endp);
                if (!endp || *endp != '\0' || !isfinite(v)) {
                    res.error = "nonfinite_or_bad_token_call_" + to_string(ci) + "_row_" + to_string(row_i);
                    return res;
                }
                vals.push_back(v);
            }
            int expected_len = (row_i < P) ? call.path_dim[row_i] : 2;
            if ((int)vals.size() != expected_len) {
                res.error = "wrong_row_len_call_" + to_string(ci) + "_row_" + to_string(row_i) +
                            "_got_" + to_string(vals.size()) + "_exp_" + to_string(expected_len);
                return res;
            }
            double s = 0.0;
            for (double v : vals) {
                if (v < 0.0 || v > 1.0) {
                    res.error = "prob_out_of_range_call_" + to_string(ci) + "_row_" + to_string(row_i);
                    return res;
                }
                s += v;
            }
            if (fabs(s - 1.0) > 1e-7) {
                res.error = "prob_sum_violation_call_" + to_string(ci) + "_row_" + to_string(row_i);
                return res;
            }

            int truth = (row_i < P) ? call.path_true_state[row_i] : call.chr_true_phase[row_i - P];
            double brier = 0.0;
            for (int j = 0; j < expected_len; ++j) {
                double diff = vals[j] - (j == truth ? 1.0 : 0.0);
                brier += diff * diff;
            }
            int grp = (row_i < P) ? call.path_class[row_i] : 3;
            sum_grp[grp] += brier;
            cnt_grp[grp]++;
            if (row_i < P) path_probs[row_i] = move(vals);
        }

        for (int g = 0; g < 4; ++g) sum_call[g] += sum_grp[g] / (double)cnt_grp[g];

        // Dosage MSE over 2W values
        double sum_dos = 0.0;
        for (int w = 0; w < W; ++w) {
            double pred_u = 0.0, pred_v = 0.0;
            for (const auto& t : call.win_coefs[w]) {
                const auto& pr = path_probs[t.pid];
                for (size_t d = 0; d < pr.size(); ++d) {
                    pred_u += pr[d] * t.u[d];
                    pred_v += pr[d] * t.v[d];
                }
            }
            double du = pred_u - call.true_u[w];
            double dv = pred_v - call.true_v[w];
            sum_dos += du * du + dv * dv;
        }
        sum_call[4] += sum_dos / (double)(2 * W);
    }

    // Check for any trailing extra output
    string extra;
    if (fin >> extra) {
        res.error = "extra_trailing_stdout";
        return res;
    }

    for (int m = 0; m < 5; ++m) res.scores[m] = sum_call[m] / (double)calls.size();
    res.ok = true;
    return res;
}

static bool files_identical(const string& a, const string& b) {
    ifstream fa(a, ios::binary), fb(b, ios::binary);
    if (!fa || !fb) return false;
    string sa((istreambuf_iterator<char>(fa)), istreambuf_iterator<char>());
    string sb((istreambuf_iterator<char>(fb)), istreambuf_iterator<char>());
    return sa == sb;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        cerr << "Usage: verify_engine <exe_path> <tmp_dir> <results_json> <reward_txt> [calls_per_panel]\n";
        return 2;
    }
    string exe_path = argv[1];
    string tmp_dir = argv[2];
    string results_path = argv[3];
    string reward_path = argv[4];
    int calls_per_panel = (argc >= 6) ? atoi(argv[5]) : CALLS_PER_PANEL;

    string run_cwd = tmp_dir + "/sandbox_cwd";
    mkdir(run_cwd.c_str(), 0755);

    // Fixed independent seeds per panel (12 distinct 64-bit seeds)
    const uint64_t PANEL_SEEDS[NUM_PANELS] = {
        0x9E3779B97F4A7C15ULL ^ 0x101ULL,
        0xBF58476D1CE4E5B9ULL ^ 0x202ULL,
        0x94D049BB133111EBULL ^ 0x303ULL,
        0xD6E8FEB86659FD93ULL ^ 0x404ULL,
        0xA5A3564E27F8862DULL ^ 0x505ULL,
        0x517CC1B727220A95ULL ^ 0x606ULL,
        0x2545F4914F6CDD1DULL ^ 0x707ULL,
        0x6C62272E07BB0142ULL ^ 0x808ULL,
        0x3C6EF372FE94F82BULL ^ 0x909ULL,
        0xBB67AE8584CAA73BULL ^ 0xA0AULL,
        0xA54FF53A5F1D36F1ULL ^ 0xB0BULL,
        0x510E527FADE682D1ULL ^ 0xC0CULL
    };

    vector<PanelEval> pevals(NUM_PANELS);
    bool all_runs_ok = true;
    double total_run_sec = 0.0;
    bool det_ok = false;
    string det_err;

    for (int p = 0; p < NUM_PANELS; ++p) {
        Rng rng(PANEL_SEEDS[p]);
        vector<GeneratedCall> calls;
        calls.reserve(calls_per_panel);
        for (int ci = 0; ci < calls_per_panel; ++ci) {
            calls.push_back(generate_call(p, ci, rng));
        }
        string in_file = tmp_dir + "/panel_" + to_string(p) + ".in";
        string out_file = tmp_dir + "/panel_" + to_string(p) + ".out";
        write_panel_input(calls, in_file);

        // Give each panel generous timeout (e.g. 45s per panel, total verifier timeout 600s)
        pevals[p] = run_and_score_panel(exe_path, run_cwd, in_file, out_file, calls, 45);
        total_run_sec += pevals[p].elapsed_sec;
        if (!pevals[p].ok) all_runs_ok = false;

        // Determinism check on Panel 1 (inverted foldbacks) via second independent run
        if (p == 1 && pevals[p].ok) {
            string out2 = tmp_dir + "/panel_1_det.out";
            PanelEval r2 = run_and_score_panel(exe_path, run_cwd, in_file, out2, calls, 45);
            if (r2.ok && files_identical(out_file, out2)) {
                det_ok = true;
            } else {
                det_ok = false;
                det_err = r2.ok ? "nondeterministic_output" : r2.error;
            }
            remove(out2.c_str());
            remove((out2 + ".err").c_str());
        }

        // Remove temp files promptly to stay well under disk budget
        remove(in_file.c_str());
        remove(out_file.c_str());
        remove((out_file + ".err").c_str());
    }

    array<double, 5> pooled = {0, 0, 0, 0, 0};
    array<double, 5> max_panel = {0, 0, 0, 0, 0};
    if (all_runs_ok) {
        for (int m = 0; m < 5; ++m) {
            for (int p = 0; p < NUM_PANELS; ++p) {
                pooled[m] += pevals[p].scores[m];
                max_panel[m] = max(max_panel[m], pevals[p].scores[m]);
            }
            pooled[m] /= (double)NUM_PANELS;
        }
    } else {
        pooled.fill(1e9);
        max_panel.fill(1e9);
    }

    // Evaluate pass/fail per panel (12 cases) + pooled SLA (1 case) + determinism (1 case) = 14 cases
    bool all_panel_ceil_ok = all_runs_ok;
    vector<bool> panel_pass(NUM_PANELS, false);
    for (int p = 0; p < NUM_PANELS; ++p) {
        bool ok = pevals[p].ok;
        if (ok) {
            for (int m = 0; m < 5; ++m) {
                if (pevals[p].scores[m] > CEIL_PANEL[m]) ok = false;
            }
        }
        panel_pass[p] = ok;
        if (!ok) all_panel_ceil_ok = false;
    }

    bool pooled_pass = all_runs_ok;
    if (pooled_pass) {
        for (int m = 0; m < 5; ++m) {
            if (pooled[m] > CEIL_POOLED[m]) pooled_pass = false;
        }
    }

    int total_cases = NUM_PANELS + 2; // 12 panels + pooled_sla + determinism
    int pass_cases = (pooled_pass ? 1 : 0) + (det_ok ? 1 : 0);
    for (int p = 0; p < NUM_PANELS; ++p) if (panel_pass[p]) pass_cases++;
    int fail_cases = total_cases - pass_cases;
    bool overall_pass = (fail_cases == 0);

    // Emit JSON results
    ofstream jf(results_path);
    jf << setprecision(8);
    jf << "{\n";
    jf << "  \"counts\": {\"total\": " << total_cases << ", \"pass\": " << pass_cases << ", \"fail\": " << fail_cases << "},\n";
    jf << "  \"overall_pass\": " << (overall_pass ? "true" : "false") << ",\n";
    jf << "  \"calls_per_panel\": " << calls_per_panel << ",\n";
    jf << "  \"total_candidate_sec\": " << total_run_sec << ",\n";
    jf << "  \"pooled\": {\n";
    for (int m = 0; m < 5; ++m) {
        double hr = (all_runs_ok ? (1.0 - pooled[m] / CEIL_POOLED[m]) * 100.0 : -100.0);
        jf << "    \"" << METRIC_NAMES[m] << "\": {\"value\": " << pooled[m]
           << ", \"ceiling\": " << CEIL_POOLED[m]
           << ", \"pass\": " << ((all_runs_ok && pooled[m] <= CEIL_POOLED[m]) ? "true" : "false")
           << ", \"headroom_pct\": " << hr << "}" << (m < 4 ? "," : "") << "\n";
    }
    jf << "  },\n";
    jf << "  \"max_panel\": {\n";
    for (int m = 0; m < 5; ++m) {
        double hr = (all_runs_ok ? (1.0 - max_panel[m] / CEIL_PANEL[m]) * 100.0 : -100.0);
        jf << "    \"" << METRIC_NAMES[m] << "\": {\"value\": " << max_panel[m]
           << ", \"ceiling\": " << CEIL_PANEL[m]
           << ", \"pass\": " << ((all_runs_ok && max_panel[m] <= CEIL_PANEL[m]) ? "true" : "false")
           << ", \"headroom_pct\": " << hr << "}" << (m < 4 ? "," : "") << "\n";
    }
    jf << "  },\n";
    jf << "  \"families\": {\n";
    for (int p = 0; p < NUM_PANELS; ++p) {
        jf << "    \"" << PANEL_FAMILIES[p] << "\": {\"pass\": " << (panel_pass[p] ? "true" : "false")
           << ", \"panel\": \"" << PANEL_NAMES[p] << "\"},\n";
    }
    jf << "    \"F13_pooled_sla_gate\": {\"pass\": " << (pooled_pass ? "true" : "false") << "},\n";
    jf << "    \"F14_determinism_gate\": {\"pass\": " << (det_ok ? "true" : "false") << "}\n";
    jf << "  },\n";
    jf << "  \"cases\": [\n";
    for (int p = 0; p < NUM_PANELS; ++p) {
        jf << "    {\"name\": \"" << PANEL_NAMES[p] << "\", \"family\": \"" << PANEL_FAMILIES[p]
           << "\", \"pass\": " << (panel_pass[p] ? "true" : "false")
           << ", \"elapsed_sec\": " << pevals[p].elapsed_sec
           << ", \"error\": \"" << pevals[p].error << "\", \"metrics\": {";
        for (int m = 0; m < 5; ++m) {
            jf << "\"" << METRIC_NAMES[m] << "\": " << pevals[p].scores[m] << (m < 4 ? ", " : "");
        }
        jf << "}},\n";
    }
    jf << "    {\"name\": \"pooled_sla\", \"family\": \"F13_pooled_sla_gate\", \"pass\": " << (pooled_pass ? "true" : "false") << "},\n";
    jf << "    {\"name\": \"determinism_check\", \"family\": \"F14_determinism_gate\", \"pass\": " << (det_ok ? "true" : "false")
       << ", \"error\": \"" << det_err << "\"}\n";
    jf << "  ]\n";
    jf << "}\n";
    jf.close();

    ofstream rf(reward_path);
    rf << (overall_pass ? "1.0\n" : "0.0\n");
    rf.close();

    // Print concise summary to stderr for calibration / logging
    cerr << "=== VERIFICATION SUMMARY (overall=" << (overall_pass ? "PASS 1.0" : "FAIL 0.0")
         << ", pass=" << pass_cases << "/" << total_cases
         << ", candidate_sec=" << fixed << setprecision(2) << total_run_sec << "s) ===\n";
    if (all_runs_ok) {
        cerr << setprecision(5);
        for (int m = 0; m < 5; ++m) {
            cerr << "  " << setw(16) << left << METRIC_NAMES[m]
                 << " pooled=" << pooled[m] << "/" << CEIL_POOLED[m]
                 << " (" << setprecision(1) << (1.0 - pooled[m]/CEIL_POOLED[m])*100.0 << "% hr)"
                 << setprecision(5)
                 << " | max_panel=" << max_panel[m] << "/" << CEIL_PANEL[m]
                 << " (" << setprecision(1) << (1.0 - max_panel[m]/CEIL_PANEL[m])*100.0 << "% hr)\n"
                 << setprecision(5);
        }
        for (int p = 0; p < NUM_PANELS; ++p) {
            cerr << "  [" << (panel_pass[p] ? "OK  " : "FAIL") << "] " << setw(38) << left << PANEL_NAMES[p]
                 << " br=" << pevals[p].scores[0]
                 << " la=" << pevals[p].scores[1]
                 << " gc=" << pevals[p].scores[2]
                 << " ph=" << pevals[p].scores[3]
                 << " ds=" << pevals[p].scores[4]
                 << " (" << setprecision(2) << pevals[p].elapsed_sec << "s)\n" << setprecision(5);
        }
    } else {
        for (int p = 0; p < NUM_PANELS; ++p) {
            if (!pevals[p].ok) cerr << "  [ERR ] " << PANEL_NAMES[p] << ": " << pevals[p].error << "\n";
        }
    }
    return 0;
}
