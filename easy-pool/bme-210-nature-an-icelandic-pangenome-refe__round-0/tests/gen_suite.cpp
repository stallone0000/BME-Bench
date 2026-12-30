// Independent deterministic synthetic homologous capture regime generator.
// Strictly implements the CONTRACT.md generative model for 12 capture regimes
// plus boundary/edge-case and determinism/isolation probes.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr char kDNA[4] = {'A', 'C', 'G', 'T'};

char comp_base(char c) {
    switch (c) {
        case 'A': return 'T';
        case 'C': return 'G';
        case 'G': return 'C';
        case 'T': return 'A';
        default: return c;
    }
}

std::string revcomp(const std::string& s) {
    std::string r(s.size(), 'A');
    for (size_t i = 0; i < s.size(); ++i) r[i] = comp_base(s[s.size() - 1 - i]);
    return r;
}

char mutate_base(char b, std::mt19937_64& rng) {
    char opts[3];
    int k = 0;
    for (char c : kDNA) if (c != b) opts[k++] = c;
    return opts[rng() % 3];
}

int rand_int(std::mt19937_64& rng, int lo, int hi) {
    std::uniform_int_distribution<int> d(lo, hi);
    return d(rng);
}

double rand_real(std::mt19937_64& rng, double lo, double hi) {
    std::uniform_real_distribution<double> d(lo, hi);
    return d(rng);
}

double rand_unit(std::mt19937_64& rng) {
    return rand_real(rng, 0.0, 1.0);
}

std::string random_dna(int len, double gc, std::mt19937_64& rng) {
    std::string s(len, 'A');
    double p_at = 0.5 * (1.0 - gc);
    double p_gc = 0.5 * gc;
    double c0 = p_at, c1 = c0 + p_gc, c2 = c1 + p_gc;
    for (int i = 0; i < len; ++i) {
        double u = rand_unit(rng);
        if (u < c0) s[i] = 'A';
        else if (u < c1) s[i] = 'C';
        else if (u < c2) s[i] = 'G';
        else s[i] = 'T';
    }
    return s;
}

std::string inject_repeats(std::string seq, int motif_len, int copies, int count, std::mt19937_64& rng) {
    int L = static_cast<int>(seq.size());
    for (int c = 0; c < count; ++c) {
        std::string motif(motif_len, 'A');
        for (int i = 0; i < motif_len; ++i) motif[i] = kDNA[rng() % 4];
        std::string rep;
        for (int i = 0; i < copies; ++i) rep += motif;
        if (static_cast<int>(rep.size()) + 20 < L) {
            int pos = rand_int(rng, 10, L - static_cast<int>(rep.size()) - 10);
            for (size_t i = 0; i < rep.size(); ++i) seq[pos + i] = rep[i];
        }
    }
    return seq;
}

std::string apply_snps(std::string seq, const std::vector<int>& positions, std::mt19937_64& rng) {
    for (int p : positions) {
        if (p >= 0 && p < static_cast<int>(seq.size())) {
            seq[p] = mutate_base(seq[p], rng);
        }
    }
    return seq;
}

std::string apply_internal_indel(const std::string& seq, int delta, double gc, std::mt19937_64& rng) {
    int L = static_cast<int>(seq.size());
    int pos = rand_int(rng, L / 3, (2 * L) / 3);
    if (delta > 0) {
        return seq.substr(0, pos) + random_dna(delta, gc, rng) + seq.substr(pos);
    } else if (delta < 0) {
        int d = -delta;
        if (pos + d < L - 20) {
            return seq.substr(0, pos) + seq.substr(pos + d);
        }
    }
    return seq;
}

int round_half_to_even(double x) {
    double r = std::nearbyint(x); // IEEE default round-to-nearest-even
    return static_cast<int>(r);
}

int sample_span(double mean, double sd, int min_span, int max_span, std::mt19937_64& rng) {
    std::normal_distribution<double> nd(mean, sd);
    for (int tries = 0; tries < 64; ++tries) {
        int s = round_half_to_even(nd(rng));
        if (s >= min_span && s <= max_span) return s;
    }
    // Exact discrete normal interval fallback
    constexpr double kInvSqrt2 = 0.70710678118654752440;
    int cnt = max_span - min_span + 1;
    std::vector<double> lps(cnt);
    double mx = -1e300;
    for (int i = 0; i < cnt; ++i) {
        int s = min_span + i;
        double z1 = (s - 0.5 - mean) / sd;
        double z2 = (s + 0.5 - mean) / sd;
        double p = 0.0;
        if (z1 >= 0.0) p = 0.5 * (std::erfc(z1 * kInvSqrt2) - std::erfc(z2 * kInvSqrt2));
        else if (z2 <= 0.0) p = 0.5 * (std::erfc(-z2 * kInvSqrt2) - std::erfc(-z1 * kInvSqrt2));
        else p = 0.5 * (std::erf(z2 * kInvSqrt2) - std::erf(z1 * kInvSqrt2));
        double zm = 0.5 * (z1 + z2);
        lps[i] = (p > 0.0) ? std::log(p) : (-0.5 * zm * zm - 20.0);
        if (lps[i] > mx) mx = lps[i];
    }
    double tot = 0.0;
    for (double& x : lps) { x = std::exp(x - mx); tot += x; }
    double u = rand_unit(rng) * tot;
    double c = 0.0;
    for (int i = 0; i < cnt; ++i) {
        c += lps[i];
        if (u <= c) return min_span + i;
    }
    return max_span;
}

std::vector<int> sample_qualities(int m, int q_mode, std::mt19937_64& rng) {
    std::vector<int> qs(m);
    for (int i = 0; i < m; ++i) {
        double frac = static_cast<double>(i) / std::max(1, m - 1);
        int q = 35;
        if (q_mode == 0) { // standard
            int base = 36 - static_cast<int>(10.0 * std::pow(frac, 1.5));
            q = base + rand_int(rng, -6, 4);
            if (rand_unit(rng) < 0.06) q = rand_int(rng, 8, 16);
        } else if (q_mode == 1) { // low_decay
            int base = 34 - static_cast<int>(24.0 * std::pow(frac, 1.3));
            q = base + rand_int(rng, -5, 4);
            if (rand_unit(rng) < 0.14) q = rand_int(rng, 5, 11);
        } else if (q_mode == 2) { // noisy
            int base = 28 - static_cast<int>(14.0 * frac);
            q = base + rand_int(rng, -8, 6);
            if (rand_unit(rng) < 0.14) q = rand_int(rng, 6, 12);
        } else { // extreme_low_boundary
            q = (i % 2 == 0) ? 5 : 41;
        }
        qs[i] = std::max(5, std::min(41, q));
    }
    return qs;
}

std::pair<std::string, std::string> emit_end(
    const std::string& tmpl, int m, double gap, const std::vector<int>& qs, std::mt19937_64& rng
) {
    std::string pre;
    pre.reserve(m);
    double u_gap = rand_unit(rng);
    if (u_gap < 0.5 * gap) {
        int ins_idx = rand_int(rng, 1, m - 2);
        char ins_base = kDNA[rng() % 4];
        pre.append(tmpl, 0, ins_idx);
        pre.push_back(ins_base);
        pre.append(tmpl, ins_idx, (m - 1) - ins_idx);
    } else if (u_gap < gap) {
        int del_off = rand_int(rng, 1, m - 1);
        pre.append(tmpl, 0, del_off);
        pre.append(tmpl, del_off + 1, m - del_off);
    } else {
        pre.append(tmpl, 0, m);
    }

    std::string out(m, 'A');
    std::string qstr(m, 'I');
    for (int i = 0; i < m; ++i) {
        double eps = std::pow(10.0, -static_cast<double>(qs[i]) / 10.0);
        out[i] = (rand_unit(rng) < eps) ? mutate_base(pre[i], rng) : pre[i];
        qstr[i] = static_cast<char>(qs[i] + 33);
    }
    return {out, qstr};
}

struct RegimeSpec {
    int id;
    const char* name;
    bool extreme;
    int L, H;
    int n_lo, n_hi;
    int m_lo, m_hi;
    int len_lo, len_hi;
    double mean_lo, mean_hi;
    double sd_lo, sd_hi;
    double gap_lo, gap_hi;
    double gc;
    int q_mode; // 0=standard, 1=low_decay, 2=noisy
    double shared_prob;
    int psnp_lo, psnp_hi;
    int isnp_lo, isnp_hi;
    int pindel_lo, pindel_hi;
    double pindel_prob;
    double mw0, mw1, mw2;
    int repeat_motifs;
    int freq_profile; // 0=skewed_minor, 1=two_minor, 2=multi_minor, 3=one_rare_3
    double conserved_frac;
};

// 12 independent hidden capture regimes matching CONTRACT.md tiers:
// Standard tier: {0, 1, 3, 4, 6, 8, 9, 11}
// Extreme tier:  {2, 5, 7, 10}
const RegimeSpec kRegimes[12] = {
    // 0 (std): 2-locus paralogous gene conversion
    {0, "paralog_gene_conversion", false, 2, 4, 54, 74, 56, 68, 340, 430,
     195, 235, 16, 26, 0.16, 0.20, 0.50, 0, 0.34, 2, 3, 3, 5, 0, 0, 0.0,
     0.33, 0.33, 0.34, 0, 0, 0.54},
    // 1 (std): Phased structural indels + tight insert size
    {1, "phased_indel_tight_insert", false, 2, 5, 58, 80, 56, 68, 345, 435,
     200, 240, 7, 11, 0.16, 0.20, 0.48, 0, 0.34, 1, 2, 2, 4, 10, 20, 0.72,
     0.33, 0.33, 0.34, 0, 1, 0.58},
    // 2 (EXT): 3-locus x 6-haplotype deep paralogy + rare alleles
    {2, "deep_3locus_6hap_paralogy", true, 3, 6, 98, 130, 55, 66, 345, 435,
     185, 225, 18, 28, 0.17, 0.20, 0.52, 2, 0.31, 2, 3, 3, 5, 6, 14, 0.25,
     0.33, 0.33, 0.34, 0, 2, 0.54},
    // 3 (std): High instrument indel rate stress (gap 0.17-0.20)
    {3, "high_instrument_indel", false, 3, 4, 80, 108, 56, 68, 335, 425,
     195, 235, 16, 26, 0.17, 0.20, 0.50, 0, 0.31, 2, 3, 3, 5, 0, 0, 0.0,
     0.33, 0.33, 0.34, 0, 0, 0.51},
    // 4 (std): High haplotype diversity (2x6) + multiple minor alleles
    {4, "high_diversity_2x6_minor", false, 2, 6, 78, 104, 58, 70, 350, 440,
     210, 255, 18, 28, 0.16, 0.20, 0.46, 0, 0.32, 2, 3, 3, 5, 8, 16, 0.35,
     0.33, 0.33, 0.34, 0, 1, 0.56},
    // 5 (EXT): 4-locus x 4-haplotype segmental duplication complex
    {5, "four_locus_complex_4x4", true, 4, 4, 104, 138, 55, 66, 335, 425,
     180, 220, 16, 26, 0.17, 0.20, 0.52, 2, 0.31, 2, 3, 3, 5, 8, 14, 0.30,
     0.33, 0.33, 0.34, 0, 0, 0.51},
    // 6 (std): Severe 3'-end quality decay & anchor dropout stress
    {6, "low_quality_decay_dropouts", false, 3, 4, 80, 108, 58, 70, 335, 425,
     205, 248, 18, 30, 0.16, 0.20, 0.50, 1, 0.30, 2, 3, 3, 5, 0, 0, 0.0,
     0.33, 0.33, 0.34, 0, 0, 0.51},
    // 7 (EXT): Low & skewed trio coverage (Mendelian rescue stress)
    {7, "low_skewed_trio_rescue", true, 2, 5, 52, 72, 55, 66, 345, 435,
     185, 225, 14, 24, 0.17, 0.20, 0.50, 2, 0.34, 2, 3, 3, 5, 8, 14, 0.25,
     0.19, 0.42, 0.39, 0, 1, 0.56},
    // 8 (std): GC-rich + tandem repeat motifs (shifted minimizers & window edges)
    {8, "gc_repeat_diagonal_shift", false, 2, 4, 56, 78, 60, 72, 365, 455,
     220, 265, 18, 28, 0.17, 0.20, 0.68, 0, 0.34, 2, 3, 3, 5, 6, 14, 0.30,
     0.33, 0.33, 0.34, 4, 0, 0.58},
    // 9 (std): Long paths, long reads, wide insert variance
    {9, "long_paths_wide_insert", false, 3, 5, 82, 110, 80, 94, 520, 675,
     300, 380, 45, 66, 0.17, 0.20, 0.42, 0, 0.30, 2, 3, 3, 6, 0, 0, 0.0,
     0.33, 0.33, 0.34, 0, 1, 0.50},
    // 10 (EXT): Compound adversarial (high indels + low Q + gene conversion + phased indels)
    {10, "compound_adversarial", true, 3, 5, 88, 118, 53, 64, 340, 430,
     175, 215, 9, 15, 0.17, 0.20, 0.54, 1, 0.32, 2, 3, 3, 5, 8, 16, 0.50,
     0.33, 0.33, 0.34, 2, 1, 0.54},
    // 11 (std): 4-locus mosaic duplication with rare allele transmission
    {11, "four_locus_mosaic_4x3", false, 4, 3, 90, 118, 58, 70, 330, 420,
     195, 240, 16, 26, 0.17, 0.20, 0.50, 0, 0.29, 2, 3, 3, 5, 8, 14, 0.25,
     0.33, 0.33, 0.34, 0, 3, 0.49},
};

std::vector<double> make_frequencies(int H, int profile, std::mt19937_64& rng) {
    std::vector<double> raw(H, 0.0);
    if (profile == 3 && H == 3) {
        double r = rand_real(rng, 0.09, 0.13);
        double mid = rand_real(rng, 0.26, 0.36);
        raw = {1.0 - r - mid, mid, r};
    } else if (profile == 0) {
        double minor = rand_real(rng, 0.09, 0.132);
        double rem = 1.0 - minor;
        double s = 0.0;
        for (int i = 0; i < H - 1; ++i) { raw[i] = rand_real(rng, 0.5, 1.5); s += raw[i]; }
        for (int i = 0; i < H - 1; ++i) raw[i] = rem * raw[i] / s;
        raw[H - 1] = minor;
    } else if (profile == 1 && H >= 4) {
        double m1 = rand_real(rng, 0.08, 0.125);
        double m2 = rand_real(rng, 0.09, 0.132);
        double rem = 1.0 - m1 - m2;
        double s = 0.0;
        for (int i = 0; i < H - 2; ++i) { raw[i] = rand_real(rng, 0.5, 1.5); s += raw[i]; }
        for (int i = 0; i < H - 2; ++i) raw[i] = rem * raw[i] / s;
        raw[H - 2] = m1;
        raw[H - 1] = m2;
    } else {
        double m1 = rand_real(rng, 0.075, 0.11);
        double m2 = rand_real(rng, 0.085, 0.12);
        double m3 = rand_real(rng, 0.095, 0.132);
        double rem = 1.0 - m1 - m2 - m3;
        double s = 0.0;
        for (int i = 0; i < H - 3; ++i) { raw[i] = rand_real(rng, 0.6, 1.4); s += raw[i]; }
        for (int i = 0; i < H - 3; ++i) raw[i] = rem * raw[i] / s;
        raw[H - 3] = m1;
        raw[H - 2] = m2;
        raw[H - 1] = m3;
    }
    std::shuffle(raw.begin(), raw.end(), rng);
    double sum = 0.0;
    int idx_max = 0;
    for (int i = 0; i < H; ++i) {
        raw[i] = std::round(raw[i] * 1e6) / 1e6;
        sum += raw[i];
        if (raw[i] > raw[idx_max]) idx_max = i;
    }
    raw[idx_max] = std::round((raw[idx_max] + (1.0 - sum)) * 1e6) / 1e6;
    return raw;
}

std::vector<int> sample_without_replacement(const std::vector<int>& pool, int k, std::mt19937_64& rng) {
    if (k <= 0 || pool.empty()) return {};
    std::vector<int> copy = pool;
    int n = static_cast<int>(copy.size());
    k = std::min(k, n);
    for (int i = 0; i < k; ++i) {
        int j = rand_int(rng, i, n - 1);
        std::swap(copy[i], copy[j]);
    }
    copy.resize(k);
    return copy;
}

void write_family(const RegimeSpec& spec, std::mt19937_64& rng,
                  std::ostream& in_out, std::ostream& truth_out) {
    const int L = spec.L;
    const int H = spec.H;
    const int m = rand_int(rng, spec.m_lo, spec.m_hi);
    const int base_len = rand_int(rng, std::max(2 * m + 30, spec.len_lo), spec.len_hi);
    const int N = rand_int(rng, spec.n_lo, spec.n_hi);
    const double mean = std::round(rand_real(rng, spec.mean_lo, spec.mean_hi) * 100.0) / 100.0;
    const double sd = std::round(rand_real(rng, spec.sd_lo, spec.sd_hi) * 100.0) / 100.0;
    const double gap = std::round(rand_real(rng, spec.gap_lo, spec.gap_hi) * 10000.0) / 10000.0;

    std::string anc = random_dna(base_len, spec.gc, rng);
    if (spec.repeat_motifs > 0) {
        anc = inject_repeats(anc, rand_int(rng, 3, 6), rand_int(rng, 3, 5), spec.repeat_motifs, rng);
    }

    int cons_len = static_cast<int>(base_len * spec.conserved_frac);
    int cons_start = rand_int(rng, 0, base_len - cons_len);
    int cons_end = cons_start + cons_len;
    std::vector<int> var_pos;
    for (int p = 0; p < base_len; ++p) {
        if (p < cons_start || p >= cons_end) var_pos.push_back(p);
    }
    if (static_cast<int>(var_pos.size()) < 16) {
        var_pos.resize(base_len);
        std::iota(var_pos.begin(), var_pos.end(), 0);
    }

    std::vector<double> freqs;
    std::vector<std::string> paths;
    std::vector<std::string> locus0_paths;
    freqs.reserve(L * H);
    paths.reserve(L * H);

    for (int l = 0; l < L; ++l) {
        auto fl = make_frequencies(H, spec.freq_profile, rng);
        freqs.insert(freqs.end(), fl.begin(), fl.end());

        std::string l_backbone = anc;
        if (l > 0) {
            int n_psnp = rand_int(rng, spec.psnp_lo, spec.psnp_hi);
            l_backbone = apply_snps(anc, sample_without_replacement(var_pos, n_psnp, rng), rng);
        }

        std::vector<std::string> l_paths;
        std::set<std::string> seen;

        std::vector<std::string> shared_pool;
        if (l > 0) {
            int n_shared = 0;
            for (int h = 0; h < H; ++h) if (rand_unit(rng) < spec.shared_prob) ++n_shared;
            n_shared = std::min(n_shared, std::max(1, H - 1));
            std::vector<int> idx(H);
            std::iota(idx.begin(), idx.end(), 0);
            auto picked = sample_without_replacement(idx, n_shared, rng);
            for (int pi : picked) shared_pool.push_back(locus0_paths[pi]);
        }

        for (int h = 0; h < H; ++h) {
            if (h < static_cast<int>(shared_pool.size()) && !seen.count(shared_pool[h])) {
                seen.insert(shared_pool[h]);
                l_paths.push_back(shared_pool[h]);
                continue;
            }
            std::string p;
            bool ok = false;
            for (int att = 0; att < 32; ++att) {
                int n_snp = rand_int(rng, spec.isnp_lo, spec.isnp_hi);
                p = apply_snps(l_backbone, sample_without_replacement(var_pos, n_snp, rng), rng);
                if (spec.pindel_hi > 0 && rand_unit(rng) < spec.pindel_prob) {
                    int mag = rand_int(rng, spec.pindel_lo, spec.pindel_hi);
                    int delta = (rng() & 1) ? mag : -mag;
                    std::string cand = apply_internal_indel(p, delta, spec.gc, rng);
                    if (static_cast<int>(cand.size()) >= 2 * m + 2 && static_cast<int>(cand.size()) <= 900) {
                        p = cand;
                    }
                }
                if (!seen.count(p)) { ok = true; break; }
            }
            if (!ok) {
                p = apply_snps(l_backbone, sample_without_replacement(var_pos, 4, rng), rng);
            }
            seen.insert(p);
            l_paths.push_back(p);
        }
        std::shuffle(l_paths.begin(), l_paths.end(), rng);
        if (l == 0) locus0_paths = l_paths;
        paths.insert(paths.end(), l_paths.begin(), l_paths.end());
    }

    auto draw_h = [&](int l) -> int {
        double u = rand_unit(rng), c = 0.0;
        for (int h = 0; h < H - 1; ++h) {
            c += freqs[l * H + h];
            if (u < c) return h;
        }
        return H - 1;
    };

    std::vector<int> t0(L), u0(L), t1(L), u1(L);
    for (int l = 0; l < L; ++l) {
        t0[l] = draw_h(l);
        u0[l] = draw_h(l);
        t1[l] = draw_h(l);
        u1[l] = draw_h(l);
    }

    double mw[3] = {spec.mw0, spec.mw1, spec.mw2};
    if (spec.id == 7) {
        int perm_id = static_cast<int>(rng() % 3);
        double tmp[3] = {mw[0], mw[1], mw[2]};
        if (perm_id == 1) { mw[0] = tmp[1]; mw[1] = tmp[0]; mw[2] = tmp[2]; }
        else if (perm_id == 2) { mw[0] = tmp[2]; mw[1] = tmp[1]; mw[2] = tmp[0]; }
    }

    in_out << L << ' ' << H << ' ' << N << ' '
           << std::fixed << std::setprecision(2) << mean << ' ' << sd << ' '
           << std::setprecision(4) << gap << '\n';
    in_out << std::setprecision(6);
    for (int j = 0; j < L * H; ++j) {
        in_out << freqs[j] << ' ' << paths[j] << '\n';
    }

    truth_out << L << ' ' << H << ' ' << N << '\n';
    for (int l = 0; l < L; ++l) truth_out << t0[l] << (l + 1 == L ? '\n' : ' ');
    for (int l = 0; l < L; ++l) truth_out << u0[l] << (l + 1 == L ? '\n' : ' ');
    for (int l = 0; l < L; ++l) truth_out << t1[l] << (l + 1 == L ? '\n' : ' ');
    for (int l = 0; l < L; ++l) truth_out << u1[l] << (l + 1 == L ? '\n' : ' ');

    for (int i = 0; i < N; ++i) {
        double um = rand_unit(rng);
        int member = (um < mw[0]) ? 0 : (um < mw[0] + mw[1] ? 1 : 2);
        int b = static_cast<int>(rng() % L);
        int copy_idx = static_cast<int>(rng() & 1);
        int h_true = (member == 0) ? (copy_idx ? u0[b] : t0[b])
                   : (member == 1) ? (copy_idx ? u1[b] : t1[b])
                                   : (copy_idx ? t1[b] : t0[b]);
        int col = b * H + h_true;
        const std::string& seq = paths[col];
        int plen = static_cast<int>(seq.size());
        int s = sample_span(mean, sd, 2 * m + 2, plen, rng);
        int a = rand_int(rng, 0, plen - s);
        int right_end = a + s;

        std::string t1_seg = seq.substr(a, m + 1);
        std::string t2_seg = revcomp(seq.substr(right_end - m - 1, m + 1));

        auto q1 = sample_qualities(m, spec.q_mode, rng);
        auto q2 = sample_qualities(m, spec.q_mode, rng);
        auto [r1, qs1] = emit_end(t1_seg, m, gap, q1, rng);
        auto [r2, qs2] = emit_end(t2_seg, m, gap, q2, rng);

        in_out << member << ' ' << r1 << ' ' << qs1 << ' ' << r2 << ' ' << qs2 << '\n';
        int minor_flag = (freqs[col] < 0.145) ? 1 : 0;
        truth_out << col << ' ' << b << ' ' << minor_flag << '\n';
    }
}

void write_boundary_suite(const std::string& out_path) {
    // 8 extreme legal boundary & stability families strictly inside CONTRACT.md limits:
    // 0: minimal size L=2, H=2, N=3, m=50, path_len=200, gap=0.0, mean=140, sd=5, Q=5/41
    // 1: maximal size L=4, H=4, N=300, m=150, path_len=900, gap=0.20, mean=450, sd=80
    // 2: maximal H=6, L=3, N=30, m=50, path_len=200, gap=0.20, all paths 100% identical across loci (exact symmetry!)
    // 3: minimal span path_len == 2*m + 2 (m=100, path_len=202), mean=202, sd=5, gap=0.10
    // 4: unanchored / extreme noise Q=5 everywhere, gap=0.20, L=2, H=3, N=20
    // 5: extreme mean=450 on short path_len=220 (span truncated far in lower tail!)
    // 6: extreme mean=140 on long path_len=900 with m=140 (2m+2=282 > mean=140, span truncated far in upper tail!)
    // 7: repeat-induced negative diagonal & edge-truncated windows (poly-dinucleotide / tandem repeats)
    std::ofstream out(out_path);
    out << "8\n";
    std::mt19937_64 rng(0xB00DA71E5ULL);

    auto emit_custom = [&](int L, int H, int N, int m, int plen, double mean, double sd, double gap,
                           bool all_identical, int q_force, bool repeat_edge) {
        out << L << ' ' << H << ' ' << N << ' '
            << std::fixed << std::setprecision(2) << mean << ' ' << sd << ' '
            << std::setprecision(4) << gap << '\n';
        std::string base = random_dna(plen, 0.5, rng);
        if (repeat_edge) {
            for (int i = 0; i < std::min(80, plen); ++i) base[i] = (i % 2 == 0) ? 'A' : 'C';
            for (int i = std::max(0, plen - 80); i < plen; ++i) base[i] = (i % 2 == 0) ? 'G' : 'T';
        }
        std::vector<std::string> paths;
        out << std::setprecision(6);
        for (int l = 0; l < L; ++l) {
            for (int h = 0; h < H; ++h) {
                double f = (h == 0) ? (1.0 - (H - 1) * 0.1) : 0.1;
                std::string p = base;
                if (!all_identical && (l > 0 || h > 0)) {
                    p[(l * 31 + h * 17) % plen] = mutate_base(p[(l * 31 + h * 17) % plen], rng);
                    p[(plen - 1 - ((l * 13 + h * 23) % plen))] = mutate_base(p[(plen - 1 - ((l * 13 + h * 23) % plen))], rng);
                }
                paths.push_back(p);
                out << f << ' ' << p << '\n';
            }
        }
        for (int i = 0; i < N; ++i) {
            int member = i % 3;
            int col = static_cast<int>(rng() % (L * H));
            const std::string& seq = paths[col];
            int s = sample_span(mean, sd, 2 * m + 2, plen, rng);
            int a = repeat_edge ? ((i % 2 == 0) ? 0 : (plen - s)) : rand_int(rng, 0, plen - s);
            int right_end = a + s;
            std::string t1_seg = seq.substr(a, m + 1);
            std::string t2_seg = revcomp(seq.substr(right_end - m - 1, m + 1));
            std::vector<int> q1(m), q2(m);
            for (int k = 0; k < m; ++k) {
                if (q_force > 0) { q1[k] = q2[k] = q_force; }
                else if (q_force == -1) { q1[k] = (k % 2 == 0) ? 5 : 41; q2[k] = (k % 2 == 0) ? 41 : 5; }
                else { q1[k] = rand_int(rng, 10, 40); q2[k] = rand_int(rng, 10, 40); }
            }
            auto [r1, qs1] = emit_end(t1_seg, m, gap, q1, rng);
            auto [r2, qs2] = emit_end(t2_seg, m, gap, q2, rng);
            out << member << ' ' << r1 << ' ' << qs1 << ' ' << r2 << ' ' << qs2 << '\n';
        }
    };

    emit_custom(2, 2, 3, 50, 200, 140.0, 5.0, 0.0, false, -1, false);
    emit_custom(4, 4, 300, 150, 900, 450.0, 80.0, 0.20, false, 0, false);
    emit_custom(3, 6, 30, 50, 200, 150.0, 10.0, 0.20, true, 0, false);
    emit_custom(2, 3, 18, 100, 202, 202.0, 5.0, 0.10, false, 0, false);
    emit_custom(2, 3, 20, 60, 260, 180.0, 15.0, 0.20, false, 5, false);
    emit_custom(2, 2, 15, 60, 220, 450.0, 15.0, 0.05, false, 0, false);
    emit_custom(2, 2, 15, 140, 900, 140.0, 10.0, 0.05, false, 0, false);
    emit_custom(2, 4, 24, 60, 260, 180.0, 12.0, 0.15, false, 0, true);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: gen_suite <out_dir> <families_per_regime> [seed_base]\n";
        return 2;
    }
    std::string out_dir = argv[1];
    int n_fam = std::stoi(argv[2]);
    uint64_t seed_base = (argc >= 4) ? std::stoull(argv[3]) : 0x5EED20260701ULL;

    for (int r = 0; r < 12; ++r) {
        std::mt19937_64 rng(seed_base + static_cast<uint64_t>(r) * 0x9E3779B97F4A7C15ULL);
        std::ofstream in_f(out_dir + "/regime_" + std::to_string(r) + ".in");
        std::ofstream tr_f(out_dir + "/regime_" + std::to_string(r) + ".truth");
        if (!in_f || !tr_f) {
            std::cerr << "Failed to open output files in " << out_dir << '\n';
            return 1;
        }
        in_f << n_fam << '\n';
        tr_f << n_fam << '\n';
        for (int f = 0; f < n_fam; ++f) {
            write_family(kRegimes[r], rng, in_f, tr_f);
        }
    }

    // Boundary suite
    write_boundary_suite(out_dir + "/boundary.in");

    // Isolation / anti-cross-family-leakage probe:
    // Create 1 target family (from regime 0) standalone AND embedded as #2 of 3 families!
    {
        std::mt19937_64 rng_target(seed_base ^ 0xA11CE500ULL);
        std::mt19937_64 rng_decoy1(seed_base ^ 0xB0B00001ULL);
        std::mt19937_64 rng_decoy2(seed_base ^ 0xC0C00002ULL);
        std::ostringstream target_in, target_tr, d1_in, d1_tr, d2_in, d2_tr;
        write_family(kRegimes[0], rng_target, target_in, target_tr);
        write_family(kRegimes[3], rng_decoy1, d1_in, d1_tr);
        write_family(kRegimes[5], rng_decoy2, d2_in, d2_tr);

        std::ofstream solo(out_dir + "/iso_solo.in");
        solo << "1\n" << target_in.str();
        std::ofstream batch(out_dir + "/iso_batch.in");
        batch << "3\n" << d1_in.str() << target_in.str() << d2_in.str();
        std::ofstream meta(out_dir + "/iso_meta.txt");
        // Record N values of decoy1, target, decoy2 so verifier extracts exact slice
        std::istringstream s1(d1_tr.str()), st(target_tr.str()), s2(d2_tr.str());
        int L1, H1, N1, Lt, Ht, Nt, L2, H2, N2;
        s1 >> L1 >> H1 >> N1;
        st >> Lt >> Ht >> Nt;
        s2 >> L2 >> H2 >> N2;
        meta << (N1 + 4) << ' ' << (Nt + 4) << ' ' << (N2 + 4) << '\n';
    }
    return 0;
}
