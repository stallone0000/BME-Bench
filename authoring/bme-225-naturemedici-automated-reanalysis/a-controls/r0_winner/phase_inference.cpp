#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace {
constexpr int max_sites = 56;
constexpr int max_states = 64;
constexpr double impossible = -std::numeric_limits<double>::infinity();
constexpr double log_half = -0.6931471805599453094;

struct Fragment {
    int count;
    int site[7];
    int observed;
    double junk;
    double flip[7];
};

struct Layer {
    int states;
    int next_states;
    // Each old state has two edges, one for each origin at the new site.
    std::array<int, 2 * max_states> next;
    std::array<double, 2 * max_states> evidence;
};

double log_add(double a, double b) {
    const double high = std::max(a, b);
    if (high == impossible) {
        return impossible;
    }
    return high + std::log1p(std::exp(std::min(a, b) - high));
}

std::array<double, 128> fragment_table(const Fragment& fragment) {
    std::array<double, 128> table;
    const int patterns = 1 << fragment.count;
    const double junk = std::log(fragment.junk) + fragment.count * log_half;
    const double real = std::log1p(-fragment.junk) + log_half;
    double match[7], mismatch[7];
    for (int k = 0; k < fragment.count; ++k) {
        match[k] = std::log1p(-fragment.flip[k]);
        mismatch[k] = std::log(fragment.flip[k]);
    }
    // Complementary origin patterns swap the two sampled copies.
    for (int pattern = 0; pattern < patterns / 2; ++pattern) {
        double copy0 = real, copy1 = real;
        const int different = pattern ^ fragment.observed;
        for (int k = 0; k < fragment.count; ++k) {
            const bool flips = different & (1 << k);
            copy0 += flips ? mismatch[k] : match[k];
            copy1 += flips ? match[k] : mismatch[k];
        }
        const double likelihood = log_add(junk, log_add(copy0, copy1));
        table[pattern] = likelihood;
        table[pattern ^ (patterns - 1)] = likelihood;
    }
    return table;
}

void build_layers(int n, const int* phase, const Fragment* fragments,
                  int fragment_count, Layer* layers) {
    int last_use[max_sites];
    std::vector<int> ending[max_sites];
    for (int i = 0; i < n; ++i) {
        last_use[i] = i;
    }
    for (int i = 0; i < n; ++i) {
        if (phase[i] >= 0) {
            last_use[phase[i] / 2] = i;
        }
    }
    for (int f = 0; f < fragment_count; ++f) {
        const Fragment& fragment = fragments[f];
        const int end = fragment.site[fragment.count - 1];
        ending[end].push_back(f);
        for (int k = 0; k < fragment.count - 1; ++k) {
            const int site = fragment.site[k];
            last_use[site] = std::max(last_use[site], end);
        }
    }

    int position[max_sites];
    std::vector<int> active;
    for (int i = 0; i < n; ++i) {
        Layer& layer = layers[i];
        layer.states = 1 << active.size();
        // Temporarily append site i, then forget every site whose last factor just closed.
        position[i] = active.size();
        active.push_back(i);
        active.erase(std::remove_if(active.begin(), active.end(),
                                    [&](int site) { return last_use[site] == i; }), active.end());
        layer.next_states = 1 << active.size();
        for (int edge = 0; edge < 2 * layer.states; ++edge) {
            const int bits = (edge >> 1) | ((edge & 1) << position[i]);
            int next = 0;
            for (unsigned k = 0; k < active.size(); ++k) {
                next |= ((bits >> position[active[k]]) & 1) << k;
            }
            layer.next[edge] = next;
            const bool compatible = phase[i] < 0 ||
                (((bits >> position[phase[i] / 2]) ^ bits >> position[i]) & 1) == phase[i] % 2;
            layer.evidence[edge] = compatible ? 0.0 : impossible;
        }

        for (const int f : ending[i]) {
            const Fragment& fragment = fragments[f];
            const auto table = fragment_table(fragment);
            const int final_bit = 1 << (fragment.count - 1);
            for (int state = 0; state < layer.states; ++state) {
                int pattern = 0;
                for (int k = 0; k < fragment.count - 1; ++k) {
                    pattern |= ((state >> position[fragment.site[k]]) & 1) << k;
                }
                layer.evidence[2 * state] += table[pattern];
                layer.evidence[2 * state + 1] += table[pattern | final_bit];
            }
        }
        for (unsigned k = 0; k < active.size(); ++k) {
            position[active[k]] = k;
        }
    }
}

struct Posterior {
    double log_weight;
    double transition[max_sites][2 * max_states];
    double forward[max_sites + 1][max_states];
    double origin[max_sites];
};

void condition_on_reads(int n, const Layer* layers, const double* unary, Posterior& posterior) {
    // Backward evidence turns each edge into a transition conditioned on all
    // observations. Subsequent marginal propagation only uses probabilities.
    double backward[max_states] = {0.0};
    double previous[max_states];
    for (int i = n - 1; i >= 0; --i) {
        const Layer& layer = layers[i];
        double* transition = posterior.transition[i];
        for (int state = 0; state < layer.states; ++state) {
            const int left = 2 * state;
            const int right = left + 1;
            const double a = layer.evidence[left] + unary[2 * i] + backward[layer.next[left]];
            const double b = layer.evidence[right] + unary[2 * i + 1] + backward[layer.next[right]];
            const double high = std::max(a, b);
            if (high == impossible) {
                previous[state] = impossible;
                transition[left] = transition[right] = 0.0;
            } else {
                const double ratio = std::exp(-std::abs(a - b));
                previous[state] = high + std::log1p(ratio);
                const double larger = 1.0 / (1.0 + ratio);
                const double smaller = ratio * larger;
                transition[left] = a >= b ? larger : smaller;
                transition[right] = a >= b ? smaller : larger;
            }
        }
        std::copy_n(previous, layer.states, backward);
    }
    posterior.log_weight = backward[0];
    if (posterior.log_weight == impossible) {
        return;
    }
    posterior.forward[0][0] = 1.0;
    for (int i = 0; i < n; ++i) {
        const Layer& layer = layers[i];
        double* target = posterior.forward[i + 1];
        std::fill_n(target, layer.next_states, 0.0);
        double paternal = 0.0;
        for (int state = 0; state < layer.states; ++state) {
            const int left = 2 * state;
            const int right = left + 1;
            const double mass = posterior.forward[i][state];
            const double paternal_mass = mass * posterior.transition[i][right];
            target[layer.next[left]] += mass * posterior.transition[i][left];
            target[layer.next[right]] += paternal_mass;
            paternal += paternal_mass;
        }
        posterior.origin[i] = paternal;
    }
}

template<bool both_shared>
void accumulate_pairs(const Layer* layers, const Posterior& posterior, const double* carrier,
                      int count, const int* pairs, double weight, double* scores) {
    // For a fixed left endpoint, propagate its paternal mass once for all
    // requested right endpoints. The additional tracks require sibling ALT.
    for (int start = 0; start < count;) {
        const int i = pairs[2 * start];
        int end = start + 1;
        while (end < count && pairs[2 * end] == i) {
            ++end;
        }
        std::array<double, max_states> paternal, maternal_alt, paternal_alt;
        const Layer& first = layers[i];
        std::fill_n(paternal.data(), first.next_states, 0.0);
        if constexpr (both_shared) {
            std::fill_n(maternal_alt.data(), first.next_states, 0.0);
            std::fill_n(paternal_alt.data(), first.next_states, 0.0);
        }
        for (int state = 0; state < first.states; ++state) {
            const int left = 2 * state;
            const int right = left + 1;
            const double mass = posterior.forward[i][state];
            const double paternal_mass = mass * posterior.transition[i][right];
            paternal[first.next[right]] += paternal_mass;
            if constexpr (both_shared) {
                maternal_alt[first.next[left]] += mass * posterior.transition[i][left] * carrier[2 * i];
                paternal_alt[first.next[right]] += paternal_mass * carrier[2 * i + 1];
            }
        }
        int query = start;
        for (int j = i + 1; query < end; ++j) {
            const Layer& layer = layers[j];
            const bool measure = pairs[2 * query + 1] == j;
            double joint_paternal = 0.0;
            double alt_maternal_paternal = 0.0, alt_paternal_maternal = 0.0;
            double next_paternal[max_states], next_maternal_alt[max_states], next_paternal_alt[max_states];
            std::fill_n(next_paternal, layer.next_states, 0.0);
            if constexpr (both_shared) {
                std::fill_n(next_maternal_alt, layer.next_states, 0.0);
                std::fill_n(next_paternal_alt, layer.next_states, 0.0);
            }
            for (int state = 0; state < layer.states; ++state) {
                const int left = 2 * state;
                const int right = left + 1;
                const int next_left = layer.next[left], next_right = layer.next[right];
                const double a = posterior.transition[j][left], b = posterior.transition[j][right];
                const double paternal_right = paternal[state] * b;
                next_paternal[next_left] += paternal[state] * a;
                next_paternal[next_right] += paternal_right;
                joint_paternal += paternal_right;
                if constexpr (both_shared) {
                    const double maternal_right = maternal_alt[state] * b;
                    const double paternal_left = paternal_alt[state] * a;
                    next_maternal_alt[next_left] += maternal_alt[state] * a;
                    next_maternal_alt[next_right] += maternal_right;
                    next_paternal_alt[next_left] += paternal_left;
                    next_paternal_alt[next_right] += paternal_alt[state] * b;
                    alt_maternal_paternal += maternal_right;
                    alt_paternal_maternal += paternal_left;
                }
            }
            if (measure) {
                const double trans = posterior.origin[i] + posterior.origin[j] - 2 * joint_paternal;
                scores[2 * query] += weight * trans;
                if constexpr (both_shared) {
                    scores[2 * query + 1] += weight * (alt_maternal_paternal * carrier[2 * j + 1]
                                                    + alt_paternal_maternal * carrier[2 * j]);
                }
                ++query;
            }
            std::copy_n(next_paternal, layer.next_states, paternal.data());
            if constexpr (both_shared) {
                std::copy_n(next_maternal_alt, layer.next_states, maternal_alt.data());
                std::copy_n(next_paternal_alt, layer.next_states, paternal_alt.data());
            }
        }
        start = end;
    }
}
}  // namespace

extern "C" void infer_family(int n, const int* phase, const Fragment* fragments, int fragment_count,
                             const double* unary, const double* carrier, const int* pairs, int count,
                             double* origin, double* scores) {
    Layer layers[max_sites];
    build_layers(n, phase, fragments, fragment_count, layers);
    Posterior posteriors[4];
    double maximum = impossible;
    for (int mode = 0; mode < 4; ++mode) {
        condition_on_reads(n, layers, unary + mode * 2 * n, posteriors[mode]);
        maximum = std::max(maximum, posteriors[mode].log_weight);
    }
    double weights[4];
    double total = 0.0;
    for (int mode = 0; mode < 4; ++mode) {
        weights[mode] = std::exp(posteriors[mode].log_weight - maximum);
        total += weights[mode];
    }
    std::fill_n(origin, n, 0.0);
    std::fill_n(scores, 2 * count, 0.0);
    for (int mode = 0; mode < 4; ++mode) {
        if (weights[mode] == 0.0) {
            continue;
        }
        const double weight = weights[mode] / total;
        const Posterior& posterior = posteriors[mode];
        for (int i = 0; i < n; ++i) {
            origin[i] += weight * posterior.origin[i];
        }
        // A sibling can carry both variants of a trans pair only by sharing both copies.
        if (mode == 3) {
            accumulate_pairs<true>(layers, posterior, carrier, count, pairs, weight, scores);
        } else {
            accumulate_pairs<false>(layers, posterior, carrier, count, pairs, weight, scores);
        }
    }
}
