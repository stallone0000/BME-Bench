cat > panel_search.cpp <<'EOF'
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

constexpr int patterns = 8;
constexpr int columns = 48;
constexpr int block_width = 12;

class Random {
    uint64_t state = 0xb10c5eedb91e43adULL;

public:
    uint32_t next() {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        return (state * 2685821657736338717ULL) >> 32;
    }

    int index(int size) {
        return (uint64_t(next()) * size) >> 32;
    }

    float unit() {
        return (next() >> 8) * 0x1p-24f;
    }
};

// A sign of +1 sends the left patient to arm A and directs the edge
// from the left mask to the right mask. A balanced orientation has equal
// incoming and outgoing counts at every mask. Reversing a cycle preserves it.
class Search {
    const int size;
    const double* rows;
    const int64_t* masks;
    Random rng;
    std::vector<int> sign, position, best;
    std::vector<float> gram, field;
    std::array<std::array<std::vector<int>, patterns>, patterns> directed;
    std::array<double, 4> weights = {1.0, 0.91, 0.96, 1.01};
    double best_quality = 1e100;

    int tail(int edge) const { return masks[2 * edge + (sign[edge] < 0)]; }
    int head(int edge) const { return masks[2 * edge + (sign[edge] > 0)]; }

    void insert(int edge) {
        auto& bucket = directed[tail(edge)][head(edge)];
        position[edge] = bucket.size();
        bucket.push_back(edge);
    }

    void reverse(int edge) {
        auto& bucket = directed[tail(edge)][head(edge)];
        bucket[position[edge]] = bucket.back();
        position[bucket.back()] = position[edge];
        bucket.pop_back();
        sign[edge] = -sign[edge];
        insert(edge);
    }

    void initialize() {
        std::array<std::vector<int>, patterns> incident;
        for (int edge = 0; edge < size; ++edge) {
            incident[masks[2 * edge]].push_back(edge);
            incident[masks[2 * edge + 1]].push_back(edge);
        }
        for (int start = 0; start < patterns; ++start) {
            int vertex = start;
            // Every vertex has even degree, so a maximal trail closes.
            while (!incident[vertex].empty()) {
                int edge = incident[vertex].back();
                incident[vertex].pop_back();
                if (sign[edge] == 0) {
                    sign[edge] = masks[2 * edge] == vertex ? 1 : -1;
                    insert(edge);
                    vertex = head(edge);
                }
            }
        }
    }

    const float* gram_row(int edge) const { return gram.data() + edge * size; }

    void rebuild() {
        for (int i = 0; i < size; ++i) {
            for (int j = 0; j <= i; ++j) {
                double product = 0;
                for (int c = 0; c < columns; ++c) {
                    product += rows[i * columns + c] * rows[j * columns + c]
                               * weights[c / block_width];
                }
                gram[i * size + j] = gram[j * size + i] = product;
            }
        }
        reset_field();
    }

    void reset_field() {
        for (int i = 0; i < size; ++i) {
            double total = 0;
            for (int j = 0; j < size; ++j) {
                total += gram_row(i)[j] * sign[j];
            }
            field[i] = total;
        }
    }

    void restore_best() {
        for (int i = 0; i < size; ++i) {
            if (sign[i] != best[i]) {
                reverse(i);
            }
        }
    }

    std::array<double, 4> block_scores() const {
        std::array<double, columns> sums{};
        for (int i = 0; i < size; ++i) {
            for (int c = 0; c < columns; ++c) {
                sums[c] += sign[i] * rows[i * columns + c];
            }
        }
        std::array<double, 4> score{};
        for (int c = 0; c < columns; ++c) {
            score[c / block_width] += sums[c] * sums[c] / block_width;
        }
        return score;
    }

    bool record() {
        constexpr std::array<double, 4> target = {0.0145, 0.01595, 0.0152, 0.0144};
        double mean = 0;
        double highest = 0;
        for (int j = 0; j < 4; ++j) {
            const double relative = block_scores_cache[j] / target[j];
            mean += relative / 4;
            highest = std::max(highest, relative);
        }
        const double quality = 0.72 * mean + 0.28 * highest;
        if (quality < best_quality) {
            best_quality = quality;
            best = sign;
        }
        return mean < 0.68 && highest < 0.91;
    }

    std::array<double, 4> block_scores_cache{};

    int sample(int a, int b) {
        const auto& bucket = directed[a][b];
        return bucket[rng.index(bucket.size())];
    }

    int propose(int* cycle) {
        const int first = rng.index(size);
        const int a = tail(first);
        const int b = head(first);
        cycle[0] = first;
        if (a == b) {
            return 1;
        }
        const bool short_cycle = !directed[b][a].empty();
        const int choice = rng.index(100);
        if (short_cycle && choice < 73) {
            cycle[1] = sample(b, a);
            return 2;
        }
        // Start with a uniformly sampled edge and try paths through distinct
        // intermediate masks. Longer cycles explore different edge counts.
        const int c = rng.index(patterns);
        if (c != a && c != b && !directed[b][c].empty()) {
            if (!directed[c][a].empty() && choice < 94) {
                cycle[1] = sample(b, c);
                cycle[2] = sample(c, a);
                return 3;
            }
            const int d = rng.index(patterns);
            if (d != a && d != b && d != c &&
                !directed[c][d].empty() && !directed[d][a].empty()) {
                cycle[1] = sample(b, c);
                cycle[2] = sample(c, d);
                cycle[3] = sample(d, a);
                return 4;
            }
        }
        if (short_cycle) {
            cycle[1] = sample(b, a);
            return 2;
        }
        return 0;
    }

    float change(const int* cycle, int count) const {
        // The objective is sign^T Gram sign. Return one quarter of its change.
        float delta = 0;
        for (int i = 0; i < count; ++i) {
            const int edge = cycle[i];
            const float* row = gram_row(edge);
            delta += row[edge] - sign[edge] * field[edge];
            for (int j = 0; j < i; ++j) {
                delta += 2 * sign[edge] * sign[cycle[j]] * row[cycle[j]];
            }
        }
        return delta;
    }

    void apply(const int* cycle, int count) {
        // Accumulate each rank-one change to the field of pairwise products.
        for (int i = 0; i < count; ++i) {
            const int edge = cycle[i];
            const float factor = -2 * sign[edge];
            const float* row = gram_row(edge);
            for (int j = 0; j < size; ++j) {
                field[j] += factor * row[j];
            }
            reverse(edge);
        }
    }

public:
    Search(int n, const double* values, const int64_t* codes)
        : size(n), rows(values), masks(codes), sign(n), position(n), best(n),
          gram(n * n), field(n) {}

    void run(int64_t* result) {
        initialize();
        block_scores_cache = block_scores();
        bool done = record();
        constexpr int stages = 20;
        constexpr int steps = 12500;
        for (int pass = 0; pass < 18 && !done; ++pass) {
            restore_best();
            // Alternate a broad search with runs weighted toward stronger
            // improvements in the block that currently has the largest error.
            block_scores_cache = block_scores();
            constexpr std::array<double, 4> base = {1.0, 0.91, 0.96, 1.01};
            for (int j = 0; j < 4; ++j) {
                const double factor = pass % 3 == 0 ? 1.0 :
                    std::clamp(std::sqrt(block_scores_cache[j] * base[j] / 0.012), 0.79, 1.55);
                weights[j] = base[j] * factor;
            }
            rebuild();
            const float peak = pass == 0 ? 0.115f : (pass % 4 == 0 ? 0.050f : 0.027f);
            for (int stage = 0; stage < stages && !done; ++stage) {
                const float temperature = peak * std::pow(0.80f, stage);
                // Tabulate probabilities in bins of delta / temperature.
                std::array<float, 513> probability;
                for (size_t k = 0; k < probability.size(); ++k) {
                    probability[k] = std::exp(-float(k) / 32);
                }
                float change_since_check = 0;
                for (int step = 0; step < steps; ++step) {
                    int cycle[4];
                    const int count = propose(cycle);
                    if (count == 0) {
                        continue;
                    }
                    const float delta = change(cycle, count);
                    const float scaled = delta * (32 / temperature);
                    if (delta <= 0 || (scaled < 512 && rng.unit() < probability[int(scaled)])) {
                        apply(cycle, count);
                        change_since_check += delta;
                        if (change_since_check < -0.012f || (stage > 6 && delta < -0.002f)) {
                            block_scores_cache = block_scores();
                            done = record();
                            change_since_check = 0;
                            if (done) {
                                break;
                            }
                        }
                    }
                }
                block_scores_cache = block_scores();
                done = record() || done;
                reset_field();
            }
        }

        for (int i = 0; i < size; ++i) {
            result[i] = best[i] < 0;
        }
    }
};

}  // namespace

extern "C" void panel_search(int size, const double* rows, const int64_t* masks,
                             int64_t* result) {
    Search(size, rows, masks).run(result);
}
EOF
g++ -O3 -std=c++17 -fPIC -shared panel_search.cpp -o panel_search.so
python3 smoke.py
