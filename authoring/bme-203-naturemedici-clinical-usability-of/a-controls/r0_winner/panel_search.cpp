#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

constexpr int patterns = 8;
constexpr int columns = 48;
constexpr int block_width = 12;
constexpr std::array<double, 4> limits = {0.0145, 0.01595, 0.0152, 0.0144};
constexpr double stopping_mean = 0.65;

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
    const double* exploration_rows;
    const int64_t* masks;
    Random rng;
    std::vector<int> sign, position, best;
    std::array<std::vector<int>, 4> specialists;
    std::array<double, 4> specialist_quality = {1e100, 1e100, 1e100, 1e100};
    std::vector<float> gram, field, exploration_gram;
    std::array<std::vector<float>, 4> block_gram;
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

    void precompute_products() {
        for (auto& block : block_gram) {
            block.resize(size * size);
        }
        for (int i = 0; i < size; ++i) {
            for (int j = 0; j <= i; ++j) {
                for (int block = 0; block < 4; ++block) {
                    double product = 0;
                    for (int c = block * block_width; c < (block + 1) * block_width; ++c) {
                        product += rows[i * columns + c] * rows[j * columns + c];
                    }
                    block_gram[block][i * size + j] = block_gram[block][j * size + i] = product;
                }
                double product = 0;
                for (int c = 0; c < columns; ++c) {
                    product += exploration_rows[i * columns + c] * exploration_rows[j * columns + c];
                }
                exploration_gram[i * size + j] = exploration_gram[j * size + i] = product;
            }
        }
    }

    void rebuild(float mixing) {
        for (int i = 0; i < size * size; ++i) {
            gram[i] = (1 - mixing) * (weights[0] * block_gram[0][i]
                      + weights[1] * block_gram[1][i] + weights[2] * block_gram[2][i]
                      + weights[3] * block_gram[3][i]) + mixing * exploration_gram[i];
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

    void restore(const std::vector<int>& orientation) {
        for (int i = 0; i < size; ++i) {
            if (sign[i] != orientation[i]) {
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
        const auto scores = block_scores();
        double mean = 0;
        double highest = 0;
        for (int j = 0; j < 4; ++j) {
            const double relative = scores[j] / limits[j];
            mean += relative / 4;
            highest = std::max(highest, relative);
        }
        const double quality = 0.72 * mean + 0.28 * highest;
        if (quality < best_quality) {
            best_quality = quality;
            best = sign;
        }
        for (int j = 0; j < 4; ++j) {
            const double specialist = (2 * mean + scores[j] / limits[j]) / 3;
            if (specialist < specialist_quality[j]) {
                specialist_quality[j] = specialist;
                specialists[j] = sign;
            }
        }
        return mean < stopping_mean && highest < 0.90;
    }

    int sample(int a, int b) {
        const auto& bucket = directed[a][b];
        return bucket[rng.index(bucket.size())];
    }

    int close_cycle(int current, int start, unsigned visited, int* path) {
        const int offset = rng.index(patterns);
        for (int i = 0; i < patterns; ++i) {
            const int next = (offset + i) % patterns;
            if (directed[current][next].empty()) {
                continue;
            }
            if (next == start) {
                path[0] = sample(current, next);
                return 1;
            }
            if (visited & (1U << next)) {
                continue;
            }
            const int count = close_cycle(next, start, visited | (1U << next), path + 1);
            if (count != 0) {
                path[0] = sample(current, next);
                return 1 + count;
            }
        }
        return 0;
    }

    int propose_cycle(int* cycle) {
        const int first = rng.index(size);
        const int a = tail(first);
        const int b = head(first);
        cycle[0] = first;
        if (a == b) {
            return 1;
        }
        const bool short_cycle = !directed[b][a].empty();
        const int choice = rng.index(200);
        if (choice >= 195) {
            const int path = close_cycle(b, a, (1U << a) | (1U << b), cycle + 1);
            return path == 0 ? 0 : 1 + path;
        }
        if (short_cycle && choice < 142) {
            cycle[1] = sample(b, a);
            return 2;
        }
        // Start with a uniformly sampled edge and try paths through distinct
        // intermediate masks. Longer cycles explore different edge counts.
        const int c = rng.index(patterns);
        if (c != a && c != b && !directed[b][c].empty()) {
            if (!directed[c][a].empty() && choice < 185) {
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

    int propose(int* edges) {
        const int count = propose_cycle(edges);
        if (count == 0 || rng.index(100) >= 16) {
            return count;
        }
        const int extra = propose_cycle(edges + count);
        for (int i = 0; i < count; ++i) {
            for (int j = count; j < count + extra; ++j) {
                if (edges[i] == edges[j]) {
                    return count;
                }
            }
        }
        return count + extra;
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

    struct Move {
        std::array<int, 3 * patterns> edges;
        int count;
        float delta;
    };

    void add_move(std::vector<Move>& moves, Move move) const {
        std::sort(move.edges.begin(), move.edges.begin() + move.count);
        move.delta = change(move.edges.data(), move.count);
        moves.push_back(move);
    }

    static void keep_best(std::vector<Move>& moves, size_t limit) {
        const auto less = [](const Move& a, const Move& b) {
            if (a.delta != b.delta) {
                return a.delta < b.delta;
            }
            return a.edges < b.edges;
        };
        std::sort(moves.begin(), moves.end(), less);
        moves.erase(std::unique(moves.begin(), moves.end(), [](const Move& a, const Move& b) {
            return a.count == b.count && a.edges == b.edges;
        }), moves.end());
        if (moves.size() > limit) {
            moves.resize(limit);
        }
    }

    Move combine(const Move& a, const Move& b) const {
        Move combined{};
        combined.delta = a.delta + b.delta;
        for (int i = 0; i < a.count; ++i) {
            const int edge = a.edges[i];
            const float* row = gram_row(edge);
            for (int j = 0; j < b.count; ++j) {
                const int other = b.edges[j];
                if (other == edge) {
                    return {};
                }
                combined.delta += 2 * sign[edge] * sign[other] * row[other];
            }
        }
        combined.count = a.count + b.count;
        std::merge(a.edges.begin(), a.edges.begin() + a.count,
                   b.edges.begin(), b.edges.begin() + b.count, combined.edges.begin());
        return combined;
    }

    bool polish() {
        // Search joint reversals whose interaction can make them profitable
        // even when each component alone would increase the score.
        std::vector<Move> atomic, joined;
        for (int a = 0; a < patterns; ++a) {
            for (int edge : directed[a][a]) {
                add_move(atomic, {{edge}, 1, 0});
            }
            for (int b = 0; b < a; ++b) {
                for (int left : directed[a][b]) {
                    for (int right : directed[b][a]) {
                        add_move(atomic, {{left, right}, 2, 0});
                    }
                }
            }
        }
        for (int i = 0; i < 900; ++i) {
            Move move{};
            move.count = propose_cycle(move.edges.data());
            if (move.count > 2) {
                add_move(atomic, move);
            }
        }
        keep_best(atomic, 100);
        Move best_move{};
        best_move.delta = -0.000001f;
        for (size_t i = 0; i < atomic.size(); ++i) {
            const Move& first = atomic[i];
            if (first.delta < best_move.delta) {
                best_move = first;
            }
            for (size_t j = 0; j < i; ++j) {
                const Move pair = combine(first, atomic[j]);
                if (pair.count != 0) {
                    if (pair.delta < best_move.delta) {
                        best_move = pair;
                    }
                    joined.push_back(pair);
                }
            }
        }
        keep_best(joined, 54);
        for (const Move& pair : joined) {
            for (const Move& first : atomic) {
                const Move triple = combine(pair, first);
                if (triple.count != 0 && triple.delta < best_move.delta) {
                    best_move = triple;
                }
            }
        }
        if (best_move.count == 0) {
            return false;
        }
        apply(best_move.edges.data(), best_move.count);
        return true;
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

    void enumerate_small() {
        // Keep the first sign fixed because swapping the two arms leaves all
        // scores and feasibility unchanged. Gray-code order flips one edge.
        std::array<int, patterns> excess{};
        for (unsigned step = 1; step < (1U << (size - 1)); ++step) {
            const int edge = 1 + __builtin_ctz(step);
            const int a = tail(edge);
            const int b = head(edge);
            --excess[a];
            ++excess[b];
            reverse(edge);
            if (std::all_of(excess.begin(), excess.end(), [](int value) { return value == 0; })) {
                record();
            }
        }
    }

    double energy() const {
        double value = 0;
        for (int i = 0; i < size; ++i) {
            value += sign[i] * field[i];
        }
        return value;
    }

    double recording_ceiling() const {
        // A bound from the current metric on the unweighted mean of the four
        // relative block scores. Above it, no saved solution can improve.
        double largest_weight = 0;
        for (int j = 0; j < 4; ++j) {
            largest_weight = std::max(largest_weight, weights[j] * limits[j]);
        }
        const double saved = *std::max_element(specialist_quality.begin(),
                                               specialist_quality.end());
        const double ceiling = std::max({stopping_mean, best_quality, 1.5 * saved});
        return columns * largest_weight * ceiling + 0.002;
    }

    void anneal() {
        bool done = false;
        precompute_products();
        constexpr int stages = 20;
        constexpr int steps = 23000;
        // Tabulate acceptance probabilities in bins of change / temperature.
        std::array<float, 513> probability;
        for (size_t k = 0; k < probability.size(); ++k) {
            probability[k] = std::exp(-float(k) / 32);
        }
        for (int pass = 0; pass < 120 && !done; ++pass) {
            if (pass % 3 == 2) {
                restore(specialists[(pass / 3) % 4]);
            } else {
                restore(best);
            }
            // Alternate a broad search with runs weighted toward stronger
            // improvements in the block that currently has the largest error.
            const auto start_scores = block_scores();
            constexpr std::array<double, 4> base = {1.0, 0.91, 0.96, 1.01};
            for (int j = 0; j < 4; ++j) {
                const double factor = pass % 3 == 0 ? 1.0 :
                    std::clamp(std::sqrt(start_scores[j] * base[j] / 0.012), 0.79, 1.55);
                weights[j] = base[j] * factor;
            }
            float mixing = pass % 5 < 2 ? 0.0f : (pass % 5 == 2 ? 0.45f : 0.8f);
            rebuild(mixing);
            const float peak = pass % 17 == 0 ? 0.15f : (pass % 4 == 0 ? 0.056f : 0.027f);
            for (int stage = 0; stage < stages && !done; ++stage) {
                if (stage == 11 && mixing != 0) {
                    mixing = 0.0f;
                    rebuild(mixing);
                }
                const float temperature = peak * std::pow(0.80f, stage);
                float change_since_check = 0;
                double current_energy = energy();
                double ceiling = recording_ceiling();
                for (int step = 0; step < steps; ++step) {
                    int cycle[2 * patterns];
                    const int count = propose(cycle);
                    if (count == 0) {
                        continue;
                    }
                    const float delta = change(cycle, count);
                    const float scaled = delta * (32 / temperature);
                    if (delta <= 0 || (scaled < 512 && rng.unit() < probability[int(scaled)])) {
                        apply(cycle, count);
                        current_energy += 4 * delta;
                        change_since_check += delta;
                        if ((mixing > 0 || current_energy <= ceiling) &&
                            (change_since_check < -0.012f || (stage > 6 && delta < -0.002f))) {
                            done = record();
                            ceiling = recording_ceiling();
                            change_since_check = 0;
                            if (done) {
                                break;
                            }
                        }
                    }
                }
                done = record() || done;
                reset_field();
            }
            for (int i = 0; i < 6 && !done && polish(); ++i) {
                done = record();
            }
        }
    }

public:
    Search(int n, const double* values, const double* exploratory, const int64_t* codes)
        : size(n), rows(values), exploration_rows(exploratory), masks(codes),
          sign(n), position(n), best(n), gram(n * n), field(n), exploration_gram(n * n) {}

    void run(int64_t* result) {
        initialize();
        const bool meets_goal = record();
        if (size <= 16) {
            enumerate_small();
        } else if (!meets_goal) {
            anneal();
        }
        for (int i = 0; i < size; ++i) {
            result[i] = best[i] < 0;
        }
    }
};

}  // namespace

extern "C" void panel_search(int size, const double* rows, const double* exploration,
                             const int64_t* masks, int64_t* result) {
    Search(size, rows, exploration, masks).run(result);
}
