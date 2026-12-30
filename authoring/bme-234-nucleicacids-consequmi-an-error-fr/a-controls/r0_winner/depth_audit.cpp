// Local CPU kernels for the depth audit. See LICENSE for source terms.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace {

int edit_distance(std::string_view a, std::string_view b) {
    while (!a.empty() && !b.empty() && a.front() == b.front()) {
        a.remove_prefix(1);
        b.remove_prefix(1);
    }
    while (!a.empty() && !b.empty() && a.back() == b.back()) {
        a.remove_suffix(1);
        b.remove_suffix(1);
    }
    if (a.size() > b.size()) std::swap(a, b);
    if (a.empty()) return static_cast<int>(b.size());

    // Myers bit-vector recurrence with carries between 64-bit words.
    constexpr int max_words = 12;
    const int words = (a.size() + 63) / 64;
    std::uint64_t match[4][max_words] = {};
    for (unsigned i = 0; i < a.size(); ++i) {
        match[static_cast<unsigned>(a[i])][i / 64] |= std::uint64_t{1} << (i % 64);
    }
    std::uint64_t positive[max_words], negative[max_words] = {};
    std::fill_n(positive, words, ~std::uint64_t{0});
    const auto end = std::uint64_t{1} << ((a.size() - 1) % 64);
    int distance = a.size();

    for (unsigned char base : b) {
        std::uint64_t carry = 0, shift_p = 1, shift_n = 0;
        for (int j = 0; j < words; ++j) {
            const auto eq = match[base][j];
            const auto pv = positive[j];
            const auto mv = negative[j];
            const auto addend = eq & pv;
            const auto partial = addend + carry;
            const auto total = partial + pv;
            carry = (partial < addend) || (total < partial);
            const auto horizontal = (total ^ pv) | eq;
            auto hp = mv | ~(horizontal | pv);
            auto hn = pv & horizontal;
            if (j == words - 1) {
                distance += (hp & end) != 0;
                distance -= (hn & end) != 0;
            }
            const auto next_p = hp >> 63;
            const auto next_n = hn >> 63;
            hp = (hp << 1) | shift_p;
            hn = (hn << 1) | shift_n;
            shift_p = next_p;
            shift_n = next_n;
            const auto vertical = eq | mv;
            positive[j] = hn | ~(vertical | hp);
            negative[j] = hp & vertical;
        }
    }
    return distance;
}

double squared_norm(const double* vector, int length) {
    double sum = 0;
    for (int j = 0; j < length; ++j) sum += vector[j] * vector[j];
    return sum;
}

class Selection {
public:
    Selection(const double* points, const double* projected, int n, int size, int dims)
        : points(points), projected(projected), n(n), size(size), dims(dims),
          gram(n * n), swap_norm(n * n), residual(dims), gradient(n),
          inside(size), outside(n - size), included(n), best(size) {}

    void run(const int* seeds, int seed_count, int* output) {
        if (small_search()) {
            enumerate(0, 0);
        } else {
            initialize();
            search(seeds, seed_count);
        }
        std::copy(best.begin(), best.end(), output);
    }

private:
    struct Pair {
        double projection[4];
        int first, second;
    };
    struct Outcome {
        double score;
        std::vector<int> ids;
    };

    const double* points;
    const double* projected;
    const int n, size, dims;
    std::vector<double> gram, swap_norm, residual, gradient;
    std::array<std::vector<double>, 4> block_gram;
    std::array<double, 4> weights{1, 1, 1, 1};
    std::vector<int> inside, outside;
    std::vector<unsigned char> included;
    std::vector<int> best;
    std::vector<Pair> pairs;
    std::vector<Outcome> pool;
    std::mt19937 rng{745927};
    double best_score = std::numeric_limits<double>::infinity();
    double best_max = std::numeric_limits<double>::infinity();
    long long one_work = 0, two_work = 0;

    bool small_search() const {
        double combinations = 1;
        for (int i = 1; i <= size; ++i) {
            combinations *= static_cast<double>(n - i + 1) / i;
            if (combinations > 3000000) return false;
        }
        return true;
    }

    double score(const double* sum) {
        double total = 0;
        double largest = 0;
        for (int block = 0; block < 4; ++block) {
            const double value = squared_norm(sum + block * (dims / 4), dims / 4);
            total += value;
            largest = std::max(largest, value);
        }
        const double merit = total + 0.5 * largest;
        if (merit < best_score) {
            best_score = merit;
            best_max = largest;
            best = inside;
        }
        return merit;
    }

    void enumerate(int start, int count) {
        if (count == size) {
            score(residual.data());
            return;
        }
        for (int i = start; i <= n - (size - count); ++i) {
            inside[count] = i;
            const auto* row = points + i * dims;
            for (int j = 0; j < dims; ++j) residual[j] += row[j];
            enumerate(i + 1, count + 1);
            for (int j = 0; j < dims; ++j) residual[j] -= row[j];
        }
    }

    void initialize() {
        const int width = dims / 4;
        for (int block = 0; block < 4; ++block) {
            auto& matrix = block_gram[block];
            matrix.resize(n * n);
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j <= i; ++j) {
                    double dot = 0;
                    for (int col = block * width; col < (block + 1) * width; ++col) {
                        dot += points[i * dims + col] * points[j * dims + col];
                    }
                    matrix[i * n + j] = matrix[j * n + i] = dot;
                }
            }
        }
        set_weights({1, 1, 1, 1});
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < i; ++j) {
                Pair pair{{}, i, j};
                for (int col = 0; col < 4; ++col) {
                    pair.projection[col] =
                        projected[i * dims + col] + projected[j * dims + col];
                }
                pairs.push_back(pair);
            }
        }
        std::stable_sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) {
            return a.projection[0] < b.projection[0];
        });
    }

    void set_weights(const std::array<double, 4>& next) {
        weights = next;
        for (int i = 0; i < n * n; ++i) {
            gram[i] = weights[0] * block_gram[0][i] + weights[1] * block_gram[1][i]
                    + weights[2] * block_gram[2][i] + weights[3] * block_gram[3][i];
        }
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < i; ++j) {
                swap_norm[i * n + j] = swap_norm[j * n + i] =
                    gram[i * n + i] + gram[j * n + j] - 2 * gram[i * n + j];
            }
        }
    }

    void rebalance(int phase) {
        std::array<double, 4> next{1, 1, 1, 1};
        if (phase % 4 != 0) {
            std::fill(residual.begin(), residual.end(), 0);
            for (int id : best) {
                for (int j = 0; j < dims; ++j) residual[j] += points[id * dims + j];
            }
            std::array<double, 4> errors{};
            for (int block = 0; block < 4; ++block) {
                errors[block] = squared_norm(
                    residual.data() + block * (dims / 4), dims / 4);
                next[block] += std::min(2.75, (phase % 4) * 0.4 * errors[block]);
            }
            const auto peak = std::max_element(errors.begin(), errors.end());
            if (phase % 4 == 3 && *peak > 1.0) {
                next[peak - errors.begin()] += 8;
            }
        }
        set_weights(next);
    }

    void set_inside(const std::vector<int>& ids) {
        inside = ids;
        std::fill(included.begin(), included.end(), 0);
        for (int id : inside) included[id] = 1;
        auto dest = outside.begin();
        for (int i = 0; i < n; ++i) {
            if (!included[i]) *dest++ = i;
        }
    }

    void exchange(int a, int b) {
        const int remove = inside[a], add = outside[b];
        const double* removed = &gram[remove * n];
        const double* added = &gram[add * n];
        for (int i = 0; i < n; ++i) gradient[i] += added[i] - removed[i];
        included[remove] = 0;
        included[add] = 1;
        std::swap(inside[a], outside[b]);
    }

    void initialize_gradient() {
        std::fill(gradient.begin(), gradient.end(), 0);
        for (int id : inside) {
            const auto* row = &gram[id * n];
            for (int j = 0; j < n; ++j) gradient[j] += row[j];
        }
    }

    void descend() {
        initialize_gradient();
        for (int step = 0; step < 120; ++step) {
            double best_delta = -1e-10;
            int remove = -1, add = -1;
            for (int a = 0; a < size; ++a) {
                const auto* norm = &swap_norm[inside[a] * n];
                const double offset = 2 * gradient[inside[a]];
                for (int b = 0; b < n - size; ++b) {
                    const int id = outside[b];
                    const double delta = 2 * gradient[id] + norm[id] - offset;
                    if (delta < best_delta) {
                        best_delta = delta;
                        remove = a;
                        add = b;
                    }
                }
            }
            one_work += static_cast<long long>(size) * (n - size);
            if (remove == -1) break;
            exchange(remove, add);
        }
    }

    double assess() {
        std::fill(residual.begin(), residual.end(), 0);
        for (int id : inside) {
            const auto* row = points + id * dims;
            for (int j = 0; j < dims; ++j) residual[j] += row[j];
        }
        return score(residual.data());
    }

    bool double_swap(long long work_limit) {
        double current = 0;
        for (int block = 0; block < 4; ++block) {
            current += weights[block] * squared_norm(
                residual.data() + block * (dims / 4), dims / 4);
        }
        double bound = current - 1e-10;
        if (bound <= 0 || size < 2) return false;

        double center[4] = {};
        for (int id : inside) {
            for (int j = 0; j < 4; ++j) center[j] += projected[id * dims + j];
        }
        int a_best = -1, b_best = -1, c_best = -1, d_best = -1;
        for (int a = 1; a < size && two_work < work_limit; ++a) {
            const int remove_a = inside[a];
            const auto* ai = &gram[remove_a * n];
            for (int b = 0; b < a && two_work < work_limit; ++b) {
                const int remove_b = inside[b];
                const auto* bi = &gram[remove_b * n];
                double target[4];
                for (int j = 0; j < 4; ++j) {
                    target[j] = projected[remove_a * dims + j]
                              + projected[remove_b * dims + j] - center[j];
                }
                const double radius = std::sqrt(bound) + 1e-9;
                const double limit = target[0] + radius;
                const auto start = std::lower_bound(
                    pairs.begin(), pairs.end(), target[0] - radius,
                    [](const Pair& pair, double x) { return pair.projection[0] < x; });
                const double removal = ai[remove_a] + bi[remove_b] + 2 * ai[remove_b]
                                     - 2 * (gradient[remove_a] + gradient[remove_b]);
                for (auto it = start; it != pairs.end() && it->projection[0] <= limit; ++it) {
                    ++two_work;
                    const int c = it->first, d = it->second;
                    if (included[c] || included[d]) continue;
                    double lower = 0;
                    for (int j = 0; j < 4; ++j) {
                        const double diff = it->projection[j] - target[j];
                        lower += diff * diff;
                    }
                    if (lower > bound + 1e-9) continue;
                    const auto* ci = &gram[c * n];
                    const double next = current + removal
                        + ci[c] + gram[d * n + d] + 2 * ci[d]
                        + 2 * (gradient[c] + gradient[d] - ai[c] - ai[d] - bi[c] - bi[d]);
                    if (next < bound) {
                        bound = next;
                        a_best = a;
                        b_best = b;
                        c_best = c;
                        d_best = d;
                    }
                }
            }
        }
        if (a_best < 0) return false;
        const int c = std::find(outside.begin(), outside.end(), c_best) - outside.begin();
        const int d = std::find(outside.begin(), outside.end(), d_best) - outside.begin();
        exchange(a_best, c);
        exchange(b_best, d);
        return true;
    }

    void remember(double merit) {
        auto ids = inside;
        std::sort(ids.begin(), ids.end());
        for (const auto& item : pool) {
            if (item.ids == ids) return;
        }
        const auto at = std::lower_bound(pool.begin(), pool.end(), merit,
            [](const Outcome& x, double y) { return x.score < y; });
        pool.insert(at, Outcome{merit, std::move(ids)});
        if (pool.size() > 16) pool.pop_back();
    }

    void perturb(int count) {
        std::shuffle(inside.begin(), inside.end(), rng);
        std::shuffle(outside.begin(), outside.end(), rng);
        for (int i = 0; i < count; ++i) std::swap(inside[i], outside[i]);
        set_inside(inside);
    }

    void guided_exchange() {
        initialize_gradient();
        double cheapest = std::numeric_limits<double>::infinity();
        int remove_slot = 0, add_slot = 0;
        for (int attempt = 0; attempt < 48; ++attempt) {
            const int a = rng() % size, b = rng() % outside.size();
            const int remove = inside[a], add = outside[b];
            const double delta = 2 * (gradient[add] - gradient[remove])
                               + swap_norm[remove * n + add];
            if (delta < cheapest) {
                cheapest = delta;
                remove_slot = a;
                add_slot = b;
            }
        }
        exchange(remove_slot, add_slot);
    }

    void anneal(double initial) {
        initialize_gradient();
        double temperature = initial;
        for (int stage = 0; stage < 10; ++stage) {
            // A table of thresholds keeps the Metropolis test inexpensive.
            double thresholds[64];
            for (double& value : thresholds) {
                const double uniform = (rng() + 1.0) / (rng.max() + 1.0);
                value = -temperature * std::log(uniform);
            }
            for (int step = 0; step < 1200; ++step) {
                const int a = rng() % size, b = rng() % outside.size();
                const int remove = inside[a], add = outside[b];
                const double delta = 2 * (gradient[add] - gradient[remove])
                                   + swap_norm[remove * n + add];
                if (delta < thresholds[step % 64]) exchange(a, b);
            }
            temperature *= 0.73;
        }
        assess();
    }

    void paired_search() {
        constexpr int max_pairs = 14;
        const auto& donor = pool[rng() % pool.size()].ids;
        std::vector<int> slots(size), available = outside;
        for (int i = 0; i < size; ++i) slots[i] = i;
        std::shuffle(slots.begin(), slots.end(), rng);
        std::shuffle(available.begin(), available.end(), rng);
        if (rng() % 2 == 0) {
            std::stable_partition(slots.begin(), slots.end(), [&](int slot) {
                return !std::binary_search(donor.begin(), donor.end(), inside[slot]);
            });
            std::stable_partition(available.begin(), available.end(), [&](int id) {
                return std::binary_search(donor.begin(), donor.end(), id);
            });
        }
        const int count = std::min(size, max_pairs);
        double changes[max_pairs][64] = {};
        for (int i = 0; i < count; ++i) {
            const int removed = inside[slots[i]];
            const int limit = std::min(static_cast<int>(available.size()), i + 3 + int(rng() % 22));
            int best_match = i;
            for (int j = i + 1; j < limit; ++j) {
                if (swap_norm[removed * n + available[j]] <
                    swap_norm[removed * n + available[best_match]]) best_match = j;
            }
            std::swap(available[i], available[best_match]);
            for (int j = 0; j < dims; ++j) {
                changes[i][j] = points[available[i] * dims + j] - points[removed * dims + j];
            }
        }

        double merit = assess();
        unsigned winning_mask = 0;
        // Gray order flips one pair per step and preserves cardinality.
        for (unsigned step = 1; step < (1u << count); ++step) {
            const int bit = __builtin_ctz(step);
            const unsigned mask = step ^ (step >> 1);
            const double sign = (mask & (1u << bit)) ? 1.0 : -1.0;
            for (int j = 0; j < dims; ++j) residual[j] += sign * changes[bit][j];
            double total = 0, largest = 0;
            for (int block = 0; block < 4; ++block) {
                const double value = squared_norm(
                    residual.data() + block * (dims / 4), dims / 4);
                total += value;
                largest = std::max(largest, value);
            }
            const double value = total + 0.5 * largest;
            if (value < merit) {
                merit = value;
                winning_mask = mask;
            }
        }
        for (int i = 0; i < count; ++i) {
            if (winning_mask & (1u << i)) inside[slots[i]] = available[i];
        }
        set_inside(inside);
    }

    void crossover() {
        const auto& other = pool[rng() % pool.size()].ids;
        std::vector<int> different, replacements;
        for (int id : inside) {
            if (!std::binary_search(other.begin(), other.end(), id)) different.push_back(id);
        }
        for (int id : other) {
            if (!included[id]) replacements.push_back(id);
        }
        std::shuffle(different.begin(), different.end(), rng);
        std::shuffle(replacements.begin(), replacements.end(), rng);
        for (unsigned i = 0; i < different.size() / 2; ++i) {
            *std::find(inside.begin(), inside.end(), different[i]) = replacements[i];
        }
        set_inside(inside);
    }

    void search(const int* seeds, int seed_count) {
        std::vector<int> permutation(n);
        for (int i = 0; i < n; ++i) permutation[i] = i;
        // Count candidate evaluations to keep work deterministic across CPUs.
        constexpr long long one_budget = 225000000;
        constexpr long long two_budget = 115000000;
        constexpr double goal_squared = 0.42;  // About 65% of each pooled limit.
        for (int round = 0; round < 1800 && one_work < one_budget; ++round) {
            if (round > 0 && round % 64 == 0) rebalance(round / 64);
            if (round < seed_count) {
                set_inside(std::vector<int>(seeds + round * size, seeds + (round + 1) * size));
            } else if (pool.empty() || round % 12 == 0) {
                std::shuffle(permutation.begin(), permutation.end(), rng);
                set_inside(std::vector<int>(permutation.begin(), permutation.begin() + size));
            } else {
                const unsigned pool_size = pool.size();
                const unsigned choice = std::min(rng() % pool_size, rng() % pool_size);
                set_inside(pool[choice].ids);
                if (round % 11 == 3 && two_work < two_budget) {
                    // Repair a deliberate exchange before single-swap descent
                    // can undo it. This can reach a three-exchange neighbor.
                    guided_exchange();
                    assess();
                    double_swap(std::min(two_budget, two_work + 350000));
                } else if (round % 5 == 2) {
                    paired_search();
                    remember(assess());
                } else if (round % 3 == 1) {
                    const double start = std::clamp(pool[choice].score * 0.17, 0.13, 3.0);
                    anneal(start * (0.55 + (rng() % 1000) * 0.001));
                } else {
                    if (pool_size > 1 && round % 7 == 0) crossover();
                    const int max_perturb = std::min(size, 2 + size / 3);
                    const int count = 1 + rng() % max_perturb;
                    perturb(count);
                }
            }
            descend();
            double merit = assess();
            if (best_max < goal_squared) break;
            // Interleave wider local searches with cheaper single-swap restarts.
            if ((round < 6 || round % 4 == 0) && two_work < two_budget
                && *std::max_element(weights.begin(), weights.end()) < 6) {
                const long long limit = std::min(two_budget, two_work + 1000000);
                for (int step = 0; step < 8 && two_work < limit; ++step) {
                    if (!double_swap(limit)) break;
                    descend();
                    merit = assess();
                }
            }
            remember(merit);
            if (best_max < goal_squared) break;
        }
    }
};

}  // namespace

extern "C" void audit_distances(
    const char* calls, int n, int h, int width, int* distances, int* drift
) {
    const int rows = n * h;
    std::vector<std::string> sequences(rows + 1);
    for (int i = 0; i <= rows; ++i) {
        auto& seq = sequences[i];
        seq.reserve(width);
        for (int j = 0; j < width; ++j) {
            switch (calls[i * width + j]) {
                case 'A': seq.push_back(0); break;
                case 'C': seq.push_back(1); break;
                case 'G': seq.push_back(2); break;
                case 'T': seq.push_back(3); break;
                default: break;
            }
        }
    }
    const auto& full = sequences.back();
    for (int i = 0; i < rows; ++i) {
        const auto& seq = sequences[i];
        drift[i] = static_cast<int>(seq.size()) - static_cast<int>(full.size());
        distances[i] = edit_distance(seq, full);
        distances[rows + i] = (i + 1) % h == 0
            ? distances[i] : edit_distance(seq, sequences[i + 1]);
    }
}

extern "C" void audit_select(
    const double* points, const double* projected, int n, int size, int dims,
    const int* seeds, int seed_count, int* output
) {
    Selection(points, projected, n, size, dims).run(seeds, seed_count, output);
}
