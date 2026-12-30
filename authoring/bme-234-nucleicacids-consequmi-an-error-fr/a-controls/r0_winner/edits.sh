python3 - <<'PY'
from pathlib import Path
p = Path('features.py')
p.write_text(p.read_text().replace('        raise NotImplementedError\n','''        counts = sample.features
        reverse = counts[:, [8, 0, 1, 2, 3]].astype(np.float64)
        forward = counts[:, [9, 4, 5, 6, 7]].astype(np.float64)
        support = 2 * (forward + reverse) + np.minimum(forward, reverse)
        return support / support.sum(axis=1, keepdims=True)
'''))
p = Path('labels.py')
p.write_text(p.read_text().replace('        raise NotImplementedError\n','''        from depth_audit import compress

        return compress(gapped, confidence, depths, k)
'''))
PY
cat > depth_audit.py <<'PY'
"""Diagnostic calculation and cardinality-constrained panel selection."""

import ctypes
from pathlib import Path

import numpy as np


def _load_kernels():
    from numpy.ctypeslib import ndpointer

    kernel = ctypes.CDLL(str(Path(__file__).with_name("_depth_audit.so")))
    integer = ctypes.c_int
    f64 = ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    i32 = ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    kernel.audit_distances.argtypes = [
        ctypes.c_void_p, integer, integer, integer, i32, i32,
    ]
    kernel.audit_distances.restype = None
    kernel.audit_select.argtypes = [
        f64, f64, integer, integer, integer, i32, integer, integer, i32,
    ]
    kernel.audit_select.restype = None
    return kernel


def _diagnostics(gapped, confidence, h, kernel):
    n = (len(gapped) - 1) // h
    calls = np.ascontiguousarray(gapped, dtype="S1")
    distances = np.empty((2, n, h), dtype=np.int32)
    lengths = np.empty((n, h), dtype=np.int32)
    kernel.audit_distances(
        calls.ctypes.data, n, h, calls.shape[1], distances, lengths,
    )
    error, change = distances

    q = 1 - confidence[:-1].reshape(n, h, -1)
    u = np.log1p(q.sum(axis=2))
    v = np.log1p((q * q).sum(axis=2))
    scale = np.maximum(u.std(axis=0), 0.05)
    weight = 1 / (1 + np.exp((u - u.mean(axis=0)) / scale))

    z = np.empty((n, 4, h, 2))
    z[:, 0, :, 0] = weight * np.log1p(error)
    z[:, 0, :, 1] = weight * (error == 0)
    z[:, 1, :, 0] = weight * np.arcsinh(lengths)
    z[:, 1, :, 1] = weight * np.log1p(np.abs(lengths))
    z[:, 2, :, 0] = weight * np.log1p(change)
    z[:, 2, :, 1] = weight * (change == 0)
    z[:, 3, :, 0] = u
    z[:, 3, :, 1] = v
    return z


def _round_fractional(points, fractional, k):
    fixed = np.flatnonzero(fractional >= 1 - 1e-8)
    choices = np.flatnonzero((fractional > 1e-8) & (fractional < 1 - 1e-8))
    if len(fixed) > k or len(fixed) + len(choices) < k:
        return np.argsort(-fractional, kind="stable")[:k]

    selected = list(fixed)
    residual = points[fixed].sum(axis=0)
    while len(selected) < k:
        trial = points[choices] + residual
        best = np.argmin(np.einsum("ij,ij->i", trial, trial))
        residual = trial[best]
        selected.append(choices[best])
        choices = np.delete(choices, best)
    return selected


def _select(z, k, kernel):
    import math

    n, _, h, _ = z.shape
    if np.all(z == z[0]):
        return np.arange(k, dtype=np.int32)

    # A subset and its complement have opposite centered sums.
    size = min(k, n - k)
    targets = np.array([0.01155, 0.01195, 0.01315, 0.01105])
    scale = np.maximum(z.std(axis=0), 0.15)
    points = (z - z.mean(axis=0)) / scale
    points /= targets[:, None, None] * (k * np.sqrt(2 * h))
    points = np.ascontiguousarray(points.reshape(n, -1))
    projected = points
    seeds = np.empty((0, size), dtype=np.int32)
    if math.comb(n, size) > 250_000:
        from scipy import linalg, optimize
        from threadpoolctl import threadpool_limits

        # Orthogonal coordinates give inexpensive lower bounds for swap search.
        # Linear programs provide diverse starts near the population moments.
        with threadpool_limits(limits=2, user_api="blas"):
            u, s, _ = linalg.svd(points, full_matrices=False)
        projected = np.ascontiguousarray(u * s)
        rank = np.count_nonzero(s > s[0] * 1e-9)
        rng = np.random.default_rng(1729)
        starts = []
        for dims in (rank, min(rank, 24), min(rank, 12), rank,
                     min(rank, 32), min(rank, 18)):
            a = np.vstack((np.ones(n), u[:, :dims].T))
            b = a.sum(axis=1) * (size / n)
            fit = optimize.linprog(
                rng.standard_normal(n), A_eq=a, b_eq=b,
                bounds=(0, 1), method="highs-ds",
            )
            if fit.success:
                starts.append(_round_fractional(points, fit.x, size))
        seeds = np.asarray(starts, dtype=np.int32).reshape(-1, size)

    result = np.empty(size, dtype=np.int32)
    kernel.audit_select(
        points, projected, n, size, points.shape[1], seeds, len(seeds), k, result,
    )
    if size != k:
        keep = np.ones(n, dtype=bool)
        keep[result] = False
        return np.flatnonzero(keep)
    return result


def compress(gapped, confidence, depths, k):
    kernel = _load_kernels()
    z = _diagnostics(gapped, confidence, len(depths), kernel)
    return z, _select(z, k, kernel)
PY
cat > depth_audit.cpp <<'CPP'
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
            if (combinations > 250000) return false;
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
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                double dot = 0;
                for (int col = 0; col < dims; ++col) {
                    dot += points[i * dims + col] * points[j * dims + col];
                }
                gram[i * n + j] = gram[j * n + i] = dot;
            }
        }
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < i; ++j) {
                swap_norm[i * n + j] = swap_norm[j * n + i] =
                    gram[i * n + i] + gram[j * n + j] - 2 * gram[i * n + j];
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

    void descend() {
        std::fill(gradient.begin(), gradient.end(), 0);
        for (int id : inside) {
            const auto* row = &gram[id * n];
            for (int j = 0; j < n; ++j) gradient[j] += row[j];
        }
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
        const double current = squared_norm(residual.data(), dims);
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
        constexpr long long one_budget = 105000000;
        constexpr long long two_budget = 42000000;
        for (int round = 0; round < 960 && one_work < one_budget; ++round) {
            if (round < seed_count) {
                set_inside(std::vector<int>(seeds + round * size, seeds + (round + 1) * size));
            } else if (pool.empty() || round % 12 == 0) {
                std::shuffle(permutation.begin(), permutation.end(), rng);
                set_inside(std::vector<int>(permutation.begin(), permutation.begin() + size));
            } else {
                const unsigned pool_size = pool.size();
                const unsigned choice = std::min(rng() % pool_size, rng() % pool_size);
                set_inside(pool[choice].ids);
                if (pool_size > 1 && round % 6 == 0) crossover();
                const int max_perturb = std::min(size, 2 + size / 3);
                const int count = 1 + rng() % max_perturb;
                perturb(count);
            }
            descend();
            double merit = assess();
            if (best_max < 0.42) break;
            // Interleave wider local searches with cheaper single-swap restarts.
            if ((round < seed_count || round % 4 == 0) && two_work < two_budget) {
                const long long limit = std::min(two_budget, two_work + 1000000);
                for (int step = 0; step < 8 && two_work < limit; ++step) {
                    if (!double_swap(limit)) break;
                    descend();
                    merit = assess();
                }
            }
            remember(merit);
            if (best_max < 0.42) break;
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
CPP
python3 - <<'PY'
from pathlib import Path
p = Path('depth_audit.py')
s = p.read_text().replace('i32, integer, integer, i32,','i32, integer, i32,').replace('seeds, len(seeds), k, result','seeds, len(seeds), result')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p = Path('depth_audit.py')
s = p.read_text().replace('        projected = np.ascontiguousarray(u * s)\n','        projected = np.zeros_like(points)\n        projected[:, :len(s)] = u * s\n')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path("depth_audit.cpp")
s=p.read_text()
s=s.replace('    void descend() {\n','    void initialize_gradient() {\n',1)
s=s.replace('        for (int step = 0; step < 120; ++step) {','    }\n\n    void descend() {\n        initialize_gradient();\n        for (int step = 0; step < 120; ++step) {',1)
loc=s.index('    void crossover() {')
s=s[:loc]+'''    void anneal(double initial) {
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

'''+s[loc:]
s=s.replace('constexpr long long one_budget = 105000000;', 'constexpr long long one_budget = 225000000;')
s=s.replace('constexpr long long two_budget = 42000000;', 'constexpr long long two_budget = 90000000;')
s=s.replace('round < 960', 'round < 1800')
s=s.replace('                if (pool_size > 1 && round % 6 == 0) crossover();\n                const int max_perturb', '''                if (pool_size > 1 && round % 7 == 0) crossover();
                if (round % 3 == 1) {
                    const double start = std::clamp(pool[choice].score * 0.17, 0.13, 3.0);
                    anneal(start * (0.55 + (rng() % 1000) * 0.001));
                } else {
                const int max_perturb''')
s=s.replace('                perturb(count);\n','                perturb(count);\n                }\n')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path("depth_audit.cpp")
s=p.read_text()
loc=s.index('    void crossover() {')
s=s[:loc]+'''    void paired_search() {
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

'''+s[loc:]
a=s.index('                if (pool_size > 1')
b=s.index('\n            }\n            descend();',a)
s=s[:a]+'''                if (round % 5 == 2) {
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
                }'''+s[b:]
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path("depth_audit.cpp")
s=p.read_text()
s=s.replace('    std::vector<double> gram, swap_norm, residual, gradient;', '''    std::vector<double> gram, swap_norm, residual, gradient;
    std::array<std::vector<double>, 4> block_gram;
    std::array<double, 4> weights{1, 1, 1, 1};''')
a=s.index('        for (int i = 0; i < n; ++i) {',s.index('    void initialize()'))
b=s.index('                Pair pair{{}, i, j};',a)
s=s[:a]+'''        const int width = dims / 4;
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
'''+s[b:]
a=s.index('    void set_inside(')
s=s[:a]+'''    void set_weights(const std::array<double, 4>& next) {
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
            for (int block = 0; block < 4; ++block) {
                const double error = squared_norm(
                    residual.data() + block * (dims / 4), dims / 4);
                next[block] += std::min(2.75, (phase % 4) * 0.4 * error);
            }
        }
        set_weights(next);
    }

'''+s[a:]
s=s.replace('        const double current = squared_norm(residual.data(), dims);','''        double current = 0;
        for (int block = 0; block < 4; ++block) {
            current += weights[block] * squared_norm(
                residual.data() + block * (dims / 4), dims / 4);
        }''')
s=s.replace('            if (round < seed_count) {','            if (round > 0 && round % 64 == 0) rebalance(round / 64);\n            if (round < seed_count) {')
s=s.replace('combinations > 250000','combinations > 3000000')
p.write_text(s)
p=Path("depth_audit.py")
s=p.read_text().replace('> 250_000','> 3_000_000')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path("depth_audit.py")
s=p.read_text().replace('def _round_fractional(points, fractional, k):','def _round_fractional(points, fractional, k, rng):')
a=s.index('    if len(fixed) > k')
b=s.index('\n\ndef _select',a)
s=s[:a]+'''    needed = k - len(fixed)
    if needed < 0 or needed > len(choices):
        return [np.argsort(-fractional, kind="stable")[:k]]
    if needed in (0, len(choices)):
        return [np.r_[fixed, choices[:needed]]]

    selected = list(fixed)
    residual = points[fixed].sum(axis=0)
    available = choices.copy()
    while len(selected) < k:
        trial = points[available] + residual
        best = np.argmin(np.einsum("ij,ij->i", trial, trial))
        residual = trial[best]
        selected.append(available[best])
        available = np.delete(available, best)

    # Perturb the fractional priorities to obtain additional integer starts.
    # Keep each start at the required cardinality throughout the search.
    p = fractional[choices]
    priority = np.log(p) - np.log1p(-p)
    draws = priority + rng.gumbel(size=(128, len(choices)))
    indexes = np.argpartition(-draws, needed - 1, axis=1)[:, :needed]
    sums = points[fixed].sum(axis=0) + points[choices[indexes]].sum(axis=1)
    errors = np.einsum("ij,ij->i", sums, sums)
    starts = [selected]
    seen = {tuple(sorted(selected))}
    for row in np.argsort(errors, kind="stable"):
        candidate = np.r_[fixed, choices[indexes[row]]]
        key = tuple(sorted(candidate))
        if key not in seen:
            seen.add(key)
            starts.append(candidate)
            if len(starts) == 3:
                break
    return starts
'''+s[b:]
s=s.replace('starts.append(_round_fractional(points, fit.x, size))','starts.extend(_round_fractional(points, fit.x, size, rng))')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('depth_audit.cpp')
s=p.read_text()
a=s.index('            for (int block = 0; block < 4; ++block) {',s.index('    void rebalance'))
b=s.index('\n        }\n        set_weights(next);',a)
s=s[:a]+'''            std::array<double, 4> errors{};
            for (int block = 0; block < 4; ++block) {
                errors[block] = squared_norm(
                    residual.data() + block * (dims / 4), dims / 4);
                next[block] += std::min(2.75, (phase % 4) * 0.4 * errors[block]);
            }
            const auto peak = std::max_element(errors.begin(), errors.end());
            if (phase % 4 == 3 && *peak > 1.0) {
                next[peak - errors.begin()] += 8;
            }'''+s[b:]
s=s.replace('if ((round < seed_count || round % 4 == 0) && two_work < two_budget) {','''if ((round < 6 || round % 4 == 0) && two_work < two_budget
                && *std::max_element(weights.begin(), weights.end()) < 6) {''')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('depth_audit.cpp')
s=p.read_text()
a=s.index('    void anneal(')
s=s[:a]+'''    void guided_exchange() {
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

'''+s[a:]
s=s.replace('constexpr long long two_budget = 90000000;', 'constexpr long long two_budget = 115000000;')
s=s.replace('                if (round % 5 == 2) {','''                if (round % 11 == 3 && two_work < two_budget) {
                    // Repair a deliberate exchange before single-swap descent
                    // can undo it. This can reach a three-exchange neighbor.
                    guided_exchange();
                    assess();
                    double_swap(std::min(two_budget, two_work + 350000));
                } else if (round % 5 == 2) {''')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('depth_audit.cpp')
s=p.read_text().replace('        constexpr long long one_budget = 225000000;','''        // Count candidate evaluations to keep work deterministic across CPUs.
        constexpr long long one_budget = 225000000;''').replace('            if (best_max < 0.42) break;','            if (best_max < goal_squared) break;')
s=s.replace('        constexpr long long two_budget = 115000000;','''        constexpr long long two_budget = 115000000;
        constexpr double goal_squared = 0.42;  // About 65% of each pooled limit.''')
p.write_text(s)
PY
