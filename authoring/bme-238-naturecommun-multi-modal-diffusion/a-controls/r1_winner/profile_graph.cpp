#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <unordered_map>
#include <vector>

namespace {

constexpr int MaxFeatures = 24;
constexpr int Lanes = 3;
constexpr int MaxLevels = 5;
constexpr double Floor = 1.01e-7;
using Mask = uint32_t;
using Features = std::array<double, MaxFeatures>;
using States = std::array<std::array<std::array<Features, 2>, Lanes>, MaxLevels>;
using Grid = std::array<Features, MaxFeatures>;

int count(Mask mask) { return __builtin_popcount(mask); }

int pop(Mask& mask) {
    int index = __builtin_ctz(mask);
    mask &= mask - 1;
    return index;
}

struct Replay {
    States input{}, output{}, variance{};
};

struct Problem {
    int levels, n;
    const double* bases;
    const double* scale;

    double base(int t, int m, int i) const {
        return bases[(t * 2 + m) * n + i];
    }

    static bool fixed(int lane, int modality) { return lane == modality + 1; }

    Replay replay(const double* weights, const Mask* support) const {
        Replay run;
        for (int t = 0; t < levels; ++t) {
            for (int l = 0; l < Lanes; ++l) {
                for (int m = 0; m < 2; ++m) {
                    for (int i = 0; i < n; ++i) {
                        double x = base(t, m, i);
                        if (t && !fixed(l, m)) {
                            x += 1.15 * std::tanh(run.output[t-1][l][m][i] - base(t-1, m, i));
                        }
                        run.input[t][l][m][i] = x;
                    }
                }
                for (int m = 0; m < 2; ++m) {
                    const auto& query = run.input[t][l][m];
                    const auto& key = run.input[t][l][1-m];
                    for (int i = 0; i < n; ++i) {
                        double slope = scale[m] * query[i];
                        double mass = 0, first = 0, second = 0;
                        int row = m * n + i;
                        Mask keys = support ? support[row] : (Mask(1) << n) - 1;
                        while (keys) {
                            int j = pop(keys);
                            double p = std::exp(slope * key[j]);
                            if (weights) p *= weights[row * n + j];
                            mass += p;
                            first += p * key[j];
                            second += p * key[j] * key[j];
                        }
                        double mean = first / mass;
                        run.output[t][l][m][i] = query[i] + scale[m+2] * mean;
                        run.variance[t][l][m][i] = second / mass - mean * mean;
                    }
                }
            }
        }
        return run;
    }
};

struct Moments {
    Grid gram{};
    std::unordered_map<Mask, double> cache;

    // Solve each equality-constrained subproblem with a Cholesky factorization.
    // Remove negative coordinates from the free set, then check the bound multipliers.
    double fit(Mask chosen, double* result = nullptr) {
        if (!result) {
            auto found = cache.find(chosen);
            if (found != cache.end()) return found->second;
        }

        constexpr double Ridge = 2e-10;
        Features linear{}, weight{};
        for (Mask indices = chosen; indices;) {
            int i = pop(indices);
            for (Mask keys = chosen; keys;) linear[i] += Floor * gram[i][pop(keys)];
            weight[i] = 1.0 / count(chosen);
        }
        double remaining = 1.0 - count(chosen) * Floor;
        Mask free = chosen;
        for (int iteration = 0; iteration < 2 * MaxFeatures; ++iteration) {
            int indices[MaxFeatures];
            int size = 0;
            for (Mask keys = free; keys;) indices[size++] = pop(keys);
            Grid lower;
            Features inv_one, inv_linear;
            double sum_one = 0, sum_linear = 0;
            for (int a = 0; a < size; ++a) {
                int i = indices[a];
                for (int b = 0; b < a; ++b) {
                    double entry = gram[i][indices[b]];
                    for (int k = 0; k < b; ++k) entry -= lower[a][k] * lower[b][k];
                    lower[a][b] = entry * lower[b][b];
                }
                double diagonal = gram[i][i] + Ridge;
                double ones = 1, rhs = linear[i];
                for (int b = 0; b < a; ++b) {
                    diagonal -= lower[a][b] * lower[a][b];
                    ones -= lower[a][b] * inv_one[b];
                    rhs -= lower[a][b] * inv_linear[b];
                }
                lower[a][a] = 1 / std::sqrt(std::max(diagonal, Ridge * 0.01));
                inv_one[a] = ones * lower[a][a];
                inv_linear[a] = rhs * lower[a][a];
                sum_one += inv_one[a] * inv_one[a];
                sum_linear += inv_one[a] * inv_linear[a];
            }
            double multiplier = (remaining + sum_linear) / sum_one;
            Features candidate;
            double step = 1;
            int remove = -1;
            for (int a = size - 1; a >= 0; --a) {
                double value = multiplier * inv_one[a] - inv_linear[a];
                for (int b = a + 1; b < size; ++b) value -= lower[b][a] * candidate[b];
                candidate[a] = value * lower[a][a];
                if (candidate[a] < -1e-13) {
                    double excess = std::max(0.0, weight[indices[a]] - Floor);
                    double hit = excess / (excess - candidate[a]);
                    if (hit < step) {
                        step = hit;
                        remove = indices[a];
                    }
                }
            }
            if (remove >= 0) {
                for (int a = 0; a < size; ++a) {
                    double& value = weight[indices[a]];
                    value = std::max(Floor, value + step * (Floor + candidate[a] - value));
                }
                free ^= Mask(1) << remove;
                weight[remove] = Floor;
                continue;
            }
            for (int a = 0; a < size; ++a) weight[indices[a]] = Floor + std::max(0.0, candidate[a]);
            double most_violated = -1e-11;
            int add = -1;
            for (Mask bound = chosen ^ free; bound;) {
                int i = pop(bound);
                double reduced = -multiplier;
                for (Mask keys = chosen; keys;) {
                    int j = pop(keys);
                    reduced += gram[i][j] * weight[j];
                }
                if (reduced < most_violated) {
                    most_violated = reduced;
                    add = i;
                }
            }
            if (add < 0) break;
            free |= Mask(1) << add;
        }

        double total = 0;
        for (Mask keys = chosen; keys;) total += weight[pop(keys)];
        double cost = 0;
        for (Mask rows = chosen; rows;) {
            int i = pop(rows);
            double product = Ridge * weight[i];
            for (Mask keys = chosen; keys;) {
                int j = pop(keys);
                product += gram[i][j] * weight[j];
            }
            cost += weight[i] * product;
        }
        if (result) {
            for (Mask keys = chosen; keys;) {
                int j = pop(keys);
                result[j] = Floor + (weight[j] - Floor) * remaining
                                    / std::max(total - count(chosen) * Floor, 1e-30);
            }
            if (total <= count(chosen) * Floor) result[__builtin_ctz(chosen)] += remaining;
        }
        return cache.emplace(chosen, cost).first->second;
    }
};

double response_weight(int t, int levels) { return t >= levels - 2 ? 2.0 : 1.0; }
constexpr double VarianceWeight = 0.20;
constexpr double ContrastWeight = 1.4;

void accumulate(Grid& gram, const Features& row, int n, double weight) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) gram[i][j] += weight * row[i] * row[j];
    }
}

std::vector<Moments> moments(const Problem& p, const Replay& dense,
                             double variance_weight, double partition_weight,
                             const Replay* current = nullptr, const double* weights = nullptr) {
    std::vector<Moments> rows(2 * p.n);
    for (int m = 0; m < 2; ++m) {
        for (int i = 0; i < p.n; ++i) {
            auto& gram = rows[m * p.n + i].gram;
            for (int t = 0; t < p.levels; ++t) {
                std::array<Features, Lanes> means;
                for (int l = 0; l < Lanes; ++l) {
                    const auto& inputs = current ? current->input : dense.input;
                    const auto& key = inputs[t][l][1-m];
                    double query = inputs[t][l][m][i];
                    double total = 0, mean = 0;
                    Features mass, variance, partition;
                    for (int j = 0; j < p.n; ++j) {
                        mass[j] = std::exp(p.scale[m] * query * key[j]);
                        total += mass[j];
                        mean += mass[j] * key[j];
                    }
                    mean /= total;
                    double normalization = total / p.n;
                    if (current) {
                        normalization = 0;
                        for (int j = 0; j < p.n; ++j) {
                            normalization += mass[j] * weights[(m*p.n+i)*p.n+j];
                        }
                        mean = (dense.output[t][l][m][i] - query) / p.scale[m+2];
                    }
                    for (int j = 0; j < p.n; ++j) {
                        double centered = key[j] - mean;
                        double relative = mass[j] / normalization;
                        // After normalization these residuals measure how far
                        // the tilted first and second moments move.
                        means[l][j] = relative * centered;
                        partition[j] = relative - 1;
                        variance[j] = relative * (centered * centered - dense.variance[t][l][m][i]);
                    }
                    accumulate(gram, means[l], p.n, response_weight(t, p.levels));
                    accumulate(gram, variance, p.n, variance_weight);
                    if (partition_weight > 0) accumulate(gram, partition, p.n, partition_weight);
                }
                if (t >= p.levels - 2) {
                    Features contrast;
                    for (int j = 0; j < p.n; ++j) contrast[j] = means[2-m][j] - means[0][j];
                    accumulate(gram, contrast, p.n, ContrastWeight);
                }
            }
        }
    }
    return rows;
}

struct Graph {
    int n, minimum;
    std::vector<Moments>& rows;
    std::vector<Mask> support;
    std::vector<double> cost;

    Graph(int size, std::vector<Moments>& objectives)
        : n(size), minimum(size == 8 ? 1 : 4), rows(objectives),
          support(2 * size, (Mask(1) << size) - 1), cost(2 * size) {
        for (int i = 0; i < 2 * n; ++i) cost[i] = rows[i].fit(support[i]);
    }

    void use(const double* weights) {
        for (int i = 0; i < 2*n; ++i) {
            support[i] = 0;
            for (int j = 0; j < n; ++j) {
                if (weights[i*n+j] > 0) support[i] |= Mask(1) << j;
            }
            cost[i] = rows[i].fit(support[i]);
        }
    }

    void trim(int budget, int degree) {
        while (budget < n * n) {
            double best = std::numeric_limits<double>::infinity();
            int row = -1, col = -1;
            for (int i = 0; i < n; ++i) {
                if (count(support[i]) <= minimum) continue;
                for (Mask cols = support[i]; cols;) {
                    int j = pop(cols);
                    if (count(support[n+j]) <= minimum) continue;
                    double increase = rows[i].fit(support[i] ^ (Mask(1) << j)) - cost[i]
                                    + rows[n+j].fit(support[n+j] ^ (Mask(1) << i)) - cost[n+j];
                    if (increase < best) {
                        best = increase;
                        row = i;
                        col = j;
                    }
                }
            }
            if (row < 0) {
                // A regular graph also satisfies the minimum if greedy deletion stalls.
                std::fill(support.begin(), support.end(), 0);
                for (int i = 0; i < n; ++i) {
                    for (int offset = 0; offset < degree; ++offset) {
                        int j = (i + offset) % n;
                        support[i] |= Mask(1) << j;
                        support[n+j] |= Mask(1) << i;
                    }
                }
                for (int i = 0; i < 2*n; ++i) cost[i] = rows[i].fit(support[i]);
                return;
            }
            support[row] ^= Mask(1) << col;
            support[n+col] ^= Mask(1) << row;
            cost[row] = rows[row].fit(support[row]);
            cost[n+col] = rows[n+col].fit(support[n+col]);
            ++budget;
        }
    }

    // Exchange a retained pair for an absent one. A shared endpoint needs
    // just one refit and keeps its incidence unchanged.
    double exchange(int i, int j, int a, int b, double allowance) {
        if (!((support[i] >> j) & 1) || ((support[a] >> b) & 1)) return 0;
        if (i != a && count(support[i]) <= minimum) return 0;
        if (j != b && count(support[n+j]) <= minimum) return 0;
        int vertex[] = {i, n+j, a, n+b};
        Mask proposed[] = {support[i] ^ (Mask(1) << j), support[n+j] ^ (Mask(1) << i),
                           support[a] ^ (Mask(1) << b), support[n+b] ^ (Mask(1) << a)};
        if (i == a) {
            proposed[0] ^= Mask(1) << b;
            vertex[2] = -1;
        }
        if (j == b) {
            proposed[1] ^= Mask(1) << a;
            vertex[3] = -1;
        }
        double change = 0, updated[4];
        for (int k = 0; k < 4; ++k) {
            int v = vertex[k];
            if (v < 0) continue;
            updated[k] = rows[v].fit(proposed[k]);
            change += updated[k] - cost[v];
        }
        if (change >= allowance) return 0;
        for (int k = 0; k < 4; ++k) {
            int v = vertex[k];
            if (v < 0) continue;
            support[v] = proposed[k];
            cost[v] = updated[k];
        }
        return change;
    }

    void improve(int attempts, unsigned seed) {
        std::mt19937 random(seed);
        auto best = support;
        double current = 0;
        for (double value : cost) current += value;
        double best_cost = current;
        double temperature = current / (2 * n) * 0.34;
        for (int s = 0; s < attempts; ++s) {
            int i = random() % n, j = random() % n;
            if (!((support[i] >> j) & 1)) continue;
            int mode = random() % 4;
            int a = mode == 0 ? i : random() % n;
            int b = mode == 1 ? j : random() % n;
            double phase = 1.0 - double(s) / attempts;
            double u = (random() + 1.0) / (random.max() + 2.0);
            double allowance = -std::log(u) * temperature * phase * phase * phase;
            current += exchange(i, j, a, b, allowance);
            if (current < best_cost) {
                best_cost = current;
                best = support;
            }
        }
        support = best;
        for (int i = 0; i < 2*n; ++i) cost[i] = rows[i].fit(support[i]);

        for (int pass = 0; pass < 3; ++pass) {
            bool improved = false;
            for (int i = 0; i < n; ++i) {
                for (Mask cols = support[i]; cols;) {
                    int j = pop(cols);
                    for (int a = 0; a < n; ++a) improved |= exchange(i, j, a, j, -1e-13) < 0;
                    for (int b = 0; b < n; ++b) improved |= exchange(i, j, i, b, -1e-13) < 0;
                }
            }
            if (!improved) break;
        }
    }
};

}  // namespace

extern "C" void plan_graph(int levels, int n, int degree, const double* bases,
                           const double* scale, int variant, double* result) {
    Problem problem{levels, n, bases, scale};
    auto dense = problem.replay(nullptr, nullptr);
    constexpr double VarianceWeights[] = {0.23, 0.32, 0.13, 0.42};
    constexpr double PartitionWeights[] = {0.025, 0.22, 0.09, 0.0};
    auto objectives = moments(problem, dense, VarianceWeights[variant], PartitionWeights[variant]);
    Graph graph(n, objectives);
    graph.trim(n * degree, degree);
    graph.improve(n == 24 ? 145000 : 5000, 83052 + 4307 * variant);

    std::fill(result, result + 2 * n * n, 0);
    for (int i = 0; i < 2 * n; ++i) {
        objectives[i].fit(graph.support[i], result + i * n);
    }
}

extern "C" void update_graph(int levels, int n, const double* bases,
                             const double* scale, const double* initial, double* result) {
    Problem problem{levels, n, bases, scale};
    Mask support[2 * MaxFeatures]{};
    for (int i = 0; i < 2 * n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (initial[i*n+j] > 0) support[i] |= Mask(1) << j;
        }
    }
    auto dense = problem.replay(nullptr, nullptr);
    auto current = problem.replay(initial, support);
    auto objectives = moments(problem, dense, 0.22, 0.04, &current, initial);
    auto reference = moments(problem, dense, 0.22, 0.04);
    for (int i = 0; i < 2*n; ++i) {
        for (int j = 0; j < n; ++j) {
            for (int k = 0; k < n; ++k) objectives[i].gram[j][k] += reference[i].gram[j][k];
        }
    }
    Graph graph(n, objectives);
    graph.use(initial);
    graph.improve(130000, 73124);
    std::fill(result, result + 2 * n * n, 0);
    for (int i = 0; i < 2 * n; ++i) {
        objectives[i].fit(graph.support[i], result + i * n);
    }
}

extern "C" double replay_loss(int levels, int n, const double* bases,
                               const double* scale, const double* weights,
                               double* gradient) {
    Problem problem{levels, n, bases, scale};
    Mask support[2 * MaxFeatures]{};
    for (int i = 0; i < 2 * n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (weights[i*n+j] > 0) support[i] |= Mask(1) << j;
        }
    }
    auto dense = problem.replay(nullptr, nullptr);
    auto sparse = problem.replay(weights, support);
    std::fill(gradient, gradient + 2 * n * n, 0);
    // Accumulate adjoints backward through both directions and the unfixed
    // tanh feedback. The variance adjoint is local to each sparse call.
    States output_gradient{};
    double loss = 0;
    for (int t = levels - 1; t >= 0; --t) {
        if (t >= levels - 2) {
            for (int m = 0; m < 2; ++m) {
                int conditional = 2-m;
                for (int i = 0; i < n; ++i) {
                    double contrast = (sparse.output[t][conditional][m][i] - sparse.output[t][0][m][i])
                                    - (dense.output[t][conditional][m][i] - dense.output[t][0][m][i]);
                    loss += ContrastWeight * contrast * contrast;
                    output_gradient[t][conditional][m][i] += 2 * ContrastWeight * contrast;
                    output_gradient[t][0][m][i] -= 2 * ContrastWeight * contrast;
                }
            }
        }
        for (int l = 0; l < Lanes; ++l) {
            std::array<Features, 2> input_gradient{};
            for (int m = 0; m < 2; ++m) {
                const auto& query = sparse.input[t][l][m];
                const auto& key = sparse.input[t][l][1-m];
                for (int i = 0; i < n; ++i) {
                    double state_error = sparse.output[t][l][m][i] - dense.output[t][l][m][i];
                    double variance = sparse.variance[t][l][m][i];
                    double variance_error = variance - dense.variance[t][l][m][i];
                    double response = response_weight(t, levels);
                    double variance_weight = VarianceWeight * 0.64;
                    loss += response * state_error * state_error
                          + variance_weight * variance_error * variance_error;
                    double output_adjoint = 2 * response * state_error + output_gradient[t][l][m][i];
                    double mean_adjoint = output_adjoint * scale[m+2];
                    double variance_adjoint = 2 * variance_weight * variance_error;
                    input_gradient[m][i] += output_adjoint;

                    int row = m * n + i;
                    double slope = scale[m] * query[i];
                    double total = 0, mean = 0;
                    Features mass;
                    for (Mask keys = support[row]; keys;) {
                        int j = pop(keys);
                        mass[j] = std::exp(slope * key[j]);
                        double weighted = mass[j] * weights[row*n+j];
                        total += weighted;
                        mean += weighted * key[j];
                    }
                    mean /= total;
                    for (Mask keys = support[row]; keys;) {
                        int j = pop(keys);
                        double relative = mass[j] / total;
                        double probability = relative * weights[row*n+j];
                        double centered = key[j] - mean;
                        double logit_adjoint = mean_adjoint * centered
                                             + variance_adjoint * (centered * centered - variance);
                        gradient[row*n+j] += relative * logit_adjoint;
                        input_gradient[m][i] += probability * logit_adjoint * scale[m] * centered;
                        input_gradient[1-m][j] += probability * (mean_adjoint
                            + 2 * variance_adjoint * centered + slope * logit_adjoint);
                    }
                }
            }
            if (!t) continue;
            for (int m = 0; m < 2; ++m) {
                if (Problem::fixed(l, m)) continue;
                for (int i = 0; i < n; ++i) {
                    double feedback = std::tanh(sparse.output[t-1][l][m][i] - problem.base(t-1, m, i));
                    output_gradient[t-1][l][m][i] += 1.15 * (1 - feedback * feedback) * input_gradient[m][i];
                }
            }
        }
    }
    return loss;
}
