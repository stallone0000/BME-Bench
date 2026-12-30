// SPDX-License-Identifier: GPL-3.0-only
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
constexpr int MaxAtoms = 14;
constexpr int MaxEdges = 91;
constexpr int MaxChoices = 5 * MaxAtoms;
constexpr int MaxFeatures = 27;
constexpr int Particles = 8;
constexpr int ProposalCount = 272;
constexpr int MomentStride = 16;

int bit_index(unsigned mask) { return __builtin_ctz(mask); }
int popcount(unsigned mask) { return __builtin_popcount(mask); }

struct Random {
    uint64_t state = 0x49c53d11ed832975ULL;
    double next() {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        return ((state * 2685821657736338717ULL) >> 11) * 0x1.0p-53;
    }
};

struct PoseDP {
    std::vector<double> transitions;
    std::vector<unsigned char> mode;
    double log_evidence;
};

PoseDP assignment_dp(int n, const double* weights, double log_prior) {
    const unsigned full = (1u << n) - 1;
    std::vector<double> best(full + 1), scaled_sum(full + 1);
    PoseDP result{std::vector<double>((full + 1) * n),
                  std::vector<unsigned char>(full), 0};
    scaled_sum[full] = 1;
    for (unsigned mask = full; mask-- > 0;) {
        int row = popcount(mask);
        double peak = -std::numeric_limits<double>::infinity();
        double values[MaxAtoms];
        const unsigned available = full ^ mask;
        for (unsigned bits = available; bits; bits &= bits - 1) {
            int a = bit_index(bits);
            values[a] = weights[row * n + a] + best[mask | (1u << a)];
            if (values[a] > peak) {
                peak = values[a];
                result.mode[mask] = a;
            }
        }
        double sum = 0;
        double* transition = &result.transitions[mask * n];
        for (unsigned bits = available; bits; bits &= bits - 1) {
            int a = bit_index(bits);
            double term = std::exp(values[a] - peak) * scaled_sum[mask | (1u << a)];
            transition[a] = term;
            sum += term;
        }
        best[mask] = peak;
        scaled_sum[mask] = sum;
        for (unsigned bits = available; bits; bits &= bits - 1)
            transition[bit_index(bits)] /= sum;
    }
    result.log_evidence = log_prior + best[0] + std::log(scaled_sum[0]);
    return result;
}

// Each moment records the joint prefix probability that atom a occupied row i.
void marginalize(int n, const PoseDP& dp, double weight, const int* neighbors,
                 double* mass, double* bonds) {
    unsigned full = (1u << n) - 1;
    std::vector<double> reach(full + 1);
    std::vector<double> moments(size_t(full) * n * MomentStride);
    reach[0] = weight;
    for (unsigned mask = 0; mask < full; ++mask) {
        if (reach[mask] < 1e-17) continue;
        int row = popcount(mask);
        auto* source = &moments[size_t(mask) * n * MomentStride];
        for (unsigned remaining = full ^ mask; remaining; remaining &= remaining - 1) {
            unsigned bit = remaining & -remaining;
            int a = bit_index(bit);
            double p = dp.transitions[mask * n + a];
            double joint = reach[mask] * p;
            if (joint < 1e-18) continue;
            unsigned next = mask | bit;
            reach[next] += joint;
            mass[row * n + a] += joint;
            if (next != full && (neighbors[a] & (full ^ next))) {
                auto* destination = &moments[size_t(next) * n * MomentStride];
                destination[a * MomentStride + row] += joint;
            }
            for (unsigned used = mask; used; used &= used - 1) {
                int b = bit_index(used);
                const double* history = source + b * MomentStride;
                if (neighbors[b] & bit) {
                    for (int i = 0; i < row; ++i)
                        bonds[i * n + row] += p * history[i];
                }
                if (next != full && (neighbors[b] & (full ^ next))) {
                    auto* dest = &moments[size_t(next) * n * MomentStride + b * MomentStride];
                    for (int i = 0; i < MomentStride; ++i)
                        dest[i] += p * history[i];
                }
            }
        }
    }
}

void draw(int n, int pose, const PoseDP& dp, int* output, Random& random, bool mode) {
    output[0] = pose;
    unsigned mask = 0, full = (1u << n) - 1;
    for (int row = 0; row < n; ++row) {
        if (mode) {
            int a = dp.mode[mask];
            output[row + 1] = a;
            mask |= 1u << a;
            continue;
        }
        double u = random.next();
        int chosen = 0;
        for (unsigned bits = full ^ mask; bits; bits &= bits - 1) {
            int a = bit_index(bits);
            double p = dp.transitions[mask * n + a];
            chosen = a;
            u -= p;
            if (u <= 0) break;
        }
        output[row + 1] = chosen;
        mask |= 1u << chosen;
    }
}
}  // namespace

extern "C" void infer(int n, int h, const double* log_weights, const double* prior,
                      const int* graph, double* mass, double* bonds, int* proposals,
                      int* neighbors) {
    for (int a = 0; a < n; ++a) {
        neighbors[a] = 0;
        for (int b = 0; b < n; ++b) neighbors[a] |= (graph[a * n + b] != 0) << b;
    }
    std::vector<PoseDP> dp;
    double peak = -std::numeric_limits<double>::infinity();
    for (int pose = 0; pose < h; ++pose) {
        dp.push_back(assignment_dp(n, log_weights + pose * n * n, prior[pose]));
        peak = std::max(peak, dp.back().log_evidence);
    }
    double weights[5], sum = 0;
    for (int pose = 0; pose < h; ++pose)
        sum += weights[pose] = std::exp(dp[pose].log_evidence - peak);
    Random random;
    for (int pose = 0; pose < h; ++pose) {
        weights[pose] /= sum;
        if (weights[pose] >= 1e-17)
            marginalize(n, dp[pose], weights[pose], neighbors, mass + pose * n * n, bonds);
        draw(n, pose, dp[pose], proposals + pose * (n + 1), random, true);
    }
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            bonds[j * n + i] = bonds[i * n + j];
    for (int s = h; s < ProposalCount; ++s) {
        double u = (s - h + random.next()) / (ProposalCount - h);
        int pose = 0;
        while (pose + 1 < h && (u -= weights[pose]) > 0) ++pose;
        draw(n, pose, dp[pose], proposals + s * (n + 1), random, false);
    }
}

namespace {
using Bits = __uint128_t;

int edge_index(int n, int i, int j) {
    if (i > j) std::swap(i, j);
    return i * (2 * n - i - 1) / 2 + j - i - 1;
}

int count_bits(Bits bits) {
    return __builtin_popcountll(uint64_t(bits)) + __builtin_popcountll(uint64_t(bits >> 64));
}

template<class Function>
void each_edge(Bits bits, Function function) {
    uint64_t low = uint64_t(bits), high = uint64_t(bits >> 64);
    for (; low; low &= low - 1) function(__builtin_ctzll(low));
    for (; high; high &= high - 1) function(64 + __builtin_ctzll(high));
}

struct Particle {
    int pose = 0;
    std::array<int, MaxAtoms> labels{};
    Bits edges = 0;
};

struct Move {
    Particle particle;
    double delta;
};

struct EnsembleSearch {
    const int n, h, dimensions;
    const double edge_weight;
    const double* features;
    const double* target;
    const double* type_cost;
    const double* edge_target;
    const int* kinds;
    const int* neighbors;
    const double* pose_mass;
    int indices[MaxAtoms][MaxAtoms]{};
    double inner[MaxChoices][MaxChoices]{};
    std::vector<Particle> pool;
    bool use_direct_interaction = false;
    std::array<Particle, Particles> ensemble;
    double residual[MaxAtoms][MaxFeatures]{};
    int counts[MaxAtoms][13]{};
    int edges[MaxEdges]{};
    double row_cost[MaxAtoms][MaxChoices]{};
    double edge_cost[MaxEdges]{};
    Random random;

    EnsembleSearch(int n, int h, int dimensions, double edge_weight, const double* features,
                   const double* target, const double* type_cost, const double* edge_target,
                   const int* kinds, const int* neighbors, const double* pose_mass)
        : n(n), h(h), dimensions(dimensions), edge_weight(edge_weight), features(features),
          target(target), type_cost(type_cost), edge_target(edge_target), kinds(kinds),
          neighbors(neighbors), pose_mass(pose_mass) {
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j)
                indices[i][j] = indices[j][i] = edge_index(n, i, j);
        for (int i = 0; i < h * n; ++i) {
            for (int j = 0; j <= i; ++j) {
                double value = 0;
                for (int d = 0; d < dimensions; ++d)
                    value += features[i * dimensions + d] * features[j * dimensions + d];
                inner[i][j] = inner[j][i] = value;
                if (i == j && value > 1e8) use_direct_interaction = true;
            }
        }
    }

    Bits graph(const Particle& particle) const {
        Bits result = 0;
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j)
                if (neighbors[particle.labels[i]] & (1u << particle.labels[j]))
                    result |= Bits(1) << indices[i][j];
        return result;
    }

    void add(const Particle& particle, int sign) {
        for (int i = 0; i < n; ++i) {
            int a = particle.labels[i];
            const double* f = features + (n * particle.pose + a) * dimensions;
            for (int d = 0; d < dimensions; ++d) residual[i][d] += sign * f[d];
            counts[i][kinds[a]] += sign;
        }
        each_edge(particle.edges, [&](int edge) { edges[edge] += sign; });
    }

    void rebuild() {
        for (int i = 0; i < n; ++i) {
            for (int d = 0; d < dimensions; ++d) residual[i][d] = -target[i * dimensions + d];
            std::fill_n(counts[i], 13, 0);
        }
        std::fill_n(edges, MaxEdges, 0);
        for (const auto& particle : ensemble) add(particle, 1);
    }

    double objective() const {
        double cost = 0;
        for (int i = 0; i < n; ++i) {
            for (int d = 0; d < dimensions; ++d) cost += residual[i][d] * residual[i][d];
            for (int k = 0; k < 13; ++k) cost += type_cost[(i * 13 + k) * 9 + counts[i][k]];
        }
        for (int edge = 0; edge < n * (n - 1) / 2; ++edge) {
            double difference = edges[edge] - edge_target[edge];
            cost += edge_weight * difference * difference;
        }
        return cost;
    }

    void prepare() {
        for (int i = 0; i < n; ++i) {
            double change[13];
            for (int k = 0; k < 13; ++k) {
                const double* costs = type_cost + (i * 13 + k) * 9 + counts[i][k];
                change[k] = costs[1] - costs[0];
            }
            for (int a = 0; a < h * n; ++a) {
                double cost = 0;
                const double* f = features + a * dimensions;
                for (int d = 0; d < dimensions; ++d) {
                    double center = target[i * dimensions + d] / Particles;
                    double contribution = f[d] - center;
                    cost += contribution * (2 * (residual[i][d] + center) + contribution);
                }
                row_cost[i][a] = cost + change[kinds[a % n]];
            }
        }
        for (int e = 0; e < n * (n - 1) / 2; ++e)
            edge_cost[e] = edge_weight * (2 * (edges[e] - edge_target[e]) + 1);
    }

    double score(const Particle& particle) const {
        double cost = 0;
        for (int i = 0; i < n; ++i) cost += row_cost[i][n * particle.pose + particle.labels[i]];
        each_edge(particle.edges, [&](int e) { cost += edge_cost[e]; });
        return cost;
    }

    double swap_delta(const Particle& particle, int i, int j, Bits& toggled) const {
        int a = particle.labels[i], b = particle.labels[j], offset = n * particle.pose;
        double delta = row_cost[i][offset + b] + row_cost[j][offset + a]
                       - row_cost[i][offset + a] - row_cost[j][offset + b];
        unsigned difference = neighbors[a] ^ neighbors[b];
        toggled = 0;
        for (int k = 0; k < n; ++k) {
            unsigned bit = 1u << particle.labels[k];
            if (k == i || k == j || !(difference & bit)) continue;
            int ik = indices[i][k], jk = indices[j][k];
            toggled |= (Bits(1) << ik) | (Bits(1) << jk);
            delta += (neighbors[a] & bit) ? edge_cost[jk] - edge_cost[ik]
                                          : edge_cost[ik] - edge_cost[jk];
        }
        return delta;
    }

    bool improve(int slot, bool use_pool, bool use_cycles) {
        const Particle original = ensemble[slot];
        add(original, -1);
        prepare();
        Particle best = original;
        double start = score(original), value = start;
        if (use_pool) {
            for (const Particle& candidate : pool) {
                double candidate_score = score(candidate);
                if (candidate_score < value - 1e-8) {
                    value = candidate_score;
                    best = candidate;
                }
            }
        }
        for (int step = 0; step < 8; ++step) {
            Particle next = best;
            double change = -1e-8;
            for (int pose = 0; pose < h; ++pose) {
                if (pose == best.pose || pose_mass[pose] < 1e-12) continue;
                Particle trial = best;
                trial.pose = pose;
                double delta = score(trial) - value;
                if (delta < change) {
                    change = delta;
                    next = trial;
                }
            }
            for (int i = 0; i < n; ++i) {
                for (int j = i + 1; j < n; ++j) {
                    Bits toggled;
                    double delta = swap_delta(best, i, j, toggled);
                    if (delta < change) {
                        change = delta;
                        next = best;
                        std::swap(next.labels[i], next.labels[j]);
                        next.edges ^= toggled;
                    }
                }
            }
            if (change >= -1e-8 && use_cycles && step == 0) {
                for (int i = 0; i < n; ++i) {
                    for (int j = i + 1; j < n; ++j) {
                        for (int k = j + 1; k < n; ++k) {
                            Particle trial = best;
                            std::swap(trial.labels[i], trial.labels[j]);
                            for (int direction = 0; direction < 2; ++direction) {
                                std::swap(trial.labels[direction ? i : j], trial.labels[k]);
                                int offset = n * best.pose;
                                double delta = 0;
                                for (int row : {i, j, k})
                                    delta += row_cost[row][offset + trial.labels[row]]
                                           - row_cost[row][offset + best.labels[row]];
                                Bits toggled = 0;
                                for (int row : {i, j, k}) {
                                    for (int other = 0; other < n; ++other) {
                                        if (row == other || (other < row && (other == i || other == j))) continue;
                                        bool before = neighbors[best.labels[row]] & (1u << best.labels[other]);
                                        bool after = neighbors[trial.labels[row]] & (1u << trial.labels[other]);
                                        if (before == after) continue;
                                        int edge = indices[row][other];
                                        toggled |= Bits(1) << edge;
                                        delta += after ? edge_cost[edge] : -edge_cost[edge];
                                    }
                                }
                                if (delta < change) {
                                    change = delta;
                                    next = trial;
                                    next.edges ^= toggled;
                                }
                                std::swap(trial.labels[direction ? i : j], trial.labels[k]);
                            }
                        }
                    }
                }
            }
            if (change >= -1e-8) break;
            best = next;
            value = score(best);
        }
        ensemble[slot] = best;
        add(best, 1);
        return value < start - 1e-8;
    }

    // Correct the sum of two individual move scores for their shared features.
    double interaction(const Particle& a, const Particle& b,
                       const Particle& c, const Particle& d) const {
        Bits added_a = b.edges & ~a.edges, removed_a = a.edges & ~b.edges;
        Bits added_b = d.edges & ~c.edges, removed_b = c.edges & ~d.edges;
        double value = 2 * edge_weight * (count_bits(added_a & added_b) + count_bits(removed_a & removed_b)
                                        - count_bits(added_a & removed_b) - count_bits(removed_a & added_b));
        for (int i = 0; i < n; ++i) {
            int a0 = a.pose * n + a.labels[i], a1 = b.pose * n + b.labels[i];
            int b0 = c.pose * n + c.labels[i], b1 = d.pose * n + d.labels[i];
            if (a0 == a1 || b0 == b1) continue;
            if (use_direct_interaction) {
                for (int k = 0; k < dimensions; ++k) {
                    double da = features[a1 * dimensions + k] - features[a0 * dimensions + k];
                    double db = features[b1 * dimensions + k] - features[b0 * dimensions + k];
                    value += 2 * da * db;
                }
            } else {
                value += 2 * (inner[a1][b1] - inner[a1][b0] - inner[a0][b1] + inner[a0][b0]);
            }
            int k0 = kinds[a.labels[i]], k1 = kinds[b.labels[i]];
            int l0 = kinds[c.labels[i]], l1 = kinds[d.labels[i]];
            if (k0 == k1 || l0 == l1) continue;
            const double* loss = type_cost + i * 13 * 9;
            if (k0 == l0) {
                const double* f = loss + 9 * k0 + counts[i][k0];
                value += f[-2] - 2 * f[-1] + f[0];
            }
            if (k1 == l1) {
                const double* f = loss + 9 * k1 + counts[i][k1];
                value += f[2] - 2 * f[1] + f[0];
            }
            if (k0 == l1) {
                const double* f = loss + 9 * k0 + counts[i][k0];
                value += 2 * f[0] - f[1] - f[-1];
            }
            if (k1 == l0) {
                const double* f = loss + 9 * k1 + counts[i][k1];
                value += 2 * f[0] - f[1] - f[-1];
            }
        }
        return value;
    }

    bool paired_step() {
        std::array<std::vector<Move>, Particles> moves, swaps;
        for (int s = 0; s < Particles; ++s) {
            const Particle& original = ensemble[s];
            add(original, -1);
            prepare();
            double start = score(original);
            auto& options = moves[s];
            for (int pose = 0; pose < h; ++pose) {
                if (pose == original.pose || pose_mass[pose] < 1e-12) continue;
                Particle trial = original;
                trial.pose = pose;
                options.push_back({trial, score(trial) - start});
            }
            const int pose_moves = options.size();
            for (int i = 0; i < n; ++i) {
                for (int j = i + 1; j < n; ++j) {
                    Particle trial = original;
                    Bits toggled;
                    double delta = swap_delta(original, i, j, toggled);
                    std::swap(trial.labels[i], trial.labels[j]);
                    trial.edges ^= toggled;
                    options.push_back({trial, delta});
                    swaps[s].push_back({trial, delta});
                }
            }
            auto by_score = [](const Move& a, const Move& b) { return a.delta < b.delta; };
            int keep = std::min<int>(pose_moves + 12, options.size());
            std::partial_sort(options.begin() + pose_moves, options.begin() + keep,
                              options.end(), by_score);
            options.resize(keep);
            for (const auto& candidate : pool) {
                bool duplicate = (candidate.pose == original.pose && candidate.labels == original.labels)
                    || std::any_of(options.begin(), options.begin() + keep, [&](const Move& m) {
                        return candidate.pose == m.particle.pose && candidate.labels == m.particle.labels;
                    });
                if (!duplicate) options.push_back({candidate, score(candidate) - start});
            }
            int total = std::min<int>(keep + 12, options.size());
            std::partial_sort(options.begin() + keep, options.begin() + total, options.end(), by_score);
            options.resize(total);
            add(original, 1);
        }
        double best = -1e-7;
        int first = -1, second = 0;
        Particle left, right;
        for (int s = 0; s < Particles; ++s) {
            for (int t = s + 1; t < Particles; ++t) {
                auto try_pair = [&](const Move& a, const Move& b) {
                    double delta = a.delta + b.delta + interaction(ensemble[s], a.particle,
                                                                  ensemble[t], b.particle);
                    if (delta < best) {
                        best = delta;
                        first = s;
                        second = t;
                        left = a.particle;
                        right = b.particle;
                    }
                };
                for (const Move& a : moves[s])
                    for (const Move& b : moves[t])
                        try_pair(a, b);
                for (size_t k = 0; k < swaps[s].size(); ++k)
                    try_pair(swaps[s][k], swaps[t][k]);
            }
        }
        if (first < 0) return false;
        ensemble[first] = left;
        ensemble[second] = right;
        rebuild();
        return true;
    }

    void sweep(bool use_pool, bool cycles, int offset, int limit) {
        for (int pass = 0; pass < limit; ++pass) {
            bool changed = false;
            for (int s = 0; s < Particles; ++s)
                changed |= improve((s + offset + pass) % Particles, use_pool, cycles);
            if (!changed) break;
        }
    }

    void enumerate_pairs(int slot, int first, std::array<Particle, Particles>& best,
                         double& best_cost) {
        if (slot == Particles) {
            double cost = objective();
            if (cost < best_cost) {
                best = ensemble;
                best_cost = cost;
            }
            return;
        }
        for (int index = first; index < int(pool.size()); ++index) {
            const Particle& particle = pool[index];
            ensemble[slot] = particle;
            add(particle, 1);
            enumerate_pairs(slot + 1, index, best, best_cost);
            add(particle, -1);
        }
    }

    void write(const std::array<Particle, Particles>& best, int* output) const {
        for (int s = 0; s < Particles; ++s) {
            output[s * (n + 1)] = best[s].pose;
            std::copy_n(best[s].labels.begin(), n, output + s * (n + 1) + 1);
        }
    }

    void run(int proposal_count, const int* proposals, int* output) {
        std::array<Particle, Particles> best;
        double best_cost = std::numeric_limits<double>::infinity();
        if (n == 2) {
            for (int pose = 0; pose < h; ++pose) {
                for (int a = 0; a < n; ++a) {
                    Particle particle;
                    particle.pose = pose;
                    particle.labels[0] = a;
                    particle.labels[1] = 1 - a;
                    particle.edges = graph(particle);
                    pool.push_back(particle);
                }
            }
            for (int i = 0; i < n; ++i)
                for (int d = 0; d < dimensions; ++d)
                    residual[i][d] = -target[i * dimensions + d];
            enumerate_pairs(0, 0, best, best_cost);
            write(best, output);
            return;
        }
        std::vector<Particle> starts;
        for (int s = 0; s < proposal_count; ++s) {
            Particle particle;
            particle.pose = proposals[s * (n + 1)];
            std::copy_n(proposals + s * (n + 1) + 1, n, particle.labels.begin());
            particle.edges = graph(particle);
            starts.push_back(particle);
            if (std::none_of(pool.begin(), pool.end(), [&](const Particle& other) {
                return other.pose == particle.pose && other.labels == particle.labels;
            })) pool.push_back(particle);
        }

        int restarts = pool.size() < 12 ? 6 : 20;
        for (int trial = 0; trial < restarts; ++trial) {
            if (trial >= 2 && trial % 3 != 0) ensemble = best;
            int replace = (trial < 2 || trial % 3 == 0) ? Particles : 2 + trial % 4;
            int offset = int(random.next() * Particles);
            for (int s = 0; s < replace; ++s) {
                Particle& particle = ensemble[(s + offset) % Particles];
                if (trial >= 4 && trial % 3 == 1) {
                    int i = int(random.next() * n);
                    int j = (i + 1 + int(random.next() * (n - 1))) % n;
                    std::swap(particle.labels[i], particle.labels[j]);
                    particle.edges = graph(particle);
                } else {
                    double u = trial == 0 ? (s + 0.5) / Particles : random.next();
                    int index = h + int(u * (proposal_count - h));
                    particle = starts[index];
                }
            }
            rebuild();
            sweep(true, false, offset, 7);
            if (objective() <= best_cost * 1.4 + 0.5) {
                sweep(false, n >= 4, offset, 3);
                for (int step = 0; step < 4 && paired_step(); ++step)
                    sweep(true, n >= 4, offset + step, 3);
            }
            double cost = objective();
            if (cost < best_cost) {
                best_cost = cost;
                best = ensemble;
                for (const auto& particle : best) {
                    if (std::none_of(pool.begin(), pool.end(), [&](const Particle& other) {
                        return other.pose == particle.pose && other.labels == particle.labels;
                    })) pool.push_back(particle);
                }
            }
            if (best_cost < 1e-7) break;
        }
        write(best, output);
    }
};
}  // namespace

extern "C" void select_particles(int n, int h, int dimensions, int proposal_count,
                                 double edge_weight, const double* features, const double* target,
                                 const double* type_cost, const double* edge_target, const int* kinds,
                                 const int* neighbors, const int* proposals, int* output,
                                 const double* pose_mass) {
    EnsembleSearch search(n, h, dimensions, edge_weight, features, target, type_cost,
                          edge_target, kinds, neighbors, pose_mass);
    search.run(proposal_count, proposals, output);
}
