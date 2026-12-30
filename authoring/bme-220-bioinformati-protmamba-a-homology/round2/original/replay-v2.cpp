#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
constexpr int lanes = 12;
constexpr int pairs = 6;
constexpr int max_steps = 12;
constexpr int dimensions = 13; // Two lanes of U and V, followed by Z.
constexpr int max_variables = 4 * max_steps;
constexpr double shared_gain = 0.7071067811865475244;

struct Sample {
    double x, a[3], b[3], c[3];
};
using Frame = std::array<Sample, lanes>;
using State = std::array<double, dimensions>;
using Choices = std::array<uint8_t, 2 * max_steps>;

struct Candidate {
    Choices choices;
    double cost, projection;
};

struct Replay {
    State state{};
    std::array<int, 2> refinements{};
};

struct Targets {
    bool checkpoint, moved;
    double handoff;
};

void advance(State& state, const Frame& frame, int pair,
             const double* preview, const double* full) {
    double readout = 0;
    for (int lane = 0; lane < 2; ++lane) {
        const auto& sample = frame[2 * pair + lane];
        for (int j = 0; j < 3; ++j) {
            int u = 6 * lane + j;
            int v = u + 3;
            state[u] = sample.a[j] * state[u] + sample.b[j] * preview[lane];
            state[v] = sample.a[j] * state[v] + sample.b[j] * full[lane];
            readout += sample.c[j] * state[v];
        }
    }
    state[12] = 0.985 * state[12] + shared_gain * readout;
}

struct Features {
    static constexpr int size = 21;
    std::array<double, size> values{};
};

Features features(const State& state, const Frame& frame, int pair,
                  double state_weight, double shared_weight, double switch_weight,
                  double moved_weight) {
    Features result;
    for (int lane = 0; lane < 2; ++lane) {
        double y = 0.65 * state[12];
        for (int j = 0; j < 3; ++j) {
            int u = 6 * lane + j;
            int v = u + 3;
            result.values[u] = state_weight * state[u];
            result.values[v] = state_weight * state[v];
            result.values[13 + 3 * lane + j] = switch_weight * (state[u] - state[v]);
            y += frame[2 * pair + lane].c[j] * state[v];
        }
        result.values[19 + lane] = moved_weight * y;
    }
    result.values[12] = shared_weight * state[12];
    return result;
}

double dot(const Features& a, const Features& b) {
    double result = 0;
    for (int i = 0; i < Features::size; ++i) result += a.values[i] * b.values[i];
    return result;
}

struct Block {
    const Frame* frames;
    const std::vector<Targets>& targets;
    const Replay& initial;
    int start, end, pair, clock;
    int sites, variables;
    int lower[2 * max_steps]{}, upper[2 * max_steps]{};
    bool half[2 * max_steps]{};
    double projection[max_variables]{}, origin = 0;
    double quadratic[max_variables][max_variables]{};
    double linear[max_variables]{};
    std::array<State, max_steps> baseline{};
    State response[max_steps][max_variables]{};

    Block(const Frame* frames, const std::vector<Targets>& targets, const Replay& initial,
          int start, int end, int pair, int clock)
        : frames(frames), targets(targets), initial(initial), start(start), end(end),
          pair(pair), clock(clock), sites(2 * (end - start + 1)), variables(2 * sites) {
        State state = initial.state;
        for (int t = start; t <= end; ++t) {
            int step = t - start;
            double error[2];
            for (int lane = 0; lane < 2; ++lane) {
                int s = 2 * step + lane;
                double x = frames[t][2 * pair + lane].x;
                lower[s] = static_cast<int>(std::floor(x));
                upper[s] = static_cast<int>(std::ceil(x));
                half[s] = x != lower[s];
                error[lane] = lower[s] - x;
            }
            advance(state, frames[t], pair, error, error);
            baseline[step] = state;
            for (int v = 0; v < 4 * (step + 1); ++v) {
                double dp[2]{}, dq[2]{};
                if (v / 4 == step) {
                    int lane = (v / 2) % 2;
                    dp[lane] = v % 2 == 0 ? 1.0 : 0.0;
                    dq[lane] = v % 2 == 0 ? 1.0 : 0.5;
                } else {
                    response[step][v] = response[step - 1][v];
                }
                advance(response[step][v], frames[t], pair, dp, dq);
            }

            const auto& target = targets[t];
            double terminal = t == end ? 3.0 : 0.0;
            double w_state = std::sqrt(0.25 + 12.0 * target.handoff + terminal);
            double w_shared = std::sqrt(8.0 + 12.0 * target.handoff + 2 * terminal);
            double w_switch = std::sqrt(8.0 + 70.0 * target.checkpoint + 4.0 * terminal);
            double w_moved = target.moved ? std::sqrt(22.0) : 0;
            auto base = features(state, frames[t], pair, w_state, w_shared, w_switch, w_moved);
            Features effects[max_variables];
            for (int v = 0; v < 4 * (step + 1); ++v) {
                effects[v] = features(response[step][v], frames[t], pair,
                                      w_state, w_shared, w_switch, w_moved);
                linear[v] += 2 * dot(base, effects[v]);
                for (int w = 0; w <= v; ++w) {
                    double entry = dot(effects[v], effects[w]);
                    quadratic[v][w] += entry;
                    if (v != w) quadratic[w][v] += entry;
                }
            }
        }
        if (clock >= 0) {
            auto project = [&](const State& state) {
                double value = 0;
                for (int lane = 0; lane < 2; ++lane)
                    for (int j = 0; j < 3; ++j)
                        value += frames[end + 16][2 * pair + lane].c[j] *
                                 state[6 * lane + 3 * clock + j];
                return value;
            };
            origin = project(state);
            for (int v = 0; v < variables; ++v)
                projection[v] = project(response[end - start][v]);
        }
        for (int s = 0; s < sites; ++s) {
            int t = start + s / 2;
            // Early refinements spend budget that may be useful later in the tile.
            linear[2 * s + 1] += 0.035 * (31 - (t & 31)) / 31.0;
        }
    }

    static int variable(int site, int choice) { return 2 * site + choice - 1; }

    bool legal(int site, int choice, const Choices& choices) const {
        if (!choice) return true;
        if (!half[site]) return false;
        if (choice == 1) return true;
        int lane = site % 2;
        int tile = (start + site / 2) / 32;
        int count = tile == start / 32 ? initial.refinements[lane] : 0;
        for (int s = lane; s < sites; s += 2)
            if (s != site && (start + s / 2) / 32 == tile && choices[s] == 2)
                ++count;
        return count < 4;
    }

    Candidate evaluate(const Choices& choices, double cost) const {
        double value = origin;
        for (int s = 0; s < sites; ++s)
            if (choices[s]) value += projection[variable(s, choices[s])];

        double excess = 0;
        for (int step = 0; step <= end - start; ++step) {
            auto state = baseline[step];
            for (int s = 0; s < 2 * (step + 1); ++s) {
                if (!choices[s]) continue;
                const auto& effect = response[step][variable(s, choices[s])];
                for (int j = 0; j < dimensions; ++j) state[j] += effect[j];
            }
            for (double component : state) {
                double violation = std::abs(component) - 1.559999999;
                if (violation > 0) excess += violation * violation + 0.001;
            }
        }
        return {choices, cost + 1000000 * excess, value};
    }

    struct Search {
        const Block& block;
        Choices choices{};
        double field[max_variables]{};
        double cost = 0;

        explicit Search(const Block& block) : block(block) {
            std::copy_n(block.linear, block.variables, field);
        }

        double delta(int site, int next) const {
            int old = block.variable(site, choices[site]);
            int replacement = block.variable(site, next);
            double change = 0;
            if (choices[site]) change += -field[old] + block.quadratic[old][old];
            if (next) change += field[replacement] + block.quadratic[replacement][replacement];
            if (choices[site] && next) change -= 2 * block.quadratic[old][replacement];
            return change;
        }

        void set(int site, int next, double change) {
            int old = block.variable(site, choices[site]);
            int replacement = block.variable(site, next);
            if (choices[site])
                for (int v = 0; v < block.variables; ++v)
                    field[v] -= 2 * block.quadratic[old][v];
            if (next)
                for (int v = 0; v < block.variables; ++v)
                    field[v] += 2 * block.quadratic[replacement][v];
            choices[site] = next;
            cost += change;
        }

        void optimize(double bias, uint32_t& random, int passes) {
            for (int pass = 0; pass < passes; ++pass) {
                std::array<int, 2 * max_steps> order;
                for (int s = 0; s < block.sites; ++s) order[s] = s;
                for (int s = block.sites - 1; s > 0; --s) {
                    random = 1664525u * random + 1013904223u;
                    std::swap(order[s], order[(random >> 8) % (s + 1)]);
                }
                bool changed = false;
                for (int i = 0; i < block.sites; ++i) {
                    int s = order[i];
                    int old = choices[s];
                    double before = old ? block.projection[block.variable(s, old)] : 0;
                    double best = 0;
                    int selected = old;
                    for (int choice = 0; choice <= 2; ++choice) {
                        if (choice == old || !block.legal(s, choice, choices)) continue;
                        double after = choice ? block.projection[block.variable(s, choice)] : 0;
                        double change = delta(s, choice) + bias * (after - before);
                        if (change < best - 1e-10) {
                            best = change;
                            selected = choice;
                        }
                    }
                    if (selected != old) {
                        set(s, selected, delta(s, selected));
                        changed = true;
                    }
                }
                if (!changed) break;
            }
        }
    };

    std::vector<Candidate> candidates(uint32_t& random, int limit) const {
        std::vector<Candidate> pool;
        Search base(*this);
        // An initial causal pass avoids starting descent with a long run of floors.
        for (int s = 0; s < sites; ++s) {
            double x = frames[start + s / 2][2 * pair + s % 2].x;
            int choice = x - lower[s] > 0.5;
            if (choice) base.set(s, choice, base.delta(s, choice));
        }
        base.optimize(0, random, 10);
        auto collect = [&](const Search& search, bool neighbors) {
            pool.push_back(evaluate(search.choices, search.cost));
            if (!neighbors) return;
            Choices trial = search.choices;
            for (int s = 0; s < sites; ++s) {
                for (int c = 0; c <= 2; ++c) {
                    if (c == search.choices[s] || !legal(s, c, search.choices)) continue;
                    trial[s] = c;
                    pool.push_back(evaluate(trial, search.cost + search.delta(s, c)));
                }
                trial[s] = search.choices[s];
            }
        };
        collect(base, clock >= 0);
        for (double bias : {0., 0., 0., -4., 4., -9., 9.}) {
            Search search = base;
            for (int i = 0; i < 4; ++i) {
                random = 1664525u * random + 1013904223u;
                int s = (random >> 8) % sites;
                int c = (random >> 24) % 3;
                if (legal(s, c, search.choices) && search.choices[s] != c)
                    search.set(s, c, search.delta(s, c));
            }
            search.optimize(bias, random, 7);
            collect(search, clock >= 0 && std::abs(bias) <= 4);
        }
        std::stable_sort(pool.begin(), pool.end(), [](const Candidate& a, const Candidate& b) {
            return a.cost < b.cost;
        });
        std::vector<Candidate> result;
        for (const auto& candidate : pool) {
            bool duplicate = false;
            for (const auto& kept : result)
                if (std::abs(candidate.projection - kept.projection) < 0.002) {
                    duplicate = true;
                    break;
                }
            if (duplicate) continue;
            result.push_back(candidate);
            if (static_cast<int>(result.size()) == limit) break;
        }
        return result;
    }

    void commit(const Choices& choices, Replay& replay, uint8_t* output) const {
        for (int t = start; t <= end; ++t) {
            int offset = t & 31;
            if (!offset) replay.refinements = {};
            double preview[2], full[2];
            for (int lane = 0; lane < 2; ++lane) {
                int s = 2 * (t - start) + lane;
                int nibble = choices[s] == 1 ? upper[s] : lower[s];
                uint8_t* record = output + (t / 32 * lanes + 2 * pair + lane) * 19;
                record[offset / 2] |= (nibble & 15) << (4 * (offset & 1));
                preview[lane] = nibble - frames[t][2 * pair + lane].x;
                full[lane] = preview[lane] + (choices[s] == 2 ? 0.5 : 0.0);
                if (choices[s] == 2) {
                    unsigned word = record[16] | (record[17] << 8) | (record[18] << 16);
                    int count = replay.refinements[lane]++;
                    word = (word & ~7u) | (count + 1) | (offset << (3 + 5 * count));
                    for (int b = 0; b < 3; ++b) record[16 + b] = word >> (8 * b);
                }
            }
            advance(replay.state, frames[t], pair, preview, full);
        }
    }
};

struct Triple {
    double projection, cost;
    std::array<int, 3> indices;
};

using Lists = std::array<std::vector<Candidate>, pairs>;

std::vector<Triple> triples(const Lists& lists, int first, int limit) {
    std::vector<Triple> result;
    std::array<int, 3> bounds;
    for (int j = 0; j < 3; ++j)
        bounds[j] = std::min(limit, static_cast<int>(lists[first + j].size()));
    result.reserve(bounds[0] * bounds[1] * bounds[2]);
    for (int a = 0; a < bounds[0]; ++a) {
        const auto& x = lists[first][a];
        for (int b = 0; b < bounds[1]; ++b) {
            const auto& y = lists[first + 1][b];
            for (int c = 0; c < bounds[2]; ++c) {
                const auto& z = lists[first + 2][c];
                result.push_back({x.projection + y.projection + z.projection,
                                  x.cost + y.cost + z.cost, {a, b, c}});
            }
        }
    }
    return result;
}

std::array<int, pairs> select(const Lists& lists) {
    std::array<int, pairs> selected{};
    double best = std::numeric_limits<double>::infinity();
    constexpr double tolerance = 1.05e-6;
    for (int limit : {24, 36}) {
        auto left = triples(lists, 0, limit);
        auto right = triples(lists, 3, limit);
        auto order = [](const Triple& a, const Triple& b) {
            return a.projection < b.projection;
        };
        std::sort(left.begin(), left.end(), order);
        std::sort(right.begin(), right.end(), order);
        size_t r = right.size() - 1;
        auto consider = [&](const Triple& a, const Triple& b) {
            double error = std::abs(a.projection + b.projection);
            double excess = error / tolerance;
            double score = a.cost + b.cost + 0.01 * excess * excess
                           + 6000 * std::max(0.0, excess - 1);
            if (score < best) {
                best = score;
                std::copy(a.indices.begin(), a.indices.end(), selected.begin());
                std::copy(b.indices.begin(), b.indices.end(), selected.begin() + 3);
            }
        };
        for (const auto& entry : left) {
            while (r && entry.projection + right[r].projection > -tolerance) {
                consider(entry, right[r]);
                if (entry.projection + right[r - 1].projection < -tolerance) break;
                --r;
            }
            consider(entry, right[r]);
            if (r) consider(entry, right[r - 1]);
        }
        double sum = 0;
        for (int p = 0; p < pairs; ++p) sum += lists[p][selected[p]].projection;
        if (std::abs(sum) <= tolerance) break;
    }
    return selected;
}
} // namespace

extern "C" void archive(const double* signal, const int64_t* ids, int n, uint8_t* output) {
    std::vector<Frame> frames(n);
    for (int t = 0; t < n; ++t)
        for (int lane = 0; lane < lanes; ++lane) {
            const double* source = signal + (t * lanes + lane) * 10;
            auto& sample = frames[t][lane];
            sample.x = source[0];
            std::copy_n(source + 1, 3, sample.a);
            std::copy_n(source + 4, 3, sample.b);
            std::copy_n(source + 7, 3, sample.c);
        }

    std::vector<Targets> targets(n);
    int row_start = 0;
    bool appended = false;
    for (int t = 0; t < n; ++t) {
        if (ids[t] == 0) {
            row_start = t;
            appended = false;
        }
        if (ids[t] == 2) appended = true;
        if (appended && ids[t] >= 4 && ids[t] <= 28) targets[t - 1].moved = true;
        bool row_end = t + 1 == n || ids[t + 1] == 0;
        targets[t].checkpoint = row_end || (t & 31) == 31;
        if (row_end) {
            targets[t].handoff = 4;
            for (int i = std::max(row_start, t - 3); i < t; ++i) targets[i].handoff = 1;
        }
    }
    std::array<Replay, pairs> replay;
    uint32_t random = 14763919;
    for (int start = 0; start < n;) {
        int end = std::min(n - 1, start + 7);
        int clock = -1;
        for (int t = start; t <= std::min(n - 1, start + 11); ++t) {
            if (t + 16 >= n) break;
            if ((t >= 11 && (t & 15) == 11) || (t >= 19 && (t & 15) == 3)) {
                end = t;
                clock = (t & 15) == 3;
                break;
            }
        }
        // At a tile boundary the previously consumed refinement slots expire.
        if (!(start & 31)) for (auto& lane_pair : replay) lane_pair.refinements = {};
        std::vector<Block> blocks;
        blocks.reserve(pairs);
        Lists lists;
        for (int p = 0; p < pairs; ++p) {
            blocks.emplace_back(frames.data(), targets, replay[p], start, end, p, clock);
            lists[p] = blocks.back().candidates(random, clock < 0 ? 1 : 42);
        }
        std::array<int, pairs> selected{};
        if (clock >= 0) selected = select(lists);
        for (int p = 0; p < pairs; ++p)
            blocks[p].commit(lists[p][selected[p]].choices, replay[p], output);
        start = end + 1;
    }
}
