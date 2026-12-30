#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

namespace {

using State = std::array<double, 3>;
constexpr int tile_size = 32;
constexpr int lane_count = 12;
constexpr int record_size = 19;
constexpr double excursion_limit = 1.30 - 1e-12;

struct Quadratic {
    // s^T matrix s + 2 linear^T s, up to an additive constant.
    double matrix[3][3]{};
    double constant = 0;
    State linear{};

    double value(const State& s) const {
        return constant + s[0] * (matrix[0][0]*s[0] + 2*(matrix[0][1]*s[1] + matrix[0][2]*s[2] + linear[0]))
             + s[1] * (matrix[1][1]*s[1] + 2*(matrix[1][2]*s[2] + linear[1]))
             + s[2] * (matrix[2][2]*s[2] + 2*linear[2]);
    }
};

struct Sample {
    double x;
    State a, b, c;
    State weights;
    double readout_weight;
    int lower;
    int allowed;

    bool permits(int choice) const {
        return allowed & (1 << choice);
    }
};

Quadratic add_stage(Quadratic cost, const Sample& sample) {
    for (int i = 0; i < 3; ++i) {
        cost.matrix[i][i] += sample.weights[i];
        for (int j = 0; j < 3; ++j)
            cost.matrix[i][j] += sample.readout_weight * sample.c[i] * sample.c[j];
    }
    return cost;
}

// Minimize over a continuous scalar input. This cost-to-go lets the beam
// anticipate high-weight states without assuming any future rounding choices.
Quadratic relax(const Quadratic& cost, const Sample& sample) {
    State direction{};
    double curvature = 0;
    double slope = 0;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j)
            direction[i] += cost.matrix[i][j] * sample.b[j];
        curvature += direction[i] * sample.b[i];
        slope += cost.linear[i] * sample.b[i];
    }
    Quadratic previous;
    for (int i = 0; i < 3; ++i) {
        previous.linear[i] = sample.a[i] * cost.linear[i];
        if (curvature > 1e-15)
            previous.linear[i] -= sample.a[i] * direction[i] * slope / curvature;
        for (int j = 0; j < 3; ++j) {
            double entry = cost.matrix[i][j];
            if (curvature > 1e-15)
                entry -= direction[i] * direction[j] / curvature;
            previous.matrix[i][j] = entry * sample.a[i] * sample.a[j];
        }
    }
    return previous;
}

double delta(const Sample& sample, int choice) {
    return sample.lower + 0.5 * choice - sample.x;
}

State advance(const State& state, const Sample& sample, double input) {
    State next;
    for (int j = 0; j < 3; ++j)
        next[j] = sample.a[j] * state[j] + sample.b[j] * input;
    return next;
}

double stage_cost(const State& state, const Sample& sample) {
    double cost = 0;
    for (int j = 0; j < 3; ++j)
        cost += sample.weights[j] * state[j] * state[j];
    if (sample.readout_weight) {
        double r = sample.c[0]*state[0] + sample.c[1]*state[1] + sample.c[2]*state[2];
        cost += sample.readout_weight * r * r;
    }
    return cost;
}

struct Bounds {
    State lower{-excursion_limit, -excursion_limit, -excursion_limit};
    State upper{excursion_limit, excursion_limit, excursion_limit};
    bool contains(const State& state) const {
        for (int j = 0; j < 3; ++j)
            if (state[j] < lower[j] || state[j] > upper[j])
                return false;
        return true;
    }
};

struct Suffix {
    Quadratic cost;
    Bounds bounds;
};

Quadratic substitute(const Quadratic& cost, const Sample& sample, int choice) {
    const auto offset = advance({}, sample, delta(sample, choice));
    Quadratic previous;
    previous.constant = cost.value(offset);
    for (int i = 0; i < 3; ++i) {
        double slope = cost.linear[i];
        for (int j = 0; j < 3; ++j) {
            slope += cost.matrix[i][j] * offset[j];
            previous.matrix[i][j] = sample.a[i] * cost.matrix[i][j] * sample.a[j];
        }
        previous.linear[i] = sample.a[i] * slope;
    }
    return previous;
}

// Propagate the exact cost and feasible starting states of fixed choices.
Suffix prepend(const Suffix& suffix, const Sample& sample, int choice) {
    const auto offset = advance({}, sample, delta(sample, choice));
    Suffix previous;
    previous.cost = substitute(add_stage(suffix.cost, sample), sample, choice);
    previous.cost.constant = 0;
    for (int i = 0; i < 3; ++i) {
        if (sample.a[i] > 0) {
            previous.bounds.lower[i] = std::max(-excursion_limit, (suffix.bounds.lower[i] - offset[i]) / sample.a[i]);
            previous.bounds.upper[i] = std::min(excursion_limit, (suffix.bounds.upper[i] - offset[i]) / sample.a[i]);
        } else if (sample.a[i] < 0) {
            previous.bounds.lower[i] = std::max(-excursion_limit, (suffix.bounds.upper[i] - offset[i]) / sample.a[i]);
            previous.bounds.upper[i] = std::min(excursion_limit, (suffix.bounds.lower[i] - offset[i]) / sample.a[i]);
        }
    }
    return previous;
}

struct Node {
    State state;
    double cost, rank;
    int used, parent;
    uint8_t choice;
};

struct Trace {
    uint16_t parent;
    uint8_t choice;
};

// Keep distinct recurrent states and refinement budgets in the beam.
// Nearby states compete on cost before the global beam size is applied.
class Search {
    int width;
    static constexpr unsigned table_size = 8192;
    std::array<unsigned, table_size> stamps{};
    std::array<uint32_t, table_size> keys{};
    std::array<int, table_size> indices{};
    unsigned generation = 0;
    std::vector<Node> beam;
    std::array<std::vector<Node>, 5> next;
    std::vector<Trace> trace;

    static uint32_t cell(const State& s, int used) {
        return (uint32_t(32 + int(std::floor(s[0] * 21))) << 20)
             | (uint32_t(32 + int(std::floor(s[1] * 21))) << 14)
             | (uint32_t(32 + int(std::floor(s[2] * 21))) << 8)
             | unsigned(used);
    }

    void keep(const Node& node, uint32_t key) {
        uint32_t hash = (key ^ (key >> 12)) * 0x9e3779b1u;
        unsigned index = hash >> 19;
        auto& group = next[node.used];
        while (stamps[index] == generation) {
            if (keys[index] == key) {
                auto& incumbent = group[indices[index]];
                if (node.rank < incumbent.rank)
                    incumbent = node;
                return;
            }
            index = (index + 1) & (table_size - 1);
        }
        stamps[index] = generation;
        keys[index] = key;
        indices[index] = group.size();
        group.push_back(node);
    }

public:
    explicit Search(int width) : width(width) {}

    bool run(const std::vector<Sample>& samples, const std::vector<Quadratic>& future,
             int start, int end, State initial, std::vector<uint8_t>& result,
             int initial_used = 0, int final_limit = 4, Bounds final_bounds = {}) {
        beam.assign(1, Node{initial, 0, 0, initial_used, 0, 0});
        trace.resize(size_t(end - start) * width);
        for (int t = start; t < end; ++t) {
            const auto& sample = samples[t];
            const int remaining = 31 - t % tile_size;
            const auto& lookahead = future[t + 1 - start];
            std::array<Quadratic, 3> discrete;
            const bool peek = t + 1 < end && samples[t + 1].readout_weight > 0;
            if (peek) {
                const auto& following = samples[t + 1];
                auto cost = add_stage(future[t + 2 - start], following);
                for (int choice = 0; choice < 3; ++choice)
                    if (following.permits(choice))
                        discrete[choice] = substitute(cost, following, choice);
            }
            for (auto& group : next)
                group.clear();
            ++generation;
            for (int parent = 0; parent < int(beam.size()); ++parent) {
                const auto& old = beam[parent];
                for (int choice = 0; choice < 3; ++choice) {
                    if (!sample.permits(choice))
                        continue;
                    const int used = old.used + (choice == 1);
                    const bool final_step = t + 1 == end;
                    if (used > (final_step ? final_limit : 4))
                        continue;
                    const State s = advance(old.state, sample, delta(sample, choice));
                    if (!(final_step ? final_bounds : Bounds{}).contains(s))
                        continue;
                    double cost = old.cost + stage_cost(s, sample);
                    const int carry = remaining && !final_step ? used : 0;
                    double rank = cost + lookahead.value(s);
                    if (peek) {
                        const auto& following = samples[t + 1];
                        double bound = following.permits(0) ? discrete[0].value(s) : INFINITY;
                        if (following.permits(2))
                            bound = std::min(bound, discrete[2].value(s));
                        if (following.permits(1) && carry < (t + 2 == end ? final_limit : 4))
                            bound = std::min(bound, discrete[1].value(s));
                        rank = cost + bound;
                    }
                    keep(Node{s, cost, rank, carry, parent, uint8_t(choice)}, cell(s, carry));
                }
            }
            const auto less = [](const Node& left, const Node& right) { return left.rank < right.rank; };
            const int groups = std::count_if(next.begin(), next.end(),
                [](const auto& group) { return !group.empty(); });
            if (!groups)
                return false;
            const size_t quota = width / groups;
            beam.clear();
            for (auto& group : next) {
                if (group.size() > quota) {
                    std::nth_element(group.begin(), group.begin() + quota, group.end(), less);
                    group.resize(quota);
                }
                beam.insert(beam.end(), group.begin(), group.end());
            }
            for (size_t i = 0; i < beam.size(); ++i)
                trace[size_t(t - start) * width + i] = {uint16_t(beam[i].parent), beam[i].choice};
        }
        int best = std::min_element(beam.begin(), beam.end(), [](const Node& left, const Node& right) {
            return left.rank < right.rank;
        }) - beam.begin();
        for (int t = end - 1; t >= start; --t) {
            const auto& step = trace[size_t(t - start) * width + best];
            result[t] = step.choice;
            best = step.parent;
        }
        return true;
    }
};

void improve(const std::vector<Sample>& samples, std::vector<uint8_t>& result,
             Search& search, int first_end) {
    const int n = samples.size();
    std::vector<Suffix> suffix(n + 1);
    for (int t = n - 1; t >= 0; --t)
        suffix[t] = prepend(suffix[t + 1], samples[t], result[t]);

    State state{};
    std::vector<Quadratic> future;
    std::vector<uint8_t> candidate(n);
    for (int start = 0, end = std::min(n, first_end); start < n;
         start = end, end = std::min(n, end + 64)) {
        future.resize(end - start + 1);
        future.back() = suffix[end].cost;
        for (int t = end - 1; t >= start; --t)
            future[t - start] = relax(add_stage(future[t + 1 - start], samples[t]), samples[t]);

        int used = std::count(result.begin() + start / tile_size * tile_size,
                              result.begin() + start, uint8_t(1));
        int limit = 4 - std::count(result.begin() + end,
            result.begin() + std::min(n, (end + 31) / tile_size * tile_size), uint8_t(1));
        struct Measurement { double cost; State state; };
        auto measure = [&](const std::vector<uint8_t>& path) -> Measurement {
            State last = state;
            double cost = 0;
            for (int t = start; t < end; ++t) {
                last = advance(last, samples[t], delta(samples[t], path[t]));
                cost += stage_cost(last, samples[t]);
            }
            return {cost + suffix[end].cost.value(last), last};
        };

        auto best = measure(result);
        if (search.run(samples, future, start, end, state, candidate, used, limit,
                       suffix[end].bounds)) {
            auto alternative = measure(candidate);
            if (alternative.cost < best.cost || !suffix[end].bounds.contains(best.state)) {
                std::copy(candidate.begin() + start, candidate.begin() + end, result.begin() + start);
                best = alternative;
            }
        }
        state = best.state;
    }
}

using Scores = std::array<double, 5>;

struct Lane {
    std::vector<Sample> samples;
    std::vector<uint8_t> path;
    std::vector<std::vector<uint8_t>> alternatives;
    std::vector<Scores> errors;

    bool initialize(const double* signal, int n, int lane) {
        samples.resize(n);
        path.resize(n);
        for (int t = 0; t < n; ++t) {
            const double* p = signal + (t * lane_count + lane) * 10;
            auto& sample = samples[t];
            sample.x = p[0];
            sample.lower = int(std::floor(p[0]));
            const bool fractional = p[0] != sample.lower;
            const bool lower_fits = sample.lower >= -8 && sample.lower <= 7;
            const bool upper_fits = sample.lower >= -9 && sample.lower < 7;
            sample.allowed = (lower_fits ? (fractional ? 3 : 1) : 0)
                           | (fractional && upper_fits ? 4 : 0);
            if (!sample.allowed)
                return false;
            std::copy_n(p + 1, 3, sample.a.begin());
            std::copy_n(p + 4, 3, sample.b.begin());
            std::copy_n(p + 7, 3, sample.c.begin());
        }
        return true;
    }

    bool optimize(const uint8_t* flags, const Scores& weights, int round) {
        int n = samples.size();
        for (int t = 0; t < n; ++t) {
            const double handoff = flags[t] & 2 ? weights[4] : 0;
            for (int j = 0; j < 3; ++j)
                samples[t].weights[j] = weights[j] + handoff;
            samples[t].readout_weight = flags[t] & 1 ? weights[3] : 0;
        }

        Search search(round == 0 ? 288 : 544);
        if (round == 0) {
            std::vector<Quadratic> future(n + 1);
            for (int t = n - 1; t >= 0; --t)
                future[t] = relax(add_stage(future[t + 1], samples[t]), samples[t]);
            if (!search.run(samples, future, 0, n, {}, path)) {
                Search retry(1024);
                if (!retry.run(samples, future, 0, n, {}, path))
                    return false;
            }
        }
        if (n > tile_size) {
            improve(samples, path, search, round % 2 == 0 ? 64 : 32);
            improve(samples, path, search, round % 2 == 0 ? 48 : 16);
        }
        return true;
    }

    Scores measure(const uint8_t* flags) const {
        Scores totals{};
        State state{};
        for (size_t t = 0; t < samples.size(); ++t) {
            const auto& sample = samples[t];
            state = advance(state, sample, delta(sample, path[t]));
            for (int j = 0; j < 3; ++j) {
                double squared = state[j] * state[j];
                totals[j] += squared;
                if (flags[t] & 2)
                    totals[4] += squared;
            }
            if (flags[t] & 1) {
                double readout = sample.c[0]*state[0] + sample.c[1]*state[1] + sample.c[2]*state[2];
                totals[3] += readout * readout;
            }
        }
        return totals;
    }

    void serialize(int lane, int selected, uint8_t* output) const {
        const auto& best_path = alternatives[selected];
        const int n = samples.size();
        for (int start = 0; start < n; start += tile_size) {
            uint8_t* record = output + (start / tile_size * lane_count + lane) * record_size;
            uint32_t refinements = 0;
            unsigned count = 0;
            for (int offset = 0; offset < std::min(tile_size, n - start); ++offset) {
                int t = start + offset;
                int nibble = samples[t].lower + (best_path[t] == 2);
                record[offset / 2] |= (nibble & 15) << (4 * (offset % 2));
                if (best_path[t] == 1) {
                    refinements |= uint32_t(offset) << (3 + 5 * count);
                    ++count;
                }
            }
            refinements |= count;
            for (int byte = 0; byte < 3; ++byte)
                record[16 + byte] = (refinements >> (8 * byte)) & 255;
        }
    }
};

template <typename Task>
bool parallel_lanes(Task task) {
    bool success[2] = {true, true};
    auto run = [&](int parity) {
        for (int lane = parity; lane < lane_count; lane += 2)
            success[parity] &= task(lane);
    };
    std::thread worker(run, 1);
    run(0);
    worker.join();
    return success[0] && success[1];
}

}  // namespace

extern "C" int encode_archive(const double* signal, const uint8_t* flags, int n, uint8_t* output) {
    std::array<Lane, lane_count> lanes;
    for (int lane = 0; lane < lane_count; ++lane)
        if (!lanes[lane].initialize(signal, n, lane))
            return 0;

    int moved = 0;
    int rows = 0;
    for (int t = 0; t < n; ++t) {
        moved += (flags[t] & 1) != 0;
        rows += (flags[t] & 2) != 0;
    }
    const Scores denominators{12.0*n, 12.0*n, 12.0*n, 12.0*std::max(1, moved), 36.0*rows};
    const Scores targets{0.0351, 0.0353, 0.0373, 0.01195, 0.00735};
    Scores weights{1, 1, 1.08, 35, 65};
    const Scores family_limits{0.0366, 0.0369, 0.0390, 0.01535, 0.00820};
    auto merit = [&](const Scores& scores) {
        double value = 0;
        for (size_t j = 0; j < scores.size(); ++j) {
            value += std::max(0.0, scores[j] / targets[j] - 1);
            value += 3 * std::max(0.0, scores[j] / family_limits[j] - 1);
            value += 0.002 * scores[j] / targets[j];
        }
        return value;
    };
    std::array<int, lane_count> selected{};
    Scores scores{};

    // Tune the weights against family-wide replay errors. Lanes are independent,
    // so each lane can keep an earlier solution if it improves the family scores.
    const int rounds = n >= 7000 ? 4 : 1;
    for (int round = 0; round < rounds; ++round) {
        if (!parallel_lanes([&](int lane) { return lanes[lane].optimize(flags, weights, round); }))
            return 0;

        for (auto& lane : lanes) {
            auto totals = lane.measure(flags);
            for (size_t j = 0; j < totals.size(); ++j)
                totals[j] /= denominators[j];
            lane.errors.push_back(totals);
            lane.alternatives.push_back(lane.path);
        }

        if (round == 0) {
            for (const auto& lane : lanes)
                for (size_t j = 0; j < scores.size(); ++j)
                    scores[j] += lane.errors[0][j];
        } else {
            for (int sweep = 0; sweep < 3; ++sweep) {
                bool changed = false;
                for (int l = 0; l < lane_count; ++l) {
                    const auto& errors = lanes[l].errors;
                    for (int option = 0; option <= round; ++option) {
                        if (option == selected[l])
                            continue;
                        auto candidate = scores;
                        for (size_t j = 0; j < scores.size(); ++j)
                            candidate[j] += errors[option][j] - errors[selected[l]][j];
                        if (merit(candidate) + 1e-12 < merit(scores)) {
                            selected[l] = option;
                            scores = candidate;
                            changed = true;
                        }
                    }
                }
                if (!changed)
                    break;
            }
        }

        bool within_targets = true;
        for (size_t j = 0; j < scores.size(); ++j) {
            double ratio = scores[j] / targets[j];
            if (ratio > 1) {
                weights[j] *= std::min(2.8, 1.3 + 6 * (ratio - 1));
                within_targets = false;
            }
        }
        if (within_targets)
            break;
    }

    for (int lane = 0; lane < lane_count; ++lane)
        lanes[lane].serialize(lane, selected[lane], output);
    return 1;
}
