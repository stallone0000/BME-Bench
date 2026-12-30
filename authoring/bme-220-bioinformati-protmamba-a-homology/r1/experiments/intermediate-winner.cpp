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
constexpr double excursion_limit = 1.30;

struct Quadratic {
    // s^T matrix s + 2 linear^T s, up to an additive constant.
    double matrix[3][3]{};
    State linear{};

    double value(const State& s) const {
        return s[0] * (matrix[0][0]*s[0] + 2*(matrix[0][1]*s[1] + matrix[0][2]*s[2] + linear[0]))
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
    int choices;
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

// Propagate the exact cost and feasible starting states of fixed choices.
Suffix prepend(const Suffix& suffix, const Sample& sample, int choice) {
    const auto cost = add_stage(suffix.cost, sample);
    const auto offset = advance({}, sample, delta(sample, choice));
    Suffix previous;
    for (int i = 0; i < 3; ++i) {
        double slope = cost.linear[i];
        for (int j = 0; j < 3; ++j) {
            slope += cost.matrix[i][j] * offset[j];
            previous.cost.matrix[i][j] = sample.a[i] * cost.matrix[i][j] * sample.a[j];
        }
        previous.cost.linear[i] = sample.a[i] * slope;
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
        return (uint32_t(32 + int(std::floor(s[0] * 12))) << 20)
             | (uint32_t(32 + int(std::floor(s[1] * 12))) << 14)
             | (uint32_t(32 + int(std::floor(s[2] * 12))) << 8)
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
            for (auto& group : next)
                group.clear();
            ++generation;
            for (int parent = 0; parent < int(beam.size()); ++parent) {
                const auto& old = beam[parent];
                for (int choice = 0; choice < sample.choices; ++choice) {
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
        auto measure = [&](const std::vector<uint8_t>& path) {
            State last = state;
            double cost = 0;
            for (int t = start; t < end; ++t) {
                last = advance(last, samples[t], delta(samples[t], path[t]));
                cost += stage_cost(last, samples[t]);
            }
            return std::make_pair(cost + suffix[end].cost.value(last), last);
        };

        auto best = measure(result);
        if (search.run(samples, future, start, end, state, candidate, used, limit,
                       suffix[end].bounds)) {
            auto alternative = measure(candidate);
            if (alternative.first < best.first || !suffix[end].bounds.contains(best.second)) {
                std::copy(candidate.begin() + start, candidate.begin() + end, result.begin() + start);
                best = alternative;
            }
        }
        state = best.second;
    }
}

bool encode_lane(const double* signal, const uint8_t* flags, int n, int lane, uint8_t* output) {
    std::vector<Sample> samples(n);
    std::vector<Quadratic> future(n + 1);
    for (int t = 0; t < n; ++t) {
        const double* p = signal + (t * lane_count + lane) * 10;
        auto& sample = samples[t];
        sample.x = p[0];
        sample.lower = int(std::floor(p[0]));
        sample.choices = p[0] == sample.lower ? 1 : 3;
        std::copy_n(p + 1, 3, sample.a.begin());
        std::copy_n(p + 4, 3, sample.b.begin());
        std::copy_n(p + 7, 3, sample.c.begin());
        const double handoff = flags[t] & 2 ? 65.0 : 0.0;
        sample.weights = {1.0 + handoff, 1.0 + handoff, 1.1 + handoff};
        sample.readout_weight = flags[t] & 1 ? 24.0 : 0.0;
    }
    for (int t = n - 1; t >= 0; --t)
        future[t] = relax(add_stage(future[t + 1], samples[t]), samples[t]);

    std::vector<uint8_t> result(n);
    Search search(240);
    if (!search.run(samples, future, 0, n, {}, result)) {
        Search retry(1024);
        if (!retry.run(samples, future, 0, n, {}, result))
            return false;
    }
    if (n > tile_size) {
        if (n > 48)
            improve(samples, result, search, 64);
        improve(samples, result, search, 48);
    }

    for (int start = 0; start < n; start += tile_size) {
        uint8_t* record = output + (start / tile_size * lane_count + lane) * record_size;
        uint32_t refinements = 0;
        unsigned count = 0;
        for (int offset = 0; offset < std::min(tile_size, n - start); ++offset) {
            int t = start + offset;
            int nibble = samples[t].lower + (result[t] == 2);
            record[offset / 2] |= (nibble & 15) << (4 * (offset % 2));
            if (result[t] == 1) {
                refinements |= uint32_t(offset) << (3 + 5 * count);
                ++count;
            }
        }
        refinements |= count;
        for (int byte = 0; byte < 3; ++byte)
            record[16 + byte] = (refinements >> (8 * byte)) & 255;
    }
    return true;
}

}  // namespace

extern "C" int encode_archive(const double* signal, const uint8_t* flags, int n, uint8_t* output) {
    bool success[2] = {true, true};
    auto encode_parity = [&](int parity) {
        for (int lane = parity; lane < lane_count; lane += 2)
            success[parity] &= encode_lane(signal, flags, n, lane, output);
    };
    std::thread worker(encode_parity, 1);
    encode_parity(0);
    worker.join();
    return success[0] && success[1];
}
