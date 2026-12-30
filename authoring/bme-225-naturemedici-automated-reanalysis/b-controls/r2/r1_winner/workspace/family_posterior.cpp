// Exact inference for the bounded-width family observation model.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <type_traits>
#include <vector>

namespace {
struct Site {
    int fixed, phase_anchor, phase_side;
    double dn;
    double reference_log[3];
    double carrier_log[3];
};

struct Call {
    int index, bit;
    double flip, change;
};

struct Interval {
    int sample, offset, count;
    double junk;
};

struct Axis {
    int interval, stride, radix;
};

struct Emission {
    int stride, radix;
    int phase;
    int sample;
    bool starts;
    double junk, flip;
    int bit;
};

struct Switch {
    int stride, radix;
    double probability;
};

struct Space {
    int before = 1, after = 1;
    bool same_axes = false;
    std::vector<uint16_t> from, to;
    std::vector<Emission> emissions;
    std::vector<Switch> switches;
};

// Phase axes are binary. Assay axes use two clean template states and,
// when junk is possible, one absorbing junk state.
std::vector<Space> make_spaces(int n, const Interval* intervals, int count, const Call* calls) {
    std::vector<Space> spaces(n);
    std::vector<Axis> previous;
    for (int i = 0; i < n; ++i) {
        Space& space = spaces[i];
        std::vector<Axis> active, following;
        int size = 1;
        for (int k = 0; k < count; ++k) {
            const Interval& interval = intervals[k];
            const Call* begin = calls + interval.offset;
            const Call* end = begin + interval.count;
            if (i < begin->index || i > (end - 1)->index) continue;
            const int radix = interval.junk > 0 ? 3 : 2;
            active.push_back({k, size, radix});
            if (i < (end - 1)->index) {
                following.push_back({k, space.after, radix});
                space.after *= radix;
            }
            const auto call = std::lower_bound(begin, end, i, [](const Call& a, int index) {
                return a.index < index;
            });
            if (call->index == i) {
                space.emissions.push_back({size, radix, interval.sample == -1 ? call->bit : -1,
                    interval.sample, call == begin, interval.junk, call->flip, call->bit});
                if (call->change > 0) {
                    const auto axis = std::find_if(previous.begin(), previous.end(),
                        [k](const Axis& a) { return a.interval == k; });
                    space.switches.push_back({axis->stride, radix, call->change});
                }
            }
            size *= radix;
        }
        for (const Axis& axis : previous) space.before *= axis.radix;
        space.same_axes = space.before == size && space.after == size;
        space.from.resize(size);
        space.to.resize(size);
        for (const auto& axis : active) {
            const auto old = std::find_if(previous.begin(), previous.end(),
                [&](const Axis& a) { return a.interval == axis.interval; });
            const auto next = std::find_if(following.begin(), following.end(),
                [&](const Axis& a) { return a.interval == axis.interval; });
            for (int state = 0; state < size; ++state) {
                const int digit = state / axis.stride % axis.radix;
                if (old != previous.end()) space.from[state] += digit * old->stride;
                if (next != following.end()) space.to[state] += digit * next->stride;
            }
        }
        previous = std::move(following);
    }
    return spaces;
}

// Log-space arithmetic is used when ordinary floating point loses significant
// mass, for example after sharply incompatible reads and error-free calls.
constexpr double negative_infinity = -std::numeric_limits<double>::infinity();

struct LogWeight {
    double log = negative_infinity;
    static LogWeight from_log(double x) { return {x}; }
    LogWeight operator*(LogWeight b) const { return {log + b.log}; }
    LogWeight operator/(LogWeight b) const { return {log - b.log}; }
    LogWeight& operator+=(LogWeight b) {
        if (b.log > log) std::swap(log, b.log);
        if (b.log != negative_infinity) log += std::log1p(std::exp(b.log - log));
        return *this;
    }
    bool operator<(LogWeight b) const { return log < b.log; }
};

template<class W> W from_log(double x) { return W::from_log(x); }
template<> double from_log<double>(double x) { return std::exp(x); }
double log_value(double x) { return std::log(x); }
double log_value(LogWeight x) { return x.log; }
template<class W> W probability(double x) { return from_log<W>(std::log(x)); }
template<> double probability<double>(double x) { return x; }
double to_double(double x) { return x; }
double to_double(LogWeight x) { return std::exp(x.log); }

enum Moment { Total, Paternal, MaternalInherited, PaternalInherited };

template<class W>
void apply_switches(const Space& space, std::vector<W>& values) {
    // These independent changes commute, and each switch matrix is symmetric.
    for (const Switch& change : space.switches) {
        const W stay = probability<W>(1 - change.probability);
        const W swap = probability<W>(change.probability);
        const int block = change.stride * change.radix;
        for (int first = 0; first < space.before; first += block) {
            for (int j = first; j < first + change.stride; ++j) {
                const int k = j + change.stride;
                W a = values[j] * stay;
                W b = values[k] * stay;
                a += values[k] * swap;
                b += values[j] * swap;
                values[j] = a;
                values[k] = b;
            }
        }
    }
}

template<class W>
struct Step {
    std::array<std::vector<W>, 4> weights, suffix;
    W forward_scale{}, denominator{};
    std::vector<double> scaled_total;
};

template<class W>
double initialize(const Site& site, const Space& space, int shares, Step<W>& step) {
    // Branches are indexed by 2 * origin + inherited.
    std::array<double, 4> read_log;
    read_log.fill(negative_infinity);
    for (int origin = 0; origin < 2; ++origin) {
        if (site.fixed >= 0 && site.fixed != origin) continue;
        for (int inherited = 0; inherited < 2; ++inherited) {
            const double inheritance_log = inherited ? std::log1p(-site.dn) : std::log(site.dn);
            const double log_prior = inheritance_log - (site.fixed >= 0 ? 0 : std::log(2.));
            const bool shared = shares & (1 << origin);
            read_log[2 * origin + inherited] = log_prior
                + (inherited && origin == 0 ? site.carrier_log[0] : site.reference_log[0])
                + (inherited && origin == 1 ? site.carrier_log[1] : site.reference_log[1])
                + (inherited && shared ? site.carrier_log[2] : site.reference_log[2]);
        }
    }
    const double shift = *std::max_element(read_log.begin(), read_log.end());
    const int size = space.from.size();
    const int moments = shares == 3 ? 4 : 2;
    for (int m = 0; m < moments; ++m) step.weights[m].resize(size);

    // Fill each branch once, then retain the sums needed for site and pair events.
    std::vector<W> branch(size);
    for (int b = 0; b < 4; ++b) {
        if (read_log[b] == negative_infinity) continue;
        const int origin = b / 2;
        const bool inherited = b % 2;
        std::fill(branch.begin(), branch.end(), from_log<W>(read_log[b] - shift));
        for (const Emission& e : space.emissions) {
            std::array<W, 3> factor{};
            for (int template_id = 0; template_id < e.radix; ++template_id) {
                if (e.phase >= 0) {
                    factor[template_id] = probability<W>((origin ^ e.phase) == template_id);
                    continue;
                }
                if (template_id == 2) {
                    factor[template_id] = probability<W>(0.5);
                    if (e.starts) factor[template_id] = factor[template_id] * probability<W>(e.junk);
                    continue;
                }
                bool alt = false;
                if (e.sample == 0) alt = template_id == origin;
                if (e.sample == 1 || e.sample == 2)
                    alt = inherited && origin == e.sample - 1 && template_id == 0;
                if (e.sample == 3)
                    alt = inherited && (shares & (1 << origin)) && template_id == origin;
                factor[template_id] = probability<W>(alt == e.bit ? 1 - e.flip : e.flip);
                if (e.starts)
                    factor[template_id] = factor[template_id] * probability<W>(0.5 * (1 - e.junk));
            }
            const int block = e.stride * e.radix;
            for (int first = 0; first < size; first += block) {
                for (int digit = 0; digit < e.radix; ++digit) {
                    const int start = first + digit * e.stride;
                    for (int state = start; state < start + e.stride; ++state)
                        branch[state] = branch[state] * factor[digit];
                }
            }
        }
        for (int state = 0; state < size; ++state) {
            step.weights[Total][state] += branch[state];
            if (origin) step.weights[Paternal][state] += branch[state];
            if (inherited && moments == 4)
                step.weights[MaternalInherited + origin][state] = branch[state];
        }
    }
    return shift;
}

template<class W>
void advance(const Space& space, const std::vector<W>& weights,
             const std::vector<W>& prior, std::vector<W>& next) {
    next.assign(space.after, W{});
    for (size_t state = 0; state < weights.size(); ++state)
        next[space.to[state]] += prior[space.from[state]] * weights[state];
}

template<class W>
W dot(const std::vector<W>& a, const std::vector<W>& b) {
    W sum{};
    for (size_t i = 0; i < a.size(); ++i) sum += a[i] * b[i];
    return sum;
}

struct Result {
    double log_evidence = negative_infinity;
    std::vector<double> origins, trans, both;
};

template<class W>
Result infer(const Site* sites, const std::vector<Space>& spaces, int shares,
             const std::vector<std::vector<std::pair<int, int>>>& targets, int count) {
    const int n = spaces.size();
    const int moments = shares == 3 ? 4 : 2;
    std::vector<Step<W>> steps(n);
    std::vector<std::vector<W>> prefix(n + 1);
    prefix[0] = {probability<W>(1)};
    double shifts = 0, log_scaled_evidence = 0;
    for (int i = 0; i < n; ++i) {
        const Space& space = spaces[i];
        auto& step = steps[i];
        shifts += initialize(sites[i], space, shares, step);
        auto incoming = prefix[i];
        apply_switches(space, incoming);
        advance(space, step.weights[Total], incoming, prefix[i + 1]);
        for (W weight : prefix[i + 1]) step.forward_scale += weight;
        const double log_scale = log_value(step.forward_scale);
        if (!std::isfinite(log_scale)) return {};
        log_scaled_evidence += log_scale;
        for (W& weight : prefix[i + 1]) weight = weight / step.forward_scale;
        if constexpr (std::is_same_v<W, double>) {
            if (space.same_axes && log_scale > -550) {
                step.scaled_total = step.weights[Total];
                for (double& weight : step.scaled_total) weight /= step.forward_scale;
            }
        }
    }

    if constexpr (std::is_same_v<W, double>) {
        // All scaled read factors are at most one. If their combined evidence
        // is this small, reevaluate to keep paths below the linear range.
        if (log_scaled_evidence < -550) return {};
    }

    Result result;
    result.log_evidence = shifts + log_scaled_evidence;
    result.origins.resize(n);
    result.trans.resize(count);
    if (shares == 3) result.both.resize(count);
    std::vector<W> suffix{probability<W>(1)};
    for (int i = n - 1; i >= 0; --i) {
        const Space& space = spaces[i];
        auto& step = steps[i];
        for (int moment = 0; moment < moments; ++moment) {
            auto& prior = step.suffix[moment];
            prior.resize(space.before);
            const auto& weights = step.weights[moment];
            for (size_t state = 0; state < weights.size(); ++state)
                prior[space.from[state]] += weights[state] * suffix[space.to[state]];
            apply_switches(space, prior);
        }
        step.denominator = dot(prefix[i], step.suffix[Total]);
        if (!std::isfinite(log_value(step.denominator))) return {};
        result.origins[i] = to_double(dot(prefix[i], step.suffix[Paternal]) / step.denominator);

        suffix.swap(step.suffix[Total]);
        const W max = *std::max_element(suffix.begin(), suffix.end());
        for (auto& weight : suffix) weight = weight / max;
    }

    // Tag the left endpoint, then propagate through the ordinary chain.
    // At each requested right endpoint the corresponding suffix closes the joint event.
    for (int i = 0; i < n; ++i) {
        if (targets[i].empty()) continue;
        std::array<std::vector<W>, 4> tagged;
        auto incoming = prefix[i];
        apply_switches(spaces[i], incoming);
        for (int m = 1; m < moments; ++m) {
            advance(spaces[i], steps[i].weights[m], incoming, tagged[m]);
            for (auto& weight : tagged[m]) weight = weight / steps[i].forward_scale;
        }
        auto target = targets[i].begin();
        std::vector<W> next;
        for (int j = i + 1; j <= targets[i].back().first; ++j) {
            auto& step = steps[j];
            if (j == target->first) {
                const int k = target->second;
                const double joint = to_double(dot(tagged[Paternal], step.suffix[Paternal]) /
                                               step.denominator);
                result.trans[k] = result.origins[i] + result.origins[j] - 2 * joint;
                if (shares == 3) {
                    W both = dot(tagged[MaternalInherited], step.suffix[PaternalInherited]);
                    both += dot(tagged[PaternalInherited], step.suffix[MaternalInherited]);
                    result.both[k] = to_double(both / step.denominator);
                }
                ++target;
                if (target == targets[i].end()) break;
            }
            for (int m = 1; m < moments; ++m) {
                apply_switches(spaces[j], tagged[m]);
                if constexpr (std::is_same_v<W, double>) {
                    if (!step.scaled_total.empty()) {
                        auto& values = tagged[m];
                        for (size_t state = 0; state < values.size(); ++state)
                            values[state] *= step.scaled_total[state];
                        continue;
                    }
                }
                advance(spaces[j], step.weights[Total], tagged[m], next);
                for (auto& weight : next) weight = weight / step.forward_scale;
                tagged[m].swap(next);
            }
        }
    }
    return result;
}
}  // namespace

extern "C" void family_posterior(int n, const Site* sites, int interval_count,
    const Interval* intervals, const Call* calls, int pair_count, const int* pairs,
    int affected, double* origin, double* scores) {
    const auto spaces = make_spaces(n, intervals, interval_count, calls);
    std::vector<std::vector<std::pair<int, int>>> targets(n);
    for (int k = 0; k < pair_count; ++k) targets[pairs[2 * k]].emplace_back(pairs[2 * k + 1], k);

    std::array<Result, 4> results;
    double max_log = negative_infinity;
    for (int h = 0; h < 4; ++h) {
        results[h] = infer<double>(sites, spaces, h, targets, pair_count);
        if (results[h].log_evidence == negative_infinity)
            results[h] = infer<LogWeight>(sites, spaces, h, targets, pair_count);
        max_log = std::max(max_log, results[h].log_evidence);
    }
    std::array<double, 4> weights;
    double sum = 0;
    for (int h = 0; h < 4; ++h) {
        weights[h] = std::exp(results[h].log_evidence - max_log);
        sum += weights[h];
    }
    for (int h = 0; h < 4; ++h) {
        if (weights[h] == 0) continue;
        const double weight = weights[h] / sum;
        for (int i = 0; i < n; ++i) origin[i] += weight * results[h].origins[i];
        for (int k = 0; k < pair_count; ++k) {
            const double trans = results[h].trans[k];
            const double both = h == 3 ? results[h].both[k] : 0;
            scores[2 * k] += weight * trans;
            scores[2 * k + 1] += weight * (affected ? both : trans - both);
        }
    }
    for (int i = 0; i < n; ++i) {
        const Site& site = sites[i];
        origin[i] = site.fixed >= 0 ? site.fixed : std::clamp(origin[i], 0., 1.);
        if (site.phase_anchor >= 0 && site.phase_anchor < i) {
            const int anchor = site.phase_anchor;
            origin[i] = site.phase_side == sites[anchor].phase_side ? origin[anchor] : 1 - origin[anchor];
        }
    }
    for (int k = 0; k < pair_count; ++k) {
        const int i = pairs[2 * k], j = pairs[2 * k + 1];
        if (sites[i].phase_anchor >= 0 && sites[i].phase_anchor == sites[j].phase_anchor) {
            scores[2 * k] = sites[i].phase_side != sites[j].phase_side;
            scores[2 * k + 1] = std::clamp(scores[2 * k + 1], 0., scores[2 * k]);
            continue;
        }
        const double u = origin[i], v = origin[j];
        const double low = std::abs(u - v);
        const double high = std::max(low, std::min(u + v, 2 - u - v));
        scores[2 * k] = std::clamp(scores[2 * k], low, high);
        scores[2 * k + 1] = std::clamp(scores[2 * k + 1], 0., scores[2 * k]);
    }
}
