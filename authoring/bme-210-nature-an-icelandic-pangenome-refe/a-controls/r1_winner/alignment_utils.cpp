#include <algorithm> // std::max_element
#include <cassert>
#include <cmath> // std::exp, std::log1p
#include <cstdint>
#include <limits>
#include <vector>

namespace panel
{
double add_log(double const x, double const y)
{
  assert(not std::isinf(x));
  assert(not std::isinf(y));

  return x > y ? x + std::log1p(std::exp(y - x)) : y + std::log1p(std::exp(x - y));
}

void add_log_ref(double & x, double const y)
{
  assert(not std::isinf(x));
  assert(not std::isinf(y));

  x = x > y ? x + std::log1p(std::exp(y - x)) : y + std::log1p(std::exp(x - y));
}

template <typename T>
double log_sum(std::vector<T> const & vals)
{
  assert(vals.size() > 0);
  auto max_it = std::max_element(vals.begin(), vals.end());
  double sum_exp{0.0};

  for (auto it = vals.begin(); it != vals.end(); ++it)
  {
    if (it == max_it)
      continue;

    sum_exp += std::exp(*it - *max_it);
  }

  return *max_it + std::log1p(sum_exp);
}

template <typename T>
double log_sum_base(std::vector<T> const & vals, double const base)
{
  assert(vals.size() > 0);

  if (base >= 0)
  {
    auto max_it = std::max_element(vals.begin(), vals.end());
    double sum_exp{0.0};

    for (auto it = vals.begin(); it != vals.end(); ++it)
    {
      if (it == max_it)
        continue;

      sum_exp += std::exp(static_cast<double>(*it) * base - static_cast<double>(*max_it) * base);
    }

    return static_cast<double>(*max_it) * base + std::log1p(sum_exp);
  }
  else
  {
    auto max_it = std::min_element(vals.begin(), vals.end());
    double sum_exp{0.0};

    for (auto it = vals.begin(); it != vals.end(); ++it)
    {
      if (it == max_it)
        continue;

      sum_exp += std::exp(static_cast<double>(*it) * base - static_cast<double>(*max_it) * base);
    }

    return static_cast<double>(*max_it) * base + std::log1p(sum_exp);
  }
}

template <typename T>
double log_sum_max_first(std::vector<T> const & vals)
{
  assert(vals.size() > 0);
  assert(vals.begin() == std::max_element(vals.begin(), vals.end()));

  double sum_exp{0.0};

  for (int i{1}; i < static_cast<int>(vals.size()); ++i)
    sum_exp += std::exp(vals[i] - vals[0]);

  return vals[0] + std::log1p(sum_exp);
}

double subtract_log(double const x, double const y)
{
  assert(y <= x);
  assert(not std::isinf(y));
  return x + std::log1p(-std::exp(y - x));
}

double phred_to_prob(double const phred)
{
  return std::pow(10.0, -phred / 10.0);
}

double prob_to_phred(double prob_error)
{
  return -10.0 * std::log10(prob_error);
}

template double log_sum(std::vector<double> const & vals);
template double log_sum(std::vector<float> const & vals);
template double log_sum(std::vector<int> const & vals);
template double log_sum(std::vector<int64_t> const & vals);

template double log_sum_max_first(std::vector<double> const & vals);

template double log_sum_base(std::vector<double> const & vals, double base);
template double log_sum_base(std::vector<uint8_t> const & vals, double base);
} // namespace panel

#include "kernel.hpp"
#include <array>
#include <map>
#include <numeric>
#include <utility>

namespace panel {
namespace {
constexpr int max_paths = 18;
constexpr int max_steps = 16;
using PathValues = std::array<double, max_paths>;
using PairValues = std::array<PathValues, max_paths>;

struct PartitionModel {
    int begin, count, columns, steps = 0;
    double collision;
    PathValues capture{};
    PathValues single{};
    PairValues dual{};
    std::array<PathValues, max_steps> emission{};
    std::array<double, max_steps> switches{};
    std::array<int, max_steps> group{};

    PartitionModel(const Family& family, const Partition& p)
        : begin(p.begin), count(p.count), columns(family.frequency.size()), collision(p.collision) {
        std::copy(p.capture.begin(), p.capture.end(), capture.begin());
        for (int i = 0; i < p.count; ++i) {
            if (i == 0 || (collision > 0 && p.switch_prob[i - 1] > 0)) {
                if (i != 0) switches[steps - 1] = p.switch_prob[i - 1];
                emission[steps++].fill(1);
            }
            group[i] = steps - 1;
            const Row& evidence = family.evidence[begin + i];
            double peak = *std::max_element(evidence.begin(), evidence.end());
            for (int j = 0; j < columns; ++j)
                emission[steps - 1][j] *= std::max(1e-9, evidence[j] / peak);
        }
        if (steps == 1) collision = 0;
        for (int j = 0; j < columns; ++j) {
            double likelihood = 1;
            for (int i = 0; i < steps; ++i) likelihood *= emission[i][j];
            single[j] = capture[j] * likelihood;
            dual[j][j] = capture[j] * single[j];
        }
        if (collision == 0) return;
        for (int j = 0; j < columns; ++j) {
            for (int k = 0; k < j; ++k) {
                double a = emission[0][j], b = emission[0][k];
                for (int i = 1; i < steps; ++i) {
                    double s = switches[i - 1];
                    double next = ((1 - s) * a + s * b) * emission[i][j];
                    b = (s * a + (1 - s) * b) * emission[i][k];
                    a = next;
                }
                dual[j][k] = dual[k][j] = 0.5 * (a + b) * capture[j] * capture[k];
            }
        }
    }

    double likelihood(double z, double one, double two) const {
        double inverse = 1 / z;
        return ((1 - collision) * one + collision * two * inverse) * inverse;
    }

    void add_pair(Matrix& result, int j, int k, double weight) const {
        std::array<double, max_steps> forward_a, forward_b;
        forward_a[0] = emission[0][j];
        forward_b[0] = emission[0][k];
        for (int i = 1; i < steps; ++i) {
            double s = switches[i - 1];
            forward_a[i] = ((1 - s) * forward_a[i - 1] + s * forward_b[i - 1])
                * emission[i][j];
            forward_b[i] = (s * forward_a[i - 1] + (1 - s) * forward_b[i - 1])
                * emission[i][k];
        }
        double scale = weight / (forward_a[steps - 1] + forward_b[steps - 1]);
        double a = 1, b = 1;
        for (int i = steps - 1; i >= 0; --i) {
            result[i][j] += scale * forward_a[i] * a;
            result[i][k] += scale * forward_b[i] * b;
            if (i > 0) {
                double s = switches[i - 1];
                double ea = a * emission[i][j], eb = b * emission[i][k];
                a = (1 - s) * ea + s * eb;
                b = s * ea + (1 - s) * eb;
            }
        }
    }
};

struct Dosage {
    std::array<int, 8> label;
    std::array<double, 8> count;
    int size = 0;

    void add(int a, int b) {
        label[size] = a;
        count[size++] = a == b ? 2 : 1;
        if (a != b) {
            label[size] = b;
            count[size++] = 1;
        }
    }
};

// Conditional on dosage, the single-template and doublet numerators
// are linear and quadratic in copy counts, respectively.
struct Terms {
    double capture = 0, single = 0, dual = 0;

    Terms(const PartitionModel& p, const Dosage& d) {
        for (int i = 0; i < d.size; ++i) {
            int j = d.label[i];
            double count = d.count[i];
            capture += count * p.capture[j];
            single += count * p.single[j];
            if (p.collision == 0) continue;
            double sum = count * p.dual[j][j];
            for (int k = 0; k < i; ++k)
                sum += 2 * d.count[k] * p.dual[j][d.label[k]];
            dual += count * sum;
        }
    }
};

struct LocusState {
    std::array<int, 4> label;
    std::array<int, 3> diplotype;
    double log_prior;
};

struct Inference {
    const Family& family;
    int loci, h, columns, radix;
    std::array<int, 4> place{};
    std::vector<std::pair<int, int>> diplotypes;
    std::array<std::vector<LocusState>, 4> states;
    std::array<std::vector<PartitionModel>, 3> partitions;
    std::array<Row, 3> cached;
    std::array<Row, 3> genotype_weight;

    explicit Inference(const Family& f)
        : family(f), loci(f.loci), h(f.h), columns(loci * h), radix(h * (h + 1) / 2) {
        int id[6][6];
        for (int a = 0; a < h; ++a)
            for (int b = 0; b <= a; ++b) {
                id[a][b] = id[b][a] = diplotypes.size();
                diplotypes.emplace_back(a, b);
            }
        int genotypes = 1;
        for (int l = 0; l < loci; ++l) {
            place[l] = genotypes;
            genotypes *= radix;
            PathValues log_frequency{};
            for (int a = 0; a < h; ++a) log_frequency[a] = std::log(f.frequency[l * h + a]);
            for (int a = 0; a < h; ++a)
                for (int b = 0; b < h; ++b)
                    for (int c = 0; c < h; ++c)
                        for (int d = 0; d < h; ++d)
                            states[l].push_back({{a, b, c, d}, {id[a][b], id[c][d], id[a][c]},
                                log_frequency[a] + log_frequency[b] + log_frequency[c] + log_frequency[d]});
        }
        for (int m = 0; m < 3; ++m) {
            cached[m].assign(genotypes, 1);
            genotype_weight[m].assign(genotypes, 0);
        }
        for (const auto& p : f.partitions)
            partitions[f.member[p.begin]].emplace_back(f, p);
    }

    Dosage decode(int genotype) const {
        Dosage result;
        for (int l = 0; l < loci; ++l) {
            auto [a, b] = diplotypes[genotype % radix];
            result.add(l * h + a, l * h + b);
            genotype /= radix;
        }
        return result;
    }

    double log_likelihood(int member, int genotype) {
        double& value = cached[member][genotype];
        if (value != 1) return value;
        Dosage d = decode(genotype);
        value = 0;
        for (const auto& p : partitions[member]) {
            Terms t(p, d);
            value += std::log(p.likelihood(t.capture, t.single, t.dual));
        }
        return value;
    }

    // A fractional dosage for the other loci supplies a proposal for this block.
    Row conditional(int locus, const std::array<PathValues, 3>& mean) const {
        std::array<std::array<double, 21>, 3> ll{};
        int base = locus * h;
        for (int m = 0; m < 3; ++m) {
            for (const auto& p : partitions[m]) {
                double z = 0, one = 0, two = 0;
                PathValues cross{};
                for (int j = 0; j < columns; ++j) {
                    if (j >= base && j < base + h) continue;
                    double d = mean[m][j];
                    z += d * p.capture[j];
                    one += d * p.single[j];
                    if (p.collision == 0) continue;
                    double sum = d * p.dual[j][j];
                    for (int k = 0; k < j; ++k)
                        if (k < base || k >= base + h)
                            sum += 2 * mean[m][k] * p.dual[j][k];
                    two += d * sum;
                    for (int k = base; k < base + h; ++k)
                        cross[k] += 2 * d * p.dual[j][k];
                }
                for (int g = 0; g < radix; ++g) {
                    auto [a, b] = diplotypes[g];
                    a += base;
                    b += base;
                    double mixed = two + cross[a] + cross[b]
                        + p.dual[a][a] + p.dual[b][b] + 2 * p.dual[a][b];
                    ll[m][g] += std::log(p.likelihood(z + p.capture[a] + p.capture[b],
                        one + p.single[a] + p.single[b], mixed));
                }
            }
        }
        Row result;
        result.reserve(states[locus].size());
        for (const auto& s : states[locus])
            result.push_back(s.log_prior + 0.85 * (ll[0][s.diplotype[0]]
                + ll[1][s.diplotype[1]] + ll[2][s.diplotype[2]]));
        double peak = *std::max_element(result.begin(), result.end());
        for (double& p : result) p = std::exp(p - peak);
        double sum = std::accumulate(result.begin(), result.end(), 0.);
        for (double& p : result) p /= sum;
        return result;
    }

    std::array<Row, 4> proposal() const {
        std::array<PathValues, 3> mean{};
        for (auto& m : mean)
            for (int j = 0; j < columns; ++j) m[j] = 2 * family.frequency[j];
        std::array<Row, 4> probabilities;
        for (int pass = 0; pass < 4; ++pass) {
            for (int l = 0; l < loci; ++l) {
                auto p = conditional(l, mean);
                std::array<PathValues, 3> updated{};
                for (std::size_t i = 0; i < p.size(); ++i) {
                    const auto& s = states[l][i].label;
                    updated[0][s[0]] += p[i];
                    updated[0][s[1]] += p[i];
                    updated[1][s[2]] += p[i];
                    updated[1][s[3]] += p[i];
                    updated[2][s[0]] += p[i];
                    updated[2][s[2]] += p[i];
                }
                for (int m = 0; m < 3; ++m)
                    for (int a = 0; a < h; ++a) {
                        auto& d = mean[m][l * h + a];
                        d = 0.25 * d + 0.75 * updated[m][a];
                    }
                probabilities[l] = std::move(p);
            }
        }
        return probabilities;
    }

    Matrix origin() const {
        Matrix result(family.evidence.size(), Row(columns));
        for (int m = 0; m < 3; ++m) {
            std::vector<std::pair<Dosage, double>> supported;
            for (std::size_t g = 0; g < genotype_weight[m].size(); ++g)
                if (genotype_weight[m][g] > 1e-10)
                    supported.emplace_back(decode(g), genotype_weight[m][g]);
            for (const auto& p : partitions[m]) {
                PathValues pure{};
                PairValues mixed{};
                for (const auto& [d, probability] : supported) {
                    Terms terms(p, d);
                    double scale = probability / p.likelihood(terms.capture, terms.single, terms.dual);
                    double one = scale * (1 - p.collision) / terms.capture;
                    double two = scale * p.collision / (terms.capture * terms.capture);
                    for (int i = 0; i < d.size; ++i) {
                        int j = d.label[i];
                        double count = d.count[i];
                        pure[j] += count * one * p.single[j];
                        if (p.collision == 0) continue;
                        pure[j] += count * count * two * p.dual[j][j];
                        for (int k = 0; k < i; ++k) {
                            int other = d.label[k];
                            mixed[j][other] += 2 * count * d.count[k] * two * p.dual[j][other];
                        }
                    }
                }
                Matrix groups(p.steps, Row(pure.begin(), pure.begin() + columns));
                if (p.collision > 0)
                    for (int j = 0; j < columns; ++j)
                        for (int k = 0; k < columns; ++k)
                            if (mixed[j][k] > 1e-14)
                                p.add_pair(groups, j, k, mixed[j][k]);
                for (auto& row : groups) {
                    double sum = std::accumulate(row.begin(), row.end(), 0.);
                    for (double& x : row) x /= sum;
                }
                for (int i = 0; i < p.count; ++i) result[p.begin + i] = groups[p.group[i]];
            }
        }
        return result;
    }

};

double radical_inverse(unsigned index, unsigned base) {
    double scale = 1. / base, result = 0;
    while (index != 0) {
        result += (index % base) * scale;
        index /= base;
        scale /= base;
    }
    return result;
}
}

Calls resolve(const Family& family) {
    Inference model(family);
    auto proposal = model.proposal();
    int integrated = 0;
    double largest_entropy = -1;
    for (int l = 0; l < model.loci; ++l) {
        double entropy = 0;
        for (double p : proposal[l])
            if (p > 0) entropy -= p * std::log(p);
        if (entropy > largest_entropy) {
            integrated = l;
            largest_entropy = entropy;
        }
    }

    using Context = std::array<int, 4>;
    std::vector<int> other;
    std::array<std::vector<int>, 4> ranked;
    std::array<Row, 4> cumulative;
    // Sum the most diffuse locus for every context. Enumerate compact context
    // grids and use a low-discrepancy product proposal for larger ones.
    int grid_size = 1;
    constexpr int sample_count = 512;
    int grid_limit = model.loci == 2 ? model.h * model.h * model.h * model.h : sample_count;
    for (int l = 0; l < model.loci; ++l) {
        if (l == integrated) continue;
        other.push_back(l);
        auto& order = ranked[l];
        order.resize(proposal[l].size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return proposal[l][a] > proposal[l][b];
        });
        double total = 0;
        int head = 0;
        for (int i : order) {
            total += proposal[l][i];
            cumulative[l].push_back(total);
            if (total - proposal[l][i] < 1 - 1e-7) ++head;
        }
        cumulative[l].back() = 1;
        grid_size = std::min(grid_limit + 1, grid_size * head);
    }
    std::map<Context, double> contexts;
    if (grid_size <= grid_limit) {
        auto enumerate = [&](auto&& self, Context context, std::size_t dimension) -> void {
            if (dimension == other.size()) {
                contexts.emplace(context, 0);
                return;
            }
            int l = other[dimension];
            for (std::size_t i = 0; i < ranked[l].size(); ++i) {
                context[l] = ranked[l][i];
                self(self, context, dimension + 1);
                if (cumulative[l][i] >= 1 - 1e-7) break;
            }
        };
        enumerate(enumerate, {}, 0);
    } else {
        constexpr unsigned bases[] = {2, 3, 5};
        constexpr double shifts[] = {0.381966011250105, 0.414213562373095, 0.732050807568877};
        for (unsigned i = 1; i <= sample_count; ++i) {
            Context context{};
            for (std::size_t dimension = 0; dimension < other.size(); ++dimension) {
                int l = other[dimension];
                double u = radical_inverse(i, bases[dimension]) + shifts[dimension];
                if (u >= 1) u -= 1;
                auto it = std::upper_bound(cumulative[l].begin(), cumulative[l].end(), u);
                context[l] = ranked[l][it - cumulative[l].begin()];
            }
            ++contexts[context];
        }
    }

    Matrix copies(4, Row(model.columns));
    Row local(model.states[integrated].size());
    double max_log_weight = -std::numeric_limits<double>::infinity();
    double total_weight = 0;
    for (const auto& [context, visits] : contexts) {
        std::array<int, 3> prefix{};
        double offset = visits > 0 ? std::log(visits) : 0;
        for (int l : other) {
            const auto& s = model.states[l][context[l]];
            offset += s.log_prior;
            if (visits > 0) offset -= std::log(proposal[l][context[l]]);
            for (int m = 0; m < 3; ++m)
                prefix[m] += model.place[l] * s.diplotype[m];
        }
        std::array<std::array<double, 21>, 3> ll{};
        for (int m = 0; m < 3; ++m)
            for (int g = 0; g < model.radix; ++g)
                ll[m][g] = model.log_likelihood(m, prefix[m] + model.place[integrated] * g);
        double peak = -std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < local.size(); ++i) {
            const auto& s = model.states[integrated][i];
            local[i] = s.log_prior + ll[0][s.diplotype[0]]
                + ll[1][s.diplotype[1]] + ll[2][s.diplotype[2]];
            peak = std::max(peak, local[i]);
        }

        if (peak + offset > max_log_weight) {
            double scale = std::exp(max_log_weight - (peak + offset));
            for (auto& row : copies)
                for (double& p : row) p *= scale;
            for (auto& row : model.genotype_weight)
                for (double& p : row) p *= scale;
            total_weight *= scale;
            max_log_weight = peak + offset;
        }
        if (peak + offset < max_log_weight - 35) continue;
        double context_weight = 0;
        std::array<std::array<double, 21>, 3> weights{};
        for (std::size_t i = 0; i < local.size(); ++i) {
            double delta = local[i] + offset - max_log_weight;
            if (delta < -35) continue;
            double weight = std::exp(delta);
            context_weight += weight;
            const auto& s = model.states[integrated][i];
            for (int r = 0; r < 4; ++r)
                copies[r][integrated * model.h + s.label[r]] += weight;
            for (int m = 0; m < 3; ++m)
                weights[m][s.diplotype[m]] += weight;
        }
        total_weight += context_weight;
        for (int l : other)
            for (int r = 0; r < 4; ++r)
                copies[r][l * model.h + model.states[l][context[l]].label[r]] += context_weight;
        for (int m = 0; m < 3; ++m)
            for (int g = 0; g < model.radix; ++g)
                model.genotype_weight[m][prefix[m] + model.place[integrated] * g] += weights[m][g];
    }
    for (auto& row : copies) {
        for (int l = 0; l < model.loci; ++l) {
            auto first = row.begin() + l * model.h;
            double sum = std::accumulate(first, first + model.h, 0.);
            for (auto it = first; it != first + model.h; ++it) *it /= sum;
        }
    }
    for (auto& member : model.genotype_weight)
        for (double& weight : member) weight /= total_weight;
    return {model.origin(), std::move(copies)};
}
}
