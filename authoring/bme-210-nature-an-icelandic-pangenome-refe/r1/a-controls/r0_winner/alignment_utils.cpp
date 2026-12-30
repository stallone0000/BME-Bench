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
#include <numeric>
#include <random>

namespace panel {
namespace {

constexpr int max_loci = 4;
constexpr int max_fragments = 300;
constexpr int max_genotypes = 21;
constexpr int max_states = 1296;
using Genotypes = std::array<double, max_genotypes>;

struct LocusState {
    std::array<int, 4> copy;
    std::array<int, 3> genotype;
    double prior;
};

struct Locus {
    std::vector<LocusState> states;
    std::vector<Genotypes> likelihood;
    std::array<std::vector<int>, 3> reads;
    std::vector<double> row_maximum;
};

struct Configuration {
    std::array<int, max_loci> state{};
    std::array<double, max_fragments> likelihood{};
    double log_likelihood = 0;
};

struct LocusExchange {
    int first, second;
    std::array<int, 6> forward, backward;
};

class Inference {
public:
    explicit Inference(const Family& input)
        : family(input), n(input.member.size()), h(input.h), genotype_count(h * (h + 1) / 2),
          calls{Matrix(n, Row(h * input.loci)), Matrix(4, Row(h * input.loci))} {
        int index[6][6];
        int g = 0;
        for (int a = 0; a < h; ++a)
            for (int b = a; b < h; ++b)
                index[a][b] = index[b][a] = g++;

        for (int l = 0; l < family.loci; ++l) {
            Locus& locus = loci[l];
            const double* freq = family.frequency.data() + l * h;
            for (int a = 0; a < h; ++a)
                for (int b = 0; b < h; ++b)
                    for (int c = 0; c < h; ++c)
                        for (int d = 0; d < h; ++d)
                            locus.states.push_back({{a,b,c,d}, {index[a][b],index[c][d],index[a][c]},
                                                    freq[a] * freq[b] * freq[c] * freq[d]});
            locus.likelihood.resize(n);
            locus.row_maximum.resize(n);
            for (int i = 0; i < n; ++i) {
                const double* evidence = family.evidence[i].data() + l * h;
                auto limits = std::minmax_element(evidence, evidence + h);
                locus.row_maximum[i] = *limits.second;
                if (*limits.second != *limits.first) locus.reads[family.member[i]].push_back(i);
                for (int a = 0; a < h; ++a)
                    for (int b = a; b < h; ++b)
                        locus.likelihood[i][index[a][b]] = .5 * (evidence[a] + evidence[b]);
            }
        }
    }

    Calls run() {
        std::uint64_t joint_count = 1;
        for (int l = 0; l < family.loci; ++l) joint_count *= loci[l].states.size();
        if (joint_count * n <= 300000) return enumerate(joint_count);

        // The warmer replicas and coupled locus moves help exchange
        // alternative assignments of reads with shared sequence evidence.
        const auto exchanges = match_loci();
        constexpr std::array<double, 6> temperatures{1., .83, .66, .49, .33, .17};
        std::array<Configuration, temperatures.size()> chains;
        for (auto& chain : chains) chain = initial();
        constexpr int warmup = 48;
        constexpr int draws = 192;
        for (int sweep = 0; sweep < warmup + draws; ++sweep) {
            for (size_t r = 0; r < chains.size(); ++r) {
                Configuration& chain = chains[r];
                for (int offset = 0; offset < family.loci; ++offset) {
                    int l = (offset + sweep) % family.loci;
                    const auto weights = conditional(chain, l, temperatures[r]);
                    if (r == 0 && sweep >= warmup) accumulate(chain, l, weights);
                    select(chain, l, weights);
                }
                chain.log_likelihood = 0;
                for (int i = 0; i < n; ++i)
                    chain.log_likelihood += std::log(chain.likelihood[i]);
                exchange_copies(chain, exchanges, temperatures[r]);
            }
            for (size_t r = sweep % 2; r + 1 < chains.size(); r += 2) {
                double ratio = (temperatures[r] - temperatures[r + 1]) *
                               (chains[r + 1].log_likelihood - chains[r].log_likelihood);
                if (std::log(uniform()) < ratio) std::swap(chains[r], chains[r + 1]);
            }
        }
        return finish(draws);
    }

private:
    // Added to each read likelihood to limit the influence of missed anchors.
    static constexpr double background = 1e-8;
    const Family& family;
    int n, h, genotype_count;
    Calls calls;
    std::array<Locus, max_loci> loci;
    std::mt19937 random{321987};

    double uniform() {
        return (random() + .5) / 4294967296.;
    }

    const Genotypes& local(int l, int i) const {
        return loci[l].likelihood[i];
    }

    double contribution(int l, int i, int state) const {
        return local(l, i)[loci[l].states[state].genotype[family.member[i]]];
    }

    std::vector<LocusExchange> match_loci() const {
        std::vector<LocusExchange> exchanges;
        for (int l = 0; l < family.loci; ++l) {
            for (int k = l + 1; k < family.loci; ++k) {
                double affinity[6][6]{};
                for (const auto& row : family.evidence)
                    for (int a = 0; a < h; ++a)
                        for (int b = 0; b < h; ++b)
                            affinity[a][b] += std::sqrt(row[l * h + a] * row[k * h + b]);
                LocusExchange exchange{l, k, {}, {}};
                std::array<int, 6> labels;
                std::iota(labels.begin(), labels.end(), 0);
                double best = -1;
                do {
                    double score = 0;
                    for (int a = 0; a < h; ++a) score += affinity[a][labels[a]];
                    if (score > best) {
                        best = score;
                        exchange.forward = labels;
                    }
                } while (std::next_permutation(labels.begin(), labels.begin() + h));
                for (int a = 0; a < h; ++a) exchange.backward[exchange.forward[a]] = a;
                exchanges.push_back(exchange);
            }
        }
        return exchanges;
    }

    void exchange_copies(Configuration& chain, const std::vector<LocusExchange>& exchanges,
                         double temperature) {
        const auto& exchange = exchanges[random() % exchanges.size()];
        int l = exchange.first, k = exchange.second;
        int old_l = chain.state[l], old_k = chain.state[k];
        const auto& a = loci[l].states[old_l];
        const auto& b = loci[k].states[old_k];
        unsigned roles = 1 + random() % 15;
        int new_l = 0, new_k = 0;
        for (int r = 0; r < 4; ++r) {
            bool swap = roles & (1u << r);
            new_l = new_l * h + (swap ? exchange.backward[b.copy[r]] : a.copy[r]);
            new_k = new_k * h + (swap ? exchange.forward[a.copy[r]] : b.copy[r]);
        }
        if (new_l == old_l && new_k == old_k) return;
        Configuration proposal = chain;
        proposal.state[l] = new_l;
        proposal.state[k] = new_k;
        proposal.log_likelihood = 0;
        for (int i = 0; i < n; ++i) {
            double total = background;
            for (int t = 0; t < family.loci; ++t)
                total += contribution(t, i, proposal.state[t]);
            proposal.likelihood[i] = total;
            proposal.log_likelihood += std::log(total);
        }
        double prior_ratio = std::log(loci[l].states[new_l].prior / a.prior) +
                             std::log(loci[k].states[new_k].prior / b.prior);
        if (std::log(uniform()) < prior_ratio +
            temperature * (proposal.log_likelihood - chain.log_likelihood))
            chain = proposal;
    }

    Calls enumerate(int count) {
        Configuration configuration;
        const int radix = loci[0].states.size();
        auto decode = [&](int s) {
            double log_prior = 0;
            for (int l = 0; l < family.loci; ++l) {
                configuration.state[l] = s % radix;
                log_prior += std::log(loci[l].states[s % radix].prior);
                s /= radix;
            }
            return log_prior;
        };
        auto evaluate = [&] {
            for (int i = 0; i < n; ++i) {
                double total = background;
                for (int l = 0; l < family.loci; ++l)
                    total += contribution(l, i, configuration.state[l]);
                configuration.likelihood[i] = total;
            }
        };
        Row weights(count);
        for (int s = 0; s < count; ++s) {
            weights[s] = decode(s);
            evaluate();
            for (int i = 0; i < n; ++i) weights[s] += std::log(configuration.likelihood[i]);
        }
        double maximum = *std::max_element(weights.begin(), weights.end());
        double normalization = 0;
        for (double& weight : weights) {
            weight = std::exp(weight - maximum);
            normalization += weight;
        }
        for (int s = 0; s < count; ++s) {
            double p = weights[s] / normalization;
            if (p < 1e-17) continue;
            decode(s);
            evaluate();
            for (int l = 0; l < family.loci; ++l) {
                const auto& copies = loci[l].states[configuration.state[l]].copy;
                for (int r = 0; r < 4; ++r) calls.copies[r][l * h + copies[r]] += p;
                for (int i = 0; i < n; ++i) {
                    int member = family.member[i];
                    int a = l * h + copies[member == 1 ? 2 : 0];
                    int b = l * h + copies[member == 0 ? 1 : member == 1 ? 3 : 2];
                    double factor = .5 * p / configuration.likelihood[i];
                    calls.origin[i][a] += factor * family.evidence[i][a];
                    calls.origin[i][b] += factor * family.evidence[i][b];
                }
            }
        }
        return finish(1);
    }

    Configuration initial() {
        Configuration chain;
        for (int l = 0; l < family.loci; ++l) {
            double target = uniform();
            const auto& states = loci[l].states;
            for (size_t s = 0; s + 1 < states.size(); ++s) {
                target -= states[s].prior;
                if (target <= 0) break;
                ++chain.state[l];
            }
        }
        for (int i = 0; i < n; ++i) {
            chain.likelihood[i] = background;
            for (int l = 0; l < family.loci; ++l)
                chain.likelihood[i] += contribution(l, i, chain.state[l]);
        }
        return chain;
    }

    std::array<double, max_states> conditional(const Configuration& chain, int l,
                                               double temperature) const {
        const auto& locus = loci[l];
        std::array<Genotypes, 3> relative;
        for (int member = 0; member < 3; ++member) {
            auto& weights = relative[member];
            weights.fill(1);
            const auto& reads = locus.reads[member];
            size_t processed = 0;
            auto normalize = [&] {
                double max = *std::max_element(weights.begin(), weights.begin() + genotype_count);
                for (int g = 0; g < genotype_count; ++g) weights[g] /= max;
            };
            for (int i : reads) {
                double outside = std::max(background, chain.likelihood[i] -
                                           local(l, i)[locus.states[chain.state[l]].genotype[member]]);
                double scale = 1 / (outside + locus.row_maximum[i]);
                for (int g = 0; g < genotype_count; ++g)
                    weights[g] *= (outside + local(l, i)[g]) * scale;
                if (++processed % 24 == 0) normalize();
            }
            normalize();
            if (temperature != 1)
                for (int g = 0; g < genotype_count; ++g)
                    weights[g] = std::pow(weights[g], temperature);
        }

        std::array<double, max_states> weights{};
        double sum = 0;
        for (size_t s = 0; s < locus.states.size(); ++s) {
            const auto& state = locus.states[s];
            weights[s] = state.prior * relative[0][state.genotype[0]] *
                         relative[1][state.genotype[1]] * relative[2][state.genotype[2]];
            sum += weights[s];
        }
        if (sum < 1e-280) {
            // Recover mutually incompatible member peaks in log space.
            for (auto& row : relative) row.fill(0);
            for (int member = 0; member < 3; ++member) {
                for (int i : locus.reads[member]) {
                    double outside = std::max(background, chain.likelihood[i] -
                                               contribution(l, i, chain.state[l]));
                    for (int g = 0; g < genotype_count; ++g)
                        relative[member][g] += std::log(outside + local(l, i)[g]);
                }
            }
            double maximum = -std::numeric_limits<double>::infinity();
            for (size_t s = 0; s < locus.states.size(); ++s) {
                const auto& state = locus.states[s];
                weights[s] = std::log(state.prior) + temperature * (relative[0][state.genotype[0]] +
                    relative[1][state.genotype[1]] + relative[2][state.genotype[2]]);
                maximum = std::max(maximum, weights[s]);
            }
            sum = 0;
            for (size_t s = 0; s < locus.states.size(); ++s) {
                weights[s] = std::exp(weights[s] - maximum);
                sum += weights[s];
            }
        }
        for (size_t s = 0; s < locus.states.size(); ++s) weights[s] /= sum;
        return weights;
    }

    void select(Configuration& chain, int l, const std::array<double, max_states>& weights) {
        double target = uniform();
        int selected = 0;
        int old = chain.state[l];
        int count = loci[l].states.size();
        while (selected < count - 1 && (target -= weights[selected]) > 0) ++selected;
        if (selected == old) return;
        chain.state[l] = selected;
        for (int i = 0; i < n; ++i)
            chain.likelihood[i] = std::max(background, chain.likelihood[i] +
                                       (contribution(l, i, selected) - contribution(l, i, old)));
    }

    void accumulate(const Configuration& chain, int l, const std::array<double, max_states>& weights) {
        const auto& states = loci[l].states;
        std::array<Genotypes, 3> genotype_probability{};
        for (size_t s = 0; s < states.size(); ++s) {
            double p = weights[s];
            if (p < 1e-15) continue;
            for (int r = 0; r < 4; ++r) calls.copies[r][l * h + states[s].copy[r]] += p;
            for (int member = 0; member < 3; ++member)
                genotype_probability[member][states[s].genotype[member]] += p;
        }

        for (int i = 0; i < n; ++i) {
            const double* evidence = family.evidence[i].data() + l * h;
            double* origin = calls.origin[i].data() + l * h;
            if (loci[l].row_maximum[i] < 1e-15) continue;
            double outside = std::max(background, chain.likelihood[i] -
                                       contribution(l, i, chain.state[l]));
            const auto& probabilities = genotype_probability[family.member[i]];
            int g = 0;
            for (int a = 0; a < h; ++a) {
                for (int b = a; b < h; ++b, ++g) {
                    if (probabilities[g] < 1e-15) continue;
                    double factor = .5 * probabilities[g] / (outside + local(l, i)[g]);
                    origin[a] += factor * evidence[a];
                    origin[b] += factor * evidence[b];
                }
            }
        }
    }

    Calls finish(int draws) {
        for (auto& row : calls.copies) {
            for (int l = 0; l < family.loci; ++l) {
                auto start = row.begin() + l * h;
                double sum = std::accumulate(start, start + h, 0.);
                for (auto p = start; p != start + h; ++p) *p /= sum;
            }
        }
        for (int i = 0; i < n; ++i) {
            auto& row = calls.origin[i];
            for (size_t j = 0; j < row.size(); ++j)
                row[j] = row[j] / draws + .0005 * family.evidence[i][j];
            double sum = std::accumulate(row.begin(), row.end(), 0.);
            for (auto& p : row) p /= sum;
        }
        return calls;
    }
};

} // namespace

Calls resolve(const Family& family) {
    return Inference(family).run();
}
} // namespace panel
