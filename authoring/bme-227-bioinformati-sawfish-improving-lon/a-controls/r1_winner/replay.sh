#!/bin/sh
set -eu
sed -i '/^\/\/ BEGIN EXTENSION$/q' src/graph.cpp
cat >> src/graph.cpp <<'EOF'

#include <cmath>
#include <limits>

namespace spoa {
namespace {

constexpr double kImpossible = -std::numeric_limits<double>::infinity();

double LogSum(double a, double b) {
  if (a < b) std::swap(a, b);
  return b == kImpossible ? a : a + std::log1p(std::exp(b - a));
}

// Sum over gap positions by counting the mismatches on either side.
double SequenceLikelihood(const std::string& reference, const std::string& observed,
                          const Noise& noise) {
  const int size = noise.anchor == 0 ? reference.size() : std::abs(noise.anchor);
  const int start = noise.anchor < 0 ? reference.size() - size : 0;
  const int difference = static_cast<int>(observed.size()) - size;
  if (std::abs(difference) > 1) return kImpossible;
  const double match = 1 - noise.substitution;
  const double mismatch = noise.substitution / 3;
  auto log_bases = [&](int length, int errors) {
    const int matches = length - errors;
    return (matches == 0 ? 0 : matches * std::log(match)) +
        (errors == 0 ? 0 : errors * std::log(mismatch));
  };
  if (difference == 0) {
    int errors = 0;
    for (int i = 0; i < size; ++i) errors += reference[start + i] != observed[i];
    return std::log1p(-noise.gap) + log_bases(size, errors);
  }
  if (noise.gap == 0) return kImpossible;
  const bool insertion = difference > 0;
  const int aligned = size - !insertion;
  std::array<int, 129> histogram{};
  int errors = 0;
  for (int i = 0; i < aligned; ++i) {
    errors += reference[start + i + !insertion] != observed[i + insertion];
  }
  ++histogram[errors];
  for (int i = 0; i < aligned; ++i) {
    errors += (reference[start + i] != observed[i]) -
        (reference[start + i + !insertion] != observed[i + insertion]);
    ++histogram[errors];
  }
  double sum = kImpossible;
  for (int i = 0; i <= aligned; ++i) {
    if (histogram[i]) sum = LogSum(sum, std::log(histogram[i]) + log_bases(aligned, i));
  }
  return sum + std::log(noise.gap / (2 * (aligned + 1) * (insertion ? 4 : 1)));
}

constexpr int kSamples = 4;
constexpr int kFounders = 16;
constexpr int kOrientations = 16;
using Orientations = std::array<double, kOrientations>;
using PhaseFlips = std::array<double, kSamples>;
using SamplePairs = std::array<int, kSamples>;
using LocalTable = std::array<std::array<Pair, 64>, kSamples>;
using Genotypes = std::array<double, 3>;

int First(int pair) { return pair & 1; }
int Second(int pair) { return pair >> 1; }
int Dose(int pair) { return First(pair) + Second(pair); }
int Phase(int pair) { return First(pair) - Second(pair); }

SamplePairs Chromosomes(int founder, int transmission) {
  return {founder & 3, founder >> 2,
      (founder & 1) | ((founder >> 1) & 2),
      ((founder >> (transmission & 1)) & 1) |
      ((founder >> (1 + (transmission >> 1))) & 2)};
}

struct Assays {
  std::vector<LocalTable> likelihood;
  std::vector<int> span;
  std::vector<PhaseFlips> flip;
  std::vector<Orientations> prior;
};

Assays MakeAssays(const std::vector<double>& freq, const std::vector<Fragment>& reads) {
  const int n = freq.size();
  const auto& panel = reads.front().panel;
  Assays assays;
  assays.likelihood.resize(n);
  assays.span.resize(n);
  assays.flip.resize(n);
  assays.prior.resize(n);
  for (int i = 0; i < n; ++i) {
    for (int x = 0; x < kFounders; ++x) {
      double weight = 1;
      for (int h = 0; h < 4; ++h) {
        weight *= std::max(1e-60, (x >> h) & 1 ? freq[i] : 1 - freq[i]);
      }
      assays.prior[i][x] = weight;
    }
    const auto& site = panel[i];
    for (int s = 0; s < kSamples; ++s) {
      const auto& depth = site.sample[s];
      assays.flip[i][s] = depth.flip;
      Pair by_pair[4];
      for (int pair = 0; pair < 4; ++pair) {
        const double left = 1 + site.change * First(pair);
        const double right = 1 + site.change * Second(pair);
        const double means[] = {
          0.15 + depth.exposure * ((1 - site.leakage) * left + site.leakage * right),
          0.15 + depth.exposure * ((1 - site.leakage) * right + site.leakage * left)};
        for (int z = 0; z < 2; ++z) {
          by_pair[pair][z] = depth.count[0] * std::log(means[z]) - means[z] +
              depth.count[1] * std::log(means[1 - z]) - means[1 - z];
        }
      }
      for (int j = 0; j < 64; ++j) assays.likelihood[i][s][j] = by_pair[j & 3];
    }
  }

  for (const auto& read : reads) {
    const int size = read.sites.size();
    const int last = read.sites.back();
    const int span = last - read.sites.front();
    assays.span[last] = std::max(assays.span[last], span);
    auto& table = assays.likelihood[last][read.sample];
    Pair factors[64];
    for (int code = 0; code < (1 << (2 * size)); ++code) {
      double retention[2] = {1, 1};
      double support[2] = {1, 1};
      double split_support = 1;
      Pair last_split{};
      for (int j = 0; j < size; ++j) {
        const int pair = (code >> (2 * j)) & 3;
        const auto& evidence = read.evidence[j];
        const double ratio = panel[read.sites[j]].retention;
        const double r0 = First(pair) ? ratio : 1;
        const double r1 = Second(pair) ? ratio : 1;
        const double e0 = evidence[First(pair)];
        const double e1 = evidence[Second(pair)];
        retention[0] *= r0;
        retention[1] *= r1;
        support[0] *= e0;
        support[1] *= e1;
        if (j + 1 < size) {
          split_support *= (r0 * e0 + r1 * e1) / (r0 + r1);
        } else {
          last_split = {r0 * e0 / (r0 + r1), r1 * e1 / (r0 + r1)};
        }
      }
      Pair origin;
      for (int h = 0; h < 2; ++h) {
        origin[h] = (1 - read.split) * retention[h] * support[h] /
            (retention[0] + retention[1]) + read.split * split_support * last_split[h];
      }
      for (int z = 0; z < 2; ++z) {
        const int tagged = read.tag ^ z;
        factors[code][z] = std::log(std::max(1e-38,
            (1 - read.tag_error) * origin[tagged] + read.tag_error * origin[1 - tagged]));
      }
    }
    for (int j = 0; j < 64; ++j) {
      int code = 0;
      for (int site : read.sites) code = (code << 2) | ((j >> (2 * (last - site))) & 3);
      for (int z = 0; z < 2; ++z) table[j][z] += factors[code][z];
    }
  }

  for (int i = 0; i < n; ++i) {
    for (auto& table : assays.likelihood[i]) {
      const int size = 1 << (2 * (1 + assays.span[i]));
      double maximum = kImpossible;
      for (int j = 0; j < size; ++j) maximum = std::max({maximum, table[j][0], table[j][1]});
      for (int j = 0; j < size; ++j) {
        for (double& value : table[j]) value = std::exp(std::max(-90.0, value - maximum));
      }
    }
  }
  return assays;
}

template<int Stride>
void SwitchBit(Orientations& values, double flip) {
  const double stay = 1 - flip;
  for (int base = 0; base < kOrientations; base += 2 * Stride) {
    for (int j = base; j < base + Stride; ++j) {
      const double a = values[j];
      const double b = values[j + Stride];
      values[j] = stay * a + flip * b;
      values[j + Stride] = flip * a + stay * b;
    }
  }
}

Orientations Switch(Orientations values, const PhaseFlips& flip) {
  SwitchBit<1>(values, flip[0]);
  SwitchBit<2>(values, flip[1]);
  SwitchBit<4>(values, flip[2]);
  SwitchBit<8>(values, flip[3]);
  return values;
}

void AddProduct(Orientations& to, const Orientations& from, const Orientations& weight) {
  for (int z = 0; z < kOrientations; ++z) to[z] += from[z] * weight[z];
}

double Dot(const Orientations& a, const Orientations& b) {
  double sum = 0;
  for (int z = 0; z < kOrientations; ++z) sum += a[z] * b[z];
  return sum;
}

struct SiteStates {
  // A state remembers the current founder alleles, and also the preceding
  // alleles when a molecule ending at the next site can use them.
  std::vector<Orientations> forward, backward;
  std::vector<Orientations> emission;
  std::vector<unsigned> edges;
  std::vector<unsigned> sources;
  unsigned sources_count = 0;
  bool keep_previous = false;
  double scale = 0;

  unsigned Destination(unsigned edge) const {
    return edge & (keep_previous ? 255 : 15);
  }
};

struct Moments {
  // Joint heterozygosity and the signed same/opposite phase contrast.
  double heterozygous = 0;
  double phase = 0;
};

struct Posterior {
  explicit Posterior(int n) : genotype(n * kSamples), phase(n * n * kSamples) {}
  std::vector<Genotypes> genotype;
  std::vector<Moments> phase;
};

class FamilyChain {
 public:
  FamilyChain(const Assays& assays, int transmission)
      : assays_(assays), sites_(assays.span.size()) {
    for (int x = 0; x < kFounders; ++x) pairs_[x] = Chromosomes(x, transmission);
  }

  double Forward() {
    double log_weight = 0;
    for (unsigned i = 0; i < sites_.size(); ++i) {
      auto& site = sites_[i];
      site.keep_previous = i + 1 < sites_.size() && assays_.span[i + 1] == 2;
      site.forward.resize(site.keep_previous ? 256 : 16);
      const int span = assays_.span[i];
      site.sources_count = span == 0 ? 1 : span == 1 ? 16 : 256;
      site.emission.resize(site.sources_count * kFounders);

      for (unsigned edge = 0; edge < site.emission.size(); ++edge) {
        const int x = edge & 15;
        const int recent = (edge >> 4) & 15;
        const int older = edge >> 8;
        Pair factors[kSamples];
        for (int s = 0; s < kSamples; ++s) {
          const int code = pairs_[x][s] | (span == 0 ? 0 : pairs_[recent][s] << 2) |
              (span < 2 ? 0 : pairs_[older][s] << 4);
          factors[s] = assays_.likelihood[i][s][code];
        }
        auto& likelihood = site.emission[edge];
        for (int z = 0; z < kOrientations; ++z) {
          likelihood[z] = assays_.prior[i][x] * factors[0][z & 1] *
              factors[1][(z >> 1) & 1] * factors[2][(z >> 2) & 1] * factors[3][z >> 3];
        }
      }

      Orientations initial;
      initial.fill(1.0 / kOrientations);
      const auto* previous = i == 0 ? &initial : sites_[i - 1].forward.data();
      const unsigned previous_size = i == 0 ? 1 : sites_[i - 1].forward.size();
      for (unsigned p = 0; p < previous_size; ++p) {
        const auto switched = Switch(previous[p], assays_.flip[i]);
        for (int x = 0; x < kFounders; ++x) {
          const unsigned edge = p * kFounders + x;
          AddProduct(site.forward[site.Destination(edge)], switched,
              site.emission[EmissionIndex(site, edge)]);
        }
      }
      double sum = 0;
      for (const auto& state : site.forward) for (double value : state) sum += value;
      site.scale = 1 / sum;
      log_weight += std::log(sum);
      for (auto& state : site.forward) for (double& value : state) value *= site.scale;
    }
    return log_weight;
  }

  Posterior Marginals() {
    const int n = sites_.size();
    Posterior result(n);
    sites_.back().backward.resize(sites_.back().forward.size());
    for (auto& state : sites_.back().backward) state.fill(1);

    for (int i = n - 1; i >= 0; --i) {
      auto& site = sites_[i];
      for (unsigned state = 0; state < site.forward.size(); ++state) {
        const double mass = Dot(site.forward[state], site.backward[state]);
        for (int s = 0; s < kSamples; ++s) {
          result.genotype[s * n + i][Dose(pairs_[state & 15][s])] += mass;
        }
      }
      if (i == 0) break;

      auto& previous = sites_[i - 1];
      previous.backward.resize(previous.forward.size());
      for (auto& likelihood : site.emission) for (double& weight : likelihood) {
        weight *= site.scale;
      }
      for (unsigned p = 0; p < previous.forward.size(); ++p) {
        Orientations accum{};
        const auto switched = Switch(previous.forward[p], assays_.flip[i]);
        unsigned before = site.edges.size();
        for (int x = 0; x < kFounders; ++x) {
          const unsigned edge = p * kFounders + x;
          const auto& next = site.backward[site.Destination(edge)];
          const auto& weights = site.emission[EmissionIndex(site, edge)];
          AddProduct(accum, next, weights);

          // The omitted edge mass bounds the absolute error in the pair moments.
          double mass = 0;
          for (int z = 0; z < kOrientations; ++z) mass += switched[z] * weights[z] * next[z];
          if (mass > 2e-8) site.edges.push_back(edge);
        }
        if (site.edges.size() != before) site.sources.push_back(p);
        previous.backward[p] = Switch(accum, assays_.flip[i]);
      }
    }

    for (int s = 0; s < kSamples; ++s) {
      for (int first = 0; first < n - 1; ++first) PairMoments(s, first, result);
    }
    return result;
  }

 private:
  static unsigned EmissionIndex(const SiteStates& site, unsigned edge) {
    return edge & (site.sources_count * kFounders - 1);
  }

  void PairMoments(int sample, int first, Posterior& result) const {
    const int n = sites_.size();
    // Propagate two disjoint events: the initial alternate was on chromosome
    // zero or on chromosome one. This also gives the conditioning denominator.
    struct Events {
      std::array<Orientations, 2> origin;
    };
    std::array<Events, 256> current{}, next{};
    const auto& start = sites_[first];
    for (unsigned state = 0; state < start.forward.size(); ++state) {
      const int pair = pairs_[state & 15][sample];
      if (Phase(pair)) current[state].origin[Second(pair)] = start.forward[state];
    }

    for (int i = first + 1; i < n; ++i) {
      const auto& site = sites_[i];
      std::fill_n(next.begin(), site.forward.size(), Events{});
      auto edge_it = site.edges.begin();
      for (unsigned source : site.sources) {
        const auto left = Switch(current[source].origin[0], assays_.flip[i]);
        const auto right = Switch(current[source].origin[1], assays_.flip[i]);
        while (edge_it != site.edges.end() && *edge_it / kFounders == source) {
          const unsigned edge = *edge_it++;
          auto& destination = next[site.Destination(edge)];
          const auto& weights = site.emission[EmissionIndex(site, edge)];
          AddProduct(destination.origin[0], left, weights);
          AddProduct(destination.origin[1], right, weights);
        }
      }
      auto& out = result.phase[(sample * n + first) * n + i];
      for (unsigned state = 0; state < site.forward.size(); ++state) {
        const int pair = pairs_[state & 15][sample];
        if (!Phase(pair)) continue;
        const auto& backward = site.backward[state];
        const double cis = Dot(next[state].origin[Second(pair)], backward);
        const double trans = Dot(next[state].origin[First(pair)], backward);
        out.heterozygous += cis + trans;
        out.phase += cis - trans;
      }
      std::swap(current, next);
    }
  }

  const Assays& assays_;
  std::vector<SiteStates> sites_;
  std::array<SamplePairs, kFounders> pairs_;
};

void Decode(const Posterior& posterior, int n, Calls& calls) {
  std::vector<double> signed_phase(n * kSamples);
  for (int s = 0; s < kSamples; ++s) {
    auto moment = [&](int i, int j) {
      if (i == j) return posterior.genotype[s * n + i][1];
      return posterior.phase[(s * n + std::min(i, j)) * n + std::max(i, j)].phase;
    };
    int pivot = 0;
    double best = -1;
    for (int i = 0; i < n; ++i) {
      double total = 0;
      for (int j = 0; j < n; ++j) total += std::abs(moment(i, j));
      if (total > best) {
        best = total;
        pivot = i;
      }
    }
    for (int i = 0; i < n; ++i) signed_phase[s * n + i] = moment(pivot, i);
  }

  // Align each sample to an inferred phase at its pivot, then minimize an
  // additive genotype and path loss over Mendelian calls.
  double best = kImpossible;
  std::vector<int> founders(n), candidate(n);
  int choice = 0;
  for (int transmission = 0; transmission < 4; ++transmission) {
    std::array<SamplePairs, kFounders> pairs;
    for (int x = 0; x < kFounders; ++x) pairs[x] = Chromosomes(x, transmission);
    for (int orientation = 0; orientation < kOrientations; ++orientation) {
      double total = 0;
      for (int i = 0; i < n; ++i) {
        double utility[kSamples][4];
        for (int s = 0; s < kSamples; ++s) {
          const auto& g = posterior.genotype[s * n + i];
          const double mean = g[1] + 2 * g[2];
          const double phase = signed_phase[s * n + i] * ((orientation >> s) & 1 ? -1 : 1);
          utility[s][0] = g[0] - 0.55 * mean;
          utility[s][1] = g[1] - 0.55 * (1 - phase);
          utility[s][2] = g[1] - 0.55 * (1 + phase);
          utility[s][3] = g[2] - 0.55 * (2 - mean);
        }
        double site_best = kImpossible;
        for (int x = 0; x < kFounders; ++x) {
          double score = 0;
          for (int s = 0; s < kSamples; ++s) score += utility[s][pairs[x][s]];
          if (score > site_best) {
            site_best = score;
            candidate[i] = x;
          }
        }
        total += site_best;
      }
      if (total > best) {
        best = total;
        founders = candidate;
        choice = transmission;
      }
    }
  }
  calls.paternal = choice & 1;
  calls.maternal = choice >> 1;
  for (int h = 0; h < 4; ++h) {
    calls.paths[h].resize(n);
    for (int i = 0; i < n; ++i) calls.paths[h][i] = '0' + ((founders[i] >> h) & 1);
  }
}

}  // namespace

std::vector<Pair> Graph::Evidence(const std::vector<Noise>& noise) {
  auto sequence = [&](unsigned label) {
    std::string bases;
    for (auto* node = sequences_[label]; node; node = node->Successor(label)) {
      bases.push_back(static_cast<char>(decoder_[node->code]));
    }
    return bases;
  };
  const std::array<std::string, 2> templates{sequence(0), sequence(1)};
  std::vector<Pair> evidence;
  evidence.reserve(noise.size());
  for (unsigned i = 0; i < noise.size(); ++i) {
    const auto observed = sequence(i + 2);
    const double log0 = SequenceLikelihood(templates[0], observed, noise[i]);
    const double log1 = SequenceLikelihood(templates[1], observed, noise[i]);
    const double maximum = std::max(log0, log1);
    if (maximum == kImpossible) {
      evidence.push_back({0.5, 0.5});
      continue;
    }
    const double p0 = std::exp(log0 - maximum);
    const double p1 = std::exp(log1 - maximum);
    const double alias = noise[i].alias;
    evidence.push_back({((1 - alias) * p0 + alias * p1) / (p0 + p1),
        ((1 - alias) * p1 + alias * p0) / (p0 + p1)});
  }
  return evidence;
}

Calls Graph::Resolve(const std::vector<double>& freq, const std::vector<Fragment>& reads) {
  const int n = freq.size();
  const auto assays = MakeAssays(freq, reads);
  Posterior posterior(n);
  double total = kImpossible;
  for (int transmission = 0; transmission < 4; ++transmission) {
    FamilyChain chain(assays, transmission);
    const double weight = chain.Forward();
    if (weight < total - 24) continue;
    auto conditional = chain.Marginals();
    const double merged = LogSum(total, weight);
    const double a = std::exp(total - merged);
    const double b = std::exp(weight - merged);
    for (int j = 0; j < n * kSamples; ++j) {
      for (int d = 0; d < 3; ++d) {
        posterior.genotype[j][d] = a * posterior.genotype[j][d] + b * conditional.genotype[j][d];
      }
    }
    for (unsigned j = 0; j < posterior.phase.size(); ++j) {
      auto& moment = posterior.phase[j];
      moment.heterozygous = a * moment.heterozygous + b * conditional.phase[j].heterozygous;
      moment.phase = a * moment.phase + b * conditional.phase[j].phase;
    }
    total = merged;
  }

  Calls calls;
  Decode(posterior, n, calls);
  calls.genotype = std::move(posterior.genotype);
  for (auto& g : calls.genotype) {
    const double sum = g[0] + g[1] + g[2];
    for (double& value : g) value /= sum;
  }
  for (int s = 0; s < kSamples; ++s) {
    for (int i = 0; i < n; ++i) {
      for (int j = i + 1; j < n; ++j) {
        const auto& p = posterior.phase[(s * n + i) * n + j];
        calls.cis.push_back(p.heterozygous > 0 ?
            std::clamp(0.5 + 0.5 * p.phase / p.heterozygous, 0.0, 1.0) : 0.5);
      }
    }
  }
  return calls;
}
}  // namespace spoa
EOF
python3 - <<'PY'
p='src/graph.cpp'
s=open(p).read().replace('const int pair = (code >> (2 * j)) & 3;', 'const int pair = (code >> (2 * (size - 1 - j))) & 3;')
s=s.replace('std::array<Events, 256> current{}, next{};', 'std::array<Events, 256> buffers[2]{};\n    auto* current = buffers[0].data();\n    auto* next = buffers[1].data();').replace('std::fill_n(next.begin(), site.forward.size(), Events{});','std::fill_n(next, site.forward.size(), Events{});')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='src/graph.cpp'
s=open(p).read().replace('#include <limits>\n\nnamespace spoa {','#include <future>\n#include <limits>\n\nnamespace spoa {')
s=s.replace('  const double stay = 1 - flip;\n  for (int base', '  if (flip == 0) return;\n  for (int base')
s=s.replace('      values[j] = stay * a + flip * b;\n      values[j + Stride] = flip * a + stay * b;', '      const double shift = flip * (b - a);\n      values[j] = a + shift;\n      values[j + Stride] = b - shift;')
s=s.replace('Orientations Switch(Orientations values', 'inline Orientations Switch(Orientations values')
s=s.replace('  FamilyChain(const Assays& assays, int transmission)\n      : assays_(assays), sites_(assays.span.size()) {\n    for (int x = 0; x < kFounders; ++x) pairs_[x] = Chromosomes(x, transmission);\n  }\n\n  double Forward() {','  explicit FamilyChain(const Assays& assays)\n      : assays_(assays), sites_(assays.span.size()) {}\n\n  double Forward(int transmission) {\n    for (int x = 0; x < kFounders; ++x) pairs_[x] = Chromosomes(x, transmission);')
s=s.replace('      site.forward.resize(site.keep_previous ? 256 : 16);','      site.forward.assign(site.keep_previous ? 256 : 16, Orientations{});')
s=s.replace('      site.scale = 1 / sum;', '      if (!(sum > 0) || !std::isfinite(sum)) return kImpossible;\n      site.scale = 1 / sum;')
s=s.replace('      auto& previous = sites_[i - 1];\n      previous.backward.resize', '      auto& previous = sites_[i - 1];\n      site.edges.clear();\n      site.sources.clear();\n      previous.backward.resize')
s=s.replace('          if (mass > 2e-8) site.edges.push_back(edge);', '          const double cutoff = n <= 6 ? 1e-12 : 4e-8;\n          if (mass > cutoff) site.edges.push_back(edge);')
s=s.replace('      for (int first = 0; first < n - 1; ++first) PairMoments(s, first, result);', '      for (int first = 0; first < n - 1; ++first) {\n        if (result.genotype[s * n + first][1] > 1e-10) PairMoments(s, first, result);\n      }')
anchor='void Decode(const Posterior& posterior, int n, Calls& calls) {'
s=s.replace(anchor,'''double Infer(const Assays& assays, int begin, int end, Posterior& posterior) {
  FamilyChain chain(assays);
  double total = kImpossible;
  for (int transmission = begin; transmission < end; ++transmission) {
    const double weight = chain.Forward(transmission);
    if (weight == kImpossible || weight < total - 24) continue;
    auto conditional = chain.Marginals();
    const double merged = LogSum(total, weight);
    const double a = std::exp(total - merged);
    const double b = std::exp(weight - merged);
    for (unsigned j = 0; j < posterior.genotype.size(); ++j) {
      for (int d = 0; d < 3; ++d) {
        posterior.genotype[j][d] = a * posterior.genotype[j][d] + b * conditional.genotype[j][d];
      }
    }
    for (unsigned j = 0; j < posterior.phase.size(); ++j) {
      auto& moment = posterior.phase[j];
      moment.heterozygous = a * moment.heterozygous + b * conditional.phase[j].heterozygous;
      moment.phase = a * moment.phase + b * conditional.phase[j].phase;
    }
    total = merged;
  }
  return total;
}

bool IsUsable(const Posterior& posterior) {
  for (const auto& g : posterior.genotype) {
    if (!(std::abs(g[0] + g[1] + g[2] - 1) < 1e-6)) return false;
  }
  for (const auto& p : posterior.phase) {
    if (!std::isfinite(p.phase) || !std::isfinite(p.heterozygous)) return false;
  }
  return true;
}

void Merge(Posterior& into, const Posterior& other, double a, double b) {
  for (unsigned j = 0; j < into.genotype.size(); ++j) {
    for (int d = 0; d < 3; ++d) {
      into.genotype[j][d] = a * into.genotype[j][d] + b * other.genotype[j][d];
    }
  }
  for (unsigned j = 0; j < into.phase.size(); ++j) {
    auto& moment = into.phase[j];
    moment.heterozygous = a * moment.heterozygous + b * other.phase[j].heterozygous;
    moment.phase = a * moment.phase + b * other.phase[j].phase;
  }
}

'''+anchor)
start=s.index('  const auto assays = MakeAssays(freq, reads);',s.index('Calls Graph::Resolve'))
end=s.index('\n  Calls calls;',start)
s=s[:start]+'''  auto assays = MakeAssays(freq, reads);
  Posterior posterior(n);
  const int wide = std::count(assays.span.begin(), assays.span.end(), 2);
  if (n >= 8 && wide >= 4) {
    Posterior other(n);
    auto task = std::async(std::launch::async, [&] { return Infer(assays, 2, 4, other); });
    const double left = Infer(assays, 0, 2, posterior);
    const double right = task.get();
    const double total = LogSum(left, right);
    if (total != kImpossible) {
      Merge(posterior, other, std::exp(left - total), std::exp(right - total));
    }
  } else {
    Infer(assays, 0, 4, posterior);
  }

  // Extreme counts with deterministic phase transitions can take some
  // posterior messages outside binary64's representable range.
  if (!IsUsable(posterior)) {
    for (auto& flips : assays.flip) {
      for (double& flip : flips) flip = std::max(flip, 1e-8);
    }
    for (auto& site : assays.likelihood) {
      for (auto& sample : site) {
        for (auto& entry : sample) {
          for (double& value : entry) value = std::max(value, 1e-18);
        }
      }
    }
    posterior = Posterior(n);
    Infer(assays, 0, 4, posterior);
  }
''' +s[end:]
# Share the weighted-sum operation between serial and concurrent inference.
a=s.index('void Merge(')
b=s.index('void Decode(',a)
merge=s[a:b]
s=s[:a]+s[b:]
a=s.index('double Infer(')
s=s[:a]+merge+s[a:]
a=s.index('    for (unsigned j = 0; j < posterior.genotype.size();',s.index('double Infer('))
b=s.index('    total = merged;',a)
s=s[:a]+'    Merge(posterior, conditional, a, b);\n'+s[b:]
open(p,'w').write(s)
PY
python3 - <<'PY'
p='src/graph.cpp'
s=open(p).read().replace('  if (flip == 0) return;\n  for (int base','  const double stay = 1 - flip;\n  for (int base').replace('      const double shift = flip * (b - a);\n      values[j] = a + shift;\n      values[j + Stride] = b - shift;', '      values[j] = stay * a + flip * b;\n      values[j + Stride] = flip * a + stay * b;').replace('inline Orientations Switch(', 'Orientations Switch(')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='src/graph.cpp'
s=open(p).read()
s=s.replace('using Orientations = std::array<double, kOrientations>;', 'template<typename Real>\nusing OrientationVector = std::array<Real, kOrientations>;\nusing Orientations = OrientationVector<double>;')
s=s.replace('template<int Stride>\nvoid SwitchBit(Orientations& values, double flip) {\n  const double stay = 1 - flip;', 'template<int Stride, typename Real>\nvoid SwitchBit(OrientationVector<Real>& values, Real flip) {\n  const Real stay = 1 - flip;')
s=s.replace('      const double a = values[j];\n      const double b = values[j + Stride];', '      const Real a = values[j];\n      const Real b = values[j + Stride];')
s=s.replace('Orientations Switch(Orientations values, const PhaseFlips& flip) {','template<typename Real>\nOrientationVector<Real> Switch(OrientationVector<Real> values, const PhaseFlips& flip) {')
for i,k in enumerate([1,2,4,8]):
 s=s.replace(f'SwitchBit<{k}>(values, flip[{i}]);',f'SwitchBit<{k}>(values, static_cast<Real>(flip[{i}]));')
s=s.replace('void AddProduct(Orientations& to, const Orientations& from, const Orientations& weight) {','template<typename Real>\nvoid AddProduct(OrientationVector<Real>& to, const OrientationVector<Real>& from,\n                const OrientationVector<Real>& weight) {')
s=s.replace('double Dot(const Orientations& a, const Orientations& b) {\n  double sum = 0;', 'template<typename Real>\nReal Dot(const OrientationVector<Real>& a, const OrientationVector<Real>& b) {\n  Real sum = 0;')
s=s.replace('  std::vector<Orientations> emission;', '  std::vector<Orientations> emission;\n  std::vector<OrientationVector<float>> pair_emission, pair_backward;')
s=s.replace('    for (int s = 0; s < kSamples; ++s) {\n      for (int first = 0; first < n - 1; ++first) {\n        if (result.genotype[s * n + first][1] > 1e-10) PairMoments(s, first, result);', '''    // Pair messages are bounded by the forward messages. When the adjoint
    // and the rescaled emissions are moderate, single precision suffices
    // for this pass and allows wider SIMD operations.
    const bool use_float = n > 6 && PreparePairTables();
    for (int s = 0; s < kSamples; ++s) {
      for (int first = 0; first < n - 1; ++first) {
        if (result.genotype[s * n + first][1] <= 1e-10) continue;
        if (use_float) {
          PairMoments<float>(s, first, result);
        } else {
          PairMoments<double>(s, first, result);
        }''')
s=s.replace('  void PairMoments(int sample, int first, Posterior& result) const {','''  bool PreparePairTables() {
    for (unsigned i = 1; i < sites_.size(); ++i) {
      auto& site = sites_[i];
      site.pair_emission.resize(site.emission.size());
      site.pair_backward.resize(site.backward.size());
      for (unsigned edge : site.edges) {
        const unsigned j = EmissionIndex(site, edge);
        for (int z = 0; z < kOrientations; ++z) {
          const double weight = site.emission[j][z];
          if (weight > 1e12) return false;
          site.pair_emission[j][z] = weight;
        }
      }
      for (unsigned j = 0; j < site.backward.size(); ++j) {
        for (int z = 0; z < kOrientations; ++z) {
          const double weight = site.backward[j][z];
          if (weight > 1e12) return false;
          site.pair_backward[j][z] = weight;
        }
      }
    }
    return true;
  }

  template<typename Real>
  void PairMoments(int sample, int first, Posterior& result) const {''')
s=s.replace('      std::array<Orientations, 2> origin;', '      std::array<OrientationVector<Real>, 2> origin;')
s=s.replace('      if (Phase(pair)) current[state].origin[Second(pair)] = start.forward[state];','''      if (Phase(pair)) {
        for (int z = 0; z < kOrientations; ++z) {
          current[state].origin[Second(pair)][z] = start.forward[state][z];
        }
      }''')
s=s.replace('      auto edge_it = site.edges.begin();','''      const auto& emission = [&]() -> const std::vector<OrientationVector<Real>>& {
        if constexpr (std::is_same_v<Real, float>) return site.pair_emission;
        else return site.emission;
      }();
      const auto& adjoint = [&]() -> const std::vector<OrientationVector<Real>>& {
        if constexpr (std::is_same_v<Real, float>) return site.pair_backward;
        else return site.backward;
      }();
      auto edge_it = site.edges.begin();''')
s=s.replace('          const auto& weights = site.emission[EmissionIndex(site, edge)];\n          AddProduct(destination', '          const auto& weights = emission[EmissionIndex(site, edge)];\n          AddProduct(destination')
s=s.replace('        const auto& backward = site.backward[state];','        const auto& backward = adjoint[state];')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='src/graph.cpp'
s=open(p).read().replace('#include <limits>\n\nnamespace spoa {','#include <limits>\n#include <type_traits>\n\nnamespace spoa {')
s=s.replace('std::log(noise.gap / (2 * (aligned + 1) * (insertion ? 4 : 1)))','std::log(noise.gap) - std::log(2 * (aligned + 1) * (insertion ? 4 : 1))')
start=s.index('void Decode(')
new='''void RefinePhase(const Posterior& posterior, int transmission, std::vector<int>& founders) {
  const int n = founders.size();
  std::array<SamplePairs, kFounders> pairs;
  for (int x = 0; x < kFounders; ++x) pairs[x] = Chromosomes(x, transmission);

  // With the genotypes fixed, the squared phase agreement of a call is
  // determined by the pair moments. Improve this agreement jointly for
  // the four samples over founder assignments with the same dosage.
  for (int sweep = 0; sweep < 4; ++sweep) {
    bool changed = false;
    for (int i = 0; i < n; ++i) {
      std::array<double, kSamples> agreement{};
      std::array<int, kSamples> dosage{};
      for (int s = 0; s < kSamples; ++s) {
        dosage[s] = Dose(pairs[founders[i]][s]);
        if (dosage[s] != 1) continue;
        for (int j = 0; j < n; ++j) {
          if (j == i) continue;
          const auto& moment = posterior.phase[(s * n + std::min(i, j)) * n + std::max(i, j)];
          agreement[s] += moment.phase * Phase(pairs[founders[j]][s]);
        }
      }
      auto score = [&](int x) {
        double value = 0;
        for (int s = 0; s < kSamples; ++s) {
          if (Dose(pairs[x][s]) != dosage[s]) return kImpossible;
          value += agreement[s] * Phase(pairs[x][s]);
        }
        return value;
      };
      int best = founders[i];
      double maximum = score(best);
      for (int x = 0; x < kFounders; ++x) {
        const double value = score(x);
        if (value > maximum + 1e-12) {
          best = x;
          maximum = value;
        }
      }
      changed |= best != founders[i];
      founders[i] = best;
    }
    if (!changed) break;
  }
}

'''
s=s[:start]+new+s[start:]
s=s.replace('  calls.paternal = choice & 1;', '  RefinePhase(posterior, choice, founders);\n  calls.paternal = choice & 1;')
open(p,'w').write(s)
PY
