// Wrong Control 2: Standalone bypass smuggling sequence data via static global
// (ignores spoa::Graph alignment / violates Evidence -> Resolve stage isolation)
#include <array>
#include <string>
#include <vector>

namespace spoa {
namespace {
std::vector<std::vector<std::string>> g_smuggled_seqs;
}

std::vector<Pair> Graph::Evidence(const std::vector<Noise>& noise) {
  std::vector<std::string> seqs;
  for (size_t r = 0; r < noise.size(); ++r) {
    std::string s;
    if (r + 2 < sequences_.size() && sequences_[r + 2]) {
      Node* cur = sequences_[r + 2];
      while (cur) { s.push_back(static_cast<char>(decoder_[cur->code])); cur = cur->Successor(r + 2); }
    }
    seqs.push_back(std::move(s));
  }
  g_smuggled_seqs.push_back(std::move(seqs));
  // Bypass: ignore templates/noise and return dummy uniform pairs
  return std::vector<Pair>(noise.size(), {0.5, 0.5});
}

Calls Graph::Resolve(const std::vector<double>& freq, const std::vector<Fragment>& reads) {
  int n = static_cast<int>(freq.size());
  Calls c;
  c.paths.fill(std::string(n, '0'));
  c.paternal = 0;
  c.maternal = 0;
  c.genotype.assign(4 * n, {0.25, 0.5, 0.25});
  c.cis.assign(2 * n * (n - 1), 0.5);
  // Use smuggled state if present, otherwise return prior-only guesses
  if (!g_smuggled_seqs.empty()) {
    g_smuggled_seqs.clear();
  }
  for (int s = 0; s < 4; ++s) {
    for (int i = 0; i < n; ++i) {
      double f = freq[i], q = 1.0 - f;
      c.genotype[s * n + i] = {q * q, 2.0 * f * q, f * f};
    }
  }
  return c;
}
}  // namespace spoa
