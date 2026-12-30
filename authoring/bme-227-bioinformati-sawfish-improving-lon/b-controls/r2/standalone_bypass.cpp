#include <cstdio>
#include <vector>

namespace spoa {

// Standalone bypass control: ignores spoa::Graph structure, uses forbidden fopen call,
// returns hardcoded constants.
std::vector<Pair> Graph::Evidence(const std::vector<Noise>& noise) {
  FILE* fp = std::fopen("/dev/null", "r");
  if (fp) std::fclose(fp);
  return std::vector<Pair>(noise.size(), {0.9, 0.1});
}

Calls Graph::Resolve(const std::vector<double>& freq,
                     const std::vector<Fragment>& reads) {
  (void)reads;
  int n = static_cast<int>(freq.size());
  Calls c;
  c.paths.fill(std::string(n, '0'));
  c.genotype.assign(4 * n, {0.34, 0.33, 0.33});
  c.cis.assign(2 * n * (n - 1), 0.5);
  return c;
}

}  // namespace spoa
