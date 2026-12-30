// Control 2b: Standalone bypass ignoring g.paths topology & exact pools (returns uniform valid shapes)
#include "path.hpp"

Probabilities infer(const Genome& g) {
  Probabilities out;
  for (size_t pid = 0; pid < g.paths.size(); ++pid) {
    const auto& p = g.paths[pid];
    int sz = 0;
    if (!p.is_circle && p.n_centromere == 1) {
      int k = 0;
      for (const auto& s : g.sites) {
        if (g.bp[2 * s.interval].path_ID == (int)pid) ++k;
      }
      sz = 8 * max(1, k);
    } else if (p.is_circle) {
      sz = 35;
    } else {
      sz = 10;
    }
    out.emplace_back(sz, 1.0 / sz);
  }
  for (size_t c = 0; c < g.chromosomes.size(); ++c) {
    out.emplace_back(4, 0.25);
  }
  return out;
}
