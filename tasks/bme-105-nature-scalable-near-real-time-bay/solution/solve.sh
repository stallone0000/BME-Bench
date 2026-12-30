#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd /workspace
python3 - <<'PY'
from pathlib import Path
p = Path('core/coalescent.cpp')
s = p.read_text().split('auto correction(')[0]
p.write_text(s+"""auto correction(const Phylo_tree& tree, const Pop_model& source, const Pop_model& target) -> double {
  return log_prior(tree, &target) - log_prior(tree, &source);
}
}
""")
p = Path('core/ancestral_tree_prober.cpp')
s = p.read_text()
start = s.index('  std::vector<int> marked_ancestors;')
end = s.index('  auto k =',start)
s = s[:start]+"""  // The marks are on the original tree, even when a defining tip is blank.
  std::vector<int> marked_ancestors;
  for (const auto& group : groups) {
    std::vector<int> visits(tree.size());
    int mark = -1;
    for (int tip : group) {
      for (int v=tip; v!=-1; v=tree.at(v).parent) {
        if (++visits[v] == std::ssize(group)) {
          mark = v;
          break;
        }
      }
    }
    marked_ancestors.push_back(mark);
  }
  std::vector<int> state(tree.size(),root_state);
"""+s[end:]
start = s.index('      bundle_events.push_back')
end = s.index('      if (auto it',start)
s = s[:start]+"""      auto& bit = state[node];
      if (parent!=-1) bit = state[parent];
      if (tree.at(node).missing) bit = -1;
      if (bit>=0) {
        auto segment = [&](double lo, double hi) {
          auto b = 2*cur_bundle+bit;
          bundle_events.push_back({lo,true,b});
          bundle_events.push_back({hi,false,b});
        };
        for (double t : tree.at(node).flips) {
          segment(t_parent,t);
          t_parent = t;
          bit ^= 1;
        }
        segment(t_parent,tree.at(node).t);
      }

"""+s[end:]
p.write_text(s)
PY
cp "$here/panel.cpp" core/panel.cpp
