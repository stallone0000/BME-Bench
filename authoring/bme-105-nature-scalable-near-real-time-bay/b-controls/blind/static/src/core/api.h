#pragma once
#include "tree.h"
#include "generic_tree_prober.h"

namespace forest {
using Groups = std::vector<std::vector<int>>;
using Row = std::vector<double>;
inline Row display_weights;  // Optional concatenated prefix weights, in panel order.
struct Draw {
  double log_ratio;
  Row joint;
};
auto log_prior(const Phylo_tree&, const Pop_model*) -> double;
auto correction(const Phylo_tree& tree, const Pop_model& source, const Pop_model& target) -> double;
auto make_bundles(const Phylo_tree& tree, const Groups& groups, int root_state)
    -> std::vector<Bundle_event>;
auto select_panel(const std::vector<Draw>& draws, int bundles, int probes, int first)
    -> std::vector<int>;
}
