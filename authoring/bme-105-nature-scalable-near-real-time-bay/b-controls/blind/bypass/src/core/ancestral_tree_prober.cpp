#include "api.h"
#include <limits>
#include <unordered_map>
namespace forest {
auto make_bundles(const Phylo_tree& tree, const Groups& groups, int root_state)
    -> std::vector<Bundle_event> {
  std::vector<int> marked_ancestors;
  for (const auto& group : groups) marked_ancestors.push_back(tree.at(group.front()).parent);
  auto k = static_cast<int>(std::ssize(marked_ancestors));

  auto cma_index_of = std::unordered_map<int,int>{};
  for (auto i = 0; i != k; ++i) {
    cma_index_of.try_emplace(marked_ancestors[i], i);
  }

  auto bundle_events = std::vector<Bundle_event>{};
  auto cma_stack = std::vector<std::pair<int, Node_index>>{};
  cma_stack.push_back({k, k_no_node});
  for (const auto& [node, children_so_far] : traversal(tree)) {
    if (children_so_far == 0) {

      auto parent = tree.at(node).parent;

      auto [cur_bundle, _] = cma_stack.back();
      auto t_parent = (node == tree.root) ? -std::numeric_limits<double>::infinity() : tree.at(parent).t;
      bundle_events.push_back({ .t = t_parent, .adding = true, .target_bundle = 2*cur_bundle+root_state });
      bundle_events.push_back({ .t = tree.at(node).t, .adding = false, .target_bundle = 2*cur_bundle+root_state });

      if (auto it = cma_index_of.find(node); it != cma_index_of.end()) {
        auto new_bundle = it->second;
        cma_stack.push_back({new_bundle, node});
      }
    }

    if (children_so_far == std::ssize(tree.at(node).children)) {

      auto [_, bundle_start_node] = cma_stack.back();
      if (bundle_start_node == node) {

        cma_stack.pop_back();
      }
    }
  }

  return bundle_events;
}
}
