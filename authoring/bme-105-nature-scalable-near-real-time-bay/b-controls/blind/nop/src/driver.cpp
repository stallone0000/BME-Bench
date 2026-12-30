#include "core/api.h"
#include <iostream>
#include <iomanip>

using namespace forest;

auto main() -> int {
  std::ios::sync_with_stdio(false);
  std::cin.exceptions(std::ios::failbit | std::ios::badbit);
  std::cout << std::setprecision(17);
  int count, tips, labels, times, knots, first;
  std::cin >> count >> tips >> labels >> times >> knots >> first;
  auto read_row = [](int size) {
    Row row(size);
    for (double& x : row) std::cin >> x;
    return row;
  };
  auto probes = read_row(times);
  auto x = read_row(knots);
  Groups groups(labels);
  for (auto& g : groups) {
    int n;
    std::cin >> n;
    g.resize(n);
    for (int& i : g) std::cin >> i;
  }
  int bundles = 2*(labels+1);
  std::vector<Draw> draws;
  for (int d=0; d<count; ++d) {
    int type, state;
    std::cin >> type >> state;
    auto mode = static_cast<Skygrid_pop_model::Type>(type);
    Skygrid_pop_model source(x, read_row(knots), mode);
    Skygrid_pop_model target(x, read_row(knots), mode);
    Phylo_tree tree(2*tips-1);
    for (int i=0; i<tree.size(); ++i) {
      auto& node = tree.at(i);
      int changes;
      std::cin >> node.parent >> node.t >> node.missing >> changes;
      node.flips = read_row(changes);
      if (node.parent == k_no_node) tree.root = i;
      else tree.at_parent_of(i).children.push_back(i);
    }
    auto events = make_bundles(tree, groups, state);
    Draw draw{correction(tree, source, target), Row(times*bundles)};
    generic_probe_tree(events, bundles, target, probes, draw.joint);
    std::cout << draw.log_ratio;
    for (double p : draw.joint) std::cout << ' ' << p;
    std::cout << '\n';
    draws.push_back(std::move(draw));
  }
  auto ids = select_panel(draws, bundles, times, first);
  for (int i : ids) std::cout << i << ' ';
  std::cout << '\n';
  if (display_weights.empty()) {
    for (int k : {first,2*first,4*first})
      display_weights.insert(display_weights.end(),k,1.0/k);
  }
  for (double w : display_weights) std::cout << w << ' ';
  std::cout << '\n';
}
