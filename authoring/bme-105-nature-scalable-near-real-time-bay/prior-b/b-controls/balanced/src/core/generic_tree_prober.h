#ifndef FOREST_GENERIC_TREE_PROBER_H_
#define FOREST_GENERIC_TREE_PROBER_H_

#include <span>

#include "pop_model.h"

namespace forest {

struct Bundle_event {
  double t;
  bool adding;
  int target_bundle;
};

auto generic_probe_tree(
    std::span<const Bundle_event> bundle_events,
    int num_bundles,
    const Pop_model& pop_model,
    std::span<const double> probe_times,
    std::span<double> out_results)
    -> void;

}
#endif
