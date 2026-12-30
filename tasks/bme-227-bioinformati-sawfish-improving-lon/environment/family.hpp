#pragma once
#include <array>
#include <vector>
namespace spoa {
using Pair = std::array<double,2>;
struct Depth {
  double exposure, flip;
  std::array<int,2> count;
};
struct Interval {
  int change;
  double retention, leakage;
  std::array<Depth,4> sample; // final visit for sample 2
  std::array<std::array<int,2>,2> earlier{}; // sample 2 at visits 0 and 1
};
struct Fragment {
  int sample;
  int visit = 2;
  double split; // probability of independent local origins
  std::vector<int> sites;
  std::vector<Pair> evidence;
  int tag;
  double tag_error;
  std::vector<Interval> panel; // populated only on the first fragment
};
struct Calls {
  // four founder paths and child 1 transmissions relative to child 0
  std::array<std::string,4> paths;
  int paternal = 0, maternal = 0;
  std::vector<std::array<double,3>> genotype;
  std::vector<double> cis;
  // Site-major. Four tract masses then four signed joint contrasts.
  std::array<std::array<double,8>,16> mosaic{};
};
struct Noise {
  double alias, substitution, gap;
  int anchor; // 0 complete, +k leftmost k, -k rightmost k
};
}
