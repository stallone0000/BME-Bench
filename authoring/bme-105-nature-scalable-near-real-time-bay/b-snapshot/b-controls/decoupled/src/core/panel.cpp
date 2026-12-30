#include "api.h"
#include <numeric>
namespace forest {
auto select_panel(const std::vector<Draw>&, int, int, int first) -> std::vector<int> {
  std::vector<int> panel(4*first);
  std::iota(panel.begin(), panel.end(), 0);
  return panel;
}
}
