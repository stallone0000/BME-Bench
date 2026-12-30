#include "api.h"
#include <numeric>
namespace forest {
auto select_panel(const std::vector<Draw>& draws, int, int, int first) -> std::vector<int> {
  std::vector<int> ids(draws.size());
  std::iota(ids.begin(),ids.end(),0);
  std::stable_sort(ids.begin(),ids.end(),[&](int i,int j){
      return draws[i].log_ratio>draws[j].log_ratio;
  });
  ids.resize(4*first);
  return ids;
}
}
