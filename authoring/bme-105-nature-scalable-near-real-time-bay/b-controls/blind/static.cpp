#include "api.h"
#include <numeric>
namespace forest {
auto select_panel(const std::vector<Draw>& d,int,int,int f)->std::vector<int>{
 std::vector<int> id(d.size());
 std::iota(id.begin(),id.end(),0);
 std::stable_sort(id.begin(),id.end(),[&](int a,int b){return d[a].log_ratio>d[b].log_ratio;});
 id.resize(4*f);
 return id;
}
}
