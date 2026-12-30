from pathlib import Path
import re
here=Path(__file__).resolve().parent
src=here/'upstream-repo/core'
dst=here.parents[1]/'tasks'/here.name/'environment/core'
def read(f):
    return (src/f).read_text()
def lines(f,*bounds):
    return ''.join(''.join(read(f).splitlines(True)[a-1:b]) for a,b in bounds)
def save(f,s):
    s=re.sub(r'absl::StrFormat\(.*?\)\);','"Invalid argument");',s,flags=re.S)
    s=re.sub(r'CHECK\(false\) << .*?;', 'throw std::invalid_argument("unknown curve");', s)
    for op,token in [('EQ','=='),('NE','!='),('LE','<='),('GE','>='),('GT','>'),('LT','<')]:
        s=re.sub(r'CHECK_'+op+r'\((.*?), (.*?)\);',r'CHECK(\1 '+token+r' \2);',s)
    s=s.replace('CHECK(', 'assert(').replace('delphy','forest').replace('DELPHY','FOREST')
    s=re.sub(r'//.*','',s)
    s=re.sub(r'\n{3,}','\n\n','\n'.join(z.rstrip() for z in s.splitlines()))
    (dst/f).write_text(s.strip()+'\n')
(dst.parent/'LICENSE').write_text((src.parent/'LICENSE').read_text())
tree=lines('tree.h',(20,42),(86,100),(195,275))
tree=tree.replace('cppcoro::generator<detail::Node_visitation>', 'std::vector<detail::Node_visitation>').replace('if (std::ssize(tree) == 0) { co_return; }','std::vector<detail::Node_visitation> order;\n  if (tree.empty()) return order;').replace('co_yield detail::Node_visitation{node, children_so_far};','order.push_back({node, children_so_far});')
tree=tree[:tree.rfind('}')]+'''  return order;
}
struct Phylo_node : Node<std::vector<int>> {
  double t{};
  bool missing{};
  std::vector<double> flips;
};
using Phylo_tree = Tree<Phylo_node>;
}
'''
save('tree.h','#pragma once\n#include <stack>\n#include <vector>\n#include <utility>\n'+tree)
ph=lines('pop_model.h',(10,32),(141,220))
ph=read('pop_model.h').split('  // Debug printing')[0].split('namespace delphy {')[1]
ph='''#pragma once
#include <algorithm>
#include <cmath>
#include <vector>
namespace forest {
'''+ph+'};\nclass Skygrid_pop_model : public Pop_model {'+read('pop_model.h').split('class Skygrid_pop_model : public Pop_model {')[1].split('  // Log-space value')[0]+'''
  auto log_N(double t) const -> double;
  auto interval_containing_t(double t) const -> int;
 private:
  std::vector<double> x_, gamma_, minus_gamma_;
  Type type_;
  auto log_int_N_core(double a, double b, const std::vector<double>& gamma_eff) const -> double;
};
}
'''
save('pop_model.h',ph)
save('pop_model.cpp','''#include "pop_model.h"
#include <cassert>
#include <limits>
#include <stdexcept>
namespace forest {
'''+lines('pop_model.cpp',(148,206),(248,333),(526,533),(552,562))+'}\n')
save('generic_tree_prober.h',read('generic_tree_prober.h').split('// Helper')[0]+'}\n#endif\n')
g=read('generic_tree_prober.cpp').split('auto make_uniform_probe_times')[0]
g=g[:g.index('#include <absl')]+'''#include <cassert>
namespace estd {
template<class... Ts> struct overloaded : Ts... { using Ts::operator()...; };
}
'''+g[g.index('namespace delphy {'):]
g=g[:g.index('  struct Coal_rate_change')]+g[g.index('  using Event_data'):].replace(', Coal_rate_change>', '>')
g=g[:g.index('  // Approximate')]+g[g.index('  // Sort events'):]
g=g[:g.index('        [&](const Coal_rate_change')].rstrip().rstrip(',')+'\n'+g[g.index('    }, next_event.data);'):]
g=g.replace('auto dt = next_event.t - t;', 'auto exposure = std::isinf(t) ? -t : pop_model.intensity_integral(t, next_event.t);').replace('-k * coal_rate * dt','-k * exposure')
save('generic_tree_prober.cpp',g+'}\n')
coal='''#include "api.h"
#include <cassert>
#include <limits>
namespace forest {
auto log_prior(const Phylo_tree& tree, const Pop_model* pop_model_) -> double {
  std::vector<double> coalescence_times_, tip_times_;
  for (const auto& n : tree.nodes)
    (n.is_tip() ? tip_times_ : coalescence_times_).push_back(n.t);
  std::ranges::sort(coalescence_times_);
  std::ranges::sort(tip_times_);
'''+lines('coalescent.cpp',(51,92))+'''
auto correction(const Phylo_tree&, const Pop_model&, const Pop_model&) -> double {
  return 0.0;
}
}
'''
save('coalescent.cpp',coal)
anc='''#include "api.h"
#include <limits>
#include <unordered_map>
namespace forest {
auto make_bundles(const Phylo_tree& tree, const Groups& groups, int root_state)
    -> std::vector<Bundle_event> {
  std::vector<int> marked_ancestors;
  for (const auto& group : groups) marked_ancestors.push_back(tree.at(group.front()).parent);
'''+lines('ancestral_tree_prober.cpp',(45,86)).replace('Node_map<int>', 'std::unordered_map<int,int>').replace('= cur_bundle }','= 2*cur_bundle+root_state }')+'''
  return bundle_events;
}
}
'''
save('ancestral_tree_prober.cpp',anc)
