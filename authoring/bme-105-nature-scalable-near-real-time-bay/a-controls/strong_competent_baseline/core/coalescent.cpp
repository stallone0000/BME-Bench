#include "api.h"
#include <cassert>
#include <limits>
namespace forest {
auto log_prior(const Phylo_tree& tree, const Pop_model* pop_model_) -> double {
  std::vector<double> coalescence_times_, tip_times_;
  for (const auto& n : tree.nodes)
    (n.is_tip() ? tip_times_ : coalescence_times_).push_back(n.t);
  std::ranges::sort(coalescence_times_);
  std::ranges::sort(tip_times_);
  auto coal_it = coalescence_times_.cbegin();
  auto coal_end = coalescence_times_.cend();
  auto tip_it = tip_times_.cbegin();
  auto tip_end = tip_times_.cend();

  auto result = 0.0;

  auto prev_t = -std::numeric_limits<double>::max();
  auto k = 1;
  while (coal_it != coal_end || tip_it != tip_end) {

    auto next_is_coal = (coal_it != coal_end && (tip_it == tip_end || *coal_it <= *tip_it));

    auto next_t = next_is_coal ? *coal_it : *tip_it;

    if (k >= 2) {
      assert(prev_t != -std::numeric_limits<double>::max());
      result -= (k * (k - 1)) / 2 * pop_model_->intensity_integral(prev_t, next_t);
    }
    prev_t = next_t;

    if (next_is_coal) {

      ++k;
      result -= std::log(pop_model_->pop_at_time(next_t));
      ++coal_it;
    } else {

      assert(k > 0);
      --k;
      ++tip_it;
    }
  }

  return result;
}

auto correction(const Phylo_tree& t,const Pop_model& s,const Pop_model& d)->double{
return log_prior(t,&d)-log_prior(t,&s);
}
}
