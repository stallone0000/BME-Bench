#include "generic_tree_prober.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <variant>
#include <vector>

#include <cassert>
namespace estd {
template<class... Ts> struct overloaded : Ts... { using Ts::operator()...; };
}
namespace forest {

auto generic_probe_tree(
    std::span<const Bundle_event> bundle_events,
    int num_bundles,
    const Pop_model& pop_model,
    std::span<const double> probe_times,
    std::span<double> out_results)
    -> void {

  auto num_probe_times = std::ssize(probe_times);
  auto has_finite_probe_time = false;
  for (const auto& t_i : probe_times) {
    if (std::isnan(t_i)) {
      throw std::invalid_argument(
          "Probe times should not be NaN");
    }
    if (not std::isinf(t_i)) {
      has_finite_probe_time = true;
    }
  }
  if (not probe_times.empty() && not has_finite_probe_time) {
    throw std::invalid_argument(
        "At least one probe time should be finite");
  }
  if (not std::ranges::is_sorted(probe_times)) {
    throw std::invalid_argument("Invalid argument");
  }
  if (num_bundles < 0) {
    throw std::invalid_argument("Invalid argument");
  }
  for (const auto& be : bundle_events) {
    if (be.target_bundle < 0 || be.target_bundle >= num_bundles) {
      throw std::invalid_argument("Invalid argument");
    }
    if (std::isnan(be.t)) {
      throw std::invalid_argument(
          "Event times should not be NaN");
    }
  }
  if (std::ssize(out_results) != (num_bundles * num_probe_times)) {
    throw std::invalid_argument("Invalid argument");
  }

  if (num_bundles * num_probe_times == 0) {
    return;
  }

  struct Add_to_bundle {
    int b;
  };
  struct Remove_from_bundle {
    int b;
  };
  struct Cross_probe {};
  using Event_data = std::variant<Add_to_bundle, Remove_from_bundle, Cross_probe>;
  struct Event {
    double t;
    Event_data data;
  };
  auto events = std::vector<Event>{};

  for (auto i = 0; i != std::ssize(probe_times); ++i) {
    events.push_back({probe_times[i], Cross_probe{}});
  }
  for (const auto& e : bundle_events) {
    if (e.adding) {
      events.push_back({e.t, Add_to_bundle{e.target_bundle}});
    } else {
      events.push_back({e.t, Remove_from_bundle{e.target_bundle}});
    }
  }

  auto last_probe_time = probe_times.back();
  std::erase_if(events, [last_probe_time](const auto& e) { return e.t > last_probe_time; });

  std::sort(events.begin(), events.end(), [](const Event& a, const Event& b) {

    if (a.t < b.t) { return true; }
    if (a.t > b.t) { return false; }

    static_assert(std::is_same_v<std::variant_alternative_t<0, Event_data>, Add_to_bundle>);
    static_assert(std::is_same_v<std::variant_alternative_t<1, Event_data>, Remove_from_bundle>);
    return a.data.index() < b.data.index();
  });

  struct Active_bundle_info {
    int b;
    int k_b;
    double p_attach_b;
  };
  auto p_no_attach = 1.0;
  auto active_bundles = std::vector<Active_bundle_info>{};
  auto bundle_2_active_bundle = std::vector<int>(num_bundles, -1);
  auto num_active_branches = 0;

  auto t = events.front().t;
  auto cur_probe_index = 0;
  for (const auto& next_event : events) {

    if (next_event.t > t) {
      assert(num_active_branches >= 0);
      if (num_active_branches > 0) {

        auto k = static_cast<double>(num_active_branches);
        auto one_over_k = 1.0 / k;
        auto exposure = std::isinf(t) ? -t : pop_model.intensity_integral(t, next_event.t);
        auto p_attach_dt = -std::expm1(-k * exposure);
        p_no_attach -= p_attach_dt * p_no_attach;
        for (auto& active_bundle : active_bundles) {
          auto k_b = active_bundle.k_b;
          assert(k_b >= 0);
          active_bundle.p_attach_b += p_attach_dt * (k_b * one_over_k - active_bundle.p_attach_b);

        }
      }
    }

    t = next_event.t;
    std::visit(estd::overloaded{

        [&](const Add_to_bundle& e) {
          auto active_bundle = bundle_2_active_bundle[e.b];
          if (active_bundle == -1) {
            active_bundle = std::ssize(active_bundles);
            bundle_2_active_bundle[e.b] = active_bundle;
            active_bundles.push_back(Active_bundle_info{ .b = e.b, .k_b = 0, .p_attach_b = 0.0 });
          }
          ++active_bundles[active_bundle].k_b;
          ++num_active_branches;
        },
        [&](const Remove_from_bundle& e) {
          auto active_bundle = bundle_2_active_bundle[e.b];
          assert(active_bundle >= 0);
          assert(active_bundle < std::ssize(active_bundles));
          assert(active_bundles[active_bundle].k_b > 0);
          --active_bundles[active_bundle].k_b;
          --num_active_branches;

        },

        [&](const Cross_probe&) {

          for (auto b = 0; b != num_bundles; ++b) {
            auto p = cur_probe_index == 0 ? 0.0 : out_results[b * num_probe_times + cur_probe_index-1];
            out_results[b * num_probe_times + cur_probe_index] = p_no_attach * p;
          }
          for (const auto& active_bundle : active_bundles) {
            out_results[active_bundle.b * num_probe_times + cur_probe_index] += active_bundle.p_attach_b;
          }

          for (const auto& active_bundle : active_bundles) {
            bundle_2_active_bundle[active_bundle.b] = -1;
          }
          std::erase_if(active_bundles, [](const auto& active_bundle) { return active_bundle.k_b == 0; });
          for (auto ab = 0; ab != std::ssize(active_bundles); ++ab) {
            bundle_2_active_bundle[active_bundles[ab].b] = ab;
          }

          p_no_attach = 1.0;
          for (auto& active_bundle : active_bundles) {
            active_bundle.p_attach_b = 0.0;
          }
          ++cur_probe_index;
        }
    }, next_event.data);
  }

  assert(cur_probe_index == num_probe_times);
}

}
