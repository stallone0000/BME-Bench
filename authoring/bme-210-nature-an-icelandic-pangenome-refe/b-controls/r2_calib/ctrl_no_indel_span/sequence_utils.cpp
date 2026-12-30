/*!
 * @file sequence_utils.hpp
 * @brief Implements various functions for operating on sequences.
 */

#include "sequence_utils.hpp"

#include <algorithm>
#include <string>
#include <string_view>
#include <vector>



namespace panel
{
template <typename Tstring>
std::string get_reverse_complement(Tstring const & fwd)
{
  std::string rev(fwd.size(), '\0');
  std::transform(fwd.rbegin(), fwd.rend(), rev.begin(),
                 complement); // reverse complement
  return rev;
}

template <typename Tstring1, typename Tstring2>
int count_prefix_mismatches(Tstring1 const & s1, Tstring2 const & s2)
{
  int const min_size = std::min(s1.size(), s2.size());
  int count{0};

  for (int i{0}; i < min_size; ++i)
    count += (s1[i] != s2[i] && isACGT(s1[i]) && isACGT(s2[i]));

  return count;
}

template <typename Tstring1, typename Tstring2>
int count_prefix_mismatches_s2rev(Tstring1 const & s1, Tstring2 const & s2)
{
  int const min_size = std::min(s1.size(), s2.size());
  int count{0};

  for (int i{0}; i < min_size; ++i)
  {
    int j = s2.size() - 1 - i;
    count += (s1[i] != complement(s2[j]) && isACGT(s1[i]) && isACGT(s2[j]));
  }

  return count;
}

template std::string get_reverse_complement<std::string>(std::string const & fwd);
template std::string get_reverse_complement<std::string_view>(std::string_view const & fwd);

template int count_prefix_mismatches(std::string const & s1, std::string const & s2);
template int count_prefix_mismatches(std::string_view const & s1, std::string const & s2);
template int count_prefix_mismatches(std::string const & s1, std::string_view const & s2);
template int count_prefix_mismatches(std::string_view const & s1, std::string_view const & s2);

template int count_prefix_mismatches_s2rev(std::string const & s1, std::string const & s2);
template int count_prefix_mismatches_s2rev(std::string_view const & s1, std::string const & s2);
template int count_prefix_mismatches_s2rev(std::string const & s1, std::string_view const & s2);
template int count_prefix_mismatches_s2rev(std::string_view const & s1, std::string_view const & s2);
} // namespace panel

#include "kernel.hpp"
#include <cmath>

namespace panel {
// Strong-but-flawed baseline: Phred-weighted ungapped scoring at nominated diagonal only
// (ignores instrument indels `gap`, window offset marginalization, and exact insert-size span/start prior).
Row extend(const Library&, const End& left, const End& right, const std::vector<Candidate>& candidates) {
    int m = static_cast<int>(left.bases.size());
    auto score_end = [&](const End& e, const Window& w) -> double {
        int off = w.diagonal - w.start;
        if (w.bases.empty() || off < 0 || off + m > static_cast<int>(w.bases.size())) {
            return m * std::log(0.25);
        }
        double s = 0.0;
        for (int i = 0; i < m; ++i) {
            int q = static_cast<int>(static_cast<unsigned char>(e.quality[i])) - 33;
            double err = std::pow(10.0, -double(q) / 10.0);
            s += (e.bases[i] == w.bases[off + i]) ? std::log(1.0 - err) : std::log(err / 3.0);
        }
        return s;
    };
    Row out;
    out.reserve(candidates.size());
    for (const auto& c : candidates) {
        out.push_back(score_end(left, c.left) + score_end(right, c.right));
    }
    double mx = *std::max_element(out.begin(), out.end());
    for (double& x : out) {
        x -= mx;
        if (x < -1e6) x = -1e6;
    }
    return out;
}
} // namespace panel
