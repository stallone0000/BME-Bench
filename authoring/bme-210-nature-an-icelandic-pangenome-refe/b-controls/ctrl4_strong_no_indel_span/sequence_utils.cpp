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

// Strong Competent Baseline 4b:
// Phred-quality substitution scoring across full candidate window + Gaussian span penalty,
// taking best (s, e) alignment (no indel marginalization, no truncated-normal / path-length normalization).
namespace panel {
Row extend(const Library& lib, const End& left, const End& right,
           const std::vector<Candidate>& candidates) {
    int m = static_cast<int>(left.bases.size());
    int min_span = 2 * m + 2;
    auto build = [&](const End& end) {
        std::vector<double> lm(m), lx(m);
        for (int i = 0; i < m; ++i) {
            int q = static_cast<int>(static_cast<unsigned char>(end.quality[i])) - 33;
            double e = std::pow(10.0, -q / 10.0);
            lm[i] = std::log(1.0 - e);
            lx[i] = std::log(e / 3.0);
        }
        return std::make_pair(lm, lx);
    };
    auto [lmL, lxL] = build(left);
    auto [lmR, lxR] = build(right);

    double bg = m * std::log(0.25);
    Row res(candidates.size(), 0.0);
    double mx = -1e300;
    for (size_t idx = 0; idx < candidates.size(); ++idx) {
        const auto& c = candidates[idx];
        double bestL = bg, bestR = bg;
        int best_s = -1, best_e = -1;
        if (static_cast<int>(c.left.bases.size()) >= m) {
            for (int off = 0; off + m <= static_cast<int>(c.left.bases.size()); ++off) {
                double sc = 0.0;
                for (int i = 0; i < m; ++i)
                    sc += (left.bases[i] == c.left.bases[off + i]) ? lmL[i] : lxL[i];
                if (sc > bestL) { bestL = sc; best_s = c.left.start + off; }
            }
        }
        if (static_cast<int>(c.right.bases.size()) >= m) {
            for (int off = 0; off + m <= static_cast<int>(c.right.bases.size()); ++off) {
                double sc = 0.0;
                for (int i = 0; i < m; ++i)
                    sc += (right.bases[i] == c.right.bases[off + i]) ? lmR[i] : lxR[i];
                if (sc > bestR) { bestR = sc; best_e = c.right.start + off + m; }
            }
        }
        double total = bestL + bestR;
        if (best_s >= 0 && best_e >= 0) {
            int span = best_e - best_s;
            if (span < min_span || span > c.length) {
                total -= 25.0;
            } else {
                double z = (span - lib.mean) / lib.sd;
                total -= 0.5 * z * z;
            }
        }
        res[idx] = total;
        if (total > mx) mx = total;
    }
    for (double& x : res) {
        x -= mx;
        if (x < -9e5) x = -9e5;
    }
    return res;
}
} // namespace panel
