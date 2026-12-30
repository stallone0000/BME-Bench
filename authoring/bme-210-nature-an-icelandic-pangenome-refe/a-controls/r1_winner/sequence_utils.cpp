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
#include <array>
#include <cmath>

namespace panel {
namespace {
constexpr int max_cycles = 150;
constexpr int max_offsets = 19;

struct OrientedRead {
    int cycles;
    double background = 1;
    std::array<char, max_cycles> base;
    std::array<double, max_cycles> mismatch;
    std::array<double, max_cycles> insertion;

    OrientedRead(const End& end, bool reverse) : cycles(end.bases.size()) {
        static const auto error = [] {
            std::array<double, 42> values{};
            for (int q = 5; q <= 41; ++q) values[q] = std::pow(10., -q / 10.);
            return values;
        }();
        for (int i = 0; i < cycles; ++i) {
            int j = reverse ? cycles - i - 1 : i;
            base[i] = end.bases[j];
            double correct = 1 - error[static_cast<unsigned char>(end.quality[j]) - 33];
            mismatch[i] = (1 - correct) / (3 * correct);
            insertion[i] = 0.25 / correct;
            background *= insertion[i];
        }
    }
};

struct Placement {
    int start;
    double weight;
};
struct Placements {
    std::array<Placement, max_offsets> entries;
    int count = 0;
    double best = 0;

    void add(int start, double weight) {
        entries[count++] = {start, weight};
        best = std::max(best, weight);
    }
};

struct Offset {
    std::array<double, max_cycles + 1> prefix, suffix;
};

Placements placements(const OrientedRead& read, Window window, int length,
                      bool reverse, double gap) {
    Placements out{};
    if (window.bases.empty()) return out;
    int m = read.cycles;
    int size = window.bases.size();
    int start = reverse ? length - window.start - size : window.start;
    int diagonal = reverse ? length - window.diagonal - m : window.diagonal;
    int last = size - m + (gap > 0);
    int first = std::max(0, diagonal - start - 2);
    int end = std::min(last, diagonal - start + 2);
    if (last < 0) return out;
    if (first > end) {
        first = 0;
        end = last;
    }

    std::array<Offset, max_offsets + 2> offsets;
    std::array<bool, max_offsets + 2> computed{};
    auto at = [&](int shift) -> const Offset& {
        int index = shift + 1;
        auto& result = offsets[index];
        if (!computed[index]) {
            computed[index] = true;
            std::array<double, max_cycles> weights;
            for (int i = 0; i < m; ++i) {
                int pos = shift + i;
                weights[i] = pos < 0 || pos >= size ? 0 :
                    (read.base[i] == window.bases[reverse ? size - pos - 1 : pos]
                         ? 1 : read.mismatch[i]);
            }
            result.prefix[0] = result.suffix[m] = 1;
            for (int i = 0; i < m; ++i)
                result.prefix[i + 1] = result.prefix[i] * weights[i];
            for (int i = m - 1; i >= 0; --i)
                result.suffix[i] = result.suffix[i + 1] * weights[i];
        }
        return result;
    };

    auto score = [&](int shift) {
        const auto& straight = at(shift);
        double weight = (1 - gap) * straight.prefix[m];
        if (gap > 0) {
            const auto& inserted = at(shift - 1);
            double sum = 0;
            for (int i = 1; i < m - 1; ++i)
                sum += straight.prefix[i] * read.insertion[i] * inserted.suffix[i + 1];
            weight += (0.5 * gap / (m - 2)) * sum;
            if (shift + m < size) {
                const auto& deleted = at(shift + 1);
                sum = 0;
                for (int i = 1; i < m; ++i)
                    sum += straight.prefix[i] * deleted.suffix[i];
                weight += (0.5 * gap / (m - 1)) * sum;
            }
        }
        out.add(start + shift, weight);
    };

    for (int shift = first; shift <= end; ++shift) score(shift);
    // A nominated diagonal normally differs by at most one from a true placement.
    // Search the rest of the window when the local evidence is weak.
    if (out.best < 1e-8) {
        for (int shift = 0; shift < first; ++shift) score(shift);
        for (int shift = end + 1; shift <= last; ++shift) score(shift);
    }
    return out;
}

double collect_placements(const OrientedRead& read, const std::vector<Candidate>& candidates,
                          bool reverse, double gap, std::array<Placements, 18>& hits) {
    double best = 0;
    auto window = [reverse](const Candidate& candidate) {
        return reverse ? candidate.right : candidate.left;
    };
    for (std::size_t j = 0; j < candidates.size(); ++j) {
        const auto& candidate = candidates[j];
        Window w = window(candidate);
        std::size_t same = 0;
        for (; same < j; ++same) {
            Window previous = window(candidates[same]);
            if (w.diagonal - w.start == previous.diagonal - previous.start &&
                w.bases == previous.bases) break;
        }
        if (same == j) {
            hits[j] = placements(read, w, candidate.length, reverse, gap);
        } else {
            hits[j] = hits[same];
            int shift = w.start - window(candidates[same]).start;
            if (reverse) shift = candidate.length - candidates[same].length - shift;
            for (int i = 0; i < hits[j].count; ++i) hits[j].entries[i].start += shift;
        }
        best = std::max(best, hits[j].best);
    }
    return std::max(best, 1e-300);
}

double log_tail(double z) {
    if (z < 8) return std::log(0.5 * std::erfc(z * 0.7071067811865475));
    double t = 1 / (z * z);
    return -0.5 * z * z - std::log(z) - 0.9189385332046727
        + std::log1p(t * (-1 + t * (3 + t * (-15 + 105 * t))));
}

double normal_interval(double a, double b) {
    if (b <= 0) return normal_interval(-b, -a);
    double upper = log_tail(a);
    return upper + std::log(-std::expm1(log_tail(b) - upper));
}

struct SpanWeights {
    std::array<double, 901> density;
    std::array<double, 901> normalizers;
    const Library& lib;
    int minimum;

    double mass(int span) {
        auto& value = density[span];
        if (value == 0)
            value = normal_interval((span - 0.5 - lib.mean) / lib.sd,
                                    (span + 0.5 - lib.mean) / lib.sd);
        return value;
    }

    double norm(int length) {
        auto& value = normalizers[length];
        if (value == 0)
            value = normal_interval((minimum - 0.5 - lib.mean) / lib.sd,
                                    (length + 0.5 - lib.mean) / lib.sd);
        return value;
    }
};
}

Row extend(const Library& lib, const End& left, const End& right,
           const std::vector<Candidate>& candidates) {
    OrientedRead read1(left, false), read2(right, true);
    std::array<Placements, 18> left_hits, right_hits;
    double best_left = collect_placements(read1, candidates, false, lib.gap, left_hits);
    double best_right = collect_placements(read2, candidates, true, lib.gap, right_hits);
    double rescue_left = std::clamp(read1.background / best_left, 1e-9, 1.);
    double rescue_right = std::clamp(read2.background / best_right, 1e-9, 1.);
    SpanWeights spans{{}, {}, lib, 2 * read1.cycles + 2};
    Row scores(candidates.size());
    for (std::size_t j = 0; j < candidates.size(); ++j) {
        int length = candidates[j].length;
        const auto& a = left_hits[j];
        const auto& b = right_hits[j];
        double norm = spans.norm(length);
        double joint = 0;
        for (int i = 0; i < a.count; ++i) {
            double w1 = a.entries[i].weight / best_left;
            if (w1 < 1e-15) continue;
            for (int k = 0; k < b.count; ++k) {
                double w2 = b.entries[k].weight / best_right;
                int span = length - a.entries[i].start - b.entries[k].start;
                if (span < spans.minimum || w2 < 1e-15) continue;
                joint += w1 * w2 * std::exp(spans.mass(span) - norm) / (length - span + 1);
            }
        }
        // Allow a small rescue term for a mate whose window missed its placement.
        double single = (a.best / best_left * rescue_right + b.best / best_right * rescue_left) * 0.5;
        scores[j] = joint + single / (length - spans.minimum + 1);
    }
    double best = *std::max_element(scores.begin(), scores.end());
    for (double& score : scores)
        score = best > 0 ? std::log(score / best + 1e-8) : 0;
    return scores;
}
}
