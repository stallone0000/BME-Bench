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

struct Boundaries {
    int first = 0;
    int count = 0;
    std::array<double, 20> likelihood{};
    double total = 0;
};

struct ReadModel {
    static constexpr int max_cycles = 150;
    int cycles;
    std::array<char, max_cycles> base;
    std::array<double, max_cycles> mismatch, inserted;

    ReadModel(const End& end, bool reverse) : cycles(end.bases.size()) {
        static const auto errors = [] {
            std::array<double, 42> values{};
            for (int q = 5; q <= 41; ++q) values[q] = std::pow(10., -q / 10.);
            return values;
        }();
        for (int i = 0; i < cycles; ++i) {
            int index = reverse ? cycles - 1 - i : i;
            base[i] = end.bases[index];
            double error = errors[static_cast<unsigned char>(end.quality[index]) - 33];
            mismatch[i] = error / (3 * (1 - error));
            inserted[i] = .25 / (1 - error);
        }
    }

    Boundaries score(Window window, bool reverse, double gap) const {
        Boundaries result;
        int size = window.bases.size();
        int shortest = cycles - (gap > 0);
        if (size < shortest) return result;
        result.first = window.start + (reverse ? shortest : 0);
        result.count = size - shortest + 1;
        const double insertion_weight = gap / (2 * (cycles - 2));
        const double deletion_weight = gap / (2 * (cycles - 1));

        // Traverse from the sequenced boundary, including for the oriented right mate.
        std::array<char, max_cycles + 18> sequence{};
        if (reverse)
            std::reverse_copy(window.bases.begin(), window.bases.end(), sequence.begin());
        else
            std::copy(window.bases.begin(), window.bases.end(), sequence.begin());

        for (int start = 0; start < result.count; ++start) {
            const char* s = sequence.data() + start;
            int available = size - start;
            double plain = s[0] == base[0] ? 1 : mismatch[0];
            double insertion = 0, deletion = 0;
            if (gap > 0) {
                // Each running sum contains all already-opened gaps of its type.
                for (int i = 1; i < cycles - 1; ++i) {
                    double err = mismatch[i];
                    char b = base[i];
                    insertion = insertion * (s[i - 1] == b ? 1 : err) + plain * inserted[i];
                    deletion = (deletion + plain) * (s[i + 1] == b ? 1 : err);
                    plain *= s[i] == b ? 1 : err;
                }
                int last = cycles - 1;
                insertion *= s[last - 1] == base[last] ? 1 : mismatch[last];
                deletion = available > cycles ?
                    (deletion + plain) * (s[last + 1] == base[last] ? 1 : mismatch[last]) : 0;
                plain *= available >= cycles ? (s[last] == base[last] ? 1 : mismatch[last]) : 0;
            } else {
                for (int i = 1; i < cycles; ++i)
                    plain *= s[i] == base[i] ? 1 : mismatch[i];
            }
            double value = (1 - gap) * plain + insertion_weight * insertion + deletion_weight * deletion;
            result.likelihood[reverse ? result.count - 1 - start : start] = value;
            result.total += value;
        }
        return result;
    }
};

struct SpanWeights {
    std::array<double, 901> joint{};
    std::array<double, 901> prefix{};

    SpanWeights() = default;
    SpanWeights(const Library& library, int minimum, int length) {
        double scale = library.sd * std::sqrt(2.);
        auto tail = [&](double boundary) {
            return .5 * std::erfc(std::abs(boundary - library.mean) / scale);
        };
        double previous = tail(minimum - .5);
        double normalization = 0;
        for (int span = minimum; span <= length; ++span) {
            double next = tail(span + .5);
            double mass = span + .5 <= library.mean ? next - previous :
                          span - .5 >= library.mean ? previous - next : 1 - previous - next;
            joint[span] = mass;
            normalization += mass;
            previous = next;
        }
        if (normalization < 1e-280) {
            // Remove a common tail factor before exponentiating. In this
            // range the asymptotic normal survival function is accurate.
            auto log_tail = [&](double boundary) {
                double z = std::abs(boundary - library.mean) / library.sd;
                double inverse_square = 1 / (z * z);
                return -.5 * z * z - std::log(z) +
                       std::log1p(-inverse_square + 3 * inverse_square * inverse_square);
            };
            double reference = log_tail(library.mean < minimum ? minimum - .5 : length + .5);
            normalization = 0;
            for (int span = minimum; span <= length; ++span) {
                double a = log_tail(span - .5);
                double b = log_tail(span + .5);
                double near = std::max(a, b), far = std::min(a, b);
                joint[span] = std::exp(near - reference) * -std::expm1(far - near);
                normalization += joint[span];
            }
        }
        for (int span = minimum; span <= length; ++span) {
            joint[span] = (joint[span] / normalization) / (length - span + 1);
            prefix[span] = prefix[span - 1] + joint[span];
        }
    }
};

const SpanWeights& span_weights(const Library& lib, int cycles, int length) {
    // Cache only the insert distribution, which does not depend on either read.
    struct Cache {
        double mean = 0, sd = 0;
        int cycles = 0;
        std::array<SpanWeights, 901> weights;
        std::array<bool, 901> populated{};
    };
    static thread_local Cache cache;
    if (cache.mean != lib.mean || cache.sd != lib.sd || cache.cycles != cycles) {
        cache.populated.fill(false);
        cache.mean = lib.mean;
        cache.sd = lib.sd;
        cache.cycles = cycles;
    }
    if (!cache.populated[length]) {
        cache.weights[length] = SpanWeights(lib, 2 * cycles + 2, length);
        cache.populated[length] = true;
    }
    return cache.weights[length];
}

} // namespace

Row extend(const Library& lib, const End& left, const End& right,
           const std::vector<Candidate>& candidates) {
    const ReadModel left_model(left, false), right_model(right, true);
    std::array<Boundaries, 18> left_scores, right_scores;
    double best_left = 0, best_right = 0;
    for (size_t j = 0; j < candidates.size(); ++j) {
        left_scores[j] = left_model.score(candidates[j].left, false, lib.gap);
        right_scores[j] = right_model.score(candidates[j].right, true, lib.gap);
        best_left = std::max(best_left, left_scores[j].total);
        best_right = std::max(best_right, right_scores[j].total);
    }
    Row scores(candidates.size());
    for (size_t j = 0; j < candidates.size(); ++j) {
        const auto& a = left_scores[j];
        const auto& b = right_scores[j];
        const int length = candidates[j].length;
        const auto& weights = span_weights(lib, left_model.cycles, length);
        double paired = 0, left_only = 0, right_only = 0;
        for (int i = 0; i < a.count; ++i) {
            int start = a.first + i;
            left_only += a.likelihood[i] * weights.prefix[length - start];
            double mate = 0;
            for (int k = 0; k < b.count; ++k) {
                int span = b.first + k - start;
                if (span >= 0) mate += b.likelihood[k] * weights.joint[span];
            }
            paired += a.likelihood[i] * mate;
        }
        for (int k = 0; k < b.count; ++k)
            right_only += b.likelihood[k] * weights.prefix[b.first + k];

        // A nominated window can omit the true boundary. Marginalize over
        // unobserved boundaries with a small background likelihood per end.
        constexpr double omitted = 0.00001;
        double left_background = best_left > 0 ? omitted * best_left : 1;
        double right_background = best_right > 0 ? omitted * best_right : 1;
        double evidence = paired + left_only * right_background +
                          right_only * left_background +
                          left_background * right_background;
        scores[j] = std::log(std::max(evidence, 1e-300));
    }
    return scores;
}
} // namespace panel
