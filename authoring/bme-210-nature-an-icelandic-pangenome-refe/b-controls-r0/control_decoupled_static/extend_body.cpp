#include <algorithm>
#include <cmath>
#include <vector>

namespace panel {
namespace {
constexpr double kLogQuarter = -1.3862943611198906;
}

// Decoupled/static Stage 1: Phred-weighted single-diagonal ungapped score (ignores indels, shifts, insert size)
Row extend(const Library&, const End& left, const End& right,
           const std::vector<Candidate>& candidates) {
    auto score_end = [](const End& e, const Window& w) -> double {
        const int m = static_cast<int>(e.bases.size());
        if (w.bases.empty()) return m * kLogQuarter;
        int off = w.diagonal - w.start;
        if (off < 0 || off + m > static_cast<int>(w.bases.size())) return m * kLogQuarter;
        double s = 0.0;
        for (int i = 0; i < m; ++i) {
            int q = static_cast<unsigned char>(e.quality[i]) - 33;
            double eps = std::pow(10.0, -static_cast<double>(q) / 10.0);
            s += (e.bases[i] == w.bases[off + i]) ? std::log(1.0 - eps) : std::log(eps / 3.0);
        }
        return s;
    };
    Row out(candidates.size(), 0.0);
    for (size_t i = 0; i < candidates.size(); ++i) {
        out[i] = score_end(left, candidates[i].left) + score_end(right, candidates[i].right);
    }
    double mx = *std::max_element(out.begin(), out.end());
    for (double& x : out) x = std::max(-999999.0, x - mx);
    return out;
}
} // namespace panel
