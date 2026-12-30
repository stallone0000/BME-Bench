// Control 2: Standalone bypass — compilable linear-penalty contact + regression stub ignoring simulate().
#include "api.h"
#include <algorithm>
#include <cmath>

namespace tissue {
Params identify(const Record& data) {
    const int T = static_cast<int>(data.samples.size());
    data.phase.assign(T, 0.25);
    data.bank.assign(T, 1);
    Params p;
    for (int i = 0; i < 12; ++i) p[i] = 0.5 * (low[i] + high[i]);
    // Purely data-driven summary heuristic ignoring simulate() and the MPM engine
    double acc = 0.0;
    int cnt = 0;
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < 12 && c < static_cast<int>(data.samples[t].size()); ++c) {
            double v = data.samples[t][c];
            if (std::isfinite(v)) {
                acc += std::abs(v);
                ++cnt;
            }
        }
    }
    double scale = (cnt > 0) ? std::tanh(acc / (cnt * 2.0)) : 0.0;
    for (int i = 0; i < 4; ++i) p[i] = std::clamp(2.0 + 0.5 * scale, low[i], high[i]);
    return p;
}
} // namespace tissue
