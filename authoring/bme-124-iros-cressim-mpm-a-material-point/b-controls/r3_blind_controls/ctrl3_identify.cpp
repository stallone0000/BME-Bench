// Control 3: Decoupled / static / naive identify (uses exact forward physics, passes F1/F2/F3,
// but fits reactions directly with static bank=1, phase=0.25, ignoring wrist/camera misalignment,
// R!=O clamp shift, delays, faults, and optical phase wrapping).
#include "api.h"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <vector>

namespace tissue {
Params identify(const Record& data) {
    const int T = static_cast<int>(data.samples.size());
    data.phase.assign(T, 0.25);
    data.bank.assign(T, 1);

    Params p;
    for (int i = 0; i < 12; ++i) p[i] = 0.5 * (low[i] + high[i]);

    auto eval_loss = [&](const Params& q) -> double {
        Trace tr = simulate(data.calibration, q);
        double loss = 0.0;
        int cnt = 0;
        double rho = 0.34;
        std::array<double, 12> z_prev{};
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < 12; ++c) {
                double y = tr.rows[t][c];
                double z = (1.0 - rho) * y + rho * z_prev[c];
                double e = 0.75 * z + 0.25 * z_prev[c];
                z_prev[c] = z;
                double obs = data.samples[t][c];
                if (std::isfinite(obs)) {
                    double r = (e - obs) / std::max(1e-6, double(data.sigma[c]));
                    loss += std::log1p(0.5 * r * r);
                    ++cnt;
                }
            }
        }
        return cnt > 0 ? loss / cnt : 1e9;
    };

    double best_loss = eval_loss(p);
    // Simple coordinate descent (2 passes)
    for (int pass = 0; pass < 2; ++pass) {
        double step_frac = (pass == 0) ? 0.12 : 0.04;
        for (int k = 0; k < 12; ++k) {
            double step = step_frac * (high[k] - low[k]);
            for (double sgn : {-1.0, 1.0}) {
                Params q = p;
                q[k] = std::clamp(p[k] + sgn * step, low[k], high[k]);
                double l = eval_loss(q);
                if (l < best_loss) {
                    best_loss = l;
                    p = q;
                }
            }
        }
    }
    return p;
}
} // namespace tissue
