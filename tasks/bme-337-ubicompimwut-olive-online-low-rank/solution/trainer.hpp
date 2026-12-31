#pragma once
#include "model.hpp"
#include "reward.hpp"
#include <vector>

namespace assist {
struct Preview {
    int terrain, ticks;
    float load, gate;
};
struct Tick {
    float state[STATE_DIM];
    float motor[2], command[2], reward;
};
struct Update {
    int rank = 4;
    float gains[R_MAX]{};
};
class OnlineTrainer {
public:
    Update step(const Preview& next, const std::vector<Tick>& previous);
    static VectorXf update_history(const VectorXf& h_prev,
                                   const VectorXf& s_t, float alpha = EMA_ALPHA);
private:
    Preview past{};
    double mu[16][10]{}, cov[16][10][10]{};
    double xx[2][7]{}, xy[2][7]{};
    double pv[2]{}, px[2]{};
    double emg[2][160]{},motor[2][160]{},corr[2][11]{},power[2][11]{},change[2]{};
    int lastN=0,lastTerrain=0;
    bool seen[4]{};
};
}
