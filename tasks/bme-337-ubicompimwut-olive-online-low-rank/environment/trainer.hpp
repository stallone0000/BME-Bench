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
    // Add persistent, per-wearer learning state here.
};
}
