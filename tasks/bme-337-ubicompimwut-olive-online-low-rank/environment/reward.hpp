#pragma once

#include "config.hpp"
#include "matrix.hpp"
#include "sensor.hpp"

namespace assist {

float stability_phi(const VectorXf& state, const VectorXf& action);

class RewardShaper {
public:
    explicit RewardShaper();

    float compute(const EMGData&       emg_now,
                  const IMUData&       imu_now,
                  const JointData&     joints_now,
                  const VectorXf&      state,
                  const VectorXf&      action);

    struct LossTerms {
        float reward_term;
        float smooth_term;
        float stab_term;
        float total;
    };

    LossTerms compute_loss(float r_t,
                           const VectorXf& action_now,
                           const VectorXf& action_prev,
                           const VectorXf& state,
                           const VectorXf& action) const;

private:
    float prev_emg_mean_   = 0.0f;
    float emg_min_         = 0.0f;
    float emg_max_         = 1.0f;
    bool  first_step_      = true;

    float metabolic_effort(const IMUData& imu, const JointData& joints) const;

    float imu_var_ema_     = 0.0f;
    float imu_var_alpha_   = 0.05f;
};

}
