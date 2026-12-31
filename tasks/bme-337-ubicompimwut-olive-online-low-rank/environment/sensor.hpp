#pragma once

#include "config.hpp"
#include "matrix.hpp"
#include <array>
#include <deque>

namespace assist {

struct IMUData {

    float accel_l[3];
    float gyro_l[3];
    float accel_r[3];
    float gyro_r[3];
};

struct JointData {
    float angle_l;
    float vel_l;
    float angle_r;
    float vel_r;
};

struct EMGData {

    float ch[EMG_DIM];
};

struct VibrationData {

    float left;
    float right;
};

enum class Intent : int {
    Walk   = 0,
    Climb  = 1,
    Slope  = 2,
    Uneven = 3
};

struct RunningStats {
    VectorXf mean;
    VectorXf M2;
    long count = 0;

    explicit RunningStats(int dim)
        : mean(VectorXf::Zero(dim)), M2(VectorXf::Zero(dim)) {}

    void update(const VectorXf& x) {
        ++count;
        VectorXf delta = x - mean;
        mean += delta / static_cast<float>(count);
        M2   += delta.cwiseProduct(x - mean);
    }

    VectorXf std_dev() const {
        if (count < 2) return VectorXf::Ones(mean.size());
        return (M2 / static_cast<float>(count - 1)).cwiseSqrt().cwiseMax(1e-8f);
    }

    VectorXf normalize(const VectorXf& x) const {
        return (x - mean).cwiseQuotient(std_dev());
    }
};

class SensorProcessor {
public:
    explicit SensorProcessor();

    VectorXf build_state(const IMUData&      imu,
                         const JointData&    joints,
                         const EMGData&      emg,
                         const VibrationData& vib,
                         Intent              intent,
                         const VectorXf&     history) const;

    float emg_mean_activation(const EMGData& emg) const;

    float metabolic_effort(const IMUData& imu, const JointData& joints) const;

    void update_stats(const VectorXf& raw_state);

private:

    std::deque<float> emg_window_;
    static constexpr int EMG_WIN = 50;

    RunningStats stats_;

    VectorXf encode_intent(Intent intent) const;
};

}
