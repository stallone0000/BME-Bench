#include "sensor.hpp"
#include <cmath>
#include <numeric>

namespace assist {

SensorProcessor::SensorProcessor()
    : stats_(STATE_DIM) {}

VectorXf SensorProcessor::build_state(const IMUData&       imu,
                                       const JointData&     joints,
                                       const EMGData&       emg,
                                       const VibrationData& vib,
                                       Intent               intent,
                                       const VectorXf&      history) const {

    VectorXf s(STATE_DIM);
    int offset = 0;

    s(offset++)  = imu.accel_l[0]; s(offset++) = imu.accel_l[1]; s(offset++) = imu.accel_l[2];
    s(offset++)  = imu.gyro_l[0];  s(offset++) = imu.gyro_l[1];  s(offset++) = imu.gyro_l[2];
    s(offset++)  = imu.accel_r[0]; s(offset++) = imu.accel_r[1]; s(offset++) = imu.accel_r[2];
    s(offset++)  = imu.gyro_r[0];  s(offset++) = imu.gyro_r[1];  s(offset++) = imu.gyro_r[2];

    s(offset++) = joints.angle_l;
    s(offset++) = joints.vel_l;
    s(offset++) = joints.angle_r;
    s(offset++) = joints.vel_r;

    for (int i = 0; i < EMG_DIM; ++i)
        s(offset++) = emg.ch[i];

    s(offset++) = vib.left;
    s(offset++) = vib.right;

    VectorXf ctx = encode_intent(intent);
    for (int i = 0; i < CTX_DIM; ++i)
        s(offset++) = ctx(i);

    for (int i = 0; i < HISTORY_DIM; ++i)
        s(offset++) = history(i);

    return s;
}

float SensorProcessor::emg_mean_activation(const EMGData& emg) const {
    float sum = 0.0f;
    for (int i = 0; i < EMG_DIM; ++i) sum += emg.ch[i];
    return sum / static_cast<float>(EMG_DIM);
}

float SensorProcessor::metabolic_effort(const IMUData& imu,
                                         const JointData& joints) const {

    float acc_norm_l = std::sqrt(imu.accel_l[0]*imu.accel_l[0] +
                                  imu.accel_l[1]*imu.accel_l[1] +
                                  imu.accel_l[2]*imu.accel_l[2]);
    float acc_norm_r = std::sqrt(imu.accel_r[0]*imu.accel_r[0] +
                                  imu.accel_r[1]*imu.accel_r[1] +
                                  imu.accel_r[2]*imu.accel_r[2]);

    float imu_effort = 0.5f * ((acc_norm_l + acc_norm_r) / (2.0f * 9.81f));
    imu_effort = std::min(1.0f, imu_effort);

    float angle_diff = std::abs(joints.angle_l - joints.angle_r);
    float vel_diff   = std::abs(joints.vel_l   - joints.vel_r);

    float asymmetry = std::min(1.0f, 0.5f * (angle_diff / 0.3f + vel_diff / 1.0f));

    return 0.5f * imu_effort + 0.5f * asymmetry;
}

void SensorProcessor::update_stats(const VectorXf& raw_state) {
    stats_.update(raw_state);
}

VectorXf SensorProcessor::encode_intent(Intent intent) const {
    VectorXf ctx = VectorXf::Zero(CTX_DIM);
    ctx(static_cast<int>(intent)) = 1.0f;
    return ctx;
}

}
