#pragma once
#include <array>
#include <cstddef>

namespace assist {

static constexpr int IMU_DIM      = 12;

static constexpr int JOINT_DIM    = 4;

static constexpr int EMG_DIM      = 8;

static constexpr int VIB_DIM      = 2;

static constexpr int CTX_DIM      = 4;

static constexpr int HISTORY_DIM  = 16;

static constexpr int STATE_DIM =
    IMU_DIM + JOINT_DIM + EMG_DIM + VIB_DIM + CTX_DIM + HISTORY_DIM;

static constexpr int ACTION_DIM   = 2;

static constexpr int D = 128;
static constexpr int K = 128;

static constexpr int R_MIN    = 4;
static constexpr int R_MAX    = 16;
static constexpr int NUM_RANKS = R_MAX - R_MIN + 1;

static constexpr std::array<int, 4> RANK_CANDIDATES = {4, 8, 12, 16};

static constexpr int GATE_HIDDEN = 64;

static constexpr float LEARNING_RATE  = 1e-3f;
static constexpr float EMA_ALPHA      = 0.95f;

static constexpr float W_EMG          = 0.4f;
static constexpr float W_EFFORT       = 0.3f;
static constexpr float W_STABILITY    = 0.3f;

static constexpr float LAMBDA_REWARD  = 1.0f;
static constexpr float LAMBDA_SMOOTH  = 0.05f;
static constexpr float LAMBDA_STAB   = 0.05f;

static constexpr float TORQUE_MIN     = -40.0f;
static constexpr float TORQUE_MAX     =  40.0f;

static constexpr float DELTA_W_MAX   = 5.0f;

static constexpr double LATENCY_BUDGET_MS = 10.0;
static constexpr double CONTROL_FREQ_HZ   = 100.0;

}
