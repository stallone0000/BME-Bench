#pragma once

#include <Eigen/Dense>
#include <cmath>

namespace assist {

using MatrixXf = Eigen::MatrixXf;
using VectorXf = Eigen::VectorXf;
using RowVectorXf = Eigen::RowVectorXf;

template<int Rows, int Cols>
using MatF = Eigen::Matrix<float, Rows, Cols>;

template<int N>
using VecF = Eigen::Matrix<float, N, 1>;

inline VectorXf relu(const VectorXf& x) {
    return x.cwiseMax(0.0f);
}

inline float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline VectorXf sigmoid(const VectorXf& x) {
    return x.unaryExpr([](float v){ return 1.0f / (1.0f + std::exp(-v)); });
}

inline VectorXf tanh_act(const VectorXf& x) {
    return x.unaryExpr([](float v){ return std::tanh(v); });
}

inline VectorXf normalize_minmax(const VectorXf& x, float lo, float hi) {
    float range = hi - lo;
    if (range < 1e-8f) return VectorXf::Zero(x.size());
    return (x.array() - lo) / range;
}

inline VectorXf normalize_zscore(const VectorXf& x, const VectorXf& mean,
                                  const VectorXf& std_dev) {
    return (x - mean).cwiseQuotient(
        std_dev.cwiseMax(1e-8f)
    );
}

inline VectorXf ema_update(const VectorXf& prev, const VectorXf& cur,
                            float alpha) {
    return alpha * prev + (1.0f - alpha) * cur;
}

inline MatrixXf kaiming_uniform(int rows, int cols) {
    float gain = std::sqrt(2.0f / static_cast<float>(cols));
    return MatrixXf::Random(rows, cols) * gain;
}

inline VectorXf zeros_bias(int n) {
    return VectorXf::Zero(n);
}

inline MatrixXf clamp_frobenius(const MatrixXf& M, float max_norm) {
    float fn = M.norm();
    if (fn > max_norm) return M * (max_norm / fn);
    return M;
}

}
