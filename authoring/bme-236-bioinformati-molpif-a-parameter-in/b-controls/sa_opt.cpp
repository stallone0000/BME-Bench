#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>

static inline double kl_row(const double* q, const double* r) {
    double s = 0.0;
    const double c0 = 0.36 / 13.0;
    for (int c = 0; c < 13; ++c) {
        double a1 = 0.64 * q[c] + c0;
        double a2 = 0.64 * r[c] + c0;
        double x = a1;
        double psi = 0.0;
        for (int k = 0; k < 6; ++k) {
            psi -= 1.0 / x;
            x += 1.0;
        }
        double inv = 1.0 / x;
        double inv2 = inv * inv;
        psi += std::log(x) - 0.5 * inv - inv2 * (1.0/12.0 - inv2 * (1.0/120.0 - inv2 / 252.0));
        s += std::lgamma(a2) - std::lgamma(a1) + (a1 - a2) * psi;
    }
    return s;
}

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed) : s(seed ? seed : 88172645463325252ULL) {}
    inline uint64_t next() {
        uint64_t x = s;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        return s = x;
    }
    inline double uniform() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
    inline int randint(int n) { return (int)(next() % (uint64_t)n); }
};

extern "C" {

void sa_refine_ensemble(
    int H, int N, int P,
    const double* xyz_f,   // (H, N, 3)
    const double* con_f,   // (H, N, P)
    const int32_t* kinds_f,// (N,)
    const int32_t* adj,    // (N, N)
    const double* muX, double varX,
    const double* muY, double varY,
    const double* muB, double varB,
    const double* muR, double varR,
    double wX, double wY, double wB, double wR,
    int sa_steps,
    uint64_t seed,
    int32_t* poses,        // (8,) in/out
    int32_t* labels        // (8, N) in/out
) {
    const double inv8 = 0.125;
    std::vector<double> sumX(N * 3, 0.0), sumY(N * 13, 0.0), sumB(N * N, 0.0), sumR(N * P, 0.0);
    for (int s = 0; s < 8; ++s) {
        int h = poses[s];
        const int32_t* p = labels + s * N;
        for (int i = 0; i < N; ++i) {
            int a = p[i];
            const double* xha = xyz_f + (h * N + a) * 3;
            sumX[i*3+0] += xha[0]; sumX[i*3+1] += xha[1]; sumX[i*3+2] += xha[2];
            sumY[i*13 + kinds_f[a]] += 1.0;
            const double* rha = con_f + (h * N + a) * P;
            for (int q = 0; q < P; ++q) sumR[i*P + q] += rha[q];
            for (int j = 0; j < N; ++j) sumB[i*N + j] += adj[a * N + p[j]];
        }
    }

    double qbuf[13];
    std::vector<double> rowKL(N, 0.0);
    double totKL = 0.0;
    for (int i = 0; i < N; ++i) {
        for (int c = 0; c < 13; ++c) qbuf[c] = sumY[i*13 + c] * inv8;
        rowKL[i] = kl_row(qbuf, muY + i*13);
        totKL += rowKL[i];
    }
    double errX = 0.0, errB = 0.0, errR = 0.0;
    for (int i = 0; i < N * 3; ++i) { double d = sumX[i]*inv8 - muX[i]; errX += d*d; }
    for (int i = 0; i < N * N; ++i) { double d = sumB[i]*inv8 - muB[i]; errB += d*d; }
    for (int i = 0; i < N * P; ++i) { double d = sumR[i]*inv8 - muR[i]; errR += d*d; }

    double cX = wX / varX, cY = wY / varY, cB = wB / varB, cR = wR / varR;
    double cur_obj = cX * errX + cY * totKL + cB * errB + cR * errR;

    std::vector<int32_t> best_poses(poses, poses + 8);
    std::vector<int32_t> best_labels(labels, labels + 8 * N);
    double best_obj = cur_obj;

    auto eval_swap = [&](int s, int i, int j, double& dX, double& dY, double& dB, double& dR,
                         double& new_kli, double& new_klj) -> double {
        int h = poses[s];
        const int32_t* p = labels + s * N;
        int ai = p[i], aj = p[j];
        const double* xi = xyz_f + (h * N + ai) * 3;
        const double* xj = xyz_f + (h * N + aj) * 3;
        dX = 0.0;
        for (int d = 0; d < 3; ++d) {
            double dx = (xj[d] - xi[d]) * inv8;
            double ei = sumX[i*3+d]*inv8 - muX[i*3+d];
            double ej = sumX[j*3+d]*inv8 - muX[j*3+d];
            dX += 2.0 * dx * (ei - ej) + 2.0 * dx * dx;
        }
        const double* ri = con_f + (h * N + ai) * P;
        const double* rj = con_f + (h * N + aj) * P;
        dR = 0.0;
        for (int q = 0; q < P; ++q) {
            double dr = (rj[q] - ri[q]) * inv8;
            double ei = sumR[i*P+q]*inv8 - muR[i*P+q];
            double ej = sumR[j*P+q]*inv8 - muR[j*P+q];
            dR += 2.0 * dr * (ei - ej) + 2.0 * dr * dr;
        }
        dY = 0.0;
        int ki = kinds_f[ai], kj = kinds_f[aj];
        new_kli = rowKL[i]; new_klj = rowKL[j];
        if (ki != kj) {
            for (int c = 0; c < 13; ++c) qbuf[c] = sumY[i*13+c] * inv8;
            qbuf[ki] -= inv8; qbuf[kj] += inv8;
            new_kli = kl_row(qbuf, muY + i*13);
            for (int c = 0; c < 13; ++c) qbuf[c] = sumY[j*13+c] * inv8;
            qbuf[kj] -= inv8; qbuf[ki] += inv8;
            new_klj = kl_row(qbuf, muY + j*13);
            dY = (new_kli - rowKL[i]) + (new_klj - rowKL[j]);
        }
        dB = 0.0;
        for (int k = 0; k < N; ++k) {
            if (k == i || k == j) continue;
            int ak = p[k];
            int db = adj[aj * N + ak] - adj[ai * N + ak];
            if (db != 0) {
                double dbf = db * inv8;
                double eik = sumB[i*N+k]*inv8 - muB[i*N+k];
                double ejk = sumB[j*N+k]*inv8 - muB[j*N+k];
                dB += 2.0 * (2.0 * dbf * (eik - ejk) + 2.0 * dbf * dbf);
            }
        }
        return cX * dX + cY * dY + cB * dB + cR * dR;
    };

    auto apply_swap = [&](int s, int i, int j, double dX, double dY, double dB, double dR,
                          double new_kli, double new_klj) {
        int h = poses[s];
        int32_t* p = labels + s * N;
        int ai = p[i], aj = p[j];
        const double* xi = xyz_f + (h * N + ai) * 3;
        const double* xj = xyz_f + (h * N + aj) * 3;
        for (int d = 0; d < 3; ++d) {
            double diff = xj[d] - xi[d];
            sumX[i*3+d] += diff; sumX[j*3+d] -= diff;
        }
        const double* ri = con_f + (h * N + ai) * P;
        const double* rj = con_f + (h * N + aj) * P;
        for (int q = 0; q < P; ++q) {
            double diff = rj[q] - ri[q];
            sumR[i*P+q] += diff; sumR[j*P+q] -= diff;
        }
        int ki = kinds_f[ai], kj = kinds_f[aj];
        if (ki != kj) {
            sumY[i*13+ki] -= 1.0; sumY[i*13+kj] += 1.0;
            sumY[j*13+kj] -= 1.0; sumY[j*13+ki] += 1.0;
            rowKL[i] = new_kli; rowKL[j] = new_klj;
            totKL += dY;
        }
        for (int k = 0; k < N; ++k) {
            if (k == i || k == j) continue;
            int ak = p[k];
            double db = (double)(adj[aj * N + ak] - adj[ai * N + ak]);
            if (db != 0.0) {
                sumB[i*N+k] += db; sumB[k*N+i] += db;
                sumB[j*N+k] -= db; sumB[k*N+j] -= db;
            }
        }
        p[i] = aj; p[j] = ai;
        errX += dX; errB += dB; errR += dR;
        cur_obj += cX * dX + cY * dY + cB * dB + cR * dR;
    };

    auto try_pose_change = [&](int s, int h2, double T, XorShift64& rng) {
        int h0 = poses[s];
        if (h2 == h0) return;
        const int32_t* p = labels + s * N;
        double dX = 0.0, dR = 0.0;
        for (int i = 0; i < N; ++i) {
            int a = p[i];
            const double* x0 = xyz_f + (h0 * N + a) * 3;
            const double* x2 = xyz_f + (h2 * N + a) * 3;
            for (int d = 0; d < 3; ++d) {
                double old_e = sumX[i*3+d]*inv8 - muX[i*3+d];
                double new_e = (sumX[i*3+d] - x0[d] + x2[d])*inv8 - muX[i*3+d];
                dX += new_e*new_e - old_e*old_e;
            }
            const double* r0 = con_f + (h0 * N + a) * P;
            const double* r2 = con_f + (h2 * N + a) * P;
            for (int q = 0; q < P; ++q) {
                double old_e = sumR[i*P+q]*inv8 - muR[i*P+q];
                double new_e = (sumR[i*P+q] - r0[q] + r2[q])*inv8 - muR[i*P+q];
                dR += new_e*new_e - old_e*old_e;
            }
        }
        double dobj = cX * dX + cR * dR;
        if (dobj < -1e-12 || (T > 0.0 && std::exp(-dobj / T) > rng.uniform())) {
            for (int i = 0; i < N; ++i) {
                int a = p[i];
                const double* x0 = xyz_f + (h0 * N + a) * 3;
                const double* x2 = xyz_f + (h2 * N + a) * 3;
                for (int d = 0; d < 3; ++d) sumX[i*3+d] += x2[d] - x0[d];
                const double* r0 = con_f + (h0 * N + a) * P;
                const double* r2 = con_f + (h2 * N + a) * P;
                for (int q = 0; q < P; ++q) sumR[i*P+q] += r2[q] - r0[q];
            }
            poses[s] = h2;
            errX += dX; errR += dR;
            cur_obj += dobj;
            if (cur_obj < best_obj) {
                best_obj = cur_obj;
                std::memcpy(best_poses.data(), poses, sizeof(int32_t) * 8);
                std::memcpy(best_labels.data(), labels, sizeof(int32_t) * 8 * N);
            }
        }
    };

    XorShift64 rng(seed);
    double T0 = 0.5, T1 = 0.0005;
    for (int step = 0; step < sa_steps; ++step) {
        double frac = (double)step / (double)std::max(1, sa_steps);
        double T = T0 * std::pow(T1 / T0, frac);
        int move = rng.randint(10);
        if (move == 0 && H > 1) {
            int s = rng.randint(8);
            int h2 = rng.randint(H);
            try_pose_change(s, h2, T, rng);
        } else if (move == 1 && H > 1) {
            // Pose pair swap between s1 and s2
            int s1 = rng.randint(8), s2 = rng.randint(8);
            if (s1 != s2 && poses[s1] != poses[s2]) {
                int h1 = poses[s1], h2 = poses[s2];
                // Evaluate by two sequential pose changes? Evaluate combined!
                const int32_t* p1 = labels + s1 * N;
                const int32_t* p2 = labels + s2 * N;
                double dX = 0.0, dR = 0.0;
                for (int i = 0; i < N; ++i) {
                    int a1 = p1[i], a2 = p2[i];
                    const double* x1_old = xyz_f + (h1*N + a1)*3;
                    const double* x1_new = xyz_f + (h2*N + a1)*3;
                    const double* x2_old = xyz_f + (h2*N + a2)*3;
                    const double* x2_new = xyz_f + (h1*N + a2)*3;
                    for (int d = 0; d < 3; ++d) {
                        double dd = (x1_new[d] - x1_old[d]) + (x2_new[d] - x2_old[d]);
                        double old_e = sumX[i*3+d]*inv8 - muX[i*3+d];
                        double new_e = old_e + dd*inv8;
                        dX += new_e*new_e - old_e*old_e;
                    }
                    const double* r1_old = con_f + (h1*N + a1)*P;
                    const double* r1_new = con_f + (h2*N + a1)*P;
                    const double* r2_old = con_f + (h2*N + a2)*P;
                    const double* r2_new = con_f + (h1*N + a2)*P;
                    for (int q = 0; q < P; ++q) {
                        double dd = (r1_new[q] - r1_old[q]) + (r2_new[q] - r2_old[q]);
                        double old_e = sumR[i*P+q]*inv8 - muR[i*P+q];
                        double new_e = old_e + dd*inv8;
                        dR += new_e*new_e - old_e*old_e;
                    }
                }
                double dobj = cX * dX + cR * dR;
                if (dobj < -1e-12 || std::exp(-dobj / T) > rng.uniform()) {
                    for (int i = 0; i < N; ++i) {
                        int a1 = p1[i], a2 = p2[i];
                        for (int d = 0; d < 3; ++d)
                            sumX[i*3+d] += (xyz_f[(h2*N+a1)*3+d] - xyz_f[(h1*N+a1)*3+d])
                                         + (xyz_f[(h1*N+a2)*3+d] - xyz_f[(h2*N+a2)*3+d]);
                        for (int q = 0; q < P; ++q)
                            sumR[i*P+q] += (con_f[(h2*N+a1)*P+q] - con_f[(h1*N+a1)*P+q])
                                         + (con_f[(h1*N+a2)*P+q] - con_f[(h2*N+a2)*P+q]);
                    }
                    poses[s1] = h2; poses[s2] = h1;
                    errX += dX; errR += dR; cur_obj += dobj;
                    if (cur_obj < best_obj) {
                        best_obj = cur_obj;
                        std::memcpy(best_poses.data(), poses, sizeof(int32_t) * 8);
                        std::memcpy(best_labels.data(), labels, sizeof(int32_t) * 8 * N);
                    }
                }
            }
        } else {
            int s = rng.randint(8);
            int i = rng.randint(N);
            int j = rng.randint(N - 1);
            if (j >= i) j++;
            double dX, dY, dB, dR, nkli, nklj;
            double dobj = eval_swap(s, i, j, dX, dY, dB, dR, nkli, nklj);
            if (dobj < -1e-12 || std::exp(-dobj / T) > rng.uniform()) {
                apply_swap(s, i, j, dX, dY, dB, dR, nkli, nklj);
                if (cur_obj < best_obj) {
                    best_obj = cur_obj;
                    std::memcpy(best_poses.data(), poses, sizeof(int32_t) * 8);
                    std::memcpy(best_labels.data(), labels, sizeof(int32_t) * 8 * N);
                }
            }
        }
    }

    // Restore best and polish with greedy 2-opt!
    std::memcpy(poses, best_poses.data(), sizeof(int32_t) * 8);
    std::memcpy(labels, best_labels.data(), sizeof(int32_t) * 8 * N);
    // Recompute sums from best
    std::fill(sumX.begin(), sumX.end(), 0.0);
    std::fill(sumY.begin(), sumY.end(), 0.0);
    std::fill(sumB.begin(), sumB.end(), 0.0);
    std::fill(sumR.begin(), sumR.end(), 0.0);
    for (int s = 0; s < 8; ++s) {
        int h = poses[s];
        const int32_t* p = labels + s * N;
        for (int i = 0; i < N; ++i) {
            int a = p[i];
            const double* xha = xyz_f + (h * N + a) * 3;
            sumX[i*3+0] += xha[0]; sumX[i*3+1] += xha[1]; sumX[i*3+2] += xha[2];
            sumY[i*13 + kinds_f[a]] += 1.0;
            const double* rha = con_f + (h * N + a) * P;
            for (int q = 0; q < P; ++q) sumR[i*P + q] += rha[q];
            for (int j = 0; j < N; ++j) sumB[i*N + j] += adj[a * N + p[j]];
        }
    }
    totKL = 0.0;
    for (int i = 0; i < N; ++i) {
        for (int c = 0; c < 13; ++c) qbuf[c] = sumY[i*13 + c] * inv8;
        rowKL[i] = kl_row(qbuf, muY + i*13);
        totKL += rowKL[i];
    }
    errX = errB = errR = 0.0;
    for (int i = 0; i < N * 3; ++i) { double d = sumX[i]*inv8 - muX[i]; errX += d*d; }
    for (int i = 0; i < N * N; ++i) { double d = sumB[i]*inv8 - muB[i]; errB += d*d; }
    for (int i = 0; i < N * P; ++i) { double d = sumR[i]*inv8 - muR[i]; errR += d*d; }
    cur_obj = cX * errX + cY * totKL + cB * errB + cR * errR;

    for (int it = 0; it < 20; ++it) {
        bool imp = false;
        for (int s = 0; s < 8; ++s) {
            for (int i = 0; i < N; ++i) {
                for (int j = i + 1; j < N; ++j) {
                    double dX, dY, dB, dR, nkli, nklj;
                    double dobj = eval_swap(s, i, j, dX, dY, dB, dR, nkli, nklj);
                    if (dobj < -1e-12) {
                        apply_swap(s, i, j, dX, dY, dB, dR, nkli, nklj);
                        imp = true;
                    }
                }
            }
        }
        if (!imp) break;
    }
}

} // extern "C"
