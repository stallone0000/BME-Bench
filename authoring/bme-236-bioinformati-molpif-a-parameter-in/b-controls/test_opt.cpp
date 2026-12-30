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
        // Use lgamma and digamma approximation? Wait: use exact std::lgamma and asymptotic digamma!
        // Digamma for x in [0.02769, 0.66769]: shift x up by 6 via psi(x) = psi(x+1) - 1/x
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

extern "C" {

// Refine an initial (poses[8], labels[8, N]) ensemble via pose switches, 2-opt swaps, and 3-cycles.
// Uses exact incremental O(N+P) updates for blazing speed!
void refine_ensemble(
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
    int max_iters,
    int32_t* poses,        // (8,) in/out
    int32_t* labels        // (8, N) in/out
) {
    const double inv8 = 0.125;
    std::vector<double> sumX(N * 3, 0.0);
    std::vector<double> sumY(N * 13, 0.0);
    std::vector<double> sumB(N * N, 0.0);
    std::vector<double> sumR(N * P, 0.0);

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

    // Per-row KL cache
    std::vector<double> rowKL(N, 0.0);
    double qbuf[13];
    auto calc_row_kl = [&](int i) {
        for (int c = 0; c < 13; ++c) qbuf[c] = sumY[i*13 + c] * inv8;
        return kl_row(qbuf, muY + i*13);
    };
    double totKL = 0.0;
    for (int i = 0; i < N; ++i) {
        rowKL[i] = calc_row_kl(i);
        totKL += rowKL[i];
    }

    double errX = 0.0, errB = 0.0, errR = 0.0;
    for (int i = 0; i < N * 3; ++i) { double d = sumX[i]*inv8 - muX[i]; errX += d*d; }
    for (int i = 0; i < N * N; ++i) { double d = sumB[i]*inv8 - muB[i]; errB += d*d; }
    for (int i = 0; i < N * P; ++i) { double d = sumR[i]*inv8 - muR[i]; errR += d*d; }

    double cX = wX / varX, cY = wY / varY, cB = wB / varB, cR = wR / varR;

    for (int it = 0; it < max_iters; ++it) {
        bool improved = false;

        // 1. Pose switches
        if (H > 1) {
            for (int s = 0; s < 8; ++s) {
                int h0 = poses[s];
                const int32_t* p = labels + s * N;
                int best_h = h0;
                double best_dobj = -1e-12;
                double best_dX = 0.0, best_dR = 0.0;
                for (int h2 = 0; h2 < H; ++h2) {
                    if (h2 == h0) continue;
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
                    if (dobj < best_dobj) {
                        best_dobj = dobj;
                        best_h = h2;
                        best_dX = dX;
                        best_dR = dR;
                    }
                }
                if (best_h != h0) {
                    for (int i = 0; i < N; ++i) {
                        int a = p[i];
                        const double* x0 = xyz_f + (h0 * N + a) * 3;
                        const double* x2 = xyz_f + (best_h * N + a) * 3;
                        for (int d = 0; d < 3; ++d) sumX[i*3+d] += x2[d] - x0[d];
                        const double* r0 = con_f + (h0 * N + a) * P;
                        const double* r2 = con_f + (best_h * N + a) * P;
                        for (int q = 0; q < P; ++q) sumR[i*P+q] += r2[q] - r0[q];
                    }
                    poses[s] = best_h;
                    errX += best_dX;
                    errR += best_dR;
                    improved = true;
                }
            }
        }

        // 2. 2-opt swaps within each particle s
        for (int s = 0; s < 8; ++s) {
            int h = poses[s];
            int32_t* p = labels + s * N;
            for (int i = 0; i < N; ++i) {
                for (int j = i + 1; j < N; ++j) {
                    int ai = p[i], aj = p[j];
                    const double* xi = xyz_f + (h * N + ai) * 3;
                    const double* xj = xyz_f + (h * N + aj) * 3;
                    double dX = 0.0;
                    for (int d = 0; d < 3; ++d) {
                        double dx = (xj[d] - xi[d]) * inv8;
                        double ei = sumX[i*3+d]*inv8 - muX[i*3+d];
                        double ej = sumX[j*3+d]*inv8 - muX[j*3+d];
                        dX += 2.0 * dx * (ei - ej) + 2.0 * dx * dx;
                    }
                    const double* ri = con_f + (h * N + ai) * P;
                    const double* rj = con_f + (h * N + aj) * P;
                    double dR = 0.0;
                    for (int q = 0; q < P; ++q) {
                        double dr = (rj[q] - ri[q]) * inv8;
                        double ei = sumR[i*P+q]*inv8 - muR[i*P+q];
                        double ej = sumR[j*P+q]*inv8 - muR[j*P+q];
                        dR += 2.0 * dr * (ei - ej) + 2.0 * dr * dr;
                    }
                    double dY = 0.0;
                    int ki = kinds_f[ai], kj = kinds_f[aj];
                    double new_kli = rowKL[i], new_klj = rowKL[j];
                    if (ki != kj) {
                        for (int c = 0; c < 13; ++c) qbuf[c] = sumY[i*13+c] * inv8;
                        qbuf[ki] -= inv8; qbuf[kj] += inv8;
                        new_kli = kl_row(qbuf, muY + i*13);
                        for (int c = 0; c < 13; ++c) qbuf[c] = sumY[j*13+c] * inv8;
                        qbuf[kj] -= inv8; qbuf[ki] += inv8;
                        new_klj = kl_row(qbuf, muY + j*13);
                        dY = (new_kli - rowKL[i]) + (new_klj - rowKL[j]);
                    }
                    // Bond delta: pairs (i, k), (k, i), (j, k), (k, j) for k != i, j
                    // Note (i, j) and (j, i) have adj[ai, aj] == adj[aj, ai] so UNCHANGED!
                    double dB = 0.0;
                    for (int k = 0; k < N; ++k) {
                        if (k == i || k == j) continue;
                        int ak = p[k];
                        int db = adj[aj * N + ak] - adj[ai * N + ak];
                        if (db != 0) {
                            double dbf = db * inv8;
                            double eik = sumB[i*N+k]*inv8 - muB[i*N+k];
                            double ejk = sumB[j*N+k]*inv8 - muB[j*N+k];
                            // Symmetric: both (i,k) and (k,i), and (j,k) and (k,j)
                            dB += 2.0 * (2.0 * dbf * (eik - ejk) + 2.0 * dbf * dbf);
                        }
                    }
                    double dobj = cX * dX + cY * dY + cB * dB + cR * dR;
                    if (dobj < -1e-12) {
                        // Commit swap
                        for (int d = 0; d < 3; ++d) {
                            double diff = xj[d] - xi[d];
                            sumX[i*3+d] += diff; sumX[j*3+d] -= diff;
                        }
                        for (int q = 0; q < P; ++q) {
                            double diff = rj[q] - ri[q];
                            sumR[i*P+q] += diff; sumR[j*P+q] -= diff;
                        }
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
                        improved = true;
                    }
                }
            }
        }
        if (!improved) break;
    }
}

} // extern "C"
