#include <cmath>
#include <cstdint>
#include <algorithm>
#include <vector>

extern "C" {

double eval_loss_grad_f64(
    int F, int N, int B, int H,
    const double* uv,        // [F, N, 2]
    const double* axial,     // [F, N, 2, 2]
    const double* radial,    // [F, N, 2, 2]
    const int64_t* branch,   // [N]
    const double* target,    // [F, H, H] (image - bg)
    const double* R,         // [B]
    const double* D,         // [F, 2]
    const double* op,        // [F, N]
    const double* a_vec,     // [F]
    const double* b_vec,     // [F]
    double huber_delta,
    double* out_Y,           // [F, H, H]
    double* g_op,            // [F, N]
    double* g_R,             // [B]
    double* g_D,             // [F, 2]
    double* g_a,             // [F]
    double* g_b              // [F]
) {
    const int HH = H * H;
    std::vector<double> clean_I(F * HH, 0.0);
    std::vector<double> T_all(F * HH, 0.0);
    std::vector<double> S_all(F * HH, 0.0);
    std::vector<double> trans_all(F * HH, 1.0);

    std::fill(g_op, g_op + F * N, 0.0);
    std::fill(g_R, g_R + B, 0.0);
    std::fill(g_D, g_D + F * 2, 0.0);
    std::fill(g_a, g_a + F, 0.0);
    std::fill(g_b, g_b + F, 0.0);

    // Forward pass: render clean_I[f]
    for (int f = 0; f < F; ++f) {
        double* trans = trans_all.data() + f * HH;
        const double du_s = D[2 * f + 0];
        const double dv_s = D[2 * f + 1];
        for (int i = 0; i < N; ++i) {
            const double opi = op[f * N + i];
            if (opi == 0.0) continue;
            const double rb = R[branch[i]];
            const double r2 = rb * rb;
            const int cidx = (f * N + i) * 4;
            const double s00 = axial[cidx + 0] + r2 * radial[cidx + 0];
            const double s01 = 0.5 * (axial[cidx + 1] + axial[cidx + 2] + r2 * (radial[cidx + 1] + radial[cidx + 2]));
            const double s11 = axial[cidx + 3] + r2 * radial[cidx + 3];
            const double det = s00 * s11 - s01 * s01;
            if (det <= 1e-18) continue;
            const double inv_det = 1.0 / det;
            const double i00 = s11 * inv_det;
            const double i01 = -s01 * inv_det;
            const double i11 = s00 * inv_det;

            const double cu = uv[(f * N + i) * 2 + 0] + du_s;
            const double cv = uv[(f * N + i) * 2 + 1] + dv_s;
            const double rx = 5.0 * std::sqrt(std::max(0.0, s00)) + 1.0;
            const double ry = 5.0 * std::sqrt(std::max(0.0, s11)) + 1.0;
            int u0 = std::max(0, static_cast<int>(std::floor(cu - rx)));
            int u1 = std::min(H - 1, static_cast<int>(std::ceil(cu + rx)));
            int v0 = std::max(0, static_cast<int>(std::floor(cv - ry)));
            int v1 = std::min(H - 1, static_cast<int>(std::ceil(cv + ry)));
            if (u0 > u1 || v0 > v1) continue;

            for (int v = v0; v <= v1; ++v) {
                const double hv = v - cv;
                const double qvv = i11 * hv * hv;
                const double t01 = 2.0 * i01 * hv;
                double* row = trans + v * H;
                for (int u = u0; u <= u1; ++u) {
                    const double hu = u - cu;
                    const double q = i00 * hu * hu + t01 * hu + qvv;
                    if (q <= 25.0) {
                        const double cov = opi * std::exp(-0.5 * q);
                        row[u] *= (1.0 - cov);
                    }
                }
            }
        }
        double* If = clean_I.data() + f * HH;
        for (int p = 0; p < HH; ++p) If[p] = 1.0 - trans[p];
    }

    // Channel forward: T, S, Y
    for (int f = 0; f < F; ++f) {
        const double af = a_vec[f];
        const double bf = b_vec[f];
        const double* If = clean_I.data() + f * HH;
        double* Tf = T_all.data() + f * HH;
        double* Sf = S_all.data() + f * HH;
        double* Yf = out_Y + f * HH;
        const double* Yprev = (f > 0) ? (out_Y + (f - 1) * HH) : nullptr;
        for (int v = 0; v < H; ++v) {
            const double* Ir = If + v * H;
            double* Tr = Tf + v * H;
            double* Sr = Sf + v * H;
            double* Yr = Yf + v * H;
            const double* Pr = Yprev ? (Yprev + v * H) : nullptr;
            for (int u = 0; u < H; ++u) {
                const double tval = 0.45 * (u >= 1 ? Ir[u - 1] : 0.0)
                                  + 0.33 * (u >= 2 ? Ir[u - 2] : 0.0)
                                  + 0.22 * (u >= 3 ? Ir[u - 3] : 0.0);
                Tr[u] = tval;
                const double sval = (1.0 - af) * Ir[u] + af * tval;
                Sr[u] = sval;
                Yr[u] = (1.0 - bf) * sval + bf * (Pr ? Pr[u] : 0.0);
            }
        }
    }

    // Loss and dL/dY (Huber)
    double total_loss = 0.0;
    std::vector<double> dL_dY(F * HH, 0.0);
    for (int idx = 0; idx < F * HH; ++idx) {
        const double r = out_Y[idx] - target[idx];
        const double ar = std::abs(r);
        if (ar <= huber_delta) {
            total_loss += 0.5 * r * r;
            dL_dY[idx] = r;
        } else {
            total_loss += huber_delta * (ar - 0.5 * huber_delta);
            dL_dY[idx] = (r > 0.0 ? huber_delta : -huber_delta);
        }
    }

    // Backward through persistence Y_f = (1 - b_f) S_f + b_f Y_{f-1}
    std::vector<double> gY(HH, 0.0);
    std::vector<double> dL_dS(F * HH, 0.0);
    for (int f = F - 1; f >= 0; --f) {
        const double bf = b_vec[f];
        const double b_next = (f + 1 < F) ? b_vec[f + 1] : 0.0;
        const double* dy = dL_dY.data() + f * HH;
        const double* Sf = S_all.data() + f * HH;
        const double* Yprev = (f > 0) ? (out_Y + (f - 1) * HH) : nullptr;
        double* ds = dL_dS.data() + f * HH;
        double gb_acc = 0.0;
        for (int p = 0; p < HH; ++p) {
            const double gy = dy[p] + b_next * gY[p];
            gY[p] = gy;
            ds[p] = (1.0 - bf) * gy;
            gb_acc += gy * ((Yprev ? Yprev[p] : 0.0) - Sf[p]);
        }
        g_b[f] = gb_acc;
    }

    // Backward through readout trail S_f = (1 - a_f) I_f + a_f T_f
    std::vector<double> dL_dI(HH, 0.0);
    for (int f = 0; f < F; ++f) {
        const double af = a_vec[f];
        const double* ds = dL_dS.data() + f * HH;
        const double* If = clean_I.data() + f * HH;
        const double* Tf = T_all.data() + f * HH;
        double ga_acc = 0.0;
        for (int v = 0; v < H; ++v) {
            const double* dsr = ds + v * H;
            const double* Ir = If + v * H;
            const double* Tr = Tf + v * H;
            double* dir = dL_dI.data() + v * H;
            for (int u = 0; u < H; ++u) {
                ga_acc += dsr[u] * (Tr[u] - Ir[u]);
                const double tadj = 0.45 * (u + 1 < H ? dsr[u + 1] : 0.0)
                                  + 0.33 * (u + 2 < H ? dsr[u + 2] : 0.0)
                                  + 0.22 * (u + 3 < H ? dsr[u + 3] : 0.0);
                dir[u] = (1.0 - af) * dsr[u] + af * tadj;
            }
        }
        g_a[f] = ga_acc;

        // Backward through compositing for frame f
        const double* trans = trans_all.data() + f * HH;
        const double du_s = D[2 * f + 0];
        const double dv_s = D[2 * f + 1];
        double gdu = 0.0, gdv = 0.0;

        for (int i = 0; i < N; ++i) {
            const double opi = op[f * N + i];
            const int b_id = static_cast<int>(branch[i]);
            const double rb = R[b_id];
            const double r2 = rb * rb;
            const int cidx = (f * N + i) * 4;
            const double rad00 = radial[cidx + 0];
            const double rad01 = 0.5 * (radial[cidx + 1] + radial[cidx + 2]);
            const double rad11 = radial[cidx + 3];
            const double s00 = axial[cidx + 0] + r2 * rad00;
            const double s01 = 0.5 * (axial[cidx + 1] + axial[cidx + 2]) + r2 * rad01;
            const double s11 = axial[cidx + 3] + r2 * rad11;
            const double det = s00 * s11 - s01 * s01;
            if (det <= 1e-18) continue;
            const double inv_det = 1.0 / det;
            const double i00 = s11 * inv_det;
            const double i01 = -s01 * inv_det;
            const double i11 = s00 * inv_det;

            const double cu = uv[(f * N + i) * 2 + 0] + du_s;
            const double cv = uv[(f * N + i) * 2 + 1] + dv_s;
            const double rx = 5.0 * std::sqrt(std::max(0.0, s00)) + 1.0;
            const double ry = 5.0 * std::sqrt(std::max(0.0, s11)) + 1.0;
            int u0 = std::max(0, static_cast<int>(std::floor(cu - rx)));
            int u1 = std::min(H - 1, static_cast<int>(std::ceil(cu + rx)));
            int v0 = std::max(0, static_cast<int>(std::floor(cv - ry)));
            int v1 = std::min(H - 1, static_cast<int>(std::ceil(cv + ry)));
            if (u0 > u1 || v0 > v1) continue;

            double gopi = 0.0;
            double gr_acc = 0.0;
            for (int v = v0; v <= v1; ++v) {
                const double hv = v - cv;
                const double qvv = i11 * hv * hv;
                const double t01 = 2.0 * i01 * hv;
                const double* tr_row = trans + v * H;
                const double* di_row = dL_dI.data() + v * H;
                for (int u = u0; u <= u1; ++u) {
                    const double hu = u - cu;
                    const double q = i00 * hu * hu + t01 * hu + qvv;
                    if (q <= 25.0) {
                        const double e = std::exp(-0.5 * q);
                        const double cov = opi * e;
                        const double denom = std::max(1e-12, 1.0 - cov);
                        const double dL_dc = di_row[u] * (tr_row[u] / denom);
                        gopi += dL_dc * e;
                        if (opi > 0.0) {
                            const double vu = i00 * hu + i01 * hv;
                            const double vv = i01 * hu + i11 * hv;
                            const double dL_dc_cov = dL_dc * cov;
                            gdu += dL_dc_cov * vu;
                            gdv += dL_dc_cov * vv;
                            const double qrad = vu * vu * rad00 + 2.0 * vu * vv * rad01 + vv * vv * rad11;
                            gr_acc += dL_dc_cov * rb * qrad;
                        }
                    }
                }
            }
            g_op[f * N + i] = gopi;
            g_R[b_id] += gr_acc;
        }
        g_D[2 * f + 0] = gdu;
        g_D[2 * f + 1] = gdv;
    }

    return total_loss;
}

} // extern "C"
