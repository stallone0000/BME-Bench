#include "api.h"
#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace tissue {
namespace {
struct D3 {
    double x = 0.0, y = 0.0, z = 0.0;
    D3() = default;
    D3(double a, double b, double c) : x(a), y(b), z(c) {}
    explicit D3(const V& v) : x(double(v.x())), y(double(v.y())), z(double(v.z())) {}
    D3 operator+(const D3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    D3 operator-(const D3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    D3 operator*(double s) const { return {x * s, y * s, z * s}; }
    D3 operator/(double s) const { return {x / s, y / s, z / s}; }
    D3& operator+=(const D3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    D3& operator-=(const D3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
    double dot(const D3& o) const { return x * o.x + y * o.y + z * o.z; }
    D3 cross(const D3& o) const {
        return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
    }
    double sq() const { return x * x + y * y + z * z; }
    double norm() const { return std::sqrt(sq()); }
    bool finite() const { return std::isfinite(x) && std::isfinite(y) && std::isfinite(z); }
};
} // namespace

void inspect(const Pair& tools, const std::vector<Site>& sites, const std::vector<Impulses>& impulses) {
    if (impulses.size() != sites.size()) {
        throw std::runtime_error("observer: impulse vector size mismatch");
    }

    D3 P[2]{}, L[2]{};
    for (size_t i = 0; i < sites.size(); ++i) {
        const Site& s = sites[i];
        if (!std::isfinite(s.mass) || s.mass <= 0.0f) {
            throw std::runtime_error("observer: invalid site mass");
        }
        for (int j = 0; j < 2; ++j) {
            D3 p(impulses[i][j]);
            if (!p.finite()) {
                throw std::runtime_error("observer: non-finite contact impulse");
            }
            if (s.resistance[j] <= 0.0f) {
                if (p.norm() > 1e-8) {
                    throw std::runtime_error("observer: non-zero impulse on inactive contact");
                }
            }
            D3 arm(s.arm[j]);
            P[j] -= p;
            L[j] -= arm.cross(p);
        }
    }

    const Clutch& cl = tools[0].clutch;
    const double dt = cl.dt;
    const double a = cl.paid;
    if (!std::isfinite(dt) || dt <= 0.0 || !std::isfinite(a) || a < 0.0) {
        throw std::runtime_error("observer: invalid clutch state");
    }

    double Q[2] = {cl.tension[0], cl.tension[1]};
    for (int l = 0; l < 2; ++l) {
        if (!std::isfinite(Q[l]) || Q[l] < 0.0 || Q[l] >= 10000.0) {
            throw std::runtime_error("observer: tensile impulse out of [0, 10000)");
        }
        D3 n(cl.direction[l]);
        D3 thrust0 = n * Q[l];
        D3 thrust1 = n * (-Q[l]);
        P[0] += thrust0;
        L[0] += D3(cl.arm[l][0]).cross(thrust0);
        P[1] += thrust1;
        L[1] += D3(cl.arm[l][1]).cross(thrust1);
    }

    D3 v_fin[2], w_fin[2];
    for (int j = 0; j < 2; ++j) {
        const Body& b = tools[j];
        D3 fv(b.free.v), fw(b.free.w);
        double m = double(b.mass);
        D3 I(b.inertia);
        v_fin[j] = fv + P[j] / m;
        w_fin[j] = {fw.x + L[j].x / I.x, fw.y + L[j].y / I.y, fw.z + L[j].z / I.z};
        if (!v_fin[j].finite() || !w_fin[j].finite()) {
            throw std::runtime_error("observer: non-finite final tool twist");
        }
    }

    double K_before = 0.0, K_after = 0.0;
    for (int j = 0; j < 2; ++j) {
        const Body& b = tools[j];
        D3 fv(b.free.v), fw(b.free.w), I(b.inertia);
        double m = double(b.mass);
        K_before += 0.5 * m * fv.sq() + 0.5 * (I.x * fw.x * fw.x + I.y * fw.y * fw.y + I.z * fw.z * fw.z);
        K_after += 0.5 * m * v_fin[j].sq() + 0.5 * (I.x * w_fin[j].x * w_fin[j].x + I.y * w_fin[j].y * w_fin[j].y + I.z * w_fin[j].z * w_fin[j].z);
    }

    for (size_t i = 0; i < sites.size(); ++i) {
        const Site& s = sites[i];
        double mi = double(s.mass);
        D3 v0(s.v);
        D3 p0(impulses[i][0]), p1(impulses[i][1]);
        D3 u = v0 + (p0 + p1) / mi;
        K_before += 0.5 * mi * v0.sq();
        K_after += 0.5 * mi * u.sq();

        for (int j = 0; j < 2; ++j) {
            double R = double(s.resistance[j]);
            if (R <= 0.0) continue;
            D3 U = v_fin[j] + w_fin[j].cross(D3(s.arm[j]));
            D3 w = U - u;
            D3 t(s.tangent[j]);
            double w_par = w.dot(t);
            D3 w_perp = w - t * w_par;
            double drag = double(s.drag[j]);
            double ycap = double(s.yieldCap[j]);
            double ax = std::clamp(R * drag * w_par, -R * ycap, R * ycap);
            D3 req = w_perp * R + t * ax;
            D3 sub = (j == 0 ? p0 : p1) / mi;
            double err = (sub - req).norm();
            if (!std::isfinite(err) || err > 2e-4) {
                std::ostringstream oss;
                oss << "observer: nodal contact residual " << err << " exceeds 2e-4 at site " << i << " body " << j;
                throw std::runtime_error(oss.str());
            }
        }
    }

    double delta = std::max(0.0, ((Q[0] + Q[1]) / dt - 85.0) / 120.0 - a);
    double E[2]{};
    for (int l = 0; l < 2; ++l) {
        D3 U0 = v_fin[0] + w_fin[0].cross(D3(cl.arm[l][0]));
        D3 U1 = v_fin[1] + w_fin[1].cross(D3(cl.arm[l][1]));
        E[l] = cl.trial[l] + dt * D3(cl.direction[l]).dot(U1 - U0) - delta;
        double Q_req = 3200.0 * dt * std::max(0.0, E[l]);
        double qerr = std::abs(Q[l] - Q_req);
        if (!std::isfinite(qerr) || qerr > 2e-4) {
            std::ostringstream oss;
            oss << "observer: clutch tensile residual " << qerr << " exceeds 2e-4 on limb " << l;
            throw std::runtime_error(oss.str());
        }
    }

    double spring_diff = 0.0;
    for (int l = 0; l < 2; ++l) {
        double ep = std::max(0.0, E[l]);
        double bp = std::max(0.0, cl.trial[l]);
        spring_diff += ep * ep - bp * bp;
    }
    double balance = (K_after - K_before) + 1600.0 * spring_diff + 85.0 * delta + 60.0 * ((a + delta) * (a + delta) - a * a);
    if (!std::isfinite(balance) || balance > 2e-4) {
        std::ostringstream oss;
        oss << "observer: dissipation violation " << balance << " > 2e-4";
        throw std::runtime_error(oss.str());
    }
}
} // namespace tissue
