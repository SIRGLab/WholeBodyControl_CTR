#include "wbc/cosserat.hpp"

#include <cmath>

namespace wbc {
namespace {

inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
inline double dot(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// State of one segment: r(3) R(9) u(3) l(2) J(3x2) D(2 x 3x3) Gamma(2x2)
constexpr int NS = 3 + 9 + 3 + 2 + 6 + 18 + 4;
constexpr int iR = 3, iU = 12, iL = 15, iJ = 17, iD = 23, iG = 41;

struct Ctx {
    double EI, GJ, delta;
    Vec3 F, f;
    double total;  // total robot length
};

void rhs(const Ctx& c, double s, const double* y, double* dy) {
    const double* R = y + iR;
    const Vec3 u = {y[iU], y[iU + 1], y[iU + 2]};
    const double rem = c.total - s;
    const Vec3 n = {c.F[0] + c.f[0] * rem, c.F[1] + c.f[1] * rem, c.F[2] + c.f[2] * rem};
    const Vec3 Ku = {c.EI * u[0], c.EI * u[1], c.GJ * u[2]};
    const Vec3 Kinv = {1.0 / c.EI, 1.0 / c.EI, 1.0 / c.GJ};
    // R^T n
    const Vec3 v = {R[0] * n[0] + R[3] * n[1] + R[6] * n[2], R[1] * n[0] + R[4] * n[1] + R[7] * n[2],
                    R[2] * n[0] + R[5] * n[1] + R[8] * n[2]};
    const Vec3 a = cross(u, Ku);
    const Vec3 e3v = {-v[1], v[0], 0.0};  // e3 x v
    for (int i = 0; i < 3; ++i) dy[iU + i] = -Kinv[i] * (a[i] + e3v[i]);
    // r' = R e3, R' = R [u]x
    dy[0] = R[2], dy[1] = R[5], dy[2] = R[8];
    const double H[9] = {0, -u[2], u[1], u[2], 0, -u[0], -u[1], u[0], 0};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            dy[iR + 3 * i + j] = R[3 * i] * H[j] + R[3 * i + 1] * H[3 + j] + R[3 * i + 2] * H[6 + j];
    // cables
    const Vec3 d[2] = {{c.delta, 0, 0}, {0, c.delta, 0}};
    Vec3 g[2];
    double gn[2];
    for (int w = 0; w < 2; ++w) {
        const Vec3 ud = cross(u, d[w]);
        g[w] = {ud[0], ud[1], 1.0 + ud[2]};
        gn[w] = std::sqrt(dot(g[w], g[w]));
        dy[iL + w] = gn[w];
    }
    // sensitivities
    for (int k = 0; k < 2; ++k) {
        const Vec3 Jk = {y[iJ + k], y[iJ + 2 + k], y[iJ + 4 + k]};
        const double* Dk = y + iD + 9 * k;
        const Vec3 KJ = {c.EI * Jk[0], c.EI * Jk[1], c.GJ * Jk[2]};
        const Vec3 Dn = {Dk[0] * n[0] + Dk[3] * n[1] + Dk[6] * n[2], Dk[1] * n[0] + Dk[4] * n[1] + Dk[7] * n[2],
                         Dk[2] * n[0] + Dk[5] * n[1] + Dk[8] * n[2]};
        const Vec3 t1 = cross(Ku, Jk), t2 = cross(u, KJ);
        const Vec3 t3 = {-Dn[1], Dn[0], 0.0};
        for (int i = 0; i < 3; ++i) dy[iJ + 2 * i + k] = Kinv[i] * (t1[i] - t2[i] - t3[i]);
        const double HJ[9] = {0, -Jk[2], Jk[1], Jk[2], 0, -Jk[0], -Jk[1], Jk[0], 0};
        double* dD = dy + iD + 9 * k;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                dD[3 * i + j] = Dk[3 * i] * H[j] + Dk[3 * i + 1] * H[3 + j] + Dk[3 * i + 2] * H[6 + j] +
                                R[3 * i] * HJ[j] + R[3 * i + 1] * HJ[3 + j] + R[3 * i + 2] * HJ[6 + j];
        for (int w = 0; w < 2; ++w) {
            const Vec3 dg = cross(Jk, d[w]);
            dy[iG + 2 * w + k] = dot(g[w], dg) / gn[w];
        }
    }
}

}  // namespace

double Solution::eps_norm() const {
    double s = 0;
    for (int i = 0; i < 2 * segments; ++i) s += eps[i] * eps[i];
    return std::sqrt(s);
}

void constant_curvature(const Robot& robot, const double* action, double* u0) {
    for (int j = 0; j < robot.segments; ++j) {
        const double l = robot.length + action[3 * j];
        u0[2 * j] = -action[3 * j + 2] / (robot.delta * l);
        u0[2 * j + 1] = action[3 * j + 1] / (robot.delta * l);
    }
}

Solution integrate(const Robot& robot, const double* action, const double* u0, const Loads& loads,
                   bool backbone) {
    Ctx c{robot.EI, robot.GJ, robot.delta, loads.tip, loads.distributed, 0.0};
    for (int j = 0; j < robot.segments; ++j) c.total += robot.length + action[3 * j];
    Solution sol;
    sol.segments = robot.segments;
    double y[NS], k1[NS], k2[NS], k3[NS], k4[NS], t[NS];
    Vec3 r = {0, 0, 0};
    Mat3 R = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    if (backbone) sol.backbone.push_back(r), sol.frames.push_back(R);
    double s = 0.0;
    for (int j = 0; j < robot.segments; ++j) {
        const double l = robot.length + action[3 * j];
        for (double& v : y) v = 0.0;
        for (int i = 0; i < 3; ++i) y[i] = r[i];
        for (int i = 0; i < 9; ++i) y[iR + i] = R[i];
        y[iU] = u0[2 * j], y[iU + 1] = u0[2 * j + 1], y[iU + 2] = 0.0;
        y[iJ + 0] = 1.0, y[iJ + 3] = 1.0;  // J(0) = [e1 e2]
        const double h = l / robot.steps;
        for (int st = 0; st < robot.steps; ++st) {
            rhs(c, s, y, k1);
            for (int i = 0; i < NS; ++i) t[i] = y[i] + 0.5 * h * k1[i];
            rhs(c, s + 0.5 * h, t, k2);
            for (int i = 0; i < NS; ++i) t[i] = y[i] + 0.5 * h * k2[i];
            rhs(c, s + 0.5 * h, t, k3);
            for (int i = 0; i < NS; ++i) t[i] = y[i] + h * k3[i];
            rhs(c, s + h, t, k4);
            for (int i = 0; i < NS; ++i) y[i] += (h / 6.0) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
            s += h;
            if (backbone) {
                sol.backbone.push_back({y[0], y[1], y[2]});
                Mat3 Rk;
                for (int i = 0; i < 9; ++i) Rk[i] = y[iR + i];
                sol.frames.push_back(Rk);
            }
        }
        sol.eps[2 * j] = y[iL] - (l - action[3 * j + 1]);
        sol.eps[2 * j + 1] = y[iL + 1] - (l - action[3 * j + 2]);
        for (int i = 0; i < 4; ++i) sol.Gamma[4 * j + i] = y[iG + i];
        for (int i = 0; i < 3; ++i) r[i] = y[i];
        for (int i = 0; i < 9; ++i) R[i] = y[iR + i];
    }
    sol.tip = r;
    sol.R = R;
    return sol;
}

// ------------------------------------------------------------------------------------------------
}  // namespace wbc
