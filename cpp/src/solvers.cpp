// Shooting solvers for the boundary-value problem: the unknowns are the base curvatures u0
// (2 per segment), the residual is the cable length error at the segment ends.
#include <algorithm>
#include <cmath>
#include <vector>

#include "wbc/cosserat.hpp"

namespace wbc {
namespace {

using Vec = std::vector<double>;

double norm(const Vec& v) {
    double s = 0;
    for (double x : v) s += x * x;
    return std::sqrt(s);
}

// Solve A x = b (n x n, row-major) by Gaussian elimination with partial pivoting.
bool lin_solve(std::vector<double> A, Vec& b) {
    const int n = static_cast<int>(b.size());
    for (int k = 0; k < n; ++k) {
        int p = k;
        for (int i = k + 1; i < n; ++i)
            if (std::abs(A[i * n + k]) > std::abs(A[p * n + k])) p = i;
        if (std::abs(A[p * n + k]) < 1e-300) return false;
        if (p != k) {
            for (int j = 0; j < n; ++j) std::swap(A[k * n + j], A[p * n + j]);
            std::swap(b[k], b[p]);
        }
        for (int i = k + 1; i < n; ++i) {
            const double f = A[i * n + k] / A[k * n + k];
            for (int j = k; j < n; ++j) A[i * n + j] -= f * A[k * n + j];
            b[i] -= f * b[k];
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        for (int j = i + 1; j < n; ++j) b[i] -= A[i * n + j] * b[j];
        b[i] /= A[i * n + i];
    }
    return true;
}

struct Problem {
    const Robot& robot;
    const double* action;
    const Loads& loads;
    int n;
    int count = 0;
    Vec residual(const Vec& x) {
        ++count;
        const Solution s = integrate(robot, action, x.data(), loads);
        return Vec(s.eps, s.eps + n);
    }
    // forward-difference Jacobian (n x n, row-major)
    std::vector<double> jacobian(const Vec& x, const Vec& e) {
        std::vector<double> J(n * n);
        for (int k = 0; k < n; ++k) {
            Vec xp = x;
            const double h = 1e-6 * std::max(1.0, std::abs(x[k]));
            xp[k] += h;
            const Vec ep = residual(xp);
            for (int i = 0; i < n; ++i) J[i * n + k] = (ep[i] - e[i]) / h;
        }
        return J;
    }
};

}  // namespace

ShootResult shoot_newton(const Robot& robot, const double* action, const Loads& loads, double* u0, double tol) {
    Problem pb{robot, action, loads, 2 * robot.segments};
    Vec x(u0, u0 + pb.n), e = pb.residual(x);
    ShootResult res;
    for (int it = 0; it < 60 && norm(e) >= tol; ++it) {
        Vec d = e;
        if (!lin_solve(pb.jacobian(x, e), d)) break;
        double t = 1.0;
        bool ok = false;
        for (int ls = 0; ls < 30; ++ls, t *= 0.5) {
            Vec xt = x;
            for (int i = 0; i < pb.n; ++i) xt[i] -= t * d[i];
            const Vec et = pb.residual(xt);
            if (norm(et) < norm(e)) {
                x = xt, e = et, ok = true;
                break;
            }
        }
        if (!ok) break;
    }
    std::copy(x.begin(), x.end(), u0);
    res.integrations = pb.count;
    res.converged = norm(e) < tol;
    return res;
}

ShootResult shoot_lm(const Robot& robot, const double* action, const Loads& loads, double* u0, double tol) {
    Problem pb{robot, action, loads, 2 * robot.segments};
    const int n = pb.n;
    Vec x(u0, u0 + n), e = pb.residual(x);
    double mu = 1e-3;
    for (int it = 0; it < 100 && norm(e) >= tol; ++it) {
        const auto J = pb.jacobian(x, e);
        // scale-invariant damping: (J^T J + mu diag(J^T J)) d = -J^T e
        std::vector<double> JtJ(n * n, 0.0);
        Vec g(n, 0.0);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                for (int k = 0; k < n; ++k) JtJ[i * n + j] += J[k * n + i] * J[k * n + j];
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < n; ++k) g[i] -= J[k * n + i] * e[k];
        bool ok = false;
        for (int tries = 0; tries < 12 && !ok; ++tries) {
            auto A = JtJ;
            for (int i = 0; i < n; ++i) A[i * n + i] *= (1.0 + mu);
            Vec d = g;
            if (lin_solve(A, d)) {
                Vec xt = x;
                for (int i = 0; i < n; ++i) xt[i] += d[i];
                const Vec et = pb.residual(xt);
                if (norm(et) < norm(e)) {
                    x = xt, e = et, ok = true;
                    mu = std::max(mu * 0.3, 1e-9);
                }
            }
            if (!ok) mu *= 10.0;
        }
        if (!ok) break;
    }
    std::copy(x.begin(), x.end(), u0);
    return {pb.count, norm(e) < tol};
}

}  // namespace wbc
