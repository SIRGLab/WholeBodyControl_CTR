// Cosserat rod model of a multi-segment tendon-driven continuum robot under tip and distributed loads.
// It is the "real robot" of the simulations: the Shape-NODE is trained on its shapes, and the policies
// are tested on it in closed loop.
//
// Cosserat rod, with n(s) the internal force (world frame) of the tip load F and the distributed load f:
//   r' = R e3,   R' = R [u]x,   u' = -K^-1 ( [u]x K u + [e3]x R^T n(s) ),   n(s) = F + f (l - s)
//   l_i' = || e3 + [u]x d_i ||                                      (cable path length)
// Boundary conditions: r(0) = 0, R(0) = I, u_z(0) = 0, l_i(0) = 0, l_i(end) = L_i.
//
// Each segment carries two independent cables, at d_1 = [delta, 0, 0] and d_2 = [0, delta, 0].
// The action of a segment is [extension, pull of cable 1, pull of cable 2]:
//   segment length l = l0 + extension,  L_1 = l - pull_1,  L_2 = l - pull_2.
// The unknowns are the curvatures u0 = [u_x, u_y] at each segment base; the sensitivities
// J = du/du0, D = dR/du0 and Gamma = dl/du0 are integrated with the rod for the shooting solvers.
#pragma once

#include <array>
#include <vector>

namespace wbc {

using Vec3 = std::array<double, 3>;
using Mat3 = std::array<double, 9>;  // row-major
constexpr int MAX_SEGMENTS = 8;

struct Robot {
    int segments = 3;
    double length = 0.05;              // rest length of each segment [m]
    double EI = 300e3 * 7.363e-9;      // bending stiffness [N m^2]
    double GJ = 70e3 * 1.4726e-8;      // torsional stiffness [N m^2]
    double delta = 7.5e-3;             // cable offset from the backbone [m]
    int steps = 30;                    // RK4 steps per segment
};

struct Loads {
    Vec3 tip{0, 0, 0};          // point force at the robot tip, world frame [N]
    Vec3 distributed{0, 0, 0};  // uniform force per length along the robot, world frame [N/m]
};

struct Solution {
    int segments = 0;
    double eps[2 * MAX_SEGMENTS] = {};    // cable length error l_i(end) - L_i per segment
    double Gamma[4 * MAX_SEGMENTS] = {};  // dl/du0 (2x2, row-major) per segment
    Vec3 tip{0, 0, 0};
    Mat3 R{1, 0, 0, 0, 1, 0, 0, 0, 1};
    std::vector<Vec3> backbone;
    std::vector<Mat3> frames;  // R along the backbone (with backbone = true)
    double eps_norm() const;
};

// Integrate the robot as an initial-value problem for the base curvatures u0 (2 per segment).
Solution integrate(const Robot& robot, const double* action, const double* u0, const Loads& loads,
                   bool backbone = false);

// Constant-curvature curvatures, u_y = pull_1 / (delta l), u_x = -pull_2 / (delta l): the exact
// solution without loads.
void constant_curvature(const Robot& robot, const double* action, double* u0);

// Shooting solvers for the boundary-value problem; u0 is the warm start and the result.
struct ShootResult {
    int integrations = 0;
    bool converged = false;
};
ShootResult shoot_newton(const Robot& robot, const double* action, const Loads& loads, double* u0,
                         double tol = 1e-12);  // finite-difference Newton (reference)
ShootResult shoot_lm(const Robot& robot, const double* action, const Loads& loads, double* u0, double tol);

}  // namespace wbc
