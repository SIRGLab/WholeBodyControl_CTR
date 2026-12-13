// Checks of the Cosserat model and of the neural-network runtime.
#include <cmath>
#include <cstdio>
#include <random>
#include <string>

#include "wbc/cosserat.hpp"
#include "wbc/nn.hpp"

using namespace wbc;

static int failures = 0;
static void check(const char* name, double value, double tol) {
    const bool ok = value < tol;
    std::printf("[%s] %-58s %.3e\n", ok ? "PASS" : "FAIL", name, value);
    failures += !ok;
}

// A Shape-NODE whose learned parts are zero: it must equal the unloaded Cosserat model (constant curvature).
static Tensors prior_shape_node(int S, int n_aug, int hidden) {
    Tensors t;
    std::mt19937 rng(1);
    std::normal_distribution<double> nd(0.0, 0.1);
    auto layer = [&](const std::string& p, int i, int n_in, int n_out, bool zero) {
        std::vector<double> W(static_cast<std::size_t>(n_in * n_out)), b(static_cast<std::size_t>(n_out));
        if (!zero)
            for (double& w : W) w = nd(rng);
        t[p + "." + std::to_string(i) + ".weight"] = W;
        t[p + "." + std::to_string(i) + ".bias"] = b;
    };
    for (const std::string p : {"shape.f", "shape.base"}) {
        const int n_in = p == "shape.f" ? 12 + n_aug : 3 * S, n_out = p == "shape.f" ? 2 + n_aug : 2 * S + n_aug;
        layer(p, 0, n_in, hidden, false);
        layer(p, 2, hidden, hidden, false);
        layer(p, 4, hidden, n_out, true);
    }
    t["shape.segments"] = {double(S)};
    t["shape.n_aug"] = {double(n_aug)};
    t["shape.pps"] = {10.0};
    t["shape.delta"] = {7.5e-3};
    t["shape.length"] = {0.05};
    t["shape.u_scale"] = {20.0};
    t["shape.du_scale"] = {100.0};
    t["shape.du0_scale"] = {10.0};
    return t;
}

int main() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> ext(-0.015, 0.015), pull(-0.012, 0.012);
    Robot robot;
    robot.segments = 3, robot.steps = 40;

    // 1. Without loads the constant-curvature curvatures meet the cable lengths exactly
    double worst = 0;
    for (int trial = 0; trial < 20; ++trial) {
        double a[9], u[6];
        for (int j = 0; j < 3; ++j) a[3 * j] = ext(rng), a[3 * j + 1] = pull(rng), a[3 * j + 2] = pull(rng);
        constant_curvature(robot, a, u);
        worst = std::max(worst, integrate(robot, a, u, Loads{}).eps_norm());
    }
    check("constant curvature meets the cable lengths without loads", worst, 1e-10);

    // 2. Newton shooting under the weight and a payload
    worst = 0;
    Loads L;
    L.tip = {0, 0, -0.049};
    L.distributed = {0, 0, -1.0};
    for (int trial = 0; trial < 20; ++trial) {
        double a[9], u[6];
        for (int j = 0; j < 3; ++j) a[3 * j] = ext(rng), a[3 * j + 1] = pull(rng), a[3 * j + 2] = pull(rng);
        constant_curvature(robot, a, u);
        shoot_newton(robot, a, L, u);
        worst = std::max(worst, integrate(robot, a, u, L).eps_norm());
    }
    check("Newton shooting under load (20 random actions)", worst, 1e-10);

    // 3. Shape-NODE with zero learned terms equals the unloaded Cosserat model
    const ShapeNode sn(prior_shape_node(3, 2, 32));
    worst = 0;
    for (int trial = 0; trial < 20; ++trial) {
        double a[9], u[6], P[93];
        for (int j = 0; j < 3; ++j) a[3 * j] = ext(rng), a[3 * j + 1] = pull(rng), a[3 * j + 2] = pull(rng);
        constant_curvature(robot, a, u);
        robot.steps = 200;
        const Solution s = integrate(robot, a, u, Loads{});
        robot.steps = 40;
        sn.forward(a, P);
        for (int k = 0; k < 3; ++k) worst = std::max(worst, std::fabs(P[90 + k] - s.tip[k]));
    }
    check("Shape-NODE prior equals the Cosserat model (tip, m)", worst, 1e-5);

    // 4. Downsampling indices
    double B[93], D[30];
    for (int i = 0; i < 93; ++i) B[i] = i / 3;
    downsample(B, 31, 10, D);
    check("downsampled points are every third backbone point", std::fabs(D[0] - 3) + std::fabs(D[27] - 30), 1e-12);

    std::printf(failures ? "%d test(s) failed\n" : "all tests passed\n", failures);
    return failures ? 1 : 0;
}
