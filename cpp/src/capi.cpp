// C interface used by the Python package (wbc/cosserat.py, through ctypes).
#include <algorithm>
#include <cstring>
#include <thread>
#include <vector>

#include "wbc/cosserat.hpp"
#include "wbc/nn.hpp"

using namespace wbc;

namespace {

Robot make_robot(const double* p) {
    Robot r;
    r.segments = static_cast<int>(p[0]), r.length = p[1], r.EI = p[2], r.GJ = p[3], r.delta = p[4];
    r.steps = static_cast<int>(p[5]);
    return r;
}

// Exact shape for one action. Returns 1 when the boundary conditions are met to 1e-9 m.
int solve_one(const Robot& robot, int pps, const double* action, const Loads& L, double* u, double* points) {
    double cc[2 * MAX_SEGMENTS];
    constant_curvature(robot, action, cc);
    shoot_newton(robot, action, L, u, 1e-12);
    Solution s = integrate(robot, action, u, L, true);
    if (!(s.eps_norm() < 1e-9)) {  // restart from the no-load solution
        std::copy(cc, cc + 2 * robot.segments, u);
        shoot_lm(robot, action, L, u, 1e-13);
        shoot_newton(robot, action, L, u, 1e-12);
        s = integrate(robot, action, u, L, true);
    }
    const int stride = robot.steps / pps;
    const int n = robot.segments * pps + 1;
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < 3; ++k) points[3 * i + k] = s.backbone[static_cast<std::size_t>(i * stride)][k];
    return s.eps_norm() < 1e-9 ? 1 : 0;
}

}  // namespace

extern "C" {

// params = [segments, length, EI, GJ, delta, steps]; loads = [tip(3), distributed(3)].
// actions: n x (3 segments); points: n x (segments * pps + 1) x 3 backbone points, pps per segment at equal
// arc length; u: n x (2 segments) base curvatures, used as the warm start when warm != 0; ok: n flags.
void wbc_solve_batch(const double* params, const double* loads, int pps, int n, const double* actions, double* u,
                     int warm, double* points, int* ok, int threads) {
    const Robot robot = make_robot(params);
    Loads L;
    std::memcpy(L.tip.data(), loads, 3 * sizeof(double));
    std::memcpy(L.distributed.data(), loads + 3, 3 * sizeof(double));
    const int S = robot.segments, np = (S * pps + 1) * 3;
    auto work = [&](int begin, int end) {
        for (int i = begin; i < end; ++i) {
            double* ui = u + 2 * S * i;
            if (!warm) constant_curvature(robot, actions + 3 * S * i, ui);
            ok[i] = solve_one(robot, pps, actions + 3 * S * i, L, ui, points + static_cast<std::size_t>(np) * i);
        }
    };
    threads = std::max(1, std::min(threads, n));
    std::vector<std::thread> pool;
    const int chunk = (n + threads - 1) / threads;
    for (int t = 0; t < threads; ++t) pool.emplace_back(work, t * chunk, std::min(n, (t + 1) * chunk));
    for (auto& th : pool) th.join();
}

// Exported Shape-NODE and Control-NODE (for checking the C++ runtime against PyTorch).
struct wbc_models {
    ShapeNode shape;
    ControlNode policy;
};

wbc_models* wbc_models_load(const char* path) {
    try {
        const Tensors t = load_tensors(path);
        return new wbc_models{ShapeNode(t), ControlNode(t)};
    } catch (...) {
        return nullptr;
    }
}
void wbc_models_free(wbc_models* m) { delete m; }

// q: n x 3S actions; out: n x points x 3
void wbc_shape_node(const wbc_models* m, int n, const double* q, double* out) {
    const int S = m->shape.segments(), np = m->shape.points();
    for (int i = 0; i < n; ++i) m->shape.forward(q + 3 * S * i, out + 3 * np * i);
}

// One policy step: shape is the n_shape x 3 downsampled backbone
void wbc_policy(const wbc_models* m, const double* q, const double* shape, const double* x, const double* g,
                double* q_next) {
    m->policy.act(q, shape, x, g, q_next);
}

}  // extern "C"
