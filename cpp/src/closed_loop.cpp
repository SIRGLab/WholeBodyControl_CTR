// Closed-loop whole-body control of the Cosserat robot with the exported Shape-NODE and Control-NODE.
//
//   ./build/wbc_closed_loop ../trainedModel/wbc_models.bin ../results/control
//
// Every sample: the Shape-NODE predicts the backbone for the current actions, the policy reads it with the
// measured tip (Gaussian noise of 0.33 mm) and the next target, and the new actions are applied to the
// robot (Cosserat rod under its weight and a payload, solved exactly). The approach to the first target
// (20 samples) is not counted in the error.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "wbc/cosserat.hpp"
#include "wbc/nn.hpp"
#include "wbc/trajectories.hpp"

using namespace wbc;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <wbc_models.bin> <out_dir>\n", argv[0]);
        return 1;
    }
    const Tensors t = load_tensors(argv[1]);
    const ShapeNode sn(t);
    const ControlNode pi(t);
    const std::string out = argv[2];
    const int S = sn.segments(), np = sn.points();

    Robot robot;  // the real robot of wbc/config.py
    robot.segments = S, robot.length = 0.05, robot.delta = 7.0e-3, robot.steps = 40;
    Loads loads;
    loads.tip = {0, 0, -0.005 * 9.81};
    loads.distributed = {0, 0, -1.0};

    std::ofstream csv(out + "/cpp_closed_loop.csv");
    csv << "trajectory,k,gx,gy,gz,x,y,z\n";
    std::FILE* summary = std::fopen((out + "/cpp_closed_loop_summary.txt").c_str(), "w");
    double t_ctrl = 0, t_plant = 0;
    long n_ctrl = 0;
    for (const std::string name : {"circle", "square", "s_shape", "ellipse", "helix"}) {
        std::mt19937 rng(0);
        std::normal_distribution<double> noise(0.0, 0.00033);
        const auto ref = reference(name);
        std::vector<double> q(3 * S, 0.0), qn(3 * S), P(3 * np), shape(3 * pi.n_shape()), u(2 * S);
        constant_curvature(robot, q.data(), u.data());
        shoot_newton(robot, q.data(), loads, u.data());
        Solution sol = integrate(robot, q.data(), u.data(), loads);
        // targets: 20 samples from the start to the first point, then the trajectory
        std::vector<std::array<double, 3>> goals;
        for (int k = 1; k <= 20; ++k) {
            const double a = k / 20.0;
            goals.push_back({sol.tip[0] + a * (ref[0][0] - sol.tip[0]), sol.tip[1] + a * (ref[0][1] - sol.tip[1]),
                             sol.tip[2] + a * (ref[0][2] - sol.tip[2])});
        }
        for (std::size_t k = 1; k < ref.size(); ++k) goals.push_back(ref[k]);
        double se[3] = {0, 0, 0};
        int n = 0;
        for (std::size_t k = 0; k < goals.size(); ++k) {
            auto t0 = Clock::now();
            sn.forward(q.data(), P.data());
            downsample(P.data(), np, pi.n_shape(), shape.data());
            const double x[3] = {sol.tip[0] + noise(rng), sol.tip[1] + noise(rng), sol.tip[2] + noise(rng)};
            pi.act(q.data(), shape.data(), x, goals[k].data(), qn.data());
            t_ctrl += std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
            ++n_ctrl;
            q = qn;
            t0 = Clock::now();
            shoot_newton(robot, q.data(), loads, u.data());
            sol = integrate(robot, q.data(), u.data(), loads);
            t_plant += std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
            csv << name << "," << k << "," << goals[k][0] << "," << goals[k][1] << "," << goals[k][2] << ","
                << sol.tip[0] << "," << sol.tip[1] << "," << sol.tip[2] << "\n";
            if (k >= 20)
                for (int i = 0; i < 3; ++i) se[i] += std::pow(sol.tip[i] - goals[k][i], 2), n += (i == 0);
        }
        std::printf("%-8s RMSE x %.3f  y %.3f  z %.3f mm\n", name.c_str(), 1e3 * std::sqrt(se[0] / n),
                    1e3 * std::sqrt(se[1] / n), 1e3 * std::sqrt(se[2] / n));
        std::fprintf(summary, "%s %.6f %.6f %.6f\n", name.c_str(), 1e3 * std::sqrt(se[0] / n),
                     1e3 * std::sqrt(se[1] / n), 1e3 * std::sqrt(se[2] / n));
    }
    std::printf("Shape-NODE + Control-NODE: %.1f us per sample; Cosserat robot: %.1f us per sample\n",
                t_ctrl / n_ctrl, t_plant / n_ctrl);
    std::fprintf(summary, "timing_us %.3f %.3f\n", t_ctrl / n_ctrl, t_plant / n_ctrl);
    std::fclose(summary);
    return 0;
}
