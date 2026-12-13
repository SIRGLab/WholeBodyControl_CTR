// Reference tip trajectories (same as wbc/trajectories.py): T samples, centred above the robot base.
#pragma once

#include <array>
#include <cmath>
#include <string>
#include <vector>

namespace wbc {

inline std::vector<std::array<double, 3>> reference(const std::string& name, int T = 100) {
    const double Z0 = 0.12, PI = 3.14159265358979323846;
    std::vector<std::array<double, 3>> g;
    for (int i = 0; i <= T; ++i) {
        const double t = i, w = 2 * PI * t / T;
        if (name == "circle") {
            g.push_back({0.05 * std::cos(w), 0.05 * std::sin(w), Z0});
        } else if (name == "square") {
            const double h = 0.03, c[5][2] = {{h, h}, {-h, h}, {-h, -h}, {h, -h}, {h, h}};
            const double u = 4.0 * std::fmod(t, T) / T;
            const int k = std::min(static_cast<int>(u), 3);
            g.push_back({c[k][0] + (u - k) * (c[k + 1][0] - c[k][0]), c[k][1] + (u - k) * (c[k + 1][1] - c[k][1]), Z0});
        } else if (name == "s_shape") {
            g.push_back({0.03 * std::cos(w), 0.05 * std::sin(2 * w), Z0});
        } else if (name == "ellipse") {
            g.push_back({0.05 * std::cos(w), 0.03 * std::sin(w), Z0 + 0.01 * std::sin(2 * w)});
        } else if (name == "helix") {
            g.push_back({0.03 * std::cos(2 * w), 0.03 * std::sin(2 * w), 0.09 + 0.04 * t / T});
        }
    }
    return g;
}

}  // namespace wbc
