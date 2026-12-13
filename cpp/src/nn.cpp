#include "wbc/nn.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace wbc {

Tensors load_tensors(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    char magic[4];
    f.read(magic, 4);
    if (std::strncmp(magic, "WBC1", 4) != 0) throw std::runtime_error(path + ": not a WBC1 file");
    Tensors t;
    while (true) {
        std::int32_t len = 0;
        if (!f.read(reinterpret_cast<char*>(&len), 4)) break;
        std::string name(static_cast<std::size_t>(len), '\0');
        f.read(&name[0], len);
        std::int64_t n = 0;
        f.read(reinterpret_cast<char*>(&n), 8);
        std::vector<double> v(static_cast<std::size_t>(n));
        f.read(reinterpret_cast<char*>(v.data()), n * 8);
        t[name] = std::move(v);
    }
    return t;
}

static double scalar(const Tensors& t, const std::string& k) {
    auto it = t.find(k);
    if (it == t.end() || it->second.empty()) throw std::runtime_error("missing " + k);
    return it->second[0];
}

MLP::MLP(const Tensors& t, const std::string& prefix) {
    for (int i = 0; i < 16; ++i) {
        auto w = t.find(prefix + "." + std::to_string(i) + ".weight");
        if (w == t.end()) continue;
        const auto& b = t.at(prefix + "." + std::to_string(i) + ".bias");
        out_.push_back(static_cast<int>(b.size()));
        in_.push_back(static_cast<int>(w->second.size() / b.size()));
        // stored transposed (in x out) so that the product is a sequence of vectorisable axpy updates
        const int n_out = out_.back(), n_in = in_.back();
        std::vector<double> WT(w->second.size());
        for (int r = 0; r < n_out; ++r)
            for (int c = 0; c < n_in; ++c)
                WT[static_cast<std::size_t>(c) * n_out + r] = w->second[static_cast<std::size_t>(r) * n_in + c];
        W_.push_back(std::move(WT));
        b_.push_back(b);
    }
    if (W_.empty()) throw std::runtime_error("no layers for " + prefix);
    int widest = 0;
    for (int o : out_) widest = std::max(widest, o);
    for (int i : in_) widest = std::max(widest, i);
    h0_.resize(static_cast<std::size_t>(widest)), h1_.resize(static_cast<std::size_t>(widest));
}

void MLP::forward(const double* x, double* y) const {
    std::copy(x, x + in_[0], h0_.begin());
    for (std::size_t l = 0; l < W_.size(); ++l) {
        const int n = out_[l], m = in_[l];
        const double* WT = W_[l].data();
        double* acc = h1_.data();
        std::copy(b_[l].begin(), b_[l].end(), acc);
        for (int j = 0; j < m; ++j) {
            const double xj = h0_[static_cast<std::size_t>(j)];
            const double* w = WT + static_cast<std::size_t>(j) * n;
            for (int i = 0; i < n; ++i) acc[i] += w[i] * xj;
        }
        if (l + 1 == W_.size()) {
            std::copy(acc, acc + n, y);
        } else {
            for (int i = 0; i < n; ++i) acc[i] = acc[i] > 0 ? acc[i] : 0.01 * acc[i];
            std::swap(h0_, h1_);
        }
    }
}

// ------------------------------------------------------------------------------------------- Shape-NODE
ShapeNode::ShapeNode(const Tensors& t)
    : f_(t, "shape.f"), base_(t, "shape.base"), S_(static_cast<int>(scalar(t, "shape.segments"))),
      n_aug_(static_cast<int>(scalar(t, "shape.n_aug"))), pps_(static_cast<int>(scalar(t, "shape.pps"))),
      delta_(scalar(t, "shape.delta")), length_(scalar(t, "shape.length")), u_scale_(scalar(t, "shape.u_scale")),
      du_scale_(scalar(t, "shape.du_scale")), du0_scale_(scalar(t, "shape.du0_scale")) {}

void ShapeNode::rhs(const double* R, const double* u, const double* a, double rem, double* dp, double* dR,
                    double* du, double* da) const {
    double x[32], y[16];
    for (int i = 0; i < 9; ++i) x[i] = R[i];
    x[9] = u[0] / u_scale_, x[10] = u[1] / u_scale_;
    for (int i = 0; i < n_aug_; ++i) x[11 + i] = a[i];
    x[11 + n_aug_] = rem / (length_ * S_);
    f_.forward(x, y);
    dp[0] = R[2], dp[1] = R[5], dp[2] = R[8];
    // R [u]x with u = (ux, uy, 0)
    for (int i = 0; i < 3; ++i) {
        const double r0 = R[3 * i], r1 = R[3 * i + 1], r2 = R[3 * i + 2];
        dR[3 * i + 0] = -r2 * u[1];
        dR[3 * i + 1] = r2 * u[0];
        dR[3 * i + 2] = r0 * u[1] - r1 * u[0];
    }
    du[0] = du_scale_ * y[0], du[1] = du_scale_ * y[1];
    for (int i = 0; i < n_aug_; ++i) da[i] = y[2 + i];
}

void ShapeNode::forward(const double* q, double* out) const {
    const int S = S_, na = n_aug_;
    std::vector<double> qin(static_cast<std::size_t>(3 * S)), corr(static_cast<std::size_t>(2 * S + na));
    double total = 0;
    for (int i = 0; i < 3 * S; ++i) qin[static_cast<std::size_t>(i)] = q[i] / 0.01;
    for (int j = 0; j < S; ++j) total += length_ + q[3 * j];
    base_.forward(qin.data(), corr.data());
    // state y = p(3) R(9) u(2) a(na)
    const int n = 14 + na;
    double y[32], k[4][32], t[32];
    for (double& v : y) v = 0;
    y[3] = y[7] = y[11] = 1.0;
    for (int i = 0; i < na; ++i) y[14 + i] = corr[static_cast<std::size_t>(2 * S + i)];
    out[0] = out[1] = out[2] = 0;
    double s = 0;
    const double h = 1.0 / pps_;
    auto eval = [&](const double* yy, double rem, double l, double* dy) {
        rhs(yy + 3, yy + 12, yy + 14, rem, dy, dy + 3, dy + 12, dy + 14);
        for (int i = 0; i < n; ++i) dy[i] *= l;
    };
    for (int j = 0; j < S; ++j) {
        const double l = length_ + q[3 * j];
        y[12] = -q[3 * j + 2] / (delta_ * l) + du0_scale_ * corr[static_cast<std::size_t>(2 * j)];
        y[13] = q[3 * j + 1] / (delta_ * l) + du0_scale_ * corr[static_cast<std::size_t>(2 * j + 1)];
        for (int st = 0; st < pps_; ++st) {
            eval(y, total - s, l, k[0]);
            for (int i = 0; i < n; ++i) t[i] = y[i] + 0.5 * h * k[0][i];
            eval(t, total - s - 0.5 * h * l, l, k[1]);
            for (int i = 0; i < n; ++i) t[i] = y[i] + 0.5 * h * k[1][i];
            eval(t, total - s - 0.5 * h * l, l, k[2]);
            for (int i = 0; i < n; ++i) t[i] = y[i] + h * k[2][i];
            eval(t, total - s - h * l, l, k[3]);
            for (int i = 0; i < n; ++i) y[i] += h / 6.0 * (k[0][i] + 2 * k[1][i] + 2 * k[2][i] + k[3][i]);
            s += h * l;
            const int idx = j * pps_ + st + 1;
            out[3 * idx] = y[0], out[3 * idx + 1] = y[1], out[3 * idx + 2] = y[2];
        }
    }
}

// ----------------------------------------------------------------------------------------- Control-NODE
ControlNode::ControlNode(const Tensors& t)
    : net_(t, "policy.net"), S_(static_cast<int>(scalar(t, "policy.segments"))),
      n_shape_(static_cast<int>(scalar(t, "policy.n_shape"))), center_(t.at("policy.center")),
      range_(t.at("policy.range")) {}

void ControlNode::act(const double* q, const double* shape, const double* x, const double* g, double* q_next) const {
    std::vector<double> z(static_cast<std::size_t>(net_.n_in())), y(static_cast<std::size_t>(3 * S_));
    std::size_t k = 0;
    for (int i = 0; i < 3 * S_; ++i) z[k++] = (q[i] - center_[static_cast<std::size_t>(i)]) / range_[static_cast<std::size_t>(i)];
    for (int i = 0; i < 3 * n_shape_; ++i) z[k++] = shape[i] / 0.1;
    for (int i = 0; i < 3; ++i) z[k++] = x[i] / 0.1;
    for (int i = 0; i < 3; ++i) z[k++] = (g[i] - x[i]) / 0.01;
    net_.forward(z.data(), y.data());
    for (int i = 0; i < 3 * S_; ++i)
        q_next[i] = center_[static_cast<std::size_t>(i)] + range_[static_cast<std::size_t>(i)] * std::tanh(y[static_cast<std::size_t>(i)]);
}

void downsample(const double* backbone, int n_points, int n_shape, double* out) {
    // same indices as torch.linspace(0, n - 1, m + 1).round()[1:] (round half to even)
    for (int i = 1; i <= n_shape; ++i) {
        const double v = static_cast<double>(n_points - 1) * i / n_shape;
        const int idx = static_cast<int>(std::nearbyint(v));
        for (int k = 0; k < 3; ++k) out[3 * (i - 1) + k] = backbone[3 * idx + k];
    }
}

}  // namespace wbc
