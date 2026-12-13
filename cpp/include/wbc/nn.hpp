// Inference of the trained Shape-NODE and Control-NODE (weights exported by scripts/export_models.py).
//
// File format (little endian): "WBC1", then a sequence of named blocks: name (int32 length + bytes),
// count (int64), float64 data. A multilayer perceptron "<prefix>" is stored as "<prefix>.<i>.weight"
// (out x in, row-major) and "<prefix>.<i>.bias" for its Linear layers i; LeakyReLU (slope 0.01) between them.
#pragma once

#include <map>
#include <string>
#include <vector>

namespace wbc {

using Tensors = std::map<std::string, std::vector<double>>;
Tensors load_tensors(const std::string& path);

class MLP {
public:
    MLP() = default;
    MLP(const Tensors& t, const std::string& prefix);
    void forward(const double* x, double* y) const;
    int n_in() const { return in_.empty() ? 0 : in_.front(); }
    int n_out() const { return out_.empty() ? 0 : out_.back(); }

private:
    std::vector<std::vector<double>> W_, b_;
    std::vector<int> in_, out_;
    mutable std::vector<double> h0_, h1_;
};

// Shape-NODE: rod kinematics p' = R e3, R' = R [u]x along each segment, learned curvature rate u' and base
// curvature correction, RK4 in normalised arc length with pps steps per segment.
class ShapeNode {
public:
    explicit ShapeNode(const Tensors& t);
    int segments() const { return S_; }
    int points() const { return S_ * pps_ + 1; }
    // q: 3 S actions; out: points() x 3 backbone positions
    void forward(const double* q, double* out) const;

private:
    void rhs(const double* R, const double* u, const double* a, double rem, double* dp, double* dR, double* du,
             double* da) const;
    MLP f_, base_;
    int S_, n_aug_, pps_;
    double delta_, length_, u_scale_, du_scale_, du0_scale_;
};

// Control-NODE policy: next actions from the current actions, the downsampled shape, the tip and the target.
class ControlNode {
public:
    explicit ControlNode(const Tensors& t);
    int n_shape() const { return n_shape_; }
    // shape: n_shape x 3 points (the backbone downsampled, without the base)
    void act(const double* q, const double* shape, const double* x, const double* g, double* q_next) const;

private:
    MLP net_;
    int S_, n_shape_;
    std::vector<double> center_, range_;
};

// The n_shape points of the policy input from a full backbone of S pps + 1 points.
void downsample(const double* backbone, int n_points, int n_shape, double* out);

}  // namespace wbc
