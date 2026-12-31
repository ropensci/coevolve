#pragma once
#include <stan/model/model_header.hpp>

// Batched two-trait transitions. Each output is [F | V | chol(V) | d].
// Stan differentiates the upstream Lyapunov solve, A inverse b and the
// scalar invariants. All inputs except lengths share one autodiff type.
// The callback stores only arena-owned pointers until the reverse pass.
namespace coev_detail {
using stan::math::vari;
template <class T> inline T *scratch(size_t count) {
  return stan::math::ChainableStack::instance_->memalloc_.alloc_array<T>(count);
}
struct Row2 {
  vari *y[14];
  double c, s, c_mu, s_mu, c_disc, s_disc, c_det, s_det;
};
inline Row2 coefficients(double mu, double disc, double det, double t) {
  Row2 r{};
  // Follow exp_2x2 through all three discriminant regimes. In the real
  // branch differentiate the stable eigenvalue det / (mu - sqrt(disc))
  // with respect to the three independent inputs, including det.
  double a = disc * t * t;
  if (a > 1e-8) {
    const double w = std::sqrt(disc), den = mu - w;
    const double ep = std::exp((det / den) * t), e = std::exp(-2 * w * t);
    r.c = .5 * ep * (1 + e);
    r.s = -.5 * ep * std::expm1(-2 * w * t) / w;
    const double q = -(det / den) * t / den;
    r.c_mu = q * r.c;
    r.s_mu = q * r.s;
    r.c_det = r.c * t / den;
    r.s_det = r.s * t / den;
    r.c_disc = (-ep * t * e - r.c_mu) / (2 * w);
    r.s_disc = ((ep * t * e - r.s) / w - r.s_mu) / (2 * w);
  } else {
    const double em = std::exp(mu * t);
    if (a < -1e-8) {
      double w = std::sqrt(-disc);
      r.c = em * std::cos(w * t);
      r.s = em * std::sin(w * t) / w;
      r.c_disc = t * r.s / 2;
      r.s_disc = (r.s - r.c * t) / (2 * w * w);
    } else {
      r.c = em * (1 + .5 * a + a * a / 24);
      r.s = em * t * (1 + a / 6 + a * a / 120);
      r.c_disc = em * (.5 + a / 12) * t * t;
      r.s_disc = em * t * (1. / 6 + a / 60) * t * t;
    }
    r.c_mu = r.c * t;
    r.s_mu = r.s * t;
  }
  return r;
}
struct Args2 {
  vari *mu, *disc, *det, *a[4], *h11, *h12, *h22, *b[2];
};
inline void reverse_table(int n, const Row2 *rows, const Args2 &x) {
  using M = Eigen::Matrix2d;
  using V = Eigen::Vector2d;
  M h, a;
  V b;
  h << x.h11->val_, x.h12->val_, x.h12->val_, x.h22->val_;
  for (int i = 0; i < 4; ++i)
    a.data()[i] = x.a[i]->val_;
  for (int i = 0; i < 2; ++i)
    b(i) = x.b[i]->val_;
  for (int u = n - 1; u >= 0; --u) {
    const auto &r = rows[u];
    auto y = r.y;
    M phi, gf, gv;
    for (int i = 0; i < 4; ++i) {
      phi.data()[i] = y[i]->val_;
      gf.data()[i] = y[i]->adj_;
    }
    V gd(y[12]->adj_, y[13]->adj_);
    V gb = (phi - M::Identity()).transpose() * gd;
    for (int i = 0; i < 2; ++i)
      x.b[i]->adj_ += gb[i];
    gf.noalias() += gd * b.transpose();
    // Lower Cholesky pullback, including both direct covariance consumers.
    double l11 = y[8]->val_, l21 = y[9]->val_, l22 = y[11]->val_;
    double t22 = .5 * y[11]->adj_ / l22;
    double t21 = y[9]->adj_ - 2 * l21 * t22;
    gv(0, 0) = y[4]->adj_ + .5 * (y[8]->adj_ - l21 * t21 / l11) / l11;
    gv(0, 1) = gv(1, 0) = .5 * (y[5]->adj_ + y[6]->adj_ + t21 / l11);
    gv(1, 1) = y[7]->adj_ + t22;
    // V = H - F H F'. Both off-diagonal entries come from H[1,2].
    M gh = gv - phi.transpose() * gv * phi;
    x.h11->adj_ += gh(0, 0);
    x.h12->adj_ += gh(0, 1) + gh(1, 0);
    x.h22->adj_ += gh(1, 1);
    gf.noalias() -= 2 * gv * phi * h;
    double gc = gf.trace(), gs = (gf.array() * a.array()).sum();
    for (int i = 0; i < 4; ++i)
      x.a[i]->adj_ += r.s * gf.data()[i];
    x.mu->adj_ += gc * r.c_mu + gs * r.s_mu;
    x.disc->adj_ += gc * r.c_disc + gs * r.s_disc;
    x.det->adj_ += gc * r.c_det + gs * r.s_det;
  }
}
} // namespace coev_detail

template <class S, class A, class H, class B>
auto coev_table2(const S &mu, const S &disc, const S &det, const A &a,
                 const H &h, const B &b, const std::vector<double> &dt,
                 std::ostream *) {
  using namespace coev_detail;
  using stan::math::value_of;
  constexpr bool ad = std::is_same_v<S, stan::math::var>;
  using Mat = Eigen::Matrix<S, -1, -1>;
  const int n = dt.size();
  std::vector<Mat> result(n, Mat(2, 7));
  Row2 *rows = nullptr;
  if constexpr (ad)
    rows = scratch<Row2>(n);
  const double q11 = value_of(h(0, 0)), q12 = value_of(h(0, 1)),
               q22 = value_of(h(1, 1));
  for (int u = 0; u < n; ++u) {
    auto r = coefficients(value_of(mu), value_of(disc), value_of(det), dt[u]);
    const double p11 = r.c + r.s * value_of(a(0, 0)),
                 p12 = r.s * value_of(a(0, 1));
    const double p21 = r.s * value_of(a(1, 0)),
                 p22 = r.c + r.s * value_of(a(1, 1));
    const double v11 =
        q11 - (p11 * p11 * q11 + 2. * p11 * p12 * q12 + p12 * p12 * q22);
    const double v21 =
        q12 - (p21 * (p11 * q11 + p12 * q12) + p22 * (p11 * q12 + p12 * q22));
    const double v22 =
        q22 - (p21 * p21 * q11 + 2. * p21 * p22 * q12 + p22 * p22 * q22);
    if (!(v11 > 0 && std::isfinite(v11)))
      throw std::domain_error("chol_2x2: matrix is not positive definite");
    const double l11 = std::sqrt(v11), l21 = v21 / l11, d22 = v22 - l21 * l21;
    if (!(d22 > 0 && std::isfinite(d22)))
      throw std::domain_error("chol_2x2: matrix is not positive definite");
    const double d1 = (p11 - 1.) * value_of(b(0)) + p12 * value_of(b(1));
    const double d2 = p21 * value_of(b(0)) + (p22 - 1.) * value_of(b(1));
    double block[] = {p11, p21, p12, p22, v11, v21,
                      v21, v22, l11, l21, 0.,  std::sqrt(d22),
                      d1,  d2};
    for (int i = 0; i < 14; ++i) {
      result[u].data()[i] = block[i];
      if constexpr (ad)
        r.y[i] = result[u].data()[i].vi_;
    }
    if constexpr (ad)
      rows[u] = r;
  }
  if constexpr (ad) {
    Args2 x{mu.vi_,      disc.vi_,
            det.vi_,     {a(0, 0).vi_, a(1, 0).vi_, a(0, 1).vi_, a(1, 1).vi_},
            h(0, 0).vi_, h(0, 1).vi_,
            h(1, 1).vi_, {b(0).vi_, b(1).vi_}};
    stan::math::reverse_pass_callback([=]() { reverse_table(n, rows, x); });
  }
  return result;
}
