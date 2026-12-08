// fit.hpp
//
// 計測値の当てはめ（上界の掃引 3-B で使う）
//   weighted_least_squares(X, y, w) : 重み付き最小二乗 y ≈ Xβ。係数 β、その共分散行列、重み付きの決定係数を返す
//       共分散は σ̂²·(XᵀWX)⁻¹、σ̂² = Σ w_i r_i² / (m − p)（重みは相対的な大きさだけが意味をもつので、平均 1 に正規化する）。
//       相対誤差の当てはめでは w_i = 1 / y_i² とする（探索時間が 400 ms の点と 100 ms の点の揺らぎを同じ割合として扱う）
//   ratio_with_se(a, b, …)          : a / b と、デルタ法による標準誤差
//       Var(a/b) ≈ Var(a)/b² − 2a·Cov(a, b)/b³ + a²·Var(b)/b⁴

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace prime_research {

struct LsqFit {
    bool ok = false;
    std::vector<double> beta;
    std::vector<std::vector<double>> cov;  // β の共分散行列
    double r2 = 0;                         // 重み付きの決定係数
    [[nodiscard]] double se(std::size_t i) const { return ok ? std::sqrt(std::max(cov[i][i], 0.0)) : 0.0; }
};

// 列ごとに最大の絶対値で正規化してから正規方程式 (ZᵀWZ) γ = ZᵀWy を作り、ZᵀWZ の逆行列をガウス・ジョルダン法
// （部分ピボット選択）で求める。データ点が係数の数以下、全て 0 の列、特異な行列のときは ok = false
inline LsqFit weighted_least_squares(const std::vector<std::vector<double>>& X, const std::vector<double>& y,
                                     std::vector<double> w) {
    LsqFit f;
    const std::size_t m = X.size(), p = m ? X[0].size() : 0;
    if (p == 0 || m < p + 1 || y.size() != m || w.size() != m) return f;
    double wsum = 0;
    for (double v : w) {
        if (!(v > 0) || !std::isfinite(v)) return f;
        wsum += v;
    }
    for (double& v : w) v *= static_cast<double>(m) / wsum;
    std::vector<double> scale(p, 0.0);
    for (const auto& row : X) {
        if (row.size() != p) return f;
        for (std::size_t j = 0; j < p; ++j) scale[j] = std::max(scale[j], std::fabs(row[j]));
    }
    for (double v : scale)
        if (v == 0) return f;
    // A = [ZᵀWZ | I]、b = ZᵀWy
    std::vector<std::vector<double>> A(p, std::vector<double>(2 * p, 0.0));
    std::vector<double> b(p, 0.0);
    for (std::size_t r = 0; r < m; ++r)
        for (std::size_t i = 0; i < p; ++i) {
            const double zi = X[r][i] / scale[i];
            for (std::size_t j = 0; j < p; ++j) A[i][j] += w[r] * zi * X[r][j] / scale[j];
            b[i] += w[r] * zi * y[r];
        }
    double diag_max = 0;
    for (std::size_t i = 0; i < p; ++i) {
        diag_max = std::max(diag_max, std::fabs(A[i][i]));
        A[i][p + i] = 1.0;
    }
    for (std::size_t c = 0; c < p; ++c) {
        std::size_t piv = c;
        for (std::size_t r = c + 1; r < p; ++r)
            if (std::fabs(A[r][c]) > std::fabs(A[piv][c])) piv = r;
        if (std::fabs(A[piv][c]) <= 1e-12 * diag_max) return f;
        std::swap(A[c], A[piv]);
        const double d = A[c][c];
        for (double& v : A[c]) v /= d;
        for (std::size_t r = 0; r < p; ++r) {
            if (r == c || A[r][c] == 0) continue;
            const double t = A[r][c];
            for (std::size_t j = 0; j < 2 * p; ++j) A[r][j] -= t * A[c][j];
        }
    }
    // γ = (ZᵀWZ)⁻¹ ZᵀWy、β_j = γ_j / scale_j
    f.beta.assign(p, 0.0);
    for (std::size_t i = 0; i < p; ++i) {
        double g = 0;
        for (std::size_t j = 0; j < p; ++j) g += A[i][p + j] * b[j];
        f.beta[i] = g / scale[i];
    }
    double ss_res = 0, ybar = 0;
    for (std::size_t r = 0; r < m; ++r) ybar += w[r] * y[r];
    ybar /= static_cast<double>(m);  // 正規化した重みの和は m
    double ss_tot = 0;
    for (std::size_t r = 0; r < m; ++r) {
        double pred = 0;
        for (std::size_t j = 0; j < p; ++j) pred += f.beta[j] * X[r][j];
        ss_res += w[r] * (y[r] - pred) * (y[r] - pred);
        ss_tot += w[r] * (y[r] - ybar) * (y[r] - ybar);
    }
    const double sigma2 = ss_res / static_cast<double>(m - p);
    f.cov.assign(p, std::vector<double>(p, 0.0));
    for (std::size_t i = 0; i < p; ++i)
        for (std::size_t j = 0; j < p; ++j) f.cov[i][j] = sigma2 * A[i][p + j] / (scale[i] * scale[j]);
    f.r2 = ss_tot > 0 ? 1.0 - ss_res / ss_tot : 0.0;
    f.ok = true;
    return f;
}

struct RatioEstimate {
    double value = 0;
    double se = 0;
};

inline RatioEstimate ratio_with_se(double a, double b, double var_a, double var_b, double cov_ab) {
    RatioEstimate q;
    if (b == 0) return q;
    q.value = a / b;
    const double v = var_a / (b * b) - 2.0 * a * cov_ab / (b * b * b) + a * a * var_b / (b * b * b * b);
    q.se = std::sqrt(std::max(v, 0.0));
    return q;
}

}  // namespace prime_research
