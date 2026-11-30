// timer.hpp
//
// 厳密なベンチマーク計測のための部品
//   - Stopwatch            : std::chrono::steady_clock（単調増加が保証された時計）による経過時間 [ns]
//   - cycle_counter        : x86-64 は RDTSCP、AArch64 は CNTVCT_EL0 の値（参考値。周波数は CPU による）
//   - do_not_optimize      : 値を「使った」ことにして、計算がコンパイラに消されるのを防ぐ
//   - clobber_memory       : メモリの読み書きを計測区間の外へ移されるのを防ぐ
//   - timer_resolution_ns / timer_overhead_ns : 時計の分解能と、計測そのものにかかる時間
//   - Summary / summarize  : 平均・標準偏差・変動係数・最小・最大・中央値・MAD・分位点・
//                            平均の 95% 信頼区間（t 分布）・中央値の 95% 信頼区間（順序統計量、分布によらない）
//   - measure              : ウォームアップ → 1 標本の繰り返し回数（batch）の自動調整 → measured_runs 個の標本
//
// 計測の方針
//   1 回が短い処理（数 ns〜数 µs）は時計の分解能と読み出しの時間に埋もれるので、batch 回まとめて実行し、
//   その時間を batch で割った値を 1 標本とする。batch は 1 標本が min_sample_ns 以上になるよう倍々で決める。
//   計測の時間（timer_overhead_ns、数十 ns）は 1 標本あたり 1 回だけなので、min_sample_ns = 1 ms なら 0.01% 未満。
//   外れ値は除かずに全標本を返し、外れ値の数（中央値から 5 MAD 以上離れたもの）を別に数える。

#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/types.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif

namespace prime_research {

using Clock = std::chrono::steady_clock;
static_assert(Clock::is_steady, "a monotonic clock is required for benchmarking");

// ===========================================================================
// 時計
// ===========================================================================

class Stopwatch {
public:
    Stopwatch() noexcept : t0_(Clock::now()) {}
    void restart() noexcept { t0_ = Clock::now(); }
    [[nodiscard]] double elapsed_ns() const noexcept {
        return std::chrono::duration<double, std::nano>(Clock::now() - t0_).count();
    }
    [[nodiscard]] double elapsed_ms() const noexcept { return elapsed_ns() * 1e-6; }
    [[nodiscard]] double elapsed_s() const noexcept { return elapsed_ns() * 1e-9; }

private:
    Clock::time_point t0_;
};

// CPU のカウンタ（参考値）。x86-64 の TSC は多くの CPU で一定周波数（コア周波数とは限らない）。
// AArch64 の CNTVCT_EL0 は一定周波数の仮想タイマ（CPU サイクルではない）。それ以外の環境では 0。
inline std::uint64_t cycle_counter() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    unsigned aux;
    return __rdtscp(&aux);
#elif defined(__aarch64__)
    std::uint64_t v;
    __asm__ __volatile__("isb; mrs %0, cntvct_el0" : "=r"(v));
    return v;
#else
    return 0;
#endif
}

// ===========================================================================
// 最適化の抑止（Google Benchmark の DoNotOptimize / ClobberMemory と同じ考え方）
// ===========================================================================

// レジスタに載る小さい値はレジスタかメモリ、それ以外（std::vector など）はメモリとして扱わせる
template <class T>
inline constexpr bool kFitsInRegister = std::is_trivially_copyable_v<T> && sizeof(T) <= sizeof(void*);

template <class T>
inline void do_not_optimize(T const& value) noexcept {
    if constexpr (kFitsInRegister<T>) {
        __asm__ __volatile__("" : : "r,m"(value) : "memory");
    } else {
        __asm__ __volatile__("" : : "m"(value) : "memory");
    }
}
template <class T>
inline void do_not_optimize(T& value) noexcept {
    if constexpr (kFitsInRegister<T>) {
#if defined(__clang__)
        __asm__ __volatile__("" : "+r,m"(value) : : "memory");
#else
        __asm__ __volatile__("" : "+m,r"(value) : : "memory");
#endif
    } else {
        __asm__ __volatile__("" : "+m"(value) : : "memory");
    }
}
inline void clobber_memory() noexcept { __asm__ __volatile__("" : : : "memory"); }

// ===========================================================================
// 時計の性質
// ===========================================================================

// 連続して時計を読んだときの、0 でない差の最小値 [ns]（実効的な分解能）
inline double timer_resolution_ns(int trials = 1000) {
    double best = std::numeric_limits<double>::infinity();
    for (int i = 0; i < trials; ++i) {
        const auto a = Clock::now();
        auto b = Clock::now();
        while (b == a) b = Clock::now();
        best = std::min(best, std::chrono::duration<double, std::nano>(b - a).count());
    }
    return best;
}

// 空の区間を Stopwatch で測ったときの時間の中央値 [ns]（計測そのものの時間）
inline double timer_overhead_ns(int trials = 1000) {
    std::vector<double> v;
    v.reserve(static_cast<std::size_t>(trials));
    for (int i = 0; i < trials; ++i) {
        Stopwatch sw;
        clobber_memory();
        v.push_back(sw.elapsed_ns());
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// ===========================================================================
// 統計
// ===========================================================================

// t 分布の両側 95% 点（上側 2.5% 点）。df ≤ 30 は表、それより大きいときは Cornish–Fisher 展開
// （df = 30 で表の値 2.042 との差は 1e-4 未満）。
inline double t_quantile_975(std::size_t df) noexcept {
    static constexpr double kTable[31] = {std::numeric_limits<double>::infinity(),
                                          12.7062, 4.3027, 3.1824, 2.7764, 2.5706, 2.4469, 2.3646, 2.3060,
                                          2.2622,  2.2281, 2.2010, 2.1788, 2.1604, 2.1448, 2.1314, 2.1199,
                                          2.1098,  2.1009, 2.0930, 2.0860, 2.0796, 2.0739, 2.0687, 2.0639,
                                          2.0595,  2.0555, 2.0518, 2.0484, 2.0452, 2.0423};
    if (df <= 30) return kTable[df];
    const double z = 1.959963984540054, v = static_cast<double>(df);
    const double z3 = z * z * z, z5 = z3 * z * z, z7 = z5 * z * z;
    return z + (z3 + z) / (4 * v) + (5 * z5 + 16 * z3 + 3 * z) / (96 * v * v) +
           (3 * z7 + 19 * z5 + 17 * z3 - 15 * z) / (384 * v * v * v);
}

// 線形補間の分位点（numpy.percentile の既定と同じ）。s は昇順
inline double quantile_sorted(std::span<const double> s, double q) noexcept {
    if (s.empty()) return std::numeric_limits<double>::quiet_NaN();
    const double pos = q * static_cast<double>(s.size() - 1);
    const auto lo = static_cast<std::size_t>(std::floor(pos));
    const std::size_t hi = std::min(lo + 1, s.size() - 1);
    const double frac = pos - static_cast<double>(lo);
    return s[lo] + (s[hi] - s[lo]) * frac;
}

struct Summary {
    std::size_t n = 0;
    double mean = 0, stddev = 0, cv = 0;  // stddev は標本標準偏差（n − 1 で割る）、cv = stddev / mean
    double min = 0, max = 0;
    double median = 0, mad = 0;           // MAD = median(|x − median|)（正規分布なら σ ≈ 1.4826 MAD）
    double p05 = 0, p25 = 0, p75 = 0, p95 = 0;
    double ci95_mean_lo = 0, ci95_mean_hi = 0;      // 平均の 95% 信頼区間（t 分布。正規性を仮定）
    double ci95_median_lo = 0, ci95_median_hi = 0;  // 中央値の 95% 信頼区間（順序統計量。分布を仮定しない）
    std::size_t outliers = 0;                       // |x − median| > 5 MAD の個数（除外はしない）
};

inline Summary summarize(std::span<const double> data) {
    Summary s;
    s.n = data.size();
    if (s.n == 0) return s;
    std::vector<double> v(data.begin(), data.end());
    std::sort(v.begin(), v.end());

    // 平均と分散（Welford 法：桁落ちに強い）
    double mean = 0, m2 = 0;
    std::size_t k = 0;
    for (double x : v) {
        ++k;
        const double d = x - mean;
        mean += d / static_cast<double>(k);
        m2 += d * (x - mean);
    }
    s.mean = mean;
    s.stddev = s.n > 1 ? std::sqrt(m2 / static_cast<double>(s.n - 1)) : 0.0;
    s.cv = mean != 0 ? s.stddev / mean : 0.0;
    s.min = v.front();
    s.max = v.back();
    s.median = quantile_sorted(v, 0.5);
    s.p05 = quantile_sorted(v, 0.05);
    s.p25 = quantile_sorted(v, 0.25);
    s.p75 = quantile_sorted(v, 0.75);
    s.p95 = quantile_sorted(v, 0.95);

    std::vector<double> dev(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) dev[i] = std::abs(v[i] - s.median);
    std::sort(dev.begin(), dev.end());
    s.mad = quantile_sorted(dev, 0.5);
    for (double d : dev)
        if (d > 5.0 * s.mad && s.mad > 0) ++s.outliers;

    const double half = s.n > 1 ? t_quantile_975(s.n - 1) * s.stddev / std::sqrt(static_cast<double>(s.n)) : 0.0;
    s.ci95_mean_lo = s.mean - half;
    s.ci95_mean_hi = s.mean + half;

    // 中央値の信頼区間：x_(j) .. x_(k)（1 始まり）、j = ⌊n/2 − 1.96 √n / 2⌋、k = ⌈1 + n/2 + 1.96 √n / 2⌉
    // （二項分布 B(n, 1/2) の正規近似。n が小さいときは [min, max] に切り詰める）
    const double nn = static_cast<double>(s.n), w = 1.959963984540054 * std::sqrt(nn) / 2.0;
    const auto j = static_cast<std::ptrdiff_t>(std::floor(nn / 2.0 - w));
    const auto kk = static_cast<std::ptrdiff_t>(std::ceil(1.0 + nn / 2.0 + w));
    const std::ptrdiff_t last = static_cast<std::ptrdiff_t>(s.n);
    s.ci95_median_lo = v[static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(j, 1, last) - 1)];
    s.ci95_median_hi = v[static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(kk, 1, last) - 1)];
    return s;
}

// ===========================================================================
// 計測
// ===========================================================================

struct Measurement {
    std::vector<double> ns_per_op;  // 標本（1 回あたりの時間 [ns]）。時系列の順のまま
    std::uint64_t batch = 1;        // 1 標本で f を呼んだ回数
    double calibration_ns = 0;      // batch の調整に使った時間
    Summary summary;
};

// f() の 1 回あたりの時間を計測する。f が値を返す場合は do_not_optimize でその値を使う。
// 計測区間の前後に clobber_memory を置き、入力の準備や結果の確認が区間に入り込まないようにする。
template <class F>
Measurement measure(const BenchmarkConfig& cfg, F&& f) {
    cfg.validate();
    using R = std::invoke_result_t<F&>;
    auto run_batch = [&](std::uint64_t batch) {
        clobber_memory();
        Stopwatch sw;
        for (std::uint64_t i = 0; i < batch; ++i) {
            if constexpr (std::is_void_v<R>) {
                f();
            } else {
                auto r = f();
                do_not_optimize(r);
            }
        }
        clobber_memory();
        return sw.elapsed_ns();
    };

    Measurement m;
    // batch の調整：1 標本が min_sample_ns 以上になるまで倍にする
    Stopwatch cal;
    std::uint64_t batch = 1;
    for (;;) {
        const double t = run_batch(batch);
        if (t >= cfg.min_sample_ns || batch >= cfg.max_batch) break;
        // 目標に届くまでの倍率を見積もる（最大 10 倍ずつ。時間 0 なら 10 倍）
        const double factor = t > 0 ? std::clamp(cfg.min_sample_ns / t * 1.2, 2.0, 10.0) : 10.0;
        batch = std::min<std::uint64_t>(cfg.max_batch, static_cast<std::uint64_t>(static_cast<double>(batch) * factor));
    }
    m.batch = batch;
    m.calibration_ns = cal.elapsed_ns();

    for (std::size_t i = 0; i < cfg.warmup_runs; ++i) (void)run_batch(batch);
    m.ns_per_op.reserve(cfg.measured_runs);
    for (std::size_t i = 0; i < cfg.measured_runs; ++i)
        m.ns_per_op.push_back(run_batch(batch) / static_cast<double>(batch));
    m.summary = summarize(m.ns_per_op);
    return m;
}

// 準備（setup）が毎回必要な処理用：setup() は計測区間の外、body(state) だけを計測する。
// 1 標本 = body を 1 回（batch は使わない）。body の時間が時計の分解能より十分長い処理に使うこと。
template <class Setup, class Body>
Measurement measure_with_setup(const BenchmarkConfig& cfg, Setup&& setup, Body&& body) {
    cfg.validate();
    Measurement m;
    auto once = [&] {
        auto state = setup();
        clobber_memory();
        Stopwatch sw;
        if constexpr (std::is_void_v<std::invoke_result_t<Body&, decltype(state)&>>) {
            body(state);
        } else {
            auto r = body(state);
            do_not_optimize(r);
        }
        clobber_memory();
        const double t = sw.elapsed_ns();
        do_not_optimize(state);
        return t;
    };
    for (std::size_t i = 0; i < cfg.warmup_runs; ++i) (void)once();
    m.ns_per_op.reserve(cfg.measured_runs);
    for (std::size_t i = 0; i < cfg.measured_runs; ++i) m.ns_per_op.push_back(once());
    m.summary = summarize(m.ns_per_op);
    return m;
}

}  // namespace prime_research
