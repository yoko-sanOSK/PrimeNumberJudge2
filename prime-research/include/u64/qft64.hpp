// qft64.hpp
//
// Grantham の Quadratic Frobenius Test（QFT）64bit 版（比較用）
//   J. Grantham, "A probable prime test with high confidence", J. Number Theory 72 (1998) 32–47.
//   （手順は著者の知識に基づく。原典とは未照合）
//
//   パラメータ (b, c) は (b^2 + 4c / n) = −1 かつ (−c / n) = 1。環 R = Z_n[x] / (x^2 − b x − c) で
//     1. min(50000, √n) 以下の素数で試し割り
//     2. n が平方数なら合成数
//     3. x^{(n+1)/2} が Z_n に入らない（x の係数が 0 でない）なら合成数
//     4. x^{n+1} ≠ −c なら合成数
//     5. n^2 − 1 = 2^r s（s 奇数）として、x^s ≠ 1 かつ全ての 0 ≤ j ≤ r − 2 で x^{2^j s} ≠ −1 なら合成数
//   素数 n では R は位数 n^2 の体で、x^n は共役根、x · x̄ = −c なので 3〜5 を満たす。
//
//   (b, c) は固定の種 seed と n から作った乱数（SplitMix64）で選ぶので、同じ (n, seed) には常に同じ結果を返す
//   （呼び出し順によらない）。b, c ∈ [1, n − 1]。c = −1（mod n）付近の退化した多項式（x^2 − x + 1 など、
//   x が 1 のべき根になる場合）は乱数ではまず選ばれず、Grantham の誤り確率の評価の前提（乱択）にも合う。

#pragma once

#include <bit>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#include "common/types.hpp"
#include "u64/bpsw64.hpp"
#include "u64/miller_rabin64.hpp"
#include "u64/montgomery64.hpp"

namespace prime_research {

inline constexpr std::uint64_t kQftDefaultSeed = 0x51F15EEDC0FFEEull;
inline constexpr std::uint64_t kQftTrialBound = 50000;

namespace detail {
[[nodiscard]] constexpr std::uint64_t splitmix64(std::uint64_t& s) noexcept {
    std::uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
inline const std::vector<std::uint32_t>& qft_trial_primes() {
    static const std::vector<std::uint32_t> primes = [] {
        std::vector<std::uint32_t> p;
        std::vector<bool> comp(kQftTrialBound + 1, false);
        for (std::uint32_t i = 2; i <= kQftTrialBound; ++i) {
            if (comp[i]) continue;
            p.push_back(i);
            for (std::uint64_t j = std::uint64_t{i} * i; j <= kQftTrialBound; j += i) comp[static_cast<std::size_t>(j)] = true;
        }
        return p;
    }();
    return primes;
}

// R = Z_n[x] / (x^2 − b x − c) の元 e0 + e1 x（係数はモンゴメリ表現）
struct QftRing {
    const Montgomery64& M;
    std::uint64_t b, c;
    struct E {
        std::uint64_t e0, e1;
    };
    [[nodiscard]] E mul(E p, E q) const noexcept {
        // (p0 + p1 x)(q0 + q1 x) = p0 q0 + c p1 q1 + (p0 q1 + p1 q0 + b p1 q1) x
        const std::uint64_t t = M.mul(p.e1, q.e1);
        return {M.add(M.mul(p.e0, q.e0), M.mul(c, t)), M.add(M.add(M.mul(p.e0, q.e1), M.mul(p.e1, q.e0)), M.mul(b, t))};
    }
    [[nodiscard]] E sqr(E p) const noexcept { return mul(p, p); }
    [[nodiscard]] E mul_x(E p) const noexcept { return {M.mul(c, p.e1), M.add(p.e0, M.mul(b, p.e1))}; }
    [[nodiscard]] E pow_x(uint128_t e) const noexcept {  // x^e（e ≥ 1）
        E r{0, M.one};
        int top = 127;
        while (top > 0 && !((e >> top) & 1)) --top;
        for (int bit = top - 1; bit >= 0; --bit) {
            r = sqr(r);
            if ((e >> bit) & 1) r = mul_x(r);
        }
        return r;
    }
};
}  // namespace detail

template <bool CollectMetrics = false>
[[nodiscard]] bool is_prime_qft_u64(std::uint64_t n, std::uint64_t seed = kQftDefaultSeed, Metrics* m = nullptr) {
    if (n < kSmallPrimeLimit) return is_small_prime(n);
    if ((n & 1) == 0) return false;
    // 1. 試し割り
    for (std::uint32_t p : detail::qft_trial_primes()) {
        if (static_cast<std::uint64_t>(p) * p > n) return true;  // √n まで割り切れなければ素数
        if (n % p == 0) return false;
    }
    // 2. 平方数
    if constexpr (CollectMetrics) {
        if (m) ++m->square_checks;
    }
    if (is_perfect_square_u64(n)) return false;
    // パラメータ (b, c)
    const Montgomery64 M(n);
    std::uint64_t state = seed ^ (n * 0x9E3779B97F4A7C15ull);
    std::uint64_t b = 0, c = 0;
    bool found = false;
    for (int attempt = 0; attempt < 1000 && !found; ++attempt) {
        b = detail::splitmix64(state) % (n - 1) + 1;
        c = detail::splitmix64(state) % (n - 1) + 1;
        const auto disc = static_cast<std::uint64_t>((static_cast<uint128_t>(b) * b + static_cast<uint128_t>(4) * c) % n);
        const std::uint64_t minus_c = n - c;
        const int j1 = jacobi_u64_unsigned(disc, n), j2 = jacobi_u64_unsigned(minus_c, n);
        if constexpr (CollectMetrics) {
            if (m) m->jacobi_calls += 2;
        }
        if (j1 == 0 || j2 == 0) {
            const std::uint64_t g1 = disc ? std::gcd(n, disc) : n, g2 = std::gcd(n, c);
            if ((g1 != 1 && g1 != n) || (g2 != 1 && g2 != n)) return false;  // 自明でない約数
            continue;
        }
        found = j1 == -1 && j2 == 1;
    }
    if (!found) return false;  // 素数なら各条件は確率 1/2 で満たされるので、1000 回失敗する確率は無視できる
    if constexpr (CollectMetrics) {
        if (m) ++m->param_selections;
    }
    const detail::QftRing R{M, M.to_mont(b), M.to_mont(c)};
    const std::uint64_t minus_c_m = M.neg(R.c);
    bool ok = true;
    // 3. x^{(n+1)/2} ∈ Z_n
    const detail::QftRing::E h = R.pow_x((static_cast<uint128_t>(n) + 1) / 2);
    if (h.e1 != 0) ok = false;
    // 4. x^{n+1} = −c
    if (ok) {
        const detail::QftRing::E f = R.sqr(h);
        if (f.e1 != 0 || f.e0 != minus_c_m) ok = false;
    }
    // 5. n^2 − 1 = 2^r s
    if (ok) {
        const uint128_t m2 = static_cast<uint128_t>(n) * n - 1;
        unsigned r = 0;
        uint128_t s = m2;
        while ((s & 1) == 0) {
            s >>= 1;
            ++r;
        }
        detail::QftRing::E y = R.pow_x(s);
        bool pass = y.e1 == 0 && y.e0 == M.one;
        const std::uint64_t m1 = M.minus_one();
        for (unsigned j = 0; !pass && j + 1 < r; ++j) {  // j = 0 .. r − 2
            if (y.e1 == 0 && y.e0 == m1) pass = true;
            y = R.sqr(y);
        }
        ok = pass;
    }
    if constexpr (CollectMetrics) {
        if (m) m->record(Stage::FinalTest, !ok);
    }
    return ok;
}

}  // namespace prime_research
