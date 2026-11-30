// montgomery64.hpp
//
// 64bit 全域（奇数 n ∈ [3, 2^64 − 1]）で使えるモンゴメリ乗算器。R = 2^64。
//
//   メンバ
//     n      : 法（奇数）
//     n_inv  : n · n_inv ≡ −1 (mod 2^64)（ニュートン法 5 反復で n^{-1} を求めて符号を反転）
//     r2     : R^2 mod n = 2^128 mod n（通常表現 → モンゴメリ表現の変換に使う）
//     one    : R mod n = 2^64 mod n（モンゴメリ表現の 1）
//
//   REDC(T)（T < n·2^64）
//     m = (T mod 2^64) · n_inv mod 2^64,  t = (T + m·n) / 2^64
//     T + m·n は n ≥ 2^63 のとき 128bit を超えうる（< 2^65 · n）。そこで上位 64bit どうしを足し、
//     下位 64bit の桁上がり（T mod 2^64 ≠ 0 のとき必ず 1）と、上位の加算のあふれを明示的に扱う。
//     t < 2n なので、あふれたか t ≥ n なら n を 1 回引けば [0, n) に入る。
//
//   add / sub も n ≥ 2^63 で a + b が 2^64 を超える場合を分岐で扱う。
//
// 標準の C++20 と unsigned __int128（GCC / Clang の拡張。__extension__ で -Wpedantic の警告を抑える）だけを使う。

#pragma once

#include <bit>
#include <cstdint>

namespace prime_research {

__extension__ typedef unsigned __int128 uint128_t;

struct Montgomery64 {
    std::uint64_t n = 0;
    std::uint64_t n_inv = 0;  // n · n_inv ≡ −1 (mod 2^64)
    std::uint64_t r2 = 0;     // 2^128 mod n
    std::uint64_t one = 0;    // 2^64 mod n

    Montgomery64() = default;
    // n は 3 以上の奇数（偶数・1 は呼び出し側で除くこと）
    explicit constexpr Montgomery64(std::uint64_t modulus) noexcept { init(modulus); }

    constexpr void init(std::uint64_t modulus) noexcept {
        n = modulus;
        // 奇数 n では n·n ≡ 1 (mod 8) なので x0 = n は下位 3bit が正しい逆元。
        // x_{k+1} = x_k (2 − n x_k) で正しいビット数が倍になる：3 → 6 → 12 → 24 → 48 → 96 ≥ 64
        std::uint64_t inv = modulus;
        for (int i = 0; i < 5; ++i) inv *= 2 - modulus * inv;
        n_inv = 0 - inv;
        one = (0 - modulus) % modulus;  // 2^64 − n ≡ 2^64 (mod n)
        r2 = static_cast<std::uint64_t>(static_cast<uint128_t>(one) * one % modulus);
    }

    // REDC：T · 2^{-64} mod n（T < n · 2^64）
    [[nodiscard]] constexpr std::uint64_t reduce(uint128_t T) const noexcept {
        const auto t_lo = static_cast<std::uint64_t>(T);
        const auto t_hi = static_cast<std::uint64_t>(T >> 64);
        const std::uint64_t m = t_lo * n_inv;
        const uint128_t mn = static_cast<uint128_t>(m) * n;
        const auto mn_hi = static_cast<std::uint64_t>(mn >> 64);
        // t_lo + (mn mod 2^64) ≡ 0 (mod 2^64) なので、下位からの桁上がりは t_lo ≠ 0 のとき 1
        const std::uint64_t carry = t_lo != 0 ? 1 : 0;
        const std::uint64_t s1 = t_hi + mn_hi;
        const bool of1 = s1 < t_hi;
        const std::uint64_t s2 = s1 + carry;
        const bool of2 = s2 < s1;
        return (of1 || of2 || s2 >= n) ? s2 - n : s2;
    }

    [[nodiscard]] constexpr std::uint64_t mul(std::uint64_t a, std::uint64_t b) const noexcept {
        return reduce(static_cast<uint128_t>(a) * b);
    }
    [[nodiscard]] constexpr std::uint64_t sqr(std::uint64_t a) const noexcept { return mul(a, a); }

    // a, b ∈ [0, n)。a + b が 2^64 を超えるか n 以上なら n を引く
    [[nodiscard]] constexpr std::uint64_t add(std::uint64_t a, std::uint64_t b) const noexcept {
        const std::uint64_t s = a + b;
        return (s < a || s >= n) ? s - n : s;
    }
    [[nodiscard]] constexpr std::uint64_t sub(std::uint64_t a, std::uint64_t b) const noexcept {
        return a >= b ? a - b : a - b + n;  // 2^64 を法とする加減算で正しく折り返す
    }
    [[nodiscard]] constexpr std::uint64_t neg(std::uint64_t a) const noexcept { return a ? n - a : 0; }

    [[nodiscard]] constexpr std::uint64_t to_mont(std::uint64_t x) const noexcept { return mul(x % n, r2); }
    [[nodiscard]] constexpr std::uint64_t from_mont(std::uint64_t x) const noexcept { return reduce(x); }
    [[nodiscard]] constexpr std::uint64_t minus_one() const noexcept { return n - one; }  // モンゴメリ表現の −1

    // base_mont^exp（底も結果もモンゴメリ表現）。左から右への 2 進法
    [[nodiscard]] constexpr std::uint64_t pow(std::uint64_t base_mont, std::uint64_t exp) const noexcept {
        if (exp == 0) return one;
        std::uint64_t x = base_mont;
        for (int bit = 62 - std::countl_zero(exp); bit >= 0; --bit) {
            x = sqr(x);
            if ((exp >> bit) & 1) x = mul(x, base_mont);
        }
        return x;
    }
};

// 検算用：unsigned __int128 による通常の剰余演算
[[nodiscard]] constexpr std::uint64_t mulmod_u128(std::uint64_t a, std::uint64_t b, std::uint64_t m) noexcept {
    return static_cast<std::uint64_t>(static_cast<uint128_t>(a) * b % m);
}
[[nodiscard]] constexpr std::uint64_t powmod_u128(std::uint64_t a, std::uint64_t e, std::uint64_t m) noexcept {
    std::uint64_t r = 1 % m;
    a %= m;
    while (e) {
        if (e & 1) r = mulmod_u128(r, a, m);
        a = mulmod_u128(a, a, m);
        e >>= 1;
    }
    return r;
}

// コンパイル時の検査：最大の 64bit 素数 2^64 − 59 と 2^63 + 29、小さい法
namespace detail {
constexpr bool montgomery64_self_test() noexcept {
    constexpr std::uint64_t mods[] = {3ull, 5ull, 1000000007ull, (1ull << 63) + 29, 18446744073709551557ull,
                                      18446744073709551615ull};
    for (std::uint64_t m : mods) {
        const Montgomery64 M(m);
        if (static_cast<std::uint64_t>(m * (0 - M.n_inv)) != 1) return false;  // n · n^{-1} ≡ 1
        const std::uint64_t xs[] = {0, 1, 2, m - 1, m - 2, m / 2, m / 2 + 1, 0x9E3779B97F4A7C15ull % m};
        for (std::uint64_t a : xs)
            for (std::uint64_t b : xs) {
                const std::uint64_t am = M.to_mont(a), bm = M.to_mont(b);
                if (M.from_mont(am) != a) return false;
                if (M.from_mont(M.mul(am, bm)) != mulmod_u128(a, b, m)) return false;
                if (M.from_mont(M.add(am, bm)) != static_cast<std::uint64_t>((static_cast<uint128_t>(a) + b) % m))
                    return false;
                if (M.from_mont(M.sub(am, bm)) != static_cast<std::uint64_t>((static_cast<uint128_t>(a) + m - b) % m))
                    return false;
            }
        // フェルマーの小定理（素数の法のとき）
        if (m == 18446744073709551557ull || m == 1000000007ull) {
            if (M.from_mont(M.pow(M.to_mont(2), m - 1)) != 1) return false;
        }
    }
    return true;
}
static_assert(montgomery64_self_test(), "Montgomery64 failed its compile-time self test");
}  // namespace detail

}  // namespace prime_research
