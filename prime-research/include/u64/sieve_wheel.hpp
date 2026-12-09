// sieve_wheel.hpp
//
// 素数表の比較基準（bench_nibble_entropy の照合と π(x) で、16 decade / ワードのニブル表と比べる）
//   - OddBitSieve    : 奇数のみ 1bit（n = 2i + 1 をビット i に。64 個の奇数 = 128 個の整数 / ワード、0.5 bit/整数）
//   - Wheel30Sieve   : 法 30 ホイールのバイト表（30 個の整数 = 1 バイト、剰余 1, 7, 11, 13, 17, 19, 23, 29 を
//                      ビット 0〜7 に。8 バイト = 240 個の整数 / ワード、8/30 ≈ 0.267 bit/整数）
//   どちらもワードごとの累積 popcount を持ち、π(x) を O(1) で求める（PackedNibbleSieve と同じ方式）。
//   比較のための表なので、構築は std::vector<bool> の篩から写すだけにする（構築時間は比べない）。
//
//   ニブル表（4 bit / decade = 0.4 bit/整数）との密度の関係：
//     奇数のみ 0.5 > ニブル 0.4 > 法 30 ホイール 0.267（= Caraccioli の固定長 8/3 bit/decade と同じ密度）

#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace prime_research {

// ===========================================================================
// 奇数のみ 1bit
// ===========================================================================

struct OddBitSieve {
    std::uint64_t nmax = 0;
    std::vector<std::uint64_t> words;  // ビット i（ワード i / 64 の i % 64）⇔ 2i + 1 が素数（1 は 0）
    std::vector<std::uint64_t> cum;    // cum[w] = words[0 .. w) の popcount の合計

    [[nodiscard]] std::size_t bytes_table() const noexcept { return words.size() * sizeof(std::uint64_t); }
    [[nodiscard]] std::size_t bytes_cumulative() const noexcept { return cum.size() * sizeof(std::uint64_t); }
};

[[nodiscard]] inline OddBitSieve build_odd_bit_sieve(const std::vector<bool>& full) {
    OddBitSieve s;
    s.nmax = full.size() - 1;
    const std::uint64_t nodd = (s.nmax + 1) / 2;  // 1, 3, …, nmax 以下の奇数の個数
    s.words.assign(static_cast<std::size_t>(nodd / 64 + 1), 0);
    for (std::uint64_t i = 1; i < nodd; ++i)
        if (full[static_cast<std::size_t>(2 * i + 1)]) s.words[static_cast<std::size_t>(i >> 6)] |= std::uint64_t{1} << (i & 63);
    s.cum.assign(s.words.size() + 1, 0);
    for (std::size_t w = 0; w < s.words.size(); ++w)
        s.cum[w + 1] = s.cum[w] + static_cast<std::uint64_t>(std::popcount(s.words[w]));
    return s;
}

// π(x)（0 ≤ x ≤ nmax）
[[nodiscard]] inline std::uint64_t pi_from_odd_bits(std::uint64_t x, const OddBitSieve& s) noexcept {
    if (x > s.nmax) x = s.nmax;
    if (x < 2) return 0;
    const std::uint64_t i = (x - 1) / 2;  // 2i + 1 ≤ x となる最大の i
    const std::size_t w = static_cast<std::size_t>(i >> 6);
    const unsigned b = static_cast<unsigned>(i & 63);
    const std::uint64_t part = b == 63 ? ~std::uint64_t{0} : (std::uint64_t{2} << b) - 1;  // ビット 0..b
    return 1 + s.cum[w] + static_cast<std::uint64_t>(std::popcount(s.words[w] & part));  // 1 は素数 2
}

// ===========================================================================
// 法 30 ホイールのバイト表
// ===========================================================================

inline constexpr std::array<std::uint8_t, 8> WHEEL30_RESIDUES = {1, 7, 11, 13, 17, 19, 23, 29};

// x mod 240（0..239）以下の剰余を持つスロットのマスク（ワード = 8 バイト = 240 個の整数）
inline constexpr std::array<std::uint64_t, 240> WHEEL30_WORD_PREFIX = [] {
    std::array<std::uint64_t, 240> t{};
    for (unsigned x = 0; x < 240; ++x)
        for (unsigned byte = 0; byte < 8; ++byte)
            for (unsigned bit = 0; bit < 8; ++bit)
                if (30 * byte + WHEEL30_RESIDUES[bit] <= x) t[x] |= std::uint64_t{1} << (8 * byte + bit);
    return t;
}();

struct Wheel30Sieve {
    std::uint64_t nmax = 0;
    std::vector<std::uint64_t> words;  // ワード w のバイト j のビット k ⇔ 240w + 30j + WHEEL30_RESIDUES[k] が素数（1 は 0）
    std::vector<std::uint64_t> cum;

    [[nodiscard]] std::size_t bytes_table() const noexcept { return (nmax / 30 + 1); }  // 実際に要るバイト数
    [[nodiscard]] std::size_t bytes_cumulative() const noexcept { return cum.size() * sizeof(std::uint64_t); }
};

[[nodiscard]] inline Wheel30Sieve build_wheel30_sieve(const std::vector<bool>& full) {
    Wheel30Sieve s;
    s.nmax = full.size() - 1;
    s.words.assign(static_cast<std::size_t>(s.nmax / 240 + 1), 0);
    for (std::uint64_t base = 0; base <= s.nmax; base += 30)
        for (unsigned k = 0; k < 8; ++k) {
            const std::uint64_t n = base + WHEEL30_RESIDUES[k];
            if (n <= s.nmax && n > 1 && full[static_cast<std::size_t>(n)]) {
                const std::uint64_t slot = (base / 30) * 8 + k;  // バイト base/30 のビット k
                s.words[static_cast<std::size_t>(slot >> 6)] |= std::uint64_t{1} << (slot & 63);
            }
        }
    s.cum.assign(s.words.size() + 1, 0);
    for (std::size_t w = 0; w < s.words.size(); ++w)
        s.cum[w + 1] = s.cum[w] + static_cast<std::uint64_t>(std::popcount(s.words[w]));
    return s;
}

// π(x)（0 ≤ x ≤ nmax）
[[nodiscard]] inline std::uint64_t pi_from_wheel30(std::uint64_t x, const Wheel30Sieve& s) noexcept {
    if (x > s.nmax) x = s.nmax;
    if (x < 2) return 0;
    const std::uint64_t small = x >= 5 ? 3 : (x >= 3 ? 2 : 1);  // 2, 3, 5
    const std::size_t w = static_cast<std::size_t>(x / 240);
    return small + s.cum[w] + static_cast<std::uint64_t>(std::popcount(s.words[w] & WHEEL30_WORD_PREFIX[x - 240 * w]));
}

}  // namespace prime_research
