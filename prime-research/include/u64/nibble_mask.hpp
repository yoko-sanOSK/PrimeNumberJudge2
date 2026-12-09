// nibble_mask.hpp
//
// 10 進ブロック（decade）のニブル符号化と、法 30 / 法 210 の分解型ニブルマスク
//
//   n = 10q + r（q = ⌊n/10⌋ が decade の番号、r ∈ {1, 3, 7, 9}）。decade q の 4 候補を 4bit で表す。
//   ビット配置は LSB 順：bit0 = r=1, bit1 = r=3, bit2 = r=7, bit3 = r=9。
//   こうすると std::countr_zero で取り出す順がそのまま n の昇順になり、「x 以下の桁」のマスクも
//   下位からの連続ビットになる。
//   ※ Caraccioli (2026) は重み [8, 4, 2, 1]（r=1 が最上位）なので、ニブル値は 4bit を反転したものになる
//     （reverse_nibble で相互に変換できる。エントロピーなど分布の性質は変わらない）。
//
//   判定規則の一般形（p ≠ 2, 5）：10q + r ≡ 0 (mod p) ⇔ q ≡ c_p(r) := −r · 10^{-1} (mod p)
//     法 3（Ternary Constraint）  ：10 ≡ 1 (mod 3) より q + r ≡ 0。a = q mod 3 で
//                                    a = 0 → r = 3, 9 が 3 の倍数、a = 2 → r = 1, 7 が 3 の倍数
//     法 7（Septenary Constraint）：10 ≡ 3 (mod 7) より 3q + r ≡ 0。b = q mod 7 で
//                                    b = 0 → r = 7、b = 2 → r = 1、b = 4 → r = 9、b = 6 → r = 3
//   Z/21Z ≅ Z/3Z × Z/7Z（中国剰余定理）により、法 210 のマスクは
//     MASK_MOD210(q) = MASK_MOD3[q mod 3] & MASK_MOD7[q mod 7]
//   と、2 つの小さな表の AND に分解できる（21 個の表を持たなくてよい）。
//
//   64bit ワード並列：1 ワード = 16 decade = 160 個の整数（nibble i は bit 4i..4i+3）。
//   16 ≡ 1 (mod 3)、16 ≡ 2 (mod 7) なので、ワード番号 w のパターンは w mod 3 と w mod 7 で決まる。

#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "common/types.hpp"
#include "u64/montgomery64.hpp"

namespace prime_research {

// ===========================================================================
// ビット配置
// ===========================================================================

constexpr std::array<std::uint64_t, 4> BIT_TO_RESIDUE = {1, 3, 7, 9};
constexpr std::array<std::uint8_t, 10> RESIDUE_TO_MASK = {0, 1, 0, 2, 0, 0, 0, 4, 0, 8};

// 下1桁 d 以下の候補を表すマスク（LSB 順なので下位からの連続ビット）
constexpr std::array<std::uint8_t, 10> DIGIT_PREFIX_MASK = {0b0000, 0b0001, 0b0001, 0b0011, 0b0011,
                                                            0b0011, 0b0011, 0b0111, 0b0111, 0b1111};

// LSB 順 ⇔ Caraccioli (2026) の順（r=1 が最上位）
[[nodiscard]] constexpr std::uint8_t reverse_nibble(std::uint8_t v) noexcept {
    return static_cast<std::uint8_t>(((v & 1u) << 3) | ((v & 2u) << 1) | ((v & 4u) >> 1) | ((v & 8u) >> 3));
}

// ===========================================================================
// 素数 p ごとの規則
// ===========================================================================

// c_p(r)（ビット順 r = 1, 3, 7, 9）：decade q が q ≡ c[i] (mod p) のとき 10q + BIT_TO_RESIDUE[i] は p の倍数。
// p は 10 と互いに素な 3 以上の整数（素数でなくても式は成り立つ）。
[[nodiscard]] constexpr std::array<std::uint64_t, 4> prime_digit_offsets(std::uint64_t p) {
    if (p < 3 || p % 2 == 0 || p % 5 == 0) throw std::invalid_argument("prime_digit_offsets: p must be coprime to 10 and >= 3");
    // 10^{-1} mod p：p·t + 1 ≡ 0 (mod 10) となる t ∈ [0, 9] を取れば (p·t + 1) / 10
    uint128_t inv10 = 0;
    for (std::uint64_t t = 0; t < 10; ++t) {
        const uint128_t v = static_cast<uint128_t>(p) * t + 1;
        if (v % 10 == 0) {
            inv10 = v / 10;
            break;
        }
    }
    std::array<std::uint64_t, 4> c{};
    for (std::size_t i = 0; i < 4; ++i) {
        const auto x = static_cast<std::uint64_t>(static_cast<uint128_t>(BIT_TO_RESIDUE[i]) * inv10 % p);
        c[i] = x == 0 ? 0 : p - x;
    }
    return c;
}

// 素数 p の分解型ニブルマスク：長さ p、要素 b は decade q ≡ b (mod p) で p の倍数にならない候補のビット
[[nodiscard]] inline std::vector<std::uint8_t> build_prime_nibble_mask(std::uint64_t p) {
    const auto c = prime_digit_offsets(p);
    std::vector<std::uint8_t> m(static_cast<std::size_t>(p), 0b1111);
    for (std::size_t i = 0; i < 4; ++i) m[static_cast<std::size_t>(c[i])] &= static_cast<std::uint8_t>(~(1u << i));
    return m;
}

// 素数の集合 P（2, 5 を含まない 3 以上の相異なる素数）の分解型ニブルマスクを AND で合成した表。
// 長さ M = ∏_{p ∈ P} p で、要素 t は decade q ≡ t (mod M) で P のどの素数の倍数にもならない候補のビット。
// 中国剰余定理 Z/MZ ≅ ∏ Z/pZ により、要素 t は build_prime_nibble_mask(p)[t mod p] の AND で決まる
// （法 210 は P = {3, 7}、法 2310 は P = {3, 7, 11}）。1 周期の立っているビットの総数は 4·∏(p − 1)、
// すなわち平均 4·∏(1 − 1/p) bit/decade（tests/test_nibble_generalization.cpp で確かめる）。
[[nodiscard]] inline std::vector<std::uint8_t> build_composed_nibble_mask(const std::vector<std::uint64_t>& primes) {
    std::uint64_t M = 1;
    for (std::uint64_t p : primes) {
        if (p < 3 || p % 2 == 0 || p % 5 == 0) throw std::invalid_argument("build_composed_nibble_mask: p must be coprime to 10");
        M *= p;
        if (M > (std::uint64_t{1} << 26)) throw std::invalid_argument("build_composed_nibble_mask: modulus too large");
    }
    std::vector<std::uint8_t> m(static_cast<std::size_t>(M), 0b1111);
    for (std::uint64_t p : primes) {
        const std::vector<std::uint8_t> mp = build_prime_nibble_mask(p);
        for (std::uint64_t t = 0; t < M; ++t) m[static_cast<std::size_t>(t)] &= mp[static_cast<std::size_t>(t % p)];
    }
    return m;
}

// ===========================================================================
// 法 3 / 法 7 のマスク（仕様の値。上の規則から作ったものと一致することをコンパイル時に確かめる）
// ===========================================================================

constexpr std::array<std::uint8_t, 3> MASK_MOD3 = {0b0101, 0b1111, 0b1010};  // a = q mod 3
constexpr std::array<std::uint8_t, 7> MASK_MOD7 = {0b1011, 0b1111, 0b1110, 0b1111,
                                                   0b0111, 0b1111, 0b1101};  // b = q mod 7

namespace detail {
template <std::size_t P>
constexpr bool mask_matches_rule(const std::array<std::uint8_t, P>& mask) {
    const auto c = prime_digit_offsets(P);
    for (std::size_t b = 0; b < P; ++b) {
        unsigned expect = 0b1111;
        for (std::size_t i = 0; i < 4; ++i)
            if (c[i] == b) expect &= ~(1u << i);
        if (mask[b] != expect) return false;
        // 直接の定義でも確かめる：10b + r ≡ 0 (mod P) のビットが 0
        for (std::size_t i = 0; i < 4; ++i)
            if (((mask[b] >> i) & 1u) == ((10 * b + BIT_TO_RESIDUE[i]) % P == 0 ? 1u : 0u)) return false;
    }
    return true;
}
static_assert(mask_matches_rule<3>(MASK_MOD3), "MASK_MOD3 must match 10q + r ≡ 0 (mod 3)");
static_assert(mask_matches_rule<7>(MASK_MOD7), "MASK_MOD7 must match 10q + r ≡ 0 (mod 7)");
}  // namespace detail

// 法 210 の 21 decade 分（参考：分解しない表引き型）
constexpr std::array<std::uint8_t, 21> MASK_MOD210_TABLE = [] {
    std::array<std::uint8_t, 21> t{};
    for (std::size_t k = 0; k < 21; ++k) t[k] = static_cast<std::uint8_t>(MASK_MOD3[k % 3] & MASK_MOD7[k % 7]);
    return t;
}();

// 理論ビット長（bit / decade）：固定長で「許されるビットだけ」を持つ場合
//   ニブルそのまま 4、法 30 は (2 + 4 + 2) / 3 = 8/3、法 210 は φ(210) / 21 = 48/21
constexpr double BITS_PER_DECADE_RAW = 4.0;
constexpr double BITS_PER_DECADE_MOD30 = [] {
    unsigned s = 0;
    for (auto m : MASK_MOD3) s += static_cast<unsigned>(std::popcount(m));
    return static_cast<double>(s) / 3.0;
}();
constexpr double BITS_PER_DECADE_MOD210 = [] {
    unsigned s = 0;
    for (auto m : MASK_MOD210_TABLE) s += static_cast<unsigned>(std::popcount(m));
    return static_cast<double>(s) / 21.0;
}();
static_assert(BITS_PER_DECADE_MOD30 == 8.0 / 3.0 && BITS_PER_DECADE_MOD210 == 48.0 / 21.0);

// ===========================================================================
// 単発判定
// ===========================================================================
//
// 「2, 3, 5（と 7）以外の素因数しか持たない可能性がある」かどうか。素数は必ず true（FN = 0）。
// n < 11 は基底素数 {2, 3, 5, 7} だけを true にする。
// out_state には CrossLayerState::from_n(n, ...) を書く（n の下1桁が 1,3,7,9 でなければ is_valid() は false）。

[[nodiscard]] constexpr bool is_probable_prime_mod30(std::uint64_t n, CrossLayerState* out_state = nullptr) noexcept {
    if (out_state) *out_state = CrossLayerState::from_n(n, false);
    if (n < 11) return n == 2 || n == 3 || n == 5 || n == 7;
    const std::uint64_t q = n / 10, r = n - 10 * q;
    return (MASK_MOD3[q % 3] & RESIDUE_TO_MASK[r]) != 0;
}

[[nodiscard]] constexpr bool is_probable_prime_mod210(std::uint64_t n, CrossLayerState* out_state = nullptr) noexcept {
    if (out_state) *out_state = CrossLayerState::from_n(n, true);
    if (n < 11) return n == 2 || n == 3 || n == 5 || n == 7;
    const std::uint64_t q = n / 10, r = n - 10 * q;
    return (MASK_MOD3[q % 3] & MASK_MOD7[q % 7] & RESIDUE_TO_MASK[r]) != 0;
}

namespace detail {
constexpr bool single_judge_self_test() {
    for (std::uint64_t n = 0; n < 2 * 210 + 50; ++n) {
        bool is_p = n >= 2;
        for (std::uint64_t d = 2; d * d <= n; ++d)
            if (n % d == 0) is_p = false;
        const bool c30 = n < 11 ? is_p : (n % 2 && n % 3 && n % 5);
        const bool c210 = n < 11 ? is_p : (c30 && n % 7);
        if (is_probable_prime_mod30(n) != c30 || is_probable_prime_mod210(n) != c210) return false;
        if (is_p && (!is_probable_prime_mod30(n) || !is_probable_prime_mod210(n))) return false;  // FN = 0
    }
    return true;
}
static_assert(single_judge_self_test());
}  // namespace detail

// ===========================================================================
// 連続走査（除算なし）
// ===========================================================================
//
// [L, R] の候補を昇順に fn(n, state) へ渡す。ループ内では % を使わず、q mod 4 / 3 / 7 を
// CrossLayerState::next_decade()（比較による折り返し）で進める。各 decade では
//   for (m = mask; m; m &= m − 1) { r = BIT_TO_RESIDUE[countr_zero(m)]; ... }
// で立っているビットだけを取り出す（空振りしない）。
// 基底素数 2, 3, 5, 7 が [L, R] に入っていれば先に渡す（FN = 0）。そのときの state は from_n(n) で、
// 2 と 5 は下1桁が {1,3,7,9} でないので is_valid() が false になる。
// R は 2^64 − 1 まで可（最後の decade の 10q + r があふれないよう、上端は R − 10q と比べる）。

namespace detail {
template <bool Mod210, class Fn>
void for_each_candidate_impl(std::uint64_t L, std::uint64_t R, Fn&& fn) {
    if (L > R) return;
    for (std::uint64_t p : {2ull, 3ull, 5ull, 7ull})
        if (L <= p && p <= R) fn(p, CrossLayerState::from_n(p, Mod210));
    if (R < 11) return;
    if (L < 11) L = 11;

    std::uint64_t q = L / 10;
    const std::uint64_t q_last = R / 10;
    std::uint64_t base = 10 * q;  // = 10q（ループ内は加算だけで進める）
    CrossLayerState st = CrossLayerState::from_n(base + 1, Mod210);  // ループに入る前に 1 回だけ割り算
    // 最初の decade では L 未満の候補（下1桁 < L − 10q）を落とす。2 周目以降は 0
    const std::uint64_t first_lo = L - base;  // 1..9（L ≥ 11 なので base ≥ 10）
    unsigned low_cut = first_lo > 0 ? DIGIT_PREFIX_MASK[first_lo - 1] : 0u;
    for (;;) {
        unsigned mask = MASK_MOD3[st.a_mod3];
        if constexpr (Mod210) mask &= MASK_MOD7[st.b_mod7];
        mask &= ~low_cut;
        low_cut = 0;
        if (q == q_last) mask &= DIGIT_PREFIX_MASK[R - base];  // R − base ≤ 9
        for (unsigned m = mask; m; m &= m - 1) {
            const auto bit = static_cast<unsigned>(std::countr_zero(m));
            const std::uint64_t r = BIT_TO_RESIDUE[bit];
            fn(base + r, st.with_digit(static_cast<std::uint8_t>(r)));
        }
        if (q == q_last) break;
        ++q;
        base += 10;
        st = st.next_decade();
    }
}
}  // namespace detail

template <class Fn>
void for_each_candidate_mod30(std::uint64_t L, std::uint64_t R, Fn&& fn) {
    detail::for_each_candidate_impl<false>(L, R, fn);
}
template <class Fn>
void for_each_candidate_mod210(std::uint64_t L, std::uint64_t R, Fn&& fn) {
    detail::for_each_candidate_impl<true>(L, R, fn);
}

// ===========================================================================
// 64bit ワード並列（16 decade / ワード）
// ===========================================================================

// ワード番号 w の w mod 3 = j のときのパターン（decade 16w + i ≡ j + i (mod 3)）
constexpr std::array<std::uint64_t, 3> WORD64_MASK_MOD3 = [] {
    std::array<std::uint64_t, 3> t{};
    for (std::size_t j = 0; j < 3; ++j)
        for (std::size_t i = 0; i < 16; ++i) t[j] |= static_cast<std::uint64_t>(MASK_MOD3[(j + i) % 3]) << (4 * i);
    return t;
}();
// w mod 7 = j のときのパターン（decade 16w + i ≡ 2j + i (mod 7)）
constexpr std::array<std::uint64_t, 7> WORD64_MASK_MOD7 = [] {
    std::array<std::uint64_t, 7> t{};
    for (std::size_t j = 0; j < 7; ++j)
        for (std::size_t i = 0; i < 16; ++i) t[j] |= static_cast<std::uint64_t>(MASK_MOD7[(2 * j + i) % 7]) << (4 * i);
    return t;
}();

namespace detail {
constexpr bool word_masks_self_test() {
    for (std::uint64_t w = 0; w < 42; ++w)
        for (std::uint64_t i = 0; i < 16; ++i) {
            const std::uint64_t q = 16 * w + i;
            if (((WORD64_MASK_MOD3[w % 3] >> (4 * i)) & 0xF) != MASK_MOD3[q % 3]) return false;
            if (((WORD64_MASK_MOD7[w % 7] >> (4 * i)) & 0xF) != MASK_MOD7[q % 7]) return false;
        }
    return true;
}
static_assert(word_masks_self_test());
}  // namespace detail

// ワード番号を加算だけで進めるカーソル（w mod 3、w mod 7 を比較で折り返す）
struct WordMaskCursor {
    std::uint8_t j3 = 0, j7 = 0;

    [[nodiscard]] static constexpr WordMaskCursor at(std::uint64_t w) noexcept {
        return {static_cast<std::uint8_t>(w % 3), static_cast<std::uint8_t>(w % 7)};
    }
    [[nodiscard]] constexpr std::uint64_t mod30() const noexcept { return WORD64_MASK_MOD3[j3]; }
    [[nodiscard]] constexpr std::uint64_t mod210() const noexcept { return WORD64_MASK_MOD3[j3] & WORD64_MASK_MOD7[j7]; }
    constexpr void next() noexcept {
        j3 = static_cast<std::uint8_t>(j3 == 2 ? 0 : j3 + 1);
        j7 = static_cast<std::uint8_t>(j7 == 6 ? 0 : j7 + 1);
    }
};

// ワード列 words[0 .. count)（先頭のワード番号 w_lo）とマスクの AND の popcount の合計
template <bool Mod210>
[[nodiscard]] std::uint64_t popcount_and_mask(const std::uint64_t* words, std::size_t count, std::uint64_t w_lo) noexcept {
    WordMaskCursor c = WordMaskCursor::at(w_lo);
    std::uint64_t s = 0;
    for (std::size_t i = 0; i < count; ++i) {
        s += static_cast<std::uint64_t>(std::popcount(words[i] & (Mod210 ? c.mod210() : c.mod30())));
        c.next();
    }
    return s;
}
// マスクの外にあるビットの数（素数表を渡せば「規約違反」＝マスクが落とした素数の数）
template <bool Mod210>
[[nodiscard]] std::uint64_t popcount_outside_mask(const std::uint64_t* words, std::size_t count, std::uint64_t w_lo) noexcept {
    WordMaskCursor c = WordMaskCursor::at(w_lo);
    std::uint64_t s = 0;
    for (std::size_t i = 0; i < count; ++i) {
        s += static_cast<std::uint64_t>(std::popcount(words[i] & ~(Mod210 ? c.mod210() : c.mod30())));
        c.next();
    }
    return s;
}

}  // namespace prime_research
