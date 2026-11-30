// str_screening.hpp
//
// 10 進数字列のまま行う基数変換前のスクリーニング（法 30 / 法 210）
//
// 入力：std::string_view s（'0'〜'9' だけ、先頭の空白なし、正の整数、桁数 d ≥ 2）。n = 10q + r（r = 末尾の数字）。
// 素数は必ず通過する（偽陰性なし）。先頭の 0 は値を変えないので剰余の計算には影響しない。
// "07" のように先頭の 0 で値が 1 桁（n < 10）になる入力は、棄却の経路でだけ値そのものが 2, 3, 5, 7 かを調べて通す
// （Phase 7 の監査で修正。通常の入力では s[0] ≠ '0' の比較 1 回で済む）。
//
//   screen_decimal_mod30(s, out_state)
//     1. r = s.back() − '0' が {1, 3, 7, 9} でなければ false（O(1)。一様な乱数列の 60% がここで落ちる）
//     2. a = q mod 3 を q の数字の和から求め（10 ≡ 1 (mod 3)）、MASK_MOD3[a] & RESIDUE_TO_MASK[r] を見る
//        '0' = 48 ≡ 0 (mod 3) なので、文字コードの和をそのまま使える（8 バイトずつ SWAR で加算）
//     3. 通過したら q mod 4 を q の下 2 桁から O(1) で求める（100 ≡ 0 (mod 4)）。
//        q の下 2 桁は s[len−3], s[len−2] で、q mod 4 = (2·s[len−3] + s[len−2]) mod 4（10 ≡ 2 (mod 4)）。
//        '0' = 48 ≡ 0 (mod 4) なので文字コードの下位 2bit で計算できる。
//        ※ s[len−2] の下位 2bit だけでは足りない（例：q = 12 なら q mod 4 = 0 だが '2' & 3 = 2）
//   screen_decimal_mod210(s, out_state)
//     1–2 は法 30 と同じ（ここで 73.33% が落ちる）。残りの 26.67% だけで b = q mod 7 を求める 2 段の短絡構造。
//     b は 10^6 ≡ 1 (mod 7) により q を右から 6 桁ずつのブロック B_k に分けた Σ B_k (mod 7)。
//     実装は各ブロックの同じ位置の数字を 6 個の累算器に足し込み（除算なし）、最後に重み
//     10^j mod 7 = 1, 3, 2, 6, 4, 5（j = 0..5）を掛けて 1 回だけ mod 7 をとる（Σ B_k を位置ごとにまとめたもの）。
//     完全なブロックの '0' の寄与は 48·(1+3+2+6+4+5) = 48·21 ≡ 0 (mod 7) なので、補正は端数のブロックだけでよい。
//
//   out_state は通過したときだけ書く（法 30 は has_mod7 = false・b_mod7 = 0、法 210 は has_mod7 = true）。
//   値は CrossLayerState::from_n / crosslayer_state_mpz と同じ（n_mod8(), jacobi_*() などがそのまま使える）。
//
//   DecimalEditScreen : 1 桁の書き換え（桁編集探索）用。元の文字列から q mod 3, q mod 7, q の下 2 桁, r を
//                       1 回 O(d) で求めておき、書き換え後の判定と状態を O(1) で返す。

#pragma once

#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <string_view>

#include "common/types.hpp"
#include "u64/nibble_mask.hpp"

namespace prime_research {

namespace decimal_detail {

// 10^j mod 7（j = 0..5）。10^6 ≡ 1 (mod 7) で周期 6
inline constexpr std::array<std::uint8_t, 6> kPow10Mod7 = {1, 3, 2, 6, 4, 5};
static_assert(1 + 3 + 2 + 6 + 4 + 5 == 21, "a full 6-digit block of '0' contributes 48·21 ≡ 0 (mod 7)");

// p[0..len) の文字コードの和（8 バイトずつ、16bit の 4 レーンで足す）
[[nodiscard]] inline std::uint64_t char_sum(const char* p, std::size_t len) noexcept {
    constexpr std::uint64_t kEven = 0x00FF00FF00FF00FFull;
    std::uint64_t total = 0;
    std::size_t i = 0;
    while (i + 8 <= len) {
        // 1 回で各レーンに最大 2·127 が加わる。256 回（2048 バイト）ごとに 64bit へ移せば 16bit を超えない
        const std::size_t stop = (len - i) / 8 > 256 ? i + 8 * 256 : len - (len - i) % 8;
        std::uint64_t lanes = 0;
        for (; i < stop; i += 8) {
            std::uint64_t x;
            std::memcpy(&x, p + i, 8);
            lanes += (x & kEven) + ((x >> 8) & kEven);
        }
        total += (lanes & 0xFFFF) + ((lanes >> 16) & 0xFFFF) + ((lanes >> 32) & 0xFFFF) + (lanes >> 48);
    }
    for (; i < len; ++i) total += static_cast<unsigned char>(p[i]);
    return total;
}

// q mod 3（q = p[0..len)。'0' ≡ 0 (mod 3) なので文字コードの和で足りる）
[[nodiscard]] inline unsigned q_mod3(const char* p, std::size_t len) noexcept {
    return static_cast<unsigned>(char_sum(p, len) % 3);
}

// q mod 7（q = p[0..len)）。右から 6 桁ずつのブロックの和（10^6 ≡ 1）を、位置ごとの 6 個の累算器で求める
[[nodiscard]] inline unsigned q_mod7(const char* p, std::size_t len) noexcept {
    const auto* u = reinterpret_cast<const unsigned char*>(p);
    std::uint64_t c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0;  // c_j：右から j 番目（mod 6）の文字コードの和
    std::size_t end = len;
    for (; end >= 6; end -= 6) {
        const unsigned char* b = u + end - 6;
        c5 += b[0];
        c4 += b[1];
        c3 += b[2];
        c2 += b[3];
        c1 += b[4];
        c0 += b[5];
    }
    // 完全なブロックの '0' の寄与は 0 (mod 7)。端数（先頭の end < 6 桁）は数字の値で足す
    std::uint64_t part = 0;
    for (std::size_t j = 0; j < end; ++j) part += static_cast<std::uint64_t>(u[end - 1 - j] - '0') * kPow10Mod7[j];
    const std::uint64_t v = c0 + 3 * c1 + 2 * c2 + 6 * c3 + 4 * c4 + 5 * c5 + part;
    return static_cast<unsigned>(v % 7);
}

// q mod 4（q = p[0..len)、len ≥ 1）。下 2 桁だけで決まる（100 ≡ 0, 10 ≡ 2 (mod 4)、'0' ≡ 0 (mod 4)）
[[nodiscard]] inline unsigned q_mod4(const char* p, std::size_t len) noexcept {
    const unsigned ones = static_cast<unsigned char>(p[len - 1]);
    const unsigned tens = len >= 2 ? static_cast<unsigned char>(p[len - 2]) : 0u;
    return (2u * tens + ones) & 3u;
}

// 先頭の 0 で値が 1 桁（q = 0）になり、その値 r が素数 2, 3, 5, 7 か（Phase 7 の監査で追加）。
// 通常の入力（s[0] ≠ '0'）では比較 1 回で false を返す（d ≥ 2 で s[0] は q の桁なので q ≥ 1）
[[nodiscard]] inline bool single_digit_prime_value(std::string_view s, unsigned r) noexcept {
    if (s[0] != '0') return false;
    for (std::size_t i = 1; i + 1 < s.size(); ++i)
        if (s[i] != '0') return false;
    return r == 2 || r == 3 || r == 5 || r == 7;
}

[[nodiscard]] inline bool all_digits(std::string_view s) noexcept {
    for (char c : s)
        if (c < '0' || c > '9') return false;
    return true;
}

}  // namespace decimal_detail

// 棄却の経路：値が 1 桁の素数（"07" など先頭の 0 がある入力）だけは通す（偽陰性を出さない）
[[nodiscard]] inline bool reject_or_small_prime(std::string_view s, unsigned r, bool mod7, CrossLayerState* out_state) noexcept {
    if (!decimal_detail::single_digit_prime_value(s, r)) return false;
    if (out_state) *out_state = CrossLayerState::from_n(r, mod7);
    return true;
}

// 法 30 の判定（gcd(n, 30) = 1 なら true）。通過したら out_state に (q mod 4, r, q mod 3, 0, false) を書く
[[nodiscard]] inline bool screen_decimal_mod30(std::string_view s, CrossLayerState* out_state = nullptr) noexcept {
    assert(s.size() >= 2 && decimal_detail::all_digits(s));
    const std::size_t len = s.size();
    const auto r = static_cast<unsigned>(s[len - 1] - '0');
    const unsigned rbit = RESIDUE_TO_MASK[r];
    if (rbit == 0) return reject_or_small_prime(s, r, false, out_state);  // 2 または 5 の倍数（O(1)）
    const unsigned a = decimal_detail::q_mod3(s.data(), len - 1);
    if ((MASK_MOD3[a] & rbit) == 0) return reject_or_small_prime(s, r, false, out_state);  // 3 の倍数
    if (out_state)
        *out_state = CrossLayerState{static_cast<std::uint8_t>(decimal_detail::q_mod4(s.data(), len - 1)),
                                     static_cast<std::uint8_t>(r), static_cast<std::uint8_t>(a), 0, false};
    return true;
}

// 法 210 の判定（gcd(n, 210) = 1 なら true）。mod 7 は法 30 を通った 26.67% だけで計算する
[[nodiscard]] inline bool screen_decimal_mod210(std::string_view s, CrossLayerState* out_state = nullptr) noexcept {
    assert(s.size() >= 2 && decimal_detail::all_digits(s));
    const std::size_t len = s.size();
    const auto r = static_cast<unsigned>(s[len - 1] - '0');
    const unsigned rbit = RESIDUE_TO_MASK[r];
    if (rbit == 0) return reject_or_small_prime(s, r, true, out_state);
    const unsigned a = decimal_detail::q_mod3(s.data(), len - 1);
    if ((MASK_MOD3[a] & rbit) == 0) return reject_or_small_prime(s, r, true, out_state);
    const unsigned b = decimal_detail::q_mod7(s.data(), len - 1);  // ここに来るのは 26.67%
    if ((MASK_MOD7[b] & rbit) == 0) return reject_or_small_prime(s, r, true, out_state);  // 7 の倍数
    if (out_state)
        *out_state = CrossLayerState{static_cast<std::uint8_t>(decimal_detail::q_mod4(s.data(), len - 1)),
                                     static_cast<std::uint8_t>(r), static_cast<std::uint8_t>(a),
                                     static_cast<std::uint8_t>(b), true};
    return true;
}

// ===========================================================================
// 桁編集探索：1 桁の書き換えを O(1) で判定する
// ===========================================================================
//
// reset(base) で base（d ≥ 2 桁）の q mod 3, q mod 7, q の下 2 桁, r を求める（O(d)）。
// screen_edit_mod*(pos, digit, st) は base の左から pos 番目を digit に書き換えた数を判定する（O(1)）：
//   pos = d − 1（末尾）：r が変わり q はそのまま
//   それ以外：q の右から j = d − 2 − pos 番目が δ = digit − 元の数字 だけ変わるので
//             q mod 3 += δ、q mod 7 += δ·10^j mod 7、j ≤ 1 なら q の下 2 桁も更新
// base の文字列は呼び出し側が保持すること（string_view を保持する）。
class DecimalEditScreen {
public:
    void reset(std::string_view base) noexcept {
        assert(base.size() >= 2 && decimal_detail::all_digits(base));
        s_ = base;
        const std::size_t L = base.size() - 1;  // q の桁数
        r_ = static_cast<unsigned>(base[L] - '0');
        a_ = decimal_detail::q_mod3(base.data(), L);
        b_ = decimal_detail::q_mod7(base.data(), L);
        ones_ = static_cast<unsigned>(base[L - 1] - '0');
        tens_ = L >= 2 ? static_cast<unsigned>(base[L - 2] - '0') : 0u;
        q_nonzero_ = 0;
        for (std::size_t i = 0; i < L; ++i) q_nonzero_ += base[i] != '0';
    }

    template <bool Mod210>
    [[nodiscard]] bool screen_edit(std::size_t pos, unsigned digit, CrossLayerState* out_state = nullptr) const noexcept {
        assert(pos < s_.size() && digit <= 9);
        const std::size_t L = s_.size() - 1;
        unsigned r = r_, a = a_, b = b_, ones = ones_, tens = tens_;
        std::size_t q_nonzero = q_nonzero_;
        if (pos == L) {
            r = digit;
        } else {
            const int delta = static_cast<int>(digit) - (s_[pos] - '0');  // −9..9
            q_nonzero = q_nonzero - (s_[pos] != '0') + (digit != 0);
            const std::size_t j = L - 1 - pos;                               // q の右から j 番目
            a = static_cast<unsigned>(static_cast<int>(a) + delta + 9) % 3u;
            b = static_cast<unsigned>(static_cast<int>(b) + delta * decimal_detail::kPow10Mod7[j % 6] + 63) % 7u;
            if (j == 0) ones = digit;
            else if (j == 1) tens = digit;
        }
        const unsigned rbit = RESIDUE_TO_MASK[r];
        bool reject = rbit == 0 || (MASK_MOD3[a] & rbit) == 0;
        if constexpr (Mod210) reject = reject || (MASK_MOD7[b] & rbit) == 0;
        if (reject) {
            // 文字列版と同じく、値が 1 桁（q = 0）の素数 2, 3, 5, 7 だけは通す
            if (q_nonzero != 0 || !(r == 2 || r == 3 || r == 5 || r == 7)) return false;
            if (out_state) *out_state = CrossLayerState::from_n(r, Mod210);
            return true;
        }
        if (out_state)
            *out_state = CrossLayerState{static_cast<std::uint8_t>((2u * tens + ones) & 3u), static_cast<std::uint8_t>(r),
                                         static_cast<std::uint8_t>(a), static_cast<std::uint8_t>(Mod210 ? b : 0u), Mod210};
        return true;
    }

private:
    std::string_view s_;
    unsigned r_ = 0, a_ = 0, b_ = 0, ones_ = 0, tens_ = 0;
    std::size_t q_nonzero_ = 0;  // q の桁のうち 0 でないものの個数（0 なら値は 1 桁）
};

}  // namespace prime_research
