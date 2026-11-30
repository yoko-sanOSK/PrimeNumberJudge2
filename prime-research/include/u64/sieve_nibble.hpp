// sieve_nibble.hpp
//
// 篩と π(x) の復元
//   - build_full_sieve(nmax)          : std::vector<bool>（1 整数 1bit）のエラトステネスの篩。比較の基準。
//   - build_nibble_sieve_packed(nmax) : 16 decade を uint64_t 1 ワードに詰めた「本物の素数」のビット表。
//                                       法 210 の分解型ワードマスク（WORD64_MASK_MOD3 & WORD64_MASK_MOD7）で
//                                       初期化し、11 以上 √nmax 以下の素数 p は規則 q ≡ c_p(r) (mod p) の
//                                       decade の r ビットを、p^2 以上の範囲で消す（区分篩）。
//   - pi_from_nibble_packed(x, db)    : 累積 popcount 配列（ワードごと）+ 現在のワードの部分マスクの popcount で
//                                       π(x) を O(1) で正確に求める。
//
// ニブル表現に現れない素数 2, 5 は π(x) で別に数える。decade 0 は 3 と 7 のビットだけを立てる。

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "u64/nibble_mask.hpp"

namespace prime_research {

// ===========================================================================
// 比較の基準：std::vector<bool>
// ===========================================================================

[[nodiscard]] inline std::vector<bool> build_full_sieve(std::uint64_t nmax) {
    std::vector<bool> s(static_cast<std::size_t>(nmax) + 1, true);
    s[0] = false;
    if (nmax >= 1) s[1] = false;
    for (std::uint64_t i = 2; i * i <= nmax; ++i)
        if (s[static_cast<std::size_t>(i)])
            for (std::uint64_t j = i * i; j <= nmax; j += i) s[static_cast<std::size_t>(j)] = false;
    return s;
}

// ===========================================================================
// 16 decade / ワードの素数表
// ===========================================================================

struct PackedNibbleSieve {
    std::uint64_t nmax = 0;
    std::vector<std::uint64_t> words;  // ワード w の nibble i = decade 16w + i（LSB 順：bit0 = r=1, ... bit3 = r=9）
    std::vector<std::uint64_t> cum;    // cum[w] = words[0 .. w) の popcount の合計（size = words.size() + 1）

    [[nodiscard]] std::uint64_t decades() const noexcept { return nmax / 10 + 1; }  // decade 0 .. nmax/10
    [[nodiscard]] unsigned nibble(std::uint64_t q) const noexcept {
        return static_cast<unsigned>((words[static_cast<std::size_t>(q >> 4)] >> (4 * (q & 15))) & 0xF);
    }
    [[nodiscard]] bool is_prime(std::uint64_t n) const noexcept {
        if (n > nmax) return false;
        if (n == 2 || n == 5) return true;
        const std::uint64_t q = n / 10;
        return (nibble(q) & RESIDUE_TO_MASK[n - 10 * q]) != 0;
    }
    [[nodiscard]] std::size_t bytes() const noexcept { return (words.size() + cum.size()) * sizeof(std::uint64_t); }
};

// √n 以下の奇素数（単純な篩）
[[nodiscard]] inline std::vector<std::uint64_t> small_odd_primes(std::uint64_t limit) {
    std::vector<std::uint64_t> primes;
    if (limit < 3) return primes;
    std::vector<std::uint8_t> comp(static_cast<std::size_t>(limit / 2 + 1), 0);  // comp[i] ⇔ 2i+1 が合成数
    for (std::uint64_t i = 1; 2 * i + 1 <= limit; ++i) {
        if (comp[static_cast<std::size_t>(i)]) continue;
        const std::uint64_t p = 2 * i + 1;
        primes.push_back(p);
        for (std::uint64_t j = (p * p) / 2; 2 * j + 1 <= limit; j += p) comp[static_cast<std::size_t>(j)] = 1;
    }
    return primes;
}

inline std::uint64_t isqrt_u64(std::uint64_t n) noexcept {
    auto r = static_cast<std::uint64_t>(std::sqrt(static_cast<long double>(n)));
    while (r > 0 && static_cast<uint128_t>(r) * r > n) --r;
    while (static_cast<uint128_t>(r + 1) * (r + 1) <= n) ++r;
    return r;
}

[[nodiscard]] inline PackedNibbleSieve build_nibble_sieve_packed(std::uint64_t nmax) {
    PackedNibbleSieve db;
    db.nmax = nmax;
    const std::uint64_t q_last = nmax / 10;
    const std::size_t nwords = static_cast<std::size_t>(q_last / 16 + 1);
    db.words.assign(nwords, 0);

    // 篩に使う素数（11 以上 √nmax 以下）と、4 系列の次の decade（p^2 以上）
    const auto primes = small_odd_primes(isqrt_u64(nmax));
    struct Seq {
        std::uint64_t p;
        std::array<std::uint64_t, 4> next;
    };
    std::vector<Seq> seqs;
    for (std::uint64_t p : primes) {
        if (p < 11) continue;
        const auto c = prime_digit_offsets(p);
        Seq s{p, {}};
        const std::uint64_t q0 = (p * p) / 10;  // p^2 を含む decade
        for (std::size_t i = 0; i < 4; ++i) s.next[i] = c[i] >= q0 ? c[i] : c[i] + (q0 - c[i] + p - 1) / p * p;
        seqs.push_back(s);
    }

    // 区分篩：1 区間 = 2^15 ワード（256 KiB）
    constexpr std::size_t kSeg = std::size_t{1} << 15;
    for (std::size_t lo = 0; lo < nwords; lo += kSeg) {
        const std::size_t hi = std::min(nwords, lo + kSeg);
        // 法 210 の分解型ワードマスクで初期化
        WordMaskCursor cur = WordMaskCursor::at(lo);
        for (std::size_t w = lo; w < hi; ++w) {
            db.words[w] = cur.mod210();
            cur.next();
        }
        if (lo == 0) db.words[0] = (db.words[0] & ~std::uint64_t{0xF}) | RESIDUE_TO_MASK[3] | RESIDUE_TO_MASK[7];
        const std::uint64_t q_end = 16 * static_cast<std::uint64_t>(hi);
        for (Seq& s : seqs) {
            if (s.next[0] >= q_end && s.next[1] >= q_end && s.next[2] >= q_end && s.next[3] >= q_end) continue;
            for (std::size_t i = 0; i < 4; ++i) {
                const std::uint64_t clear = ~(std::uint64_t{1} << i);
                std::uint64_t q = s.next[i];
                for (; q < q_end; q += s.p) {
                    std::uint64_t& w = db.words[static_cast<std::size_t>(q >> 4)];
                    w &= std::rotl(clear, static_cast<int>(4 * (q & 15)));
                }
                s.next[i] = q;
            }
        }
    }

    // nmax を超える部分を消す
    {
        const std::size_t wi = static_cast<std::size_t>(q_last >> 4);
        const unsigned sh = 4 * static_cast<unsigned>(q_last & 15);
        std::uint64_t keep = sh ? (std::uint64_t{1} << sh) - 1 : 0;
        keep |= static_cast<std::uint64_t>(DIGIT_PREFIX_MASK[nmax - 10 * q_last]) << sh;
        db.words[wi] &= keep;
        for (std::size_t w = wi + 1; w < nwords; ++w) db.words[w] = 0;
    }

    db.cum.assign(nwords + 1, 0);
    for (std::size_t w = 0; w < nwords; ++w)
        db.cum[w + 1] = db.cum[w] + static_cast<std::uint64_t>(std::popcount(db.words[w]));
    return db;
}

// π(x)（0 ≤ x ≤ db.nmax。x > nmax なら π(nmax)）
[[nodiscard]] inline std::uint64_t pi_from_nibble_packed(std::uint64_t x, const PackedNibbleSieve& db) noexcept {
    if (x > db.nmax) x = db.nmax;
    if (x < 2) return 0;
    const std::uint64_t q = x / 10;
    const std::size_t wi = static_cast<std::size_t>(q >> 4);
    const unsigned sh = 4 * static_cast<unsigned>(q & 15);
    // ワード wi のうち decade q より前の全ビットと、decade q の x 以下の桁
    const std::uint64_t part = (sh ? (std::uint64_t{1} << sh) - 1 : 0) |
                               (static_cast<std::uint64_t>(DIGIT_PREFIX_MASK[x - 10 * q]) << sh);
    return (x >= 2 ? 1u : 0u) + (x >= 5 ? 1u : 0u) + db.cum[wi] +
           static_cast<std::uint64_t>(std::popcount(db.words[wi] & part));
}

}  // namespace prime_research
