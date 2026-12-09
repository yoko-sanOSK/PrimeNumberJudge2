// khashin64.hpp
//
// 64bit 用の Khashin の Frobenius テスト。c の選び方が異なる 2 つの定義を持つ
//   奇素数版（Khashin 2013 の定義）
//     - is_prime_khashin_u64<C>(n)                    : 標準版
//     - is_prime_khashin_crosslayer<C>(n, st, m)      : 層間連携版（c を前段の剰余から O(1) で決める）
//   原論文版（Khashin 2018/2020 の定義。c = −1, 2 も使い、そのとき z = 2 + √c）
//     - is_prime_khashin_orig_u64<C>(n)               : 標準版
//     - is_prime_khashin_orig_crosslayer<C>(n, st, m) : 層間連携版
//
// 奇素数版の定義（S. Khashin, "Counterexamples for Frobenius primality test", arXiv:1307.7920, Def. 1.1）
//   n が完全平方数なら合成数。c を (c/n) = −1 となる最小の奇素数とする（c = 3, 5, 7, 11, 13, …。途中で
//   (c/n) = 0 なら n = c のときだけ素数）。環 Z_n[√c] で (1 + √c)^n ≡ 1 − √c (mod n) なら素数と判定する。
//   素数 n では Frobenius 写像が √c ↦ −√c（(c/n) = −1 のため）なので必ず成り立つ。
//   計算は (1 + √c)^n を左から右への 2 進法で直接求める（2 乗 1 回 = 乗算 4 回、底を掛ける 1 回 = 乗算 1 回）。
//   同論文の Prop. 3.12 は「c < 128 かつ 17 以下の約数を持たない FPP は 2^60 未満にない」。
//
// 原論文版の定義（S. Khashin, "Evaluation of the Effectiveness of the Frobenius Primality Test",
//   arXiv:1807.07249v2 (2020), Def. 2.1）
//   n は奇数で完全平方数でない。c を列 −1, 2, 3, 4, 5, 6, … のうち (c/n) ≠ 1 となる最初の数とする
//   （4, 6, 8, 9, 10, … は手前の数のヤコビ記号がすべて +1 なら必ず +1 になるので、実際には −1, 2 と奇素数）。
//   z = 2 + √c（c = −1, 2）、z = 1 + √c（c ≥ 3）とし、z^n ≡ z̄ (mod n) なら素数と判定する。
//   同論文の Prop. 3.14 は「2^64 未満にこの判定を通る合成数（FPP）はない」（計算機による証明）。
//
// 奇素数版で c = −1, 2 を z = 1 + √c で使わない理由（tests/test_u64_correctness.cpp の 7. で実測）
//   n ≡ 3 (mod 4) で c = −1 を選ぶと (1 + i)^2 = 2i より (1 + i)^n = (1 + i)(2i)^{(n−1)/2} となり、
//   条件 (1 + i)^n ≡ 1 − i は 2^{(n−1)/2} ≡ (2/n) (mod n)（底 2 のオイラーの判定）と同値になる。
//   このため底 2 の強擬素数 2047 = 23·89 などを素数と誤り、10^6 未満に 10 個の誤判定が出る。
//   c = 2（n ≡ 5 (mod 8)）でも 1015429 = 521·1949 などの誤判定が出る。
//   原論文版は c = −1, 2 で z = 2 + √c を使う（(2 + i)^2 = 3 + 4i で虚部が消えない）ので、この退化は起きない。
//
// 層間連携版で c を O(1) で決める根拠（n は 2, 3, 5（has_mod7 なら 7）と互いに素）
//   奇素数版
//     1. (3/n) = (n/3) (−1)^{(n−1)/2}（n mod 3 と n mod 4 で決まる）が −1 ⇒ c = 3   （1/2）
//     2. (5/n) = (n/5)（r ∈ {3, 7} ⇔ −1）                                 ⇒ c = 5   （1/4）
//     3. has_mod7 かつ (7/n) = (n/7) (−1)^{(n−1)/2} が −1                    ⇒ c = 7   （1/8）
//     4. 残り：平方数か調べてから通常の探索に戻る（法 210 なら c = 11 から、法 30 なら c = 7 から）。
//     一様な候補に対する O(1) 確定の割合は、法 30 で 1/2 + 1/4 = 75%、法 210 で 87.5%。
//   原論文版
//     1. n ≡ 3 (mod 4)（(−1/n) = −1。q mod 4 と r で決まる）            ⇒ c = −1  （1/2）
//     2. n ≡ 5 (mod 8)（(2/n) = −1。q mod 4 と r で決まる）             ⇒ c = 2   （1/4）
//     3. 以下 n ≡ 1 (mod 8)。(3/n) = (n/3) が −1                        ⇒ c = 3   （1/8）
//     4. (5/n) = (n/5)（r ∈ {3, 7} ⇔ −1）                              ⇒ c = 5   （1/16）
//     5. has_mod7 かつ (7/n) = (n/7) が −1                              ⇒ c = 7   （1/32）
//     6. 残り：平方数か調べてから通常の探索に戻る（法 210 なら c = 11 から、法 30 なら c = 7 から）。
//     O(1) 確定の割合は、法 30 で 1/2 + 1/4 + 1/8 + 1/16 = 93.75%、法 210 で 96.875%。
//   いずれも 1〜（最後の O(1) の段）で c が決まれば (c/n) = −1 なので n は平方数ではなく、平方数の判定は要らない。
//   Metrics::khashin_decided の添字：奇素数版は [0] c = 3、[1] c = 5、[2] c = 7、
//   原論文版は [0] c = −1、[1] c = 2、[2] c = 3、[3] c = 5、[4] c = 7。どちらも [5] は探索に戻った回数。

#pragma once

#include <array>
#include <bit>
#include <cassert>
#include <cstdint>

#include "common/types.hpp"
#include "u64/bpsw64.hpp"
#include "u64/miller_rabin64.hpp"
#include "u64/montgomery64.hpp"

namespace prime_research {

struct KhashinSelection {
    ParamStatus status = ParamStatus::Found;
    std::int64_t c = 0;
    bool operator==(const KhashinSelection&) const = default;
};

namespace detail {
// 奇素数を小さい順に（3, 5, 7, …）。c は実際には数十を超えないので試し割りで十分
[[nodiscard]] constexpr bool is_small_odd_prime_by_trial(std::int64_t c) noexcept {
    if (c < 3 || (c & 1) == 0) return false;
    for (std::int64_t d = 3; d * d <= c; d += 2)
        if (c % d == 0) return false;
    return true;
}

// c = c0 以上の奇素数でヤコビ記号を計算して探す（標準版と層間連携版の手順 4 で共通）
template <bool CollectMetrics>
KhashinSelection khashin_search(std::uint64_t n, std::int64_t c0, Metrics* m) noexcept {
    for (std::int64_t c = c0;; c += 2) {
        if (!is_small_odd_prime_by_trial(c)) continue;
        const int j = jacobi_u64(c, n);
        if constexpr (CollectMetrics) {
            if (m) ++m->jacobi_calls;
        }
        if (j == -1) {
            if constexpr (CollectMetrics) {
                if (m) ++m->param_selections;
            }
            return {ParamStatus::Found, c};
        }
        if (j == 0) return {n == static_cast<std::uint64_t>(c) ? ParamStatus::Prime : ParamStatus::Composite, 0};
    }
}
}  // namespace detail

// 標準版の c の選択（n は 128 以上の奇数）。最初に平方数を除く
template <bool CollectMetrics = false>
[[nodiscard]] KhashinSelection select_khashin_c_std(std::uint64_t n, Metrics* m = nullptr) noexcept {
    if constexpr (CollectMetrics) {
        if (m) ++m->square_checks;
    }
    if (is_perfect_square_u64(n)) return {ParamStatus::Composite, 0};
    return detail::khashin_search<CollectMetrics>(n, 3, m);
}

// 層間連携版の c の選択（n は 128 以上、crosslayer_residues_admissible(st) を満たすこと）
template <bool CollectMetrics = false>
[[nodiscard]] KhashinSelection select_khashin_c_crosslayer(std::uint64_t n, const CrossLayerState& st, Metrics& m) noexcept {
    std::size_t step;
    std::int64_t c;
    if (st.jacobi_3() == -1) {
        step = 0, c = 3;
    } else if (st.r == 3 || st.r == 7) {  // (5/n) = −1
        step = 1, c = 5;
    } else if (st.has_mod7 && st.jacobi_7() == -1) {
        step = 2, c = 7;
    } else {
        // 4. 通常の探索（ここでだけ平方数を調べる）
        if constexpr (CollectMetrics) {
            ++m.khashin_decided[5];
            ++m.square_checks;
        }
        if (is_perfect_square_u64(n)) return {ParamStatus::Composite, 0};
        return detail::khashin_search<CollectMetrics>(n, st.has_mod7 ? 11 : 7, &m);
    }
    if constexpr (CollectMetrics) {
        ++m.khashin_decided[step];
        ++m.param_selections;
    } else {
        (void)step;
    }
    return {ParamStatus::Found, c};
}

// (1 + √c)^n ≡ 1 − √c (mod n) か（M は Montgomery64(n)）
[[nodiscard]] inline bool khashin_power_check(const Montgomery64& M, std::int64_t c) noexcept {
    const std::uint64_t n = M.n;
    const std::uint64_t cm = detail::mont_from_signed(M, c);
    std::uint64_t a = M.one, b = M.one;  // a + b√c = 1 + √c（最上位ビットの分）
    for (int bit = 62 - std::countl_zero(n); bit >= 0; --bit) {
        // (a + b√c)^2 = (a^2 + c b^2) + 2ab √c
        const std::uint64_t a2 = M.sqr(a), b2 = M.sqr(b), ab = M.mul(a, b);
        a = M.add(a2, M.mul(cm, b2));
        b = M.add(ab, ab);
        if ((n >> bit) & 1) {
            // (a + b√c)(1 + √c) = (a + c b) + (a + b) √c
            const std::uint64_t na = M.add(a, M.mul(cm, b));
            b = M.add(a, b);
            a = na;
        }
    }
    return a == M.one && b == M.minus_one();
}

template <bool CollectMetrics = false>
[[nodiscard]] bool is_prime_khashin_u64(std::uint64_t n, Metrics* m = nullptr) noexcept {
    if (n < kSmallPrimeLimit) return is_small_prime(n);
    if ((n & 1) == 0) return false;
    const KhashinSelection sel = select_khashin_c_std<CollectMetrics>(n, m);
    if (sel.status != ParamStatus::Found) return sel.status == ParamStatus::Prime;
    const bool ok = khashin_power_check(Montgomery64(n), sel.c);
    if constexpr (CollectMetrics) {
        if (m) m->record(Stage::FinalTest, !ok);
    }
    return ok;
}

template <bool CollectMetrics = false>
[[nodiscard]] bool is_prime_khashin_crosslayer(std::uint64_t n, const CrossLayerState& st, Metrics& m) noexcept {
    if (n < kSmallPrimeLimit) return is_small_prime(n);
    assert(st.q_mod4 == (n / 10) % 4 && st.r == n % 10 && st.a_mod3 == (n / 10) % 3 &&
           (!st.has_mod7 || st.b_mod7 == (n / 10) % 7));
    if (!crosslayer_residues_admissible(st)) return false;  // 2, 3, 5（7）の倍数（n ≥ 128）
    const KhashinSelection sel = select_khashin_c_crosslayer<CollectMetrics>(n, st, m);
    if (sel.status != ParamStatus::Found) return sel.status == ParamStatus::Prime;
    const bool ok = khashin_power_check(Montgomery64(n), sel.c);
    if constexpr (CollectMetrics) m.record(Stage::FinalTest, !ok);
    return ok;
}

// ===========================================================================
// 原論文版（Khashin 2018/2020, Def. 2.1）：c ∈ {−1, 2, 3, 5, 7, 11, …}、c = −1, 2 では z = 2 + √c
// ===========================================================================

// z = a + √c の a（c = −1, 2 で 2、c ≥ 3 で 1）
[[nodiscard]] constexpr std::uint64_t khashin_orig_z_real(std::int64_t c) noexcept { return c <= 2 ? 2 : 1; }

namespace detail {
// 列 −1, 2, 3, 4, 5, … を順に見て (c/n) ≠ 1 となる最初の c（標準版。ヤコビ記号はすべて計算する）
template <bool CollectMetrics>
KhashinSelection khashin_orig_search(std::uint64_t n, Metrics* m) noexcept {
    for (std::int64_t c = -1;; ++c) {
        if (c == 0 || c == 1) continue;
        // 4, 6, 8, 9, … は手前の素因数のヤコビ記号がすべて +1 なので必ず +1。計算しない（標準実装の慣例どおり）
        if (c > 2 && !is_small_odd_prime_by_trial(c)) continue;
        const int j = jacobi_u64(c, n);
        if constexpr (CollectMetrics) {
            if (m) ++m->jacobi_calls;
        }
        if (j == -1) {
            if constexpr (CollectMetrics) {
                if (m) ++m->param_selections;
            }
            return {ParamStatus::Found, c};
        }
        if (j == 0) return {c > 0 && n == static_cast<std::uint64_t>(c) ? ParamStatus::Prime : ParamStatus::Composite, 0};
    }
}
}  // namespace detail

// 標準版の c の選択（n は 128 以上の奇数）。最初に平方数を除く
template <bool CollectMetrics = false>
[[nodiscard]] KhashinSelection select_khashin_c_orig_std(std::uint64_t n, Metrics* m = nullptr) noexcept {
    if constexpr (CollectMetrics) {
        if (m) ++m->square_checks;
    }
    if (is_perfect_square_u64(n)) return {ParamStatus::Composite, 0};
    return detail::khashin_orig_search<CollectMetrics>(n, m);
}

// 層間連携版の c の選択（n は 128 以上、crosslayer_residues_admissible(st) を満たすこと）
template <bool CollectMetrics = false>
[[nodiscard]] KhashinSelection select_khashin_c_orig_crosslayer(std::uint64_t n, const CrossLayerState& st, Metrics& m) noexcept {
    std::size_t step;
    std::int64_t c;
    if (st.n_mod4() == 3) {  // (−1/n) = −1
        step = 0, c = -1;
    } else if (st.n_mod8() == 5) {  // (2/n) = −1
        step = 1, c = 2;
    } else if (st.jacobi_3() == -1) {  // 以下 n ≡ 1 (mod 8) なので (3/n) = (n/3)
        step = 2, c = 3;
    } else if (st.r == 3 || st.r == 7) {  // (5/n) = (n/5) = −1
        step = 3, c = 5;
    } else if (st.has_mod7 && st.jacobi_7() == -1) {  // (7/n) = (n/7) = −1
        step = 4, c = 7;
    } else {
        // 6. 通常の探索（ここでだけ平方数を調べる）
        if constexpr (CollectMetrics) {
            ++m.khashin_decided[5];
            ++m.square_checks;
        }
        if (is_perfect_square_u64(n)) return {ParamStatus::Composite, 0};
        return detail::khashin_search<CollectMetrics>(n, st.has_mod7 ? 11 : 7, &m);
    }
    if constexpr (CollectMetrics) {
        ++m.khashin_decided[step];
        ++m.param_selections;
    } else {
        (void)step;
    }
    return {ParamStatus::Found, c};
}

// (a + √c)^n ≡ a − √c (mod n) か（M は Montgomery64(n)、a ∈ {1, 2}、c は −1 以上）
[[nodiscard]] inline bool khashin_power_check_z(const Montgomery64& M, std::int64_t c, std::uint64_t a0) noexcept {
    const std::uint64_t n = M.n;
    const std::uint64_t cm = detail::mont_from_signed(M, c);
    const std::uint64_t am = a0 == 1 ? M.one : M.add(M.one, M.one);
    std::uint64_t a = am, b = M.one;  // a + b√c = z（最上位ビットの分）
    for (int bit = 62 - std::countl_zero(n); bit >= 0; --bit) {
        // (a + b√c)^2 = (a^2 + c b^2) + 2ab √c
        const std::uint64_t a2 = M.sqr(a), b2 = M.sqr(b), ab = M.mul(a, b);
        a = M.add(a2, M.mul(cm, b2));
        b = M.add(ab, ab);
        if ((n >> bit) & 1) {
            // (a + b√c)(a0 + √c) = (a0·a + c b) + (a + a0·b) √c
            const std::uint64_t cb = M.mul(cm, b);
            if (a0 == 1) {
                const std::uint64_t na = M.add(a, cb);
                b = M.add(a, b);
                a = na;
            } else {
                const std::uint64_t na = M.add(M.add(a, a), cb);
                b = M.add(a, M.add(b, b));
                a = na;
            }
        }
    }
    return a == am && b == M.minus_one();
}

template <bool CollectMetrics = false>
[[nodiscard]] bool is_prime_khashin_orig_u64(std::uint64_t n, Metrics* m = nullptr) noexcept {
    if (n < kSmallPrimeLimit) return is_small_prime(n);
    if ((n & 1) == 0) return false;
    const KhashinSelection sel = select_khashin_c_orig_std<CollectMetrics>(n, m);
    if (sel.status != ParamStatus::Found) return sel.status == ParamStatus::Prime;
    const bool ok = khashin_power_check_z(Montgomery64(n), sel.c, khashin_orig_z_real(sel.c));
    if constexpr (CollectMetrics) {
        if (m) m->record(Stage::FinalTest, !ok);
    }
    return ok;
}

template <bool CollectMetrics = false>
[[nodiscard]] bool is_prime_khashin_orig_crosslayer(std::uint64_t n, const CrossLayerState& st, Metrics& m) noexcept {
    if (n < kSmallPrimeLimit) return is_small_prime(n);
    assert(st.q_mod4 == (n / 10) % 4 && st.r == n % 10 && st.a_mod3 == (n / 10) % 3 &&
           (!st.has_mod7 || st.b_mod7 == (n / 10) % 7));
    if (!crosslayer_residues_admissible(st)) return false;  // 2, 3, 5（7）の倍数（n ≥ 128）
    const KhashinSelection sel = select_khashin_c_orig_crosslayer<CollectMetrics>(n, st, m);
    if (sel.status != ParamStatus::Found) return sel.status == ParamStatus::Prime;
    const bool ok = khashin_power_check_z(Montgomery64(n), sel.c, khashin_orig_z_real(sel.c));
    if constexpr (CollectMetrics) m.record(Stage::FinalTest, !ok);
    return ok;
}

}  // namespace prime_research
