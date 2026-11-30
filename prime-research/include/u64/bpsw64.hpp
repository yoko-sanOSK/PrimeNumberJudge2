// bpsw64.hpp
//
// 64bit 用の Enhanced BPSW（Baillie–Fiori–Wagstaff 2021）
//   - jacobi_u64(a, n)              : ヤコビ記号（2 進の互除法。a は符号付き、n は正の奇数）
//   - is_perfect_square_u64(n)      : 完全平方数の判定（std::sqrt の近傍 ±1 を unsigned __int128 で厳密に確かめる）
//   - is_prime_ebpsw_std<C>(n)      : 標準版
//   - is_prime_ebpsw_crosslayer<C>(n, st, m) : 層間連携版（前段の CrossLayerState から D を O(1) で決める）
//
// 手順（論文本文とは未照合。この環境から arXiv に接続できなかったため、仕様書の記述に従う）
//   1. 底 2 の強擬素数テスト
//   2. 方法 A*：D = 5, −7, 9, −11, 13, −15, … で (D/n) = −1 となる最初の D。
//      (D/n) = 0 なら n = |D| のときだけ素数。5 個目の D でも見つからなければ平方数か調べる。
//      D = 5 なら P = Q = 5（D = P^2 − 4Q = 5）、それ以外は P = 1, Q = (1 − D)/4
//   3. n + 1 = 2^s d として、1 回のリュカ数列の計算で次の 3 つを確かめる
//        強リュカ条件 U_d ≡ 0 または V_{2^r d} ≡ 0（0 ≤ r < s）
//        V_{n+1} ≡ 2Q
//        Q^{(n+1)/2} ≡ Q · (Q/n)（オイラーの規準）
//   素数 n はこれらを必ず満たす。
//
// 層間連携版で O(1) にできる根拠（n は 2, 3, 5（と has_mod7 なら 7）と互いに素）
//   (5/n)  = (n/5)                           … 5 ≡ 1 (mod 4)。n mod 5 = r mod 5 で、r ∈ {3, 7} ⇔ −1
//   (−7/n) = (−1/n)(7/n) = (n/7)             … 7 ≡ 3 (mod 4) の相互法則の符号と (−1/n) が打ち消し合う。
//                                               平方非剰余 mod 7 は {3, 5, 6}
//   (9/n)  = (3/n)^2 = 1                      … gcd(n, 3) = 1
//   したがって D は、r ∈ {3, 7} なら 5、そうでなく n mod 7 ∈ {3, 5, 6} なら −7、
//   どちらでもなければ D = −11 からの探索になる（D = 9 は必ず +1 なので計算しない）。
//   has_mod7 が無い（法 30 の状態）ときは n mod 7 が分からないので、D = −7 だけはヤコビ記号を計算する。
//   またオイラーの規準に使う (Q/n) も、Q = 5（D = 5 と D = −19）なら (5/n) が下1桁で、
//   Q = 2（D = −7）なら (2/n) が n mod 8 で決まる。
//
// 層間連携版の前提：st は n から作った状態（CrossLayerState::from_n(n, ...) と同じ値）。
//   n が 2, 3, 5（has_mod7 なら 7）の倍数なら、st から O(1) で分かるので最初に合成数として返す。
//   したがって全ての n で標準版と同じ結果になる（tests/ で 10^6 までの全数と 2^64 直下で確認）。

#pragma once

#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>

#include "common/types.hpp"
#include "u64/miller_rabin64.hpp"
#include "u64/montgomery64.hpp"

namespace prime_research {

// ===========================================================================
// ヤコビ記号・平方数
// ===========================================================================

// (a / n)、a は符号なし、n は正の奇数
[[nodiscard]] constexpr int jacobi_u64_unsigned(std::uint64_t a, std::uint64_t n) noexcept {
    int t = 1;
    a %= n;
    while (a != 0) {
        const int z = std::countr_zero(a);
        a >>= z;
        if ((z & 1) && ((n & 7) == 3 || (n & 7) == 5)) t = -t;  // (2/n) = −1 ⇔ n ≡ ±3 (mod 8)
        if ((a & 3) == 3 && (n & 3) == 3) t = -t;               // 相互法則
        std::swap(a, n);
        a %= n;
    }
    return n == 1 ? t : 0;
}

// (a / n)、a は符号付き、n は正の奇数
[[nodiscard]] constexpr int jacobi_u64(std::int64_t a, std::uint64_t n) noexcept {
    if (a >= 0) return jacobi_u64_unsigned(static_cast<std::uint64_t>(a), n);
    const std::uint64_t abs_a = static_cast<std::uint64_t>(-(a + 1)) + 1;  // INT64_MIN でもあふれない
    const int j = jacobi_u64_unsigned(abs_a, n);
    return (n & 3) == 3 ? -j : j;  // (−1/n) = −1 ⇔ n ≡ 3 (mod 4)
}

[[nodiscard]] inline bool is_perfect_square_u64(std::uint64_t n) noexcept {
    // 平方数 mod 64 は {0,1,4,9,16,17,25,33,36,41,49,57} のみ（約 81% をここで除く）
    constexpr std::uint64_t kSquareMod64 = 0x0202021202030213ull;
    if (!((kSquareMod64 >> (n & 63)) & 1)) return false;
    // double への変換と sqrt の丸め誤差は 1 未満なので、近傍 ±1 を厳密に調べれば足りる
    const auto r = static_cast<std::uint64_t>(std::sqrt(static_cast<double>(n)));
    for (std::uint64_t c : {r - 1, r, r + 1})
        if (static_cast<uint128_t>(c) * c == n) return true;
    return false;
}

// ===========================================================================
// パラメータ選択
// ===========================================================================

struct LucasParams {
    std::int64_t D = 0, P = 0, Q = 0;
    bool operator==(const LucasParams&) const = default;
};

enum class ParamStatus : std::uint8_t {
    Found,      // (D/n) = −1 の D が見つかった
    Composite,  // 探索中に合成数と分かった（ヤコビ記号 0 で n ≠ |D|、または平方数）
    Prime,      // ヤコビ記号 0 で n = |D|（n が小さい素数そのもの）
};

struct LucasSelection {
    ParamStatus status = ParamStatus::Found;
    LucasParams params{};
    bool operator==(const LucasSelection&) const = default;
};

inline constexpr int kEbpswSquareCheckStep = 5;  // 5 個の D で見つからなければ平方数か調べる

[[nodiscard]] constexpr std::int64_t next_selfridge_D(std::int64_t D) noexcept { return D > 0 ? -(D + 2) : -(D - 2); }
// 方法 A*：D = 5 なら P = Q = 5、それ以外は P = 1, Q = (1 − D)/4（D ≡ 1 (mod 4) なので割り切れる）
[[nodiscard]] constexpr LucasParams method_a_star_params(std::int64_t D) noexcept {
    return D == 5 ? LucasParams{5, 5, 5} : LucasParams{D, 1, (1 - D) / 4};
}

// st の剰余から、n（≥ 128）が 2, 3, 5（has_mod7 なら 7）の倍数でないこと（層間連携版の前提）を確かめる
[[nodiscard]] constexpr bool crosslayer_residues_admissible(const CrossLayerState& st) noexcept {
    return st.is_valid() && st.n_mod3() != 0 && (!st.has_mod7 || st.n_mod7() != 0);
}

namespace detail {
// tries 番目（0 始まり）の D から通常の探索を続ける（標準版と層間連携版で共通）
template <bool CollectMetrics>
LucasSelection selfridge_search(std::uint64_t n, std::int64_t D, int tries, Metrics* m) noexcept {
    for (;; ++tries) {
        if (tries == kEbpswSquareCheckStep) {
            if constexpr (CollectMetrics) {
                if (m) ++m->square_checks;
            }
            if (is_perfect_square_u64(n)) return {ParamStatus::Composite, {}};
        }
        const int j = jacobi_u64(D, n);
        if constexpr (CollectMetrics) {
            if (m) ++m->jacobi_calls;
        }
        if (j == -1) {
            if constexpr (CollectMetrics) {
                if (m) ++m->param_selections;
            }
            return {ParamStatus::Found, method_a_star_params(D)};
        }
        if (j == 0) {
            const std::uint64_t abs_d = static_cast<std::uint64_t>(D < 0 ? -D : D);
            return {n == abs_d ? ParamStatus::Prime : ParamStatus::Composite, {}};
        }
        D = next_selfridge_D(D);
    }
}
}  // namespace detail

// 標準版の D の選択（n は 128 以上の奇数）
template <bool CollectMetrics = false>
[[nodiscard]] LucasSelection select_lucas_params_std(std::uint64_t n, Metrics* m = nullptr) noexcept {
    return detail::selfridge_search<CollectMetrics>(n, 5, 0, m);
}

// 層間連携版の D の選択（n は 128 以上、crosslayer_residues_admissible(st) を満たすこと）
template <bool CollectMetrics = false>
[[nodiscard]] LucasSelection select_lucas_params_crosslayer(std::uint64_t n, const CrossLayerState& st,
                                                            Metrics& m) noexcept {
    // 1. r ∈ {3, 7} ⇒ (5/n) = −1
    if (st.r == 3 || st.r == 7) {
        if constexpr (CollectMetrics) {
            ++m.jacobi_skipped_d5;
            ++m.param_selections;
        }
        return {ParamStatus::Found, method_a_star_params(5)};
    }
    if (st.has_mod7) {
        // 2. n mod 7 ∈ {3, 5, 6} ⇒ (−7/n) = (n/7) = −1
        const std::uint8_t n_mod7 = static_cast<std::uint8_t>((3 * st.b_mod7 + st.r) % 7);
        if (n_mod7 == 3 || n_mod7 == 5 || n_mod7 == 6) {
            if constexpr (CollectMetrics) {
                ++m.jacobi_skipped_d7;
                ++m.param_selections;
            }
            return {ParamStatus::Found, method_a_star_params(-7)};
        }
        // (−7/n) = +1 が分かっている
    } else {
        // 法 30 の状態では n mod 7 が分からないので D = −7 は計算する
        const int j = jacobi_u64(-7, n);
        if constexpr (CollectMetrics) ++m.jacobi_calls;
        if (j == -1) {
            if constexpr (CollectMetrics) ++m.param_selections;
            return {ParamStatus::Found, method_a_star_params(-7)};
        }
        if (j == 0) return {n == 7 ? ParamStatus::Prime : ParamStatus::Composite, {}};
    }
    // 3. D = 9 は gcd(n, 3) = 1 より (9/n) = +1。計算せずに D = −11（4 個目、tries = 3）から探す
    if constexpr (CollectMetrics) ++m.jacobi_skipped_d9;
    return detail::selfridge_search<CollectMetrics>(n, -11, 3, &m);
}

// ===========================================================================
// リュカ数列（1 回の計算で 3 条件）
// ===========================================================================

struct LucasCheck {
    bool strong = false;    // U_d ≡ 0 または V_{2^r d} ≡ 0（0 ≤ r < s）
    bool v_ok = false;      // V_{n+1} ≡ 2Q
    bool euler_ok = false;  // Q^{(n+1)/2} ≡ Q (Q/n)
    [[nodiscard]] bool all() const noexcept { return strong && v_ok && euler_ok; }
};

namespace detail {
[[nodiscard]] constexpr std::uint64_t mont_from_signed(const Montgomery64& M, std::int64_t v) noexcept {
    if (v >= 0) return M.to_mont(static_cast<std::uint64_t>(v));
    return M.neg(M.to_mont(static_cast<std::uint64_t>(-(v + 1)) + 1));
}
// x / 2 mod n（n は奇数）。モンゴメリ表現のままでよい（線形なので）
[[nodiscard]] constexpr std::uint64_t half_mod(std::uint64_t x, std::uint64_t n) noexcept {
    return (x & 1) ? (x >> 1) + (n >> 1) + 1 : x >> 1;
}
}  // namespace detail

// q_jacobi = (Q/n)。n は 3 以上の奇数で n + 1 があふれないこと（n < 2^64 − 1）
[[nodiscard]] inline LucasCheck lucas_check_ebpsw(const Montgomery64& M, const LucasParams& lp, int q_jacobi) noexcept {
    const std::uint64_t n = M.n;
    const std::uint64_t np1 = n + 1;
    const auto s = static_cast<unsigned>(std::countr_zero(np1));
    const std::uint64_t d = np1 >> s;

    const std::uint64_t P = detail::mont_from_signed(M, lp.P), Q = detail::mont_from_signed(M, lp.Q),
                        D = detail::mont_from_signed(M, lp.D);
    const bool p_is_one = lp.P == 1;
    std::uint64_t U = M.one, V = P, Qk = Q;  // k = 1：U_1 = 1, V_1 = P, Q^1
    for (int bit = 62 - std::countl_zero(d); bit >= 0; --bit) {
        U = M.mul(U, V);                       // U_2k = U_k V_k
        V = M.sub(M.sqr(V), M.add(Qk, Qk));    // V_2k = V_k^2 − 2 Q^k
        Qk = M.sqr(Qk);
        if ((d >> bit) & 1) {
            const std::uint64_t PU = p_is_one ? U : M.mul(P, U);
            const std::uint64_t PV = p_is_one ? V : M.mul(P, V);
            const std::uint64_t U1 = detail::half_mod(M.add(PU, V), n);             // U_{k+1} = (P U_k + V_k)/2
            const std::uint64_t V1 = detail::half_mod(M.add(M.mul(D, U), PV), n);   // V_{k+1} = (D U_k + P V_k)/2
            U = U1;
            V = V1;
            Qk = M.mul(Qk, Q);
        }
    }
    // U = U_d, V = V_d, Qk = Q^d
    LucasCheck res;
    bool strong = (U == 0 || V == 0);
    std::uint64_t q_half = Qk;
    for (unsigned r = 1; r <= s; ++r) {
        if (r == s) q_half = Qk;  // Q^{d 2^{s−1}} = Q^{(n+1)/2}
        V = M.sub(M.sqr(V), M.add(Qk, Qk));  // V_{d 2^r}
        if (r < s) {
            Qk = M.sqr(Qk);
            if (V == 0) strong = true;
        }
    }
    res.strong = strong;
    res.v_ok = V == M.add(Q, Q);  // V_{n+1} ≡ 2Q
    const std::uint64_t rhs = q_jacobi == 1 ? Q : (q_jacobi == -1 ? M.neg(Q) : 0);
    res.euler_ok = q_half == rhs;
    return res;
}

// gcd(n, |Q|) が 1 でも n でもなければ合成数
[[nodiscard]] inline bool q_shares_factor(std::uint64_t n, std::int64_t Q) noexcept {
    const auto aq = static_cast<std::uint64_t>(Q < 0 ? -Q : Q);
    if (aq <= 1) return false;
    const std::uint64_t g = std::gcd(n, aq);
    return g != 1 && g != n;
}

// ===========================================================================
// 判定
// ===========================================================================

template <bool CollectMetrics = false>
[[nodiscard]] bool is_prime_ebpsw_std(std::uint64_t n, Metrics* m = nullptr) noexcept {
    if (n < kSmallPrimeLimit) return is_small_prime(n);
    if ((n & 1) == 0 || n == std::numeric_limits<std::uint64_t>::max()) return false;  // 2^64 − 1 は 3 の倍数
    const Montgomery64 mont(n);
    const bool b2 = mr_single_base(n, 2, mont);
    if constexpr (CollectMetrics) {
        if (m) m->record(Stage::StrongBase2, !b2);
    }
    if (!b2) return false;
    const LucasSelection sel = select_lucas_params_std<CollectMetrics>(n, m);
    if (sel.status != ParamStatus::Found) return sel.status == ParamStatus::Prime;
    if (q_shares_factor(n, sel.params.Q)) return false;
    const int qj = jacobi_u64(sel.params.Q, n);
    if constexpr (CollectMetrics) {
        if (m) ++m->jacobi_calls;
    }
    const bool ok = lucas_check_ebpsw(mont, sel.params, qj).all();
    if constexpr (CollectMetrics) {
        if (m) m->record(Stage::FinalTest, !ok);
    }
    return ok;
}

template <bool CollectMetrics = false>
[[nodiscard]] bool is_prime_ebpsw_crosslayer(std::uint64_t n, const CrossLayerState& st, Metrics& m) noexcept {
    if (n < kSmallPrimeLimit) return is_small_prime(n);
    assert(st.q_mod4 == (n / 10) % 4 && st.r == n % 10 && st.a_mod3 == (n / 10) % 3 &&
           (!st.has_mod7 || st.b_mod7 == (n / 10) % 7));
    // 前段の剰余から 2, 3, 5（7）の倍数を O(1) で除く（n ≥ 128 なので素数ではない）
    if (!crosslayer_residues_admissible(st)) return false;
    const Montgomery64 mont(n);
    const bool b2 = mr_single_base(n, 2, mont);
    if constexpr (CollectMetrics) m.record(Stage::StrongBase2, !b2);
    if (!b2) return false;
    const LucasSelection sel = select_lucas_params_crosslayer<CollectMetrics>(n, st, m);
    if (sel.status != ParamStatus::Found) return sel.status == ParamStatus::Prime;
    if (q_shares_factor(n, sel.params.Q)) return false;
    int qj;
    if (sel.params.Q == 5) {
        qj = st.jacobi_5();  // (5/n) = (n/5) は下1桁で決まる（Q = 5 は D = 5（A*）と D = −19 の両方で起こる）
    } else if (sel.params.Q == 2) {
        qj = st.jacobi_2();  // (2/n) は n mod 8 で決まる（D = −7）
    } else {
        qj = jacobi_u64(sel.params.Q, n);
        if constexpr (CollectMetrics) ++m.jacobi_calls;
    }
    const bool ok = lucas_check_ebpsw(mont, sel.params, qj).all();
    if constexpr (CollectMetrics) m.record(Stage::FinalTest, !ok);
    return ok;
}

// ===========================================================================
// 検証用
// ===========================================================================

// 古典的な強リュカテスト（Selfridge の方法 A：P = 1, Q = (1 − D)/4、D = 5 でも置き換えない）。
// 強リュカ擬素数 5459, 5777, 10877, …（OEIS A217255）の確認に使う。n は 128 以上の奇数で平方数でないこと。
[[nodiscard]] inline bool is_strong_lucas_prp_selfridge(std::uint64_t n) noexcept {
    const LucasSelection sel = select_lucas_params_std(n);
    if (sel.status != ParamStatus::Found) return sel.status == ParamStatus::Prime;
    const LucasParams lp{sel.params.D, 1, (1 - sel.params.D) / 4};
    return lucas_check_ebpsw(Montgomery64(n), lp, 0).strong;
}

// 標準版の各段の結果（擬素数の分類用）
struct EbpswTrace {
    bool base2 = false;
    LucasSelection selection{};
    LucasCheck lucas{};
};
[[nodiscard]] inline EbpswTrace ebpsw_trace(std::uint64_t n) noexcept {
    EbpswTrace t;
    const Montgomery64 mont(n);
    t.base2 = mr_single_base(n, 2, mont);
    t.selection = select_lucas_params_std(n);
    if (t.selection.status == ParamStatus::Found)
        t.lucas = lucas_check_ebpsw(mont, t.selection.params, jacobi_u64(t.selection.params.Q, n));
    return t;
}

}  // namespace prime_research
