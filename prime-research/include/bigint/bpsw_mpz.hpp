// bpsw_mpz.hpp
//
// 多倍長（GMP）の Enhanced BPSW（標準版・層間連携版）と、共通の作業領域・計測
//   - MpzWorkspace          : mpz_t の作業用変数をまとめて確保し、呼び出しごとの確保・解放を避ける
//   - MpzPhaseMetrics       : 段ごとの時間（ns_mr2 / ns_param_search / ns_lucas_or_frob）と回数。
//                             include/common の Metrics は変更せず、ここで包む
//   - mr2_mpz               : 底 2 の強擬素数テスト（mpz_powm + 2 乗の連鎖）
//   - ebpsw_mpz_std<C>      : 標準版（D の探索は mpz_si_kronecker、5 個目から mpz_perfect_square_p）
//   - ebpsw_mpz_crosslayer<C> : 層間連携版（CrossLayerState から D = 5 / −7 を O(1) で決め、D = 9 は飛ばす）
//   - mr_random_bases_mpz   : 乱数の底による MR（L2 の選択肢）
//
// 手順は u64/bpsw64.hpp と同じ（方法 A*、強リュカ条件 + V_{n+1} ≡ 2Q + オイラーの規準を 1 回のリュカ数列で）。
// n < 2^64 は u64 の実装（tests/ で 10^6 までの全数と照合済み）に任せる。
// CollectMetrics = true のとき段ごとに時間を測る（Stopwatch 1 回あたり数十 ns。多倍長の演算に比べて小さい）。

#pragma once

#include <gmp.h>

#include <array>
#include <cassert>
#include <cstdint>
#include <random>

#include "common/timer.hpp"
#include "common/types.hpp"
#include "u64/bpsw64.hpp"
#include "u64/miller_rabin64.hpp"

namespace prime_research {

// ===========================================================================
// 作業領域と計測
// ===========================================================================

class MpzWorkspace {
public:
    MpzWorkspace() {
        for (mpz_ptr z : all()) mpz_init2(z, 4352);  // 2048bit の 2 乗 + 余裕
    }
    ~MpzWorkspace() {
        for (mpz_ptr z : all()) mpz_clear(z);
    }
    MpzWorkspace(const MpzWorkspace&) = delete;
    MpzWorkspace& operator=(const MpzWorkspace&) = delete;

    mpz_t nm1, d, x, U, V, Qk, t1, t2, qh, a, b, a2, b2, s;

private:
    std::array<mpz_ptr, 14> all() { return {nm1, d, x, U, V, Qk, t1, t2, qh, a, b, a2, b2, s}; }
};

struct MpzPhaseMetrics {
    Metrics counts;  // jacobi_calls, jacobi_skipped_d*, khashin_decided, square_checks, param_selections, 段の通過数
    double ns_mr2 = 0, ns_param_search = 0, ns_lucas_or_frob = 0;
    std::uint64_t calls = 0;  // 判定関数を呼んだ回数

    void merge(const MpzPhaseMetrics& o) {
        counts.merge(o.counts);
        ns_mr2 += o.ns_mr2;
        ns_param_search += o.ns_param_search;
        ns_lucas_or_frob += o.ns_lucas_or_frob;
        calls += o.calls;
    }
};

// n < 2^64 か
inline bool mpz_fits_u64(mpz_srcptr n) { return mpz_sgn(n) >= 0 && mpz_sizeinbase(n, 2) <= 64; }
inline std::uint64_t mpz_get_u64(mpz_srcptr n) { return mpz_size(n) ? static_cast<std::uint64_t>(mpz_getlimbn(n, 0)) : 0; }
static_assert(sizeof(mp_limb_t) == 8, "64-bit limbs are assumed");

// ===========================================================================
// 底 2 の強擬素数テスト
// ===========================================================================

// n は 5 以上の奇数
inline bool mr2_mpz(mpz_srcptr n, MpzWorkspace& w) {
    mpz_sub_ui(w.nm1, n, 1);
    const mp_bitcnt_t s = mpz_scan1(w.nm1, 0);
    mpz_tdiv_q_2exp(w.d, w.nm1, s);
    mpz_set_ui(w.x, 2);
    mpz_powm(w.x, w.x, w.d, n);
    if (mpz_cmp_ui(w.x, 1) == 0 || mpz_cmp(w.x, w.nm1) == 0) return true;
    for (mp_bitcnt_t i = 1; i < s; ++i) {
        mpz_mul(w.x, w.x, w.x);
        mpz_mod(w.x, w.x, n);
        if (mpz_cmp(w.x, w.nm1) == 0) return true;
        if (mpz_cmp_ui(w.x, 1) == 0) return false;
    }
    return false;
}

// 乱数の底で rounds 回（底は [2, n − 2]）。n は 5 以上の奇数
inline bool mr_random_bases_mpz(mpz_srcptr n, int rounds, gmp_randstate_t rs, MpzWorkspace& w) {
    mpz_sub_ui(w.nm1, n, 1);
    const mp_bitcnt_t s = mpz_scan1(w.nm1, 0);
    mpz_tdiv_q_2exp(w.d, w.nm1, s);
    mpz_sub_ui(w.t1, n, 3);
    for (int r = 0; r < rounds; ++r) {
        mpz_urandomm(w.a, rs, w.t1);
        mpz_add_ui(w.a, w.a, 2);
        mpz_powm(w.x, w.a, w.d, n);
        if (mpz_cmp_ui(w.x, 1) == 0 || mpz_cmp(w.x, w.nm1) == 0) continue;
        bool ok = false;
        for (mp_bitcnt_t i = 1; i < s && !ok; ++i) {
            mpz_mul(w.x, w.x, w.x);
            mpz_mod(w.x, w.x, n);
            if (mpz_cmp(w.x, w.nm1) == 0) ok = true;
            else if (mpz_cmp_ui(w.x, 1) == 0) return false;
        }
        if (!ok) return false;
    }
    return true;
}

// ===========================================================================
// D の選択
// ===========================================================================

namespace detail {
template <bool C>
LucasSelection selfridge_search_mpz(mpz_srcptr n, long D, int tries, MpzPhaseMetrics* m) {
    for (;; ++tries) {
        if (tries == kEbpswSquareCheckStep) {
            if constexpr (C) {
                if (m) ++m->counts.square_checks;
            }
            if (mpz_perfect_square_p(n)) return {ParamStatus::Composite, {}};
        }
        const int j = mpz_si_kronecker(D, n);
        if constexpr (C) {
            if (m) ++m->counts.jacobi_calls;
        }
        if (j == -1) {
            if constexpr (C) {
                if (m) ++m->counts.param_selections;
            }
            return {ParamStatus::Found, method_a_star_params(D)};
        }
        if (j == 0) return {mpz_cmp_ui(n, static_cast<unsigned long>(D < 0 ? -D : D)) == 0 ? ParamStatus::Prime
                                                                                             : ParamStatus::Composite,
                            {}};
        D = static_cast<long>(next_selfridge_D(D));
    }
}
}  // namespace detail

template <bool C = false>
LucasSelection select_lucas_params_mpz_std(mpz_srcptr n, MpzPhaseMetrics* m = nullptr) {
    return detail::selfridge_search_mpz<C>(n, 5, 0, m);
}

// crosslayer_residues_admissible(st) を満たすこと
template <bool C = false>
LucasSelection select_lucas_params_mpz_crosslayer(mpz_srcptr n, const CrossLayerState& st, MpzPhaseMetrics& m) {
    if (st.r == 3 || st.r == 7) {  // (5/n) = −1
        if constexpr (C) {
            ++m.counts.jacobi_skipped_d5;
            ++m.counts.param_selections;
        }
        return {ParamStatus::Found, method_a_star_params(5)};
    }
    if (st.has_mod7) {
        const auto n7 = static_cast<std::uint8_t>((3 * st.b_mod7 + st.r) % 7);
        if (n7 == 3 || n7 == 5 || n7 == 6) {  // (−7/n) = (n/7) = −1
            if constexpr (C) {
                ++m.counts.jacobi_skipped_d7;
                ++m.counts.param_selections;
            }
            return {ParamStatus::Found, method_a_star_params(-7)};
        }
    } else {
        const int j = mpz_si_kronecker(-7, n);
        if constexpr (C) ++m.counts.jacobi_calls;
        if (j == -1) {
            if constexpr (C) ++m.counts.param_selections;
            return {ParamStatus::Found, method_a_star_params(-7)};
        }
        if (j == 0) return {mpz_cmp_ui(n, 7) == 0 ? ParamStatus::Prime : ParamStatus::Composite, {}};
    }
    if constexpr (C) ++m.counts.jacobi_skipped_d9;  // (9/n) = 1（gcd(n, 3) = 1）
    return detail::selfridge_search_mpz<C>(n, -11, 3, &m);
}

// ===========================================================================
// リュカ数列（強リュカ条件 + V_{n+1} ≡ 2Q + オイラーの規準）
// ===========================================================================

namespace detail {
inline void half_mod_mpz(mpz_ptr x, mpz_srcptr n) {  // 0 ≤ x < n、n は奇数
    if (mpz_odd_p(x)) mpz_add(x, x, n);
    mpz_tdiv_q_2exp(x, x, 1);
}
}  // namespace detail

inline LucasCheck lucas_check_mpz(mpz_srcptr n, const LucasParams& lp, int q_jacobi, MpzWorkspace& w) {
    const long P = static_cast<long>(lp.P), Q = static_cast<long>(lp.Q), D = static_cast<long>(lp.D);
    // n + 1 = 2^s d
    mpz_add_ui(w.d, n, 1);
    const mp_bitcnt_t s = mpz_scan1(w.d, 0);
    mpz_tdiv_q_2exp(w.d, w.d, s);

    mpz_set_ui(w.U, 1);
    mpz_set_si(w.V, P);
    mpz_mod(w.V, w.V, n);
    mpz_set_si(w.Qk, Q);
    mpz_mod(w.Qk, w.Qk, n);
    const auto bits = static_cast<long>(mpz_sizeinbase(w.d, 2));
    for (long bit = bits - 2; bit >= 0; --bit) {
        mpz_mul(w.U, w.U, w.V);  // U_2k = U_k V_k
        mpz_mod(w.U, w.U, n);
        mpz_mul(w.V, w.V, w.V);  // V_2k = V_k^2 − 2 Q^k
        mpz_submul_ui(w.V, w.Qk, 2);
        mpz_mod(w.V, w.V, n);
        mpz_mul(w.Qk, w.Qk, w.Qk);
        mpz_mod(w.Qk, w.Qk, n);
        if (mpz_tstbit(w.d, static_cast<mp_bitcnt_t>(bit))) {
            // U_{k+1} = (P U + V)/2、V_{k+1} = (D U + P V)/2
            mpz_mul_si(w.t1, w.U, P);
            mpz_add(w.t1, w.t1, w.V);
            mpz_mod(w.t1, w.t1, n);
            detail::half_mod_mpz(w.t1, n);
            mpz_mul_si(w.t2, w.U, D);
            if (P == 1) mpz_add(w.t2, w.t2, w.V);
            else mpz_addmul_ui(w.t2, w.V, static_cast<unsigned long>(P));
            mpz_mod(w.t2, w.t2, n);
            detail::half_mod_mpz(w.t2, n);
            mpz_swap(w.U, w.t1);
            mpz_swap(w.V, w.t2);
            mpz_mul_si(w.Qk, w.Qk, Q);
            mpz_mod(w.Qk, w.Qk, n);
        }
    }
    LucasCheck res;
    bool strong = mpz_sgn(w.U) == 0 || mpz_sgn(w.V) == 0;
    for (mp_bitcnt_t r = 1; r <= s; ++r) {
        if (r == s) mpz_set(w.qh, w.Qk);  // Q^{(n+1)/2}
        mpz_mul(w.V, w.V, w.V);
        mpz_submul_ui(w.V, w.Qk, 2);
        mpz_mod(w.V, w.V, n);
        if (r < s) {
            mpz_mul(w.Qk, w.Qk, w.Qk);
            mpz_mod(w.Qk, w.Qk, n);
            if (mpz_sgn(w.V) == 0) strong = true;
        }
    }
    res.strong = strong;
    mpz_set_si(w.t1, 2 * Q);  // V_{n+1} ≡ 2Q
    mpz_mod(w.t1, w.t1, n);
    res.v_ok = mpz_cmp(w.V, w.t1) == 0;
    mpz_set_si(w.t2, Q * q_jacobi);  // Q^{(n+1)/2} ≡ Q (Q/n)
    mpz_mod(w.t2, w.t2, n);
    res.euler_ok = mpz_cmp(w.qh, w.t2) == 0;
    return res;
}

inline bool q_shares_factor_mpz(mpz_srcptr n, long Q) {
    const auto aq = static_cast<unsigned long>(Q < 0 ? -Q : Q);
    if (aq <= 1) return false;
    const unsigned long g = mpz_gcd_ui(nullptr, n, aq);
    return g != 1 && mpz_cmp_ui(n, g) != 0;
}

// ===========================================================================
// 判定
// ===========================================================================

template <bool C = false>
bool ebpsw_mpz_std(mpz_srcptr n, MpzWorkspace& w, MpzPhaseMetrics* m = nullptr) {
    if constexpr (C) {
        if (m) ++m->calls;
    }
    if (mpz_fits_u64(n)) return is_prime_ebpsw_std<C>(mpz_get_u64(n), m ? &m->counts : nullptr);
    if (mpz_even_p(n)) return false;
    Stopwatch sw;
    const bool b2 = mr2_mpz(n, w);
    if constexpr (C) {
        if (m) {
            m->ns_mr2 += sw.elapsed_ns();
            m->counts.record(Stage::StrongBase2, !b2);
        }
    }
    if (!b2) return false;
    if constexpr (C) sw.restart();
    const LucasSelection sel = select_lucas_params_mpz_std<C>(n, m);
    int qj = 0;
    bool qshare = false;
    if (sel.status == ParamStatus::Found) {
        qshare = q_shares_factor_mpz(n, static_cast<long>(sel.params.Q));
        if (!qshare) {
            qj = mpz_si_kronecker(static_cast<long>(sel.params.Q), n);
            if constexpr (C) {
                if (m) ++m->counts.jacobi_calls;
            }
        }
    }
    if constexpr (C) {
        if (m) m->ns_param_search += sw.elapsed_ns();
    }
    if (sel.status != ParamStatus::Found) return sel.status == ParamStatus::Prime;
    if (qshare) return false;
    if constexpr (C) sw.restart();
    const bool ok = lucas_check_mpz(n, sel.params, qj, w).all();
    if constexpr (C) {
        if (m) {
            m->ns_lucas_or_frob += sw.elapsed_ns();
            m->counts.record(Stage::FinalTest, !ok);
        }
    }
    return ok;
}

// st は n から作った状態（crosslayer_state_mpz(n, ...) と同じ値。前段の生成器が保持しているもの）
template <bool C = false>
bool ebpsw_mpz_crosslayer(mpz_srcptr n, const CrossLayerState& st, MpzWorkspace& w, MpzPhaseMetrics& m) {
    if constexpr (C) ++m.calls;
    if (mpz_fits_u64(n)) return is_prime_ebpsw_crosslayer<C>(mpz_get_u64(n), st, m.counts);
#ifndef NDEBUG
    {
        const std::uint64_t r840 = mpz_fdiv_ui(n, 840), q84 = r840 / 10;
        assert(st.r == r840 % 10 && st.q_mod4 == q84 % 4 && st.a_mod3 == q84 % 3 && (!st.has_mod7 || st.b_mod7 == q84 % 7));
    }
#endif
    if (!crosslayer_residues_admissible(st)) return false;  // 2, 3, 5（7）の倍数（n ≥ 2^64）
    Stopwatch sw;
    const bool b2 = mr2_mpz(n, w);
    if constexpr (C) {
        m.ns_mr2 += sw.elapsed_ns();
        m.counts.record(Stage::StrongBase2, !b2);
    }
    if (!b2) return false;
    if constexpr (C) sw.restart();
    const LucasSelection sel = select_lucas_params_mpz_crosslayer<C>(n, st, m);
    int qj = 0;
    bool qshare = false;
    if (sel.status == ParamStatus::Found) {
        qshare = q_shares_factor_mpz(n, static_cast<long>(sel.params.Q));
        if (!qshare) {
            if (sel.params.Q == 5) {
                qj = st.jacobi_5();  // D = 5（A*）と D = −19
            } else if (sel.params.Q == 2) {
                qj = st.jacobi_2();  // D = −7
            } else {
                qj = mpz_si_kronecker(static_cast<long>(sel.params.Q), n);
                if constexpr (C) ++m.counts.jacobi_calls;
            }
        }
    }
    if constexpr (C) m.ns_param_search += sw.elapsed_ns();
    if (sel.status != ParamStatus::Found) return sel.status == ParamStatus::Prime;
    if (qshare) return false;
    if constexpr (C) sw.restart();
    const bool ok = lucas_check_mpz(n, sel.params, qj, w).all();
    if constexpr (C) {
        m.ns_lucas_or_frob += sw.elapsed_ns();
        m.counts.record(Stage::FinalTest, !ok);
    }
    return ok;
}

}  // namespace prime_research
