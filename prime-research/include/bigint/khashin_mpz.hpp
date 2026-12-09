// khashin_mpz.hpp
//
// 多倍長（GMP）の Khashin の Frobenius テスト（標準版・層間連携版）。定義は u64/khashin64.hpp と同じ 2 通り：
//   奇素数版（khashin_mpz_std / khashin_mpz_crosslayer）
//     完全平方数なら合成数。c = (c/n) = −1 となる最小の奇素数（3, 5, 7, 11, …）。(1 + √c)^n ≡ 1 − √c (mod n)。
//   原論文版（khashin_mpz_orig_std / khashin_mpz_orig_crosslayer。Khashin 2018/2020 の Def. 2.1）
//     c は列 −1, 2, 3, 5, 7, 11, … で (c/n) = −1 となる最初の数。z = 2 + √c（c = −1, 2）、1 + √c（c ≥ 3）。
//     z^n ≡ z̄ (mod n)。層間連携版は c = −1, 2, 3, 5, 7 を CrossLayerState から O(1) で決める
//     （一様な候補の 93.75%（法 30）/ 96.875%（法 210））。
//
// 奇素数版で c = −1, 2 を z = 1 + √c のまま使うと、c = −1 では (1 + i)^2 = 2i よりこの条件が
// 底 2 のオイラーの判定 2^{(n−1)/2} ≡ (2/n) と同値になり、底 2 の擬素数を素数と誤る（64bit 版の
// tests/test_u64_correctness.cpp の 7. で 10^6 未満の全数について実証）。原論文版は z = 2 + √c なので退化しない。
//
// 層間連携版：(3/n), (5/n), (7/n) を CrossLayerState から O(1) で求め（u64 版の select_khashin_c_crosslayer と同じ）、
// 残りだけ平方数の判定（mpz_perfect_square_p）と mpz_si_kronecker の探索を行う。
// 標準版：最初に mpz_perfect_square_p、c の探索はすべて mpz_si_kronecker。
//
// 2 乗は (a + b√c)^2 = (a^2 + c b^2) + ((a + b)^2 − a^2 − b^2) √c とし、3 回の 2 乗で済ませる。
// Khashin のテストは単体の判定法なので底 2 の MR を含まない（ns_mr2 は 0）。
// パイプラインで前に底 2 を置く場合は mr2_then_khashin_mpz_crosslayer を使う。

#pragma once

#include <gmp.h>

#include <cassert>
#include <cstdint>

#include "bigint/bpsw_mpz.hpp"
#include "common/timer.hpp"
#include "common/types.hpp"
#include "u64/khashin64.hpp"

namespace prime_research {

namespace detail {
template <bool C>
KhashinSelection khashin_search_mpz(mpz_srcptr n, long c0, MpzPhaseMetrics* m) {
    for (long c = c0;; c += 2) {
        if (!is_small_odd_prime_by_trial(c)) continue;
        const int j = mpz_si_kronecker(c, n);
        if constexpr (C) {
            if (m) ++m->counts.jacobi_calls;
        }
        if (j == -1) {
            if constexpr (C) {
                if (m) ++m->counts.param_selections;
            }
            return {ParamStatus::Found, c};
        }
        if (j == 0) return {mpz_cmp_ui(n, static_cast<unsigned long>(c)) == 0 ? ParamStatus::Prime : ParamStatus::Composite, 0};
    }
}
}  // namespace detail

template <bool C = false>
KhashinSelection select_khashin_c_mpz_std(mpz_srcptr n, MpzPhaseMetrics* m = nullptr) {
    if constexpr (C) {
        if (m) ++m->counts.square_checks;
    }
    if (mpz_perfect_square_p(n)) return {ParamStatus::Composite, 0};
    return detail::khashin_search_mpz<C>(n, 3, m);
}

// crosslayer_residues_admissible(st) を満たすこと
template <bool C = false>
KhashinSelection select_khashin_c_mpz_crosslayer(mpz_srcptr n, const CrossLayerState& st, MpzPhaseMetrics& m) {
    std::size_t step;
    long c;
    if (st.jacobi_3() == -1) {
        step = 0, c = 3;
    } else if (st.r == 3 || st.r == 7) {
        step = 1, c = 5;
    } else if (st.has_mod7 && st.jacobi_7() == -1) {
        step = 2, c = 7;
    } else {
        if constexpr (C) {
            ++m.counts.khashin_decided[5];
            ++m.counts.square_checks;
        }
        if (mpz_perfect_square_p(n)) return {ParamStatus::Composite, 0};
        return detail::khashin_search_mpz<C>(n, st.has_mod7 ? 11 : 7, &m);
    }
    if constexpr (C) {
        ++m.counts.khashin_decided[step];
        ++m.counts.param_selections;
    } else {
        (void)step;
    }
    return {ParamStatus::Found, c};
}

// (1 + √c)^n ≡ 1 − √c (mod n) か（c は正の奇素数）
inline bool khashin_power_check_mpz(mpz_srcptr n, long c, MpzWorkspace& w) {
    const auto uc = static_cast<unsigned long>(c);
    mpz_set_ui(w.a, 1);
    mpz_set_ui(w.b, 1);
    const auto bits = static_cast<long>(mpz_sizeinbase(n, 2));
    for (long bit = bits - 2; bit >= 0; --bit) {
        // (a + b√c)^2 = (a^2 + c b^2) + ((a + b)^2 − a^2 − b^2) √c
        mpz_mul(w.a2, w.a, w.a);
        mpz_mul(w.b2, w.b, w.b);
        mpz_add(w.s, w.a, w.b);
        mpz_mul(w.s, w.s, w.s);
        mpz_sub(w.s, w.s, w.a2);
        mpz_sub(w.s, w.s, w.b2);
        mpz_mod(w.b, w.s, n);
        mpz_mul_ui(w.t1, w.b2, uc);
        mpz_add(w.t1, w.t1, w.a2);
        mpz_mod(w.a, w.t1, n);
        if (mpz_tstbit(n, static_cast<mp_bitcnt_t>(bit))) {
            // (a + b√c)(1 + √c) = (a + c b) + (a + b) √c
            mpz_mul_ui(w.t1, w.b, uc);
            mpz_add(w.t1, w.t1, w.a);
            mpz_add(w.b, w.b, w.a);
            if (mpz_cmp(w.b, n) >= 0) mpz_sub(w.b, w.b, n);
            mpz_mod(w.a, w.t1, n);
        }
    }
    if (mpz_cmp_ui(w.a, 1) != 0) return false;  // 1 − √c ≡ (1, n − 1)
    mpz_add_ui(w.t1, w.b, 1);
    return mpz_cmp(w.t1, n) == 0;
}

template <bool C = false>
bool khashin_mpz_std(mpz_srcptr n, MpzWorkspace& w, MpzPhaseMetrics* m = nullptr) {
    if constexpr (C) {
        if (m) ++m->calls;
    }
    if (mpz_fits_u64(n)) return is_prime_khashin_u64<C>(mpz_get_u64(n), m ? &m->counts : nullptr);
    if (mpz_even_p(n)) return false;
    Stopwatch sw;
    const KhashinSelection sel = select_khashin_c_mpz_std<C>(n, m);
    if constexpr (C) {
        if (m) m->ns_param_search += sw.elapsed_ns();
    }
    if (sel.status != ParamStatus::Found) return sel.status == ParamStatus::Prime;
    if constexpr (C) sw.restart();
    const bool ok = khashin_power_check_mpz(n, static_cast<long>(sel.c), w);
    if constexpr (C) {
        if (m) {
            m->ns_lucas_or_frob += sw.elapsed_ns();
            m->counts.record(Stage::FinalTest, !ok);
        }
    }
    return ok;
}

template <bool C = false>
bool khashin_mpz_crosslayer(mpz_srcptr n, const CrossLayerState& st, MpzWorkspace& w, MpzPhaseMetrics& m) {
    if constexpr (C) ++m.calls;
    if (mpz_fits_u64(n)) return is_prime_khashin_crosslayer<C>(mpz_get_u64(n), st, m.counts);
#ifndef NDEBUG
    {
        const std::uint64_t r840 = mpz_fdiv_ui(n, 840), q84 = r840 / 10;
        assert(st.r == r840 % 10 && st.q_mod4 == q84 % 4 && st.a_mod3 == q84 % 3 && (!st.has_mod7 || st.b_mod7 == q84 % 7));
    }
#endif
    if (!crosslayer_residues_admissible(st)) return false;
    Stopwatch sw;
    const KhashinSelection sel = select_khashin_c_mpz_crosslayer<C>(n, st, m);
    if constexpr (C) m.ns_param_search += sw.elapsed_ns();
    if (sel.status != ParamStatus::Found) return sel.status == ParamStatus::Prime;
    if constexpr (C) sw.restart();
    const bool ok = khashin_power_check_mpz(n, static_cast<long>(sel.c), w);
    if constexpr (C) {
        m.ns_lucas_or_frob += sw.elapsed_ns();
        m.counts.record(Stage::FinalTest, !ok);
    }
    return ok;
}

// 前に底 2 の MR を置く版（合成数の大半を MR の 1 回で落とす。パイプラインの比較用）
template <bool C = false>
bool mr2_then_khashin_mpz_crosslayer(mpz_srcptr n, const CrossLayerState& st, MpzWorkspace& w, MpzPhaseMetrics& m) {
    if (mpz_fits_u64(n)) return khashin_mpz_crosslayer<C>(n, st, w, m);
    if (!crosslayer_residues_admissible(st)) return false;
    Stopwatch sw;
    const bool b2 = mr2_mpz(n, w);
    if constexpr (C) {
        m.ns_mr2 += sw.elapsed_ns();
        m.counts.record(Stage::StrongBase2, !b2);
    }
    if (!b2) return false;
    return khashin_mpz_crosslayer<C>(n, st, w, m);
}

// ===========================================================================
// 原論文版（Khashin 2018/2020, Def. 2.1）
// ===========================================================================

template <bool C = false>
KhashinSelection select_khashin_c_mpz_orig_std(mpz_srcptr n, MpzPhaseMetrics* m = nullptr) {
    if constexpr (C) {
        if (m) ++m->counts.square_checks;
    }
    if (mpz_perfect_square_p(n)) return {ParamStatus::Composite, 0};
    // c = −1, 2 もヤコビ記号を計算する（標準実装の慣例どおり。合成数の c は手前がすべて +1 なら +1 なので飛ばす）
    for (long c : {-1L, 2L}) {
        const int j = mpz_si_kronecker(c, n);
        if constexpr (C) {
            if (m) ++m->counts.jacobi_calls;
        }
        if (j == -1) {
            if constexpr (C) {
                if (m) ++m->counts.param_selections;
            }
            return {ParamStatus::Found, c};
        }
    }
    return detail::khashin_search_mpz<C>(n, 3, m);
}

// crosslayer_residues_admissible(st) を満たすこと
template <bool C = false>
KhashinSelection select_khashin_c_mpz_orig_crosslayer(mpz_srcptr n, const CrossLayerState& st, MpzPhaseMetrics& m) {
    std::size_t step;
    long c;
    if (st.n_mod4() == 3) {
        step = 0, c = -1;
    } else if (st.n_mod8() == 5) {
        step = 1, c = 2;
    } else if (st.jacobi_3() == -1) {
        step = 2, c = 3;
    } else if (st.r == 3 || st.r == 7) {
        step = 3, c = 5;
    } else if (st.has_mod7 && st.jacobi_7() == -1) {
        step = 4, c = 7;
    } else {
        if constexpr (C) {
            ++m.counts.khashin_decided[5];
            ++m.counts.square_checks;
        }
        if (mpz_perfect_square_p(n)) return {ParamStatus::Composite, 0};
        return detail::khashin_search_mpz<C>(n, st.has_mod7 ? 11 : 7, &m);
    }
    if constexpr (C) {
        ++m.counts.khashin_decided[step];
        ++m.counts.param_selections;
    } else {
        (void)step;
    }
    return {ParamStatus::Found, c};
}

// (a0 + √c)^n ≡ a0 − √c (mod n) か（a0 ∈ {1, 2}、c ≥ −1 の 0, 1 でない整数）
inline bool khashin_power_check_mpz_z(mpz_srcptr n, long c, unsigned long a0, MpzWorkspace& w) {
    mpz_set_ui(w.a, a0);
    mpz_set_ui(w.b, 1);
    const auto bits = static_cast<long>(mpz_sizeinbase(n, 2));
    for (long bit = bits - 2; bit >= 0; --bit) {
        // (a + b√c)^2 = (a^2 + c b^2) + ((a + b)^2 − a^2 − b^2) √c
        mpz_mul(w.a2, w.a, w.a);
        mpz_mul(w.b2, w.b, w.b);
        mpz_add(w.s, w.a, w.b);
        mpz_mul(w.s, w.s, w.s);
        mpz_sub(w.s, w.s, w.a2);
        mpz_sub(w.s, w.s, w.b2);
        mpz_mod(w.b, w.s, n);
        mpz_mul_si(w.t1, w.b2, c);
        mpz_add(w.t1, w.t1, w.a2);
        mpz_mod(w.a, w.t1, n);  // mpz_mod は非負の剰余を返す
        if (mpz_tstbit(n, static_cast<mp_bitcnt_t>(bit))) {
            // (a + b√c)(a0 + √c) = (a0·a + c b) + (a + a0·b) √c
            mpz_mul_si(w.t1, w.b, c);
            mpz_addmul_ui(w.t1, w.a, a0);
            mpz_mul_ui(w.t2, w.b, a0);
            mpz_add(w.b, w.t2, w.a);
            mpz_mod(w.b, w.b, n);
            mpz_mod(w.a, w.t1, n);
        }
    }
    if (mpz_cmp_ui(w.a, a0) != 0) return false;  // a0 − √c ≡ (a0, n − 1)
    mpz_add_ui(w.t1, w.b, 1);
    return mpz_cmp(w.t1, n) == 0;
}

template <bool C = false>
bool khashin_mpz_orig_std(mpz_srcptr n, MpzWorkspace& w, MpzPhaseMetrics* m = nullptr) {
    if constexpr (C) {
        if (m) ++m->calls;
    }
    if (mpz_fits_u64(n)) return is_prime_khashin_orig_u64<C>(mpz_get_u64(n), m ? &m->counts : nullptr);
    if (mpz_even_p(n)) return false;
    Stopwatch sw;
    const KhashinSelection sel = select_khashin_c_mpz_orig_std<C>(n, m);
    if constexpr (C) {
        if (m) m->ns_param_search += sw.elapsed_ns();
    }
    if (sel.status != ParamStatus::Found) return sel.status == ParamStatus::Prime;
    if constexpr (C) sw.restart();
    const bool ok = khashin_power_check_mpz_z(n, static_cast<long>(sel.c), khashin_orig_z_real(sel.c), w);
    if constexpr (C) {
        if (m) {
            m->ns_lucas_or_frob += sw.elapsed_ns();
            m->counts.record(Stage::FinalTest, !ok);
        }
    }
    return ok;
}

template <bool C = false>
bool khashin_mpz_orig_crosslayer(mpz_srcptr n, const CrossLayerState& st, MpzWorkspace& w, MpzPhaseMetrics& m) {
    if constexpr (C) ++m.calls;
    if (mpz_fits_u64(n)) return is_prime_khashin_orig_crosslayer<C>(mpz_get_u64(n), st, m.counts);
#ifndef NDEBUG
    {
        const std::uint64_t r840 = mpz_fdiv_ui(n, 840), q84 = r840 / 10;
        assert(st.r == r840 % 10 && st.q_mod4 == q84 % 4 && st.a_mod3 == q84 % 3 && (!st.has_mod7 || st.b_mod7 == q84 % 7));
    }
#endif
    if (!crosslayer_residues_admissible(st)) return false;
    Stopwatch sw;
    const KhashinSelection sel = select_khashin_c_mpz_orig_crosslayer<C>(n, st, m);
    if constexpr (C) m.ns_param_search += sw.elapsed_ns();
    if (sel.status != ParamStatus::Found) return sel.status == ParamStatus::Prime;
    if constexpr (C) sw.restart();
    const bool ok = khashin_power_check_mpz_z(n, static_cast<long>(sel.c), khashin_orig_z_real(sel.c), w);
    if constexpr (C) {
        m.ns_lucas_or_frob += sw.elapsed_ns();
        m.counts.record(Stage::FinalTest, !ok);
    }
    return ok;
}

}  // namespace prime_research
