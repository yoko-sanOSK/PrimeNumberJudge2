// pipeline_mpz.hpp
//
// 多倍長パイプラインの部品：単発判定の L2 の選択、適応的な篩の上界、E / D の実測、探索のプロファイル
//
//   L2 の種類（L2Kind）
//     EbpswStd / EbpswCross / KhashinStd / KhashinCross / Mr2KhashinCross（底 2 の後に Khashin）/
//     GmpProbab（mpz_probab_prime_p(n, 25)。参照用）/ MrRandom（乱数の底の MR、20 回）/
//     KhashinOrigStd / KhashinOrigCross（Khashin の原論文版。c = −1, 2 で z = 2 + √c）
//
//   適応的な上界
//     openssl_bound_for_bits(bits) : OpenSSL 3.x の calc_trial_divisions（素数の個数 64 / 128 / 384 / 1024 / 2048。
//                                    2 を含む）から、最後の素数を上界とする（311 / 719 / 2657 / 8161 / 17863）
//     calibrate_E_D(bits)          : E = 底 2 の MR 1 回（"1 selfridge"）の時間、D = L1 の単精度チェック 1 回の時間を
//                                    その場で測り（9 回に分けて最小値）、限界条件 E/p = D から B* = E/D とする
//       根拠：素数 p を L1 に加えると、p に届いた候補 1 個につき D の費用がかかり、確率 1/p で E が省ける。
//             したがって E/p > D の間は p を加える方が得で、最適な上界は B* ≈ E/D
//     B_star_corr()                : 初期剰余の費用を入れた補正版 B* = E/(D + I/S)（修正案 5）。
//       I = 探索 1 回の初めに L1 の素数 1 個の初期剰余を求める時間（calibrate_E_D で E/D の上界の生成器の init を測る）、
//       S(B) = 探索 1 回あたりに L1 を通り抜ける候補の数 ≈ k·ln 2·∏_{p ≤ B}(1 − 1/p)（次の素数までの距離の期待値
//       k·ln 2 に、B 以下の素数で割り切れない割合を掛けたもの。Mertens の定理で ≈ k·ln 2·e^{−γ}/ln B）。
//       素数 p を加えたときの変化は ΔT = D·S + I − E·S/p なので、ΔT = 0 から p = E/(D + I/S(p))。
//       S が B によるので不動点として解く（corrected_cutoff）
//
//   search_next_prime_profiled : 生成器（L0+L1）と L2 の時間を分けて測る探索

#pragma once

#include <gmp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "bigint/bpsw_mpz.hpp"
#include "bigint/khashin_mpz.hpp"
#include "bigint/prefilters_mpz.hpp"
#include "common/timer.hpp"
#include "common/types.hpp"

namespace prime_research {

enum class L2Kind : std::uint8_t {
    EbpswStd, EbpswCross, KhashinStd, KhashinCross, Mr2KhashinCross, GmpProbab, MrRandom, KhashinOrigStd, KhashinOrigCross
};

inline const char* l2_name(L2Kind k) {
    switch (k) {
        case L2Kind::EbpswStd: return "ebpsw";
        case L2Kind::EbpswCross: return "ebpsw_crosslayer";
        case L2Kind::KhashinStd: return "khashin";
        case L2Kind::KhashinCross: return "khashin_crosslayer";
        case L2Kind::Mr2KhashinCross: return "mr2+khashin_crosslayer";
        case L2Kind::GmpProbab: return "gmp_probab_prime_p";
        case L2Kind::MrRandom: return "mr_random20";
        case L2Kind::KhashinOrigStd: return "khashin_orig";
        case L2Kind::KhashinOrigCross: return "khashin_orig_crosslayer";
    }
    return "?";
}

// L2 を 1 つ持ち、test(n, st) で判定する
class L2Tester {
public:
    explicit L2Tester(L2Kind k, std::uint64_t seed = 20261130) : kind_(k) {
        gmp_randinit_mt(rs_);
        gmp_randseed_ui(rs_, static_cast<unsigned long>(seed));
    }
    ~L2Tester() { gmp_randclear(rs_); }
    L2Tester(const L2Tester&) = delete;
    L2Tester& operator=(const L2Tester&) = delete;

    template <bool C = false>
    bool test(mpz_srcptr n, const CrossLayerState& st) {
        switch (kind_) {
            case L2Kind::EbpswStd: return ebpsw_mpz_std<C>(n, ws_, &metrics);
            case L2Kind::EbpswCross: return ebpsw_mpz_crosslayer<C>(n, st, ws_, metrics);
            case L2Kind::KhashinStd: return khashin_mpz_std<C>(n, ws_, &metrics);
            case L2Kind::KhashinCross: return khashin_mpz_crosslayer<C>(n, st, ws_, metrics);
            case L2Kind::Mr2KhashinCross: return mr2_then_khashin_mpz_crosslayer<C>(n, st, ws_, metrics);
            case L2Kind::KhashinOrigStd: return khashin_mpz_orig_std<C>(n, ws_, &metrics);
            case L2Kind::KhashinOrigCross: return khashin_mpz_orig_crosslayer<C>(n, st, ws_, metrics);
            case L2Kind::GmpProbab: return mpz_probab_prime_p(n, 25) != 0;
            case L2Kind::MrRandom:
                if (mpz_cmp_ui(n, 5) < 0) return mpz_cmp_ui(n, 2) == 0 || mpz_cmp_ui(n, 3) == 0;
                if (mpz_even_p(n)) return false;
                return mr_random_bases_mpz(n, 20, rs_, ws_);
        }
        return false;
    }
    L2Kind kind() const { return kind_; }
    MpzWorkspace& workspace() { return ws_; }
    MpzPhaseMetrics metrics;

private:
    L2Kind kind_;
    MpzWorkspace ws_;
    gmp_randstate_t rs_;
};

// ===========================================================================
// 適応的な上界
// ===========================================================================

inline std::uint64_t openssl_trial_division_count(std::uint64_t bits) {
    if (bits <= 512) return 64;
    if (bits <= 1024) return 128;
    if (bits <= 2048) return 384;
    if (bits <= 4096) return 1024;
    return 2048;  // NUMPRIMES
}
// 素数表（2, 3, 5, …）の先頭 T 個の最後の素数
inline std::uint64_t openssl_bound_for_bits(std::uint64_t bits) {
    const std::uint64_t T = openssl_trial_division_count(bits);
    return odd_primes_table()[static_cast<std::size_t>(T - 2)];  // 奇素数の T − 1 番目
}

// 2 を含む素数 p ≤ B について ∏(1 − 1/p)（B は素数表の上限で頭打ち。B < 2 なら 1）。
// 素数表と同じ並びの累積和 Σ log(1 − 1/p) を最初に使うときに 1 回だけ作る
inline double prime_sieve_survival(double B) {
    static const std::vector<double> cum = [] {
        std::vector<double> c;
        c.reserve(odd_primes_table().size());
        double acc = std::log(0.5);  // p = 2
        for (std::uint64_t p : odd_primes_table()) {
            acc += std::log1p(-1.0 / static_cast<double>(p));
            c.push_back(acc);
        }
        return c;
    }();
    if (B < 2) return 1.0;
    const std::vector<std::uint64_t>& t = odd_primes_table();
    const auto it = std::upper_bound(t.begin(), t.end(), static_cast<std::uint64_t>(B));
    if (it == t.begin()) return 0.5;  // 2 ≤ B < 3
    return std::exp(cum[static_cast<std::size_t>(it - t.begin()) - 1]);
}

// 探索 1 回あたりに L1（上界 B）を通り抜ける候補の数の期待値 S(B) ≈ k·ln 2·∏_{p ≤ B}(1 − 1/p)
inline double l1_survivors_per_search(std::uint64_t bits, double B) {
    return static_cast<double>(bits) * std::log(2.0) * prime_sieve_survival(B);
}

// 補正した最適な上界：B = E/(D + I/S(B)) の不動点。I = 0 なら E/D（どちらも [11, 素数表の最後の素数] に収める）。
// f(B) = E/(D + I/S(B)) は B について減少し、不動点での傾きの大きさは 1/ln B 未満なので、反復は縮小写像で収束する
inline double corrected_cutoff(double E, double D, double I, std::uint64_t bits) {
    if (!(E > 0) || !(D > 0)) return 0;
    const double lo = 11.0, hi = static_cast<double>(max_table_prime());
    double B = std::clamp(E / D, lo, hi);
    if (!(I > 0)) return B;
    for (int it = 0; it < 200; ++it) {
        const double nb = std::clamp(E / (D + I / l1_survivors_per_search(bits, B)), lo, hi);
        if (std::fabs(nb - B) <= 1e-12 * B) return nb;
        B = nb;
    }
    return B;
}

struct EDCalibration {
    std::uint64_t bits = 0;
    double E_ns = 0;  // 底 2 の MR 1 回
    double D_ns = 0;  // 単精度の剰余チェック 1 回（(mods[i] + offset) mod p_i）
    double I_ns = 0;  // 探索 1 回の初めの、L1 の素数 1 個あたりの初期剰余の計算（上界 E/D の生成器の init ÷ 素数の個数）
    [[nodiscard]] double B_star() const { return D_ns > 0 ? E_ns / D_ns : 0; }
    // 初期剰余の費用を入れた B* = E/(D + I/S)
    [[nodiscard]] double B_star_corr() const { return corrected_cutoff(E_ns, D_ns, I_ns, bits); }
};

// E と D をその場で測る。E = 乱数の k bit 奇数 samples 個での底 2 の MR の時間の中央値、D = L1 の内側のループの
// 1 チェックあたりの時間。共有環境では数十 ms 続く一時的な遅れがあるため、E の 1 回分（samples 個）と D の 1 回分を
// 交互に 9 回繰り返して時間的に散らし、それぞれ最小値をとる（遅れは時間を増やす方向にしか働かない）
inline EDCalibration calibrate_E_D(std::uint64_t bits, gmp_randstate_t rs, int samples = 30) {
    EDCalibration c;
    c.bits = bits;
    c.E_ns = 1e300;
    MpzWorkspace w;
    mpz_t n;
    mpz_init(n);
    // D の準備：11..2000 の素数と 2^14 個のオフセットで、早期終了なしに数える
    std::vector<std::uint64_t> ps, mods;
    for (std::uint64_t p : odd_primes_table()) {
        if (p > 2000) break;
        if (p >= 11) ps.push_back(p);
    }
    std::mt19937_64 g(bits);
    for (std::uint64_t p : ps) mods.push_back(g() % p);
    const std::uint64_t offsets = 1 << 14;
    double d_min = 1e300;
    for (int round = 0; round < 9; ++round) {
        std::vector<double> e;
        for (int i = 0; i < samples + 3; ++i) {
            mpz_urandomb(n, rs, static_cast<mp_bitcnt_t>(bits));
            mpz_setbit(n, static_cast<mp_bitcnt_t>(bits - 1));
            mpz_setbit(n, 0);
            Stopwatch sw;
            const bool r = mr2_mpz(n, w);
            do_not_optimize(r);
            if (i >= 3) e.push_back(sw.elapsed_ns());  // 最初の 3 回はウォームアップ
        }
        std::sort(e.begin(), e.end());
        c.E_ns = std::min(c.E_ns, e[e.size() / 2]);
        Stopwatch sw;
        std::uint64_t zeros = 0;
        for (std::uint64_t off = 1; off <= 2 * offsets; off += 2)
            for (std::size_t i = 0; i < ps.size(); ++i) zeros += (mods[i] + off) % ps[i] == 0;
        do_not_optimize(zeros);
        d_min = std::min(d_min, sw.elapsed_ns());
    }
    c.D_ns = d_min / static_cast<double>(offsets * ps.size());

    // I：上界を E/D にした L1 の生成器で、k bit の開始点 7 個の init の時間の中央値を 9 回測り、最小値を素数の個数で割る
    const double b0 = std::clamp(c.E_ns / c.D_ns, 11.0, static_cast<double>(max_table_prime()));
    const auto B_I = static_cast<std::uint64_t>(b0);
    std::size_t np = 0;
    for (std::uint64_t p : odd_primes_table()) {
        if (p > B_I) break;
        if (p >= 11) ++np;
    }
    if (np > 0) {
        HybridL0L1Generator gen(B_I, true);
        double i_min = 1e300;
        for (int round = 0; round < 9; ++round) {
            std::vector<double> t;
            for (int i = 0; i < 7 + 1; ++i) {
                mpz_urandomb(n, rs, static_cast<mp_bitcnt_t>(bits));
                mpz_setbit(n, static_cast<mp_bitcnt_t>(bits - 1));
                Stopwatch sw;
                gen.init(n);
                const double el = sw.elapsed_ns();
                if (i >= 1) t.push_back(el);  // 最初の 1 回はウォームアップ
            }
            std::sort(t.begin(), t.end());
            i_min = std::min(i_min, t[t.size() / 2]);
        }
        c.I_ns = i_min / static_cast<double>(np);
    }
    mpz_clear(n);
    return c;
}

// L1 の上界を [11, 素数表の最後の素数] に収める
inline std::uint64_t clamp_bound(double b) {
    return static_cast<std::uint64_t>(std::clamp(b, 11.0, static_cast<double>(max_table_prime())));
}

// ===========================================================================
// プロファイル付きの探索
// ===========================================================================

struct SearchProfile {
    std::uint64_t l2_calls = 0;
    double ns_init = 0;       // 生成器の初期化（初期剰余の計算）
    double ns_generator = 0;  // L0 + L1（候補を出すまで）
    double ns_l2 = 0;
    double ns_total = 0;
    GeneratorStats gen;
};

template <bool C, class Gen>
SearchProfile search_next_prime_profiled(Gen& gen, mpz_ptr out, mpz_srcptr start, L2Tester& l2) {
    SearchProfile p;
    Stopwatch total;
    Stopwatch sw;
    gen.init(start);
    p.ns_init = sw.elapsed_ns();
    CrossLayerState st{};
    for (;;) {
        sw.restart();
        gen.next(out, &st);
        p.ns_generator += sw.elapsed_ns();
        ++p.l2_calls;
        sw.restart();
        const bool ok = l2.test<C>(out, st);
        p.ns_l2 += sw.elapsed_ns();
        if (ok) break;
    }
    p.ns_total = total.elapsed_ns();
    p.gen = gen.stats;
    return p;
}

}  // namespace prime_research
