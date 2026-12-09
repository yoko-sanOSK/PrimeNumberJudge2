// test_audit_regression.cpp
//
// Phase 7（数理的正確性・計測公平性の監査）の回帰テスト。1 つでも失敗すれば終了コード 1。
//   1. Montgomery64：n ≥ 2^63（2^64 − 1, 2^63 + 1, 2^64 − 59 を含む）で to_mont / from_mont / mul / add / sub / neg /
//      pow が unsigned __int128 の剰余演算と一致し、結果が常に [0, n) に入る
//   2. is_perfect_square_u64：2^53 前後・2^64 直下の平方数とその ±1, ±2、ランダムな n ≥ 2^53 で整数の平方根と一致
//   3. Enhanced BPSW：方法 A*（D = 5 → P = Q = 5）と D = P^2 − 4Q、(−7/n) = (n/7) の O(1) 即決が
//      n ≡ 1, 3 (mod 4) の両方で正しいこと、n = 7 の境界、法 30 の状態での 7 の倍数、素数で 3 条件
//      （強リュカ・V_{n+1} ≡ 2Q・オイラーの規準）が必ず成り立つこと、層間連携版と標準版の一致
//   4. Khashin：奇数の平方数（n ≡ 1 (mod 8)）は層間連携版でも O(1) の即決に入らず、必ず平方数の判定で合成数になる
//   5. 候補生成器の FN = 0：小さい開始点（0〜3000、上界 B の前後）でも全ての生成器が「start 以上の最小の素数」を返す
//      （監査前は B 以下の素数 p 自身と 2, 3, 5, 7 を落としていた）
//   6. 10 進スクリーニング：長さ 2〜5 の全ての数字列（先頭の 0 を含む）で FN = 0、n ≥ 10 では gcd(n, 30) = 1 /
//      gcd(n, 210) = 1 と一致、状態が from_n と一致。DecimalEditScreen の全ての 1 桁書き換え（負の差分を含む）が
//      書き換えた文字列の判定と一致。長い乱数列とその書き換えで GMP の gcd と一致
//   7. 上界の掃引の当てはめ（common/fit.hpp）：雑音のないデータで係数を復元し、重みを定数倍しても（1/T² のような
//      10^-17 程度の重みでも）結果が変わらないこと、等重みの単回帰で傾きの標準誤差が教科書の式と一致すること、
//      デルタ法の標準誤差、点が足りない・列が共線のときに ok = false を返すこと
//   8. 素数表の上限 4×10^6（L1 の上界 B の上限）：表の個数・最後の素数・π(10^6)・π(2×10^6) が既知の値と一致し、
//      表が試し割りと一致すること。clamp_bound の上限が表の最後の素数であること。B を表の上限にした生成器が
//      表の上限の前後（篩の素数 p 自身を含む）と 256bit の乱数の開始点で「start 以上の最小の素数」を返すこと
//   9. 補正した最適な上界 B* = E/(D + I/S)（修正案 5）：∏_{p ≤ B}(1 − 1/p) が素朴な積と一致し、Mertens の定理
//      （∏ ≈ e^{−γ}/ln B）に従うこと。I = 0 なら E/D、I > 0 なら不動点の式を満たし、I について単調に減ること、
//      素数表の上限で頭打ちになること。較正の I が正の有限値で、B*_corr < E/D となること
//
//   ./test_audit_regression [--quick] [--seed=S]

#include <gmp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "bigint/bpsw_mpz.hpp"
#include "bigint/khashin_mpz.hpp"
#include "bigint/pipeline_mpz.hpp"
#include "bigint/prefilters_mpz.hpp"
#include "common/fit.hpp"
#include "common/timer.hpp"
#include "common/types.hpp"
#include "decimal/str_screening.hpp"
#include "u64/bpsw64.hpp"
#include "u64/khashin64.hpp"
#include "u64/miller_rabin64.hpp"
#include "u64/montgomery64.hpp"

using namespace prime_research;

namespace {

int g_failures = 0;

void report(const std::string& name, bool ok, const std::string& detail) {
    std::printf("[%s] %s\n       %s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.c_str());
    std::fflush(stdout);
    if (!ok) ++g_failures;
}

std::string fmt(const char* f, auto... a) {
    char buf[1024];
    std::snprintf(buf, sizeof buf, f, a...);
    return buf;
}

std::uint64_t isqrt_exact(std::uint64_t n) {
    std::uint64_t lo = 0, hi = std::uint64_t{1} << 32;  // lo^2 ≤ n < hi^2
    while (lo + 1 < hi) {
        const std::uint64_t mid = lo + (hi - lo) / 2;
        if (static_cast<uint128_t>(mid) * mid <= n) lo = mid;
        else hi = mid;
    }
    return lo;
}

bool same_state(const CrossLayerState& a, const CrossLayerState& b) {
    return a.q_mod4 == b.q_mod4 && a.r == b.r && a.a_mod3 == b.a_mod3 && a.b_mod7 == b.b_mod7 && a.has_mod7 == b.has_mod7;
}

bool is_prime_small(std::uint64_t n) {
    if (n < 2) return false;
    for (std::uint64_t d = 2; d * d <= n; ++d)
        if (n % d == 0) return false;
    return true;
}

std::uint64_t gcd_u64(std::uint64_t a, std::uint64_t b) {
    while (b) {
        const std::uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

// --- 5 で使う：生成器 + 正確な L2 で start 以上の最小の素数を探す ---
template <class Gen>
bool next_prime_ok(Gen& gen, mpz_ptr out, mpz_srcptr start, mpz_srcptr expect) {
    search_next_prime(gen, out, start,
                      [](mpz_srcptr x, const CrossLayerState&) { return mpz_cmp_ui(x, 2) >= 0 && mpz_probab_prime_p(x, 30) != 0; });
    return mpz_cmp(out, expect) == 0;
}

}  // namespace

int main(int argc, char** argv) {
    BenchmarkConfig cfg;
    try {
        cfg = BenchmarkConfig::from_args(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 2;
    }
    const bool quick = cfg.quick;
    std::mt19937_64 g(cfg.seed);
    Stopwatch total;
    std::printf("test_audit_regression (quick=%d)\n", quick ? 1 : 0);

    // =====================================================================
    // 1. Montgomery64（n ≥ 2^63）
    // =====================================================================
    {
        const int nmods = quick ? 300 : 3000, nops = quick ? 2000 : 5000;
        std::uint64_t bad = 0, ops = 0;
        for (int t = 0; t < nmods; ++t) {
            std::uint64_t n = g() | (std::uint64_t{1} << 63) | 1;
            if (t == 0) n = ~std::uint64_t{0};
            if (t == 1) n = (std::uint64_t{1} << 63) + 1;
            if (t == 2) n = 18446744073709551557ull;  // 2^64 − 59
            const Montgomery64 M(n);
            for (int i = 0; i < nops; ++i) {
                std::uint64_t a = g() % n, b = g() % n;
                if (i == 0) a = n - 1, b = n - 1;
                if (i == 1) a = n - 1, b = 1;
                if (i == 2) a = 0, b = n - 1;
                const std::uint64_t am = M.to_mont(a), bm = M.to_mont(b);
                const std::uint64_t mm = M.mul(am, bm), ad = M.add(am, bm), sb = M.sub(am, bm), ng = M.neg(am);
                bad += am >= n || bm >= n || mm >= n || ad >= n || sb >= n || ng >= n;
                bad += M.from_mont(am) != a;
                bad += M.from_mont(mm) != mulmod_u128(a, b, n);
                bad += M.from_mont(ad) != static_cast<std::uint64_t>((static_cast<uint128_t>(a) + b) % n);
                bad += M.from_mont(sb) != static_cast<std::uint64_t>((static_cast<uint128_t>(a) + n - b) % n);
                bad += M.from_mont(ng) != (a == 0 ? 0 : n - a);
                if (a <= ~std::uint64_t{0} - n) bad += M.to_mont(a + n) != am;  // 法以上の入力も正規化される
                if (i < 20) {
                    const std::uint64_t e = g();
                    bad += M.from_mont(M.pow(am, e)) != powmod_u128(a, e, n);
                }
                ++ops;
            }
        }
        report("1. Montgomery64 with n >= 2^63 (incl. 2^64-1, 2^63+1, 2^64-59)", bad == 0,
               fmt("%llu operand pairs x 7 operations vs unsigned __int128, mismatches=%llu", (unsigned long long)ops,
                   (unsigned long long)bad));
    }

    // =====================================================================
    // 2. 完全平方数の判定（double の 53bit を超える範囲）
    // =====================================================================
    {
        std::uint64_t bad = 0, checked = 0;
        auto chk = [&](std::uint64_t n) {
            ++checked;
            const std::uint64_t r = isqrt_exact(n);
            bad += is_perfect_square_u64(n) != (static_cast<uint128_t>(r) * r == n);
        };
        const std::uint64_t span = quick ? 200000 : 2000000;
        const std::uint64_t centers[] = {std::uint64_t{1} << 26, 94906266ull /* ≈ 2^26.5 */, std::uint64_t{1} << 27};
        for (std::uint64_t c : centers)
            for (std::uint64_t s = c - span; s <= c + span; ++s)
                for (int d = -2; d <= 2; ++d) chk(s * s + static_cast<std::uint64_t>(d));
        for (std::uint64_t s = (std::uint64_t{1} << 32) - 1; s > (std::uint64_t{1} << 32) - span; --s)
            for (int d = -2; d <= 0; ++d) chk(s * s + static_cast<std::uint64_t>(d));
        chk(~std::uint64_t{0}), chk(0), chk(1), chk(std::uint64_t{1} << 53), chk((std::uint64_t{1} << 53) + 1);
        for (std::uint64_t i = 0; i < span * 4; ++i) {
            chk(g() | (std::uint64_t{1} << 53));
            const std::uint64_t s = (g() >> 32) | (std::uint64_t{1} << 27);
            chk(s * s);
        }
        report("2. is_perfect_square_u64 around 2^53 and below 2^64", bad == 0,
               fmt("%llu inputs vs exact integer square root, mismatches=%llu", (unsigned long long)checked,
                   (unsigned long long)bad));
    }

    // =====================================================================
    // 3. Enhanced BPSW
    // =====================================================================
    {
        std::uint64_t bad_astar = 0;
        if (!(method_a_star_params(5) == LucasParams{5, 5, 5})) ++bad_astar;
        for (std::int64_t D = 5, i = 0; i < 60; ++i, D = next_selfridge_D(D)) {
            const LucasParams lp = method_a_star_params(D);
            if (lp.P * lp.P - 4 * lp.Q != D) ++bad_astar;
            if (D != 5 && (lp.P != 1 || (1 - D) % 4 != 0)) ++bad_astar;
        }
        report("3a. Method A*: D = 5 -> (P, Q) = (5, 5); D = P^2 - 4Q for the first 60 Selfridge D", bad_astar == 0,
               fmt("mismatches=%llu", (unsigned long long)bad_astar));

        // (−7/n) = (n/7)：n ≡ 1 / 3 (mod 4) を分けて数える
        std::uint64_t bad7 = 0, c1 = 0, c3 = 0;
        auto chk7 = [&](std::uint64_t n) {
            if (n % 2 == 0 || n % 7 == 0) return;
            const CrossLayerState st = CrossLayerState::from_n(n, true);
            const unsigned n7 = (3 * st.b_mod7 + st.r) % 7;
            const int o1 = (n7 == 3 || n7 == 5 || n7 == 6) ? -1 : 1;
            bad7 += o1 != jacobi_u64(-7, n);
            (n % 4 == 1 ? c1 : c3)++;
        };
        for (std::uint64_t n = 1; n < (quick ? 200000u : 2000000u); n += 2) chk7(n);
        for (int i = 0; i < (quick ? 200000 : 2000000); ++i) chk7(g() | 1);
        report("3b. cross-layer D = -7: (-7/n) = (n/7) for n = 1 and n = 3 (mod 4)", bad7 == 0 && c1 > 0 && c3 > 0,
               fmt("n = 1 mod 4: %llu, n = 3 mod 4: %llu, mismatches=%llu", (unsigned long long)c1,
                   (unsigned long long)c3, (unsigned long long)bad7));

        // n = 7 と、法 30 の状態（n mod 7 が分からない）での 7 の倍数
        Metrics m;
        MpzWorkspace w;
        MpzPhaseMetrics pm;
        mpz_t x;
        mpz_init_set_ui(x, 7);
        const bool seven = is_prime_ebpsw_std(7) && is_prime_ebpsw_crosslayer(7, CrossLayerState::from_n(7, false), m) &&
                           is_prime_ebpsw_crosslayer(7, CrossLayerState::from_n(7, true), m) &&
                           ebpsw_mpz_crosslayer(x, crosslayer_state_mpz(x, false), w, pm) &&
                           ebpsw_mpz_crosslayer(x, crosslayer_state_mpz(x, true), w, pm) && ebpsw_mpz_std(x, w);
        std::uint64_t bad_mul7 = 0, mul7 = 0;
        for (std::uint64_t k = 19; k < (quick ? 100000u : 1000000u); k += 2) {
            const std::uint64_t n = 7 * k;
            if (n % 3 == 0 || n % 5 == 0) continue;
            ++mul7;
            bad_mul7 += is_prime_ebpsw_crosslayer(n, CrossLayerState::from_n(n, false), m);
            const LucasSelection s = select_lucas_params_crosslayer(n, CrossLayerState::from_n(n, false), m);
            bad_mul7 += s.status == ParamStatus::Found && s.params.D == -7;  // (−7/n) = 0 なので D = −7 にはならない
        }
        // 7 の倍数を多倍長でも（2^64 以上）
        mpz_set_ui(x, 7);
        mpz_mul_2exp(x, x, 70);
        mpz_add_ui(x, x, 7 * 11);  // 7·(2^70 + 11)
        bad_mul7 += ebpsw_mpz_crosslayer(x, crosslayer_state_mpz(x, false), w, pm);
        mpz_clear(x);
        report("3c. n = 7 is prime in every variant; multiples of 7 are composite with the mod-30 state", seven && bad_mul7 == 0,
               fmt("n = 7: %s; %llu multiples of 7 checked, wrong=%llu", seven ? "prime" : "NOT PRIME",
                   (unsigned long long)mul7, (unsigned long long)bad_mul7));

        // 素数では 3 条件が必ず成り立つ（符号・法の誤りがあれば約半数で落ちる）。層間連携版 == 標準版
        std::uint64_t primes = 0, bad_lucas = 0, bad_eq = 0, tested = 0;
        std::uint64_t n = ~std::uint64_t{0};
        while (primes < (quick ? 3000u : 30000u)) {
            n -= 2;
            ++tested;
            const bool ref = is_prime_mr_det64(n);
            for (bool m7 : {false, true}) {
                const CrossLayerState st = CrossLayerState::from_n(n, m7);
                bad_eq += is_prime_ebpsw_crosslayer(n, st, m) != ref;
            }
            bad_eq += is_prime_ebpsw_std(n) != ref;
            if (!ref) continue;
            ++primes;
            const LucasSelection sel = select_lucas_params_std(n);
            if (sel.status != ParamStatus::Found) {
                ++bad_lucas;
                continue;
            }
            const LucasCheck c = lucas_check_ebpsw(Montgomery64(n), sel.params, jacobi_u64(sel.params.Q, n));
            bad_lucas += !c.strong + !c.v_ok + !c.euler_ok;
        }
        report("3d. primes below 2^64 satisfy strong Lucas, V_{n+1} = 2Q and Euler; cross-layer == standard == MR det7",
               bad_lucas == 0 && bad_eq == 0,
               fmt("%llu odd n below 2^64 (%llu primes): failed conditions=%llu, disagreements=%llu", (unsigned long long)tested,
                   (unsigned long long)primes, (unsigned long long)bad_lucas, (unsigned long long)bad_eq));
    }

    // =====================================================================
    // 4. Khashin と平方数
    // =====================================================================
    {
        Metrics m;
        std::uint64_t cases = 0, bad = 0, o1 = 0;
        auto chk = [&](std::uint64_t s) {
            const std::uint64_t n = s * s;
            if (n < 128 || (n & 1) == 0) return;
            if ((n & 7) != 1) ++bad;  // 奇数の平方数は 1 (mod 8)
            for (bool m7 : {false, true}) {
                const CrossLayerState st = CrossLayerState::from_n(n, m7);
                if (!crosslayer_residues_admissible(st)) continue;
                ++cases;
                const KhashinSelection sel = select_khashin_c_crosslayer(n, st, m);
                o1 += sel.status == ParamStatus::Found;
                bad += sel.status != ParamStatus::Composite;
                bad += is_prime_khashin_crosslayer(n, st, m);
            }
            bad += is_prime_khashin_u64(n);
        };
        for (std::uint64_t s = 11; s < (quick ? 300000u : 3000000u); s += 2) chk(s);
        for (std::uint64_t s = (std::uint64_t{1} << 32) - 1; s > (std::uint64_t{1} << 32) - (quick ? 200000u : 2000000u); s -= 2)
            chk(s);
        // 多倍長でも（2^64 以上の奇数の平方数）
        MpzWorkspace w;
        MpzPhaseMetrics pm;
        mpz_t x;
        mpz_init(x);
        std::uint64_t mp_bad = 0;
        for (int i = 0; i < (quick ? 2000 : 20000); ++i) {
            mpz_set_ui(x, g() | 1);
            mpz_mul_2exp(x, x, 20);
            mpz_add_ui(x, x, 1 + 2 * (g() % 1000));
            mpz_mul(x, x, x);
            for (bool m7 : {false, true}) {
                const CrossLayerState st = crosslayer_state_mpz(x, m7);
                if (!crosslayer_residues_admissible(st)) continue;
                mp_bad += select_khashin_c_mpz_crosslayer(x, st, pm).status != ParamStatus::Composite;
                mp_bad += khashin_mpz_crosslayer(x, st, w, pm);
            }
        }
        mpz_clear(x);
        report("4. Khashin: odd perfect squares (n = 1 mod 8) never take an O(1) branch and are rejected by the square check",
               bad == 0 && o1 == 0 && mp_bad == 0,
               fmt("u64: %llu cases, O(1)-decided=%llu, wrong=%llu; multi-precision wrong=%llu", (unsigned long long)cases,
                   (unsigned long long)o1, (unsigned long long)bad, (unsigned long long)mp_bad));
    }

    // =====================================================================
    // 5. 候補生成器の FN = 0（小さい開始点）
    // =====================================================================
    {
        mpz_t start, out, expect;
        mpz_inits(start, out, expect, nullptr);
        std::uint64_t searches = 0, bad = 0;
        std::string first;
        auto run_all = [&](unsigned long s0) {
            mpz_set_ui(start, s0);
            if (s0 <= 2) mpz_set_ui(expect, 2);
            else {
                mpz_sub_ui(expect, start, 1);
                mpz_nextprime(expect, expect);
            }
            auto one = [&](auto& gen, const char* name) {
                ++searches;
                if (!next_prime_ok(gen, out, start, expect)) {
                    ++bad;
                    if (first.empty()) first = fmt(" first: %s start=%lu", name, s0);
                }
            };
            ProposalMod30Only p30;
            ProposalMod210Only p210;
            HybridL0L1Generator h11(11, true), h53(53, true), h1000(1000, true), h1000_30(1000, false);
            IncrementalSieveOpenSSL o3(3), o53(53), o311(311);
            PerCandidateFilterGenerator<filter_gmp_primorial53> f53;
            PerCandidateFilterGenerator<filter_gmp_word_folding_34lsub1> f34;
            PerCandidateFilterGenerator<filter_mod210_single_word_folding> f105;
            one(p30, "mod30_only"), one(p210, "mod210_only"), one(h11, "hybrid(B=11)"), one(h53, "hybrid(B=53)");
            one(h1000, "hybrid(B=1000)"), one(h1000_30, "hybrid30(B=1000)"), one(o3, "openssl(B=3)"), one(o53, "openssl(B=53)");
            one(o311, "openssl(B=311)"), one(f53, "pp53"), one(f34, "fold34"), one(f105, "fold105");
        };
        const unsigned long lim = quick ? 1100 : 3000;
        for (unsigned long s0 = 0; s0 <= lim; ++s0) run_all(s0);
        mpz_clears(start, out, expect, nullptr);
        report("5. candidate generators return the smallest prime >= start even for small starts (FN = 0)", bad == 0,
               fmt("%llu searches (start 0..%lu, 12 generators), wrong=%llu%s", (unsigned long long)searches, lim,
                   (unsigned long long)bad, first.c_str()));
    }

    // =====================================================================
    // 6. 10 進スクリーニング
    // =====================================================================
    {
        // 6a. 長さ 2〜5 の全ての数字列（先頭の 0 を含む）
        std::uint64_t bad = 0, strings = 0, fn = 0;
        std::string s;
        for (unsigned len = 2; len <= 5; ++len) {
            std::uint64_t count = 1;
            for (unsigned i = 0; i < len; ++i) count *= 10;
            s.assign(len, '0');
            for (std::uint64_t v = 0; v < count; ++v) {
                std::uint64_t t = v;
                for (unsigned i = 0; i < len; ++i) {
                    s[len - 1 - i] = static_cast<char>('0' + t % 10);
                    t /= 10;
                }
                ++strings;
                CrossLayerState a{}, b{};
                const bool s30 = screen_decimal_mod30(s, &a), s210 = screen_decimal_mod210(s, &b);
                if (is_prime_small(v) && (!s30 || !s210)) ++fn;
                if (v >= 10) {
                    bad += s30 != (gcd_u64(v, 30) == 1) || s210 != (gcd_u64(v, 210) == 1);
                    if (s30) bad += !same_state(a, CrossLayerState::from_n(v, false));
                    if (s210) bad += !same_state(b, CrossLayerState::from_n(v, true));
                }
            }
        }
        report("6a. decimal screening on every digit string of length 2..5 (with leading zeros)", bad == 0 && fn == 0,
               fmt("%llu strings: false negatives=%llu (e.g. \"07\", \"003\" before the fix), mismatches for n >= 10=%llu",
                   (unsigned long long)strings, (unsigned long long)fn, (unsigned long long)bad));

        // 6b. DecimalEditScreen：長さ 2〜4 の全ての元の数 × 全ての 1 桁書き換え（負の差分を含む）
        std::uint64_t edits = 0, ebad = 0;
        for (unsigned len = 2; len <= 4; ++len) {
            std::uint64_t count = 1;
            for (unsigned i = 0; i < len; ++i) count *= 10;
            std::string base(len, '0');
            for (std::uint64_t v = 0; v < count; ++v) {
                std::uint64_t t = v;
                for (unsigned i = 0; i < len; ++i) {
                    base[len - 1 - i] = static_cast<char>('0' + t % 10);
                    t /= 10;
                }
                DecimalEditScreen es;
                es.reset(base);
                std::string e = base;
                for (std::size_t pos = 0; pos < len; ++pos)
                    for (unsigned d = 0; d <= 9; ++d) {
                        e[pos] = static_cast<char>('0' + d);
                        CrossLayerState a{}, b{}, c{}, f{};
                        const bool i30 = es.screen_edit<false>(pos, d, &a), i210 = es.screen_edit<true>(pos, d, &b);
                        const bool s30 = screen_decimal_mod30(e, &c), s210 = screen_decimal_mod210(e, &f);
                        ebad += i30 != s30 || i210 != s210;
                        if (i30 && s30) ebad += !same_state(a, c);
                        if (i210 && s210) ebad += !same_state(b, f);
                        e[pos] = base[pos];
                        ++edits;
                    }
            }
        }
        // 6c. 長い乱数列（20〜1300 桁）とその書き換え：GMP の gcd と比べる（mod 7 の重みの周期と負の差分を網羅）
        mpz_t n;
        mpz_init(n);
        std::uint64_t lbad = 0, lcases = 0;
        for (int it = 0; it < (quick ? 300 : 3000); ++it) {
            const std::size_t len = 20 + g() % 1281;
            std::string str(len, '0');
            str[0] = static_cast<char>('1' + g() % 9);
            for (std::size_t i = 1; i < len; ++i) str[i] = static_cast<char>('0' + g() % 10);
            DecimalEditScreen es;
            es.reset(str);
            for (int k = 0; k < 30; ++k) {
                const std::size_t pos = k < 12 ? len - 1 - static_cast<std::size_t>(k) : g() % len;  // 下位 12 桁は必ず含める
                const unsigned d = static_cast<unsigned>(g() % 10);
                std::string e = str;
                e[pos] = static_cast<char>('0' + d);
                mpz_set_str(n, e.c_str(), 10);
                const bool g30 = mpz_gcd_ui(nullptr, n, 30) == 1, g210 = mpz_gcd_ui(nullptr, n, 210) == 1;
                CrossLayerState a{}, b{};
                const bool s30 = screen_decimal_mod30(e, &a), s210 = screen_decimal_mod210(e, &b);
                lbad += s30 != g30 || s210 != g210;
                lbad += es.screen_edit<false>(pos, d) != g30 || es.screen_edit<true>(pos, d) != g210;
                if (s210) lbad += !same_state(b, crosslayer_state_mpz(n, true));
                if (s30) lbad += !same_state(a, crosslayer_state_mpz(n, false));
                ++lcases;
            }
        }
        mpz_clear(n);
        report("6b. DecimalEditScreen == screening of the edited string (every edit of every 2..4-digit base)", ebad == 0,
               fmt("%llu edits, mismatches=%llu", (unsigned long long)edits, (unsigned long long)ebad));
        report("6c. long strings (20..1300 digits) and their edits vs GMP gcd(n, 30) / gcd(n, 210)", lbad == 0,
               fmt("%llu cases, mismatches=%llu", (unsigned long long)lcases, (unsigned long long)lbad));
    }

    // =====================================================================
    // 7. 上界の掃引の当てはめ（重み付き最小二乗と B*_fit の標準誤差）
    // =====================================================================
    {
        auto rel = [](double a, double b) { return std::fabs(a - b) / std::max(std::fabs(b), 1e-300); };
        // 7a. 雑音のない T = c + E·L2 + D·L1 の形（3-B の 2048bit の大きさ）で係数を復元する
        std::vector<std::vector<double>> X;
        std::vector<double> y, w;
        const double c0 = 4.0e6, E0 = 1.7e6, D0 = 2.99;
        for (int i = 0; i < 15; ++i) {
            const double l2 = 330.0 / (1.0 + 0.4 * i), l1 = 500.0 * std::pow(2.2, i);
            X.push_back({1.0, l2, l1});
            y.push_back(c0 + E0 * l2 + D0 * l1);
            w.push_back(1.0 / (y.back() * y.back()));  // 10^-17 程度の重み
        }
        const LsqFit f = weighted_least_squares(X, y, w);
        const bool ok_a = f.ok && rel(f.beta[0], c0) < 1e-7 && rel(f.beta[1], E0) < 1e-9 && rel(f.beta[2], D0) < 1e-9 &&
                          std::fabs(f.r2 - 1.0) < 1e-12;
        report("7a. weighted least squares recovers c, E, D from noise-free data (weights ~1e-17)", ok_a,
               fmt("E=%.6g D=%.9g R^2=%.15f", f.ok ? f.beta[1] : 0.0, f.ok ? f.beta[2] : 0.0, f.r2));

        // 7b. 重みの定数倍で係数・標準誤差・R² が変わらない（雑音あり）
        std::mt19937_64 gn(cfg.seed + 7);
        std::normal_distribution<double> nd(0.0, 0.03);
        std::vector<double> yn = y, w1, w2;
        for (double& v : yn) v *= 1.0 + nd(gn);
        for (double v : yn) w1.push_back(1.0 / (v * v)), w2.push_back(1e17 / (v * v));
        const LsqFit f1 = weighted_least_squares(X, yn, w1), f2 = weighted_least_squares(X, yn, w2);
        bool ok_b = f1.ok && f2.ok && rel(f1.r2, f2.r2) < 1e-9;
        for (std::size_t j = 0; ok_b && j < 3; ++j) ok_b = rel(f1.beta[j], f2.beta[j]) < 1e-9 && rel(f1.se(j), f2.se(j)) < 1e-9;
        report("7b. scaling all weights by 1e17 changes neither coefficients, standard errors nor R^2", ok_b,
               fmt("D=%.6f±%.6f vs %.6f±%.6f", f1.ok ? f1.beta[2] : 0.0, f1.se(2), f2.ok ? f2.beta[2] : 0.0, f2.se(2)));

        // 7c. 等重みの単回帰：傾きの標準誤差 = s / √Sxx（s² = Σr² / (m − 2)）
        std::vector<std::vector<double>> Xs;
        std::vector<double> ys, ws;
        const double xs[] = {1, 2, 3, 4, 5, 6, 7, 8}, yv[] = {2.1, 3.9, 6.2, 7.8, 10.1, 12.2, 13.8, 16.1};
        double xbar = 0, ybar = 0;
        for (int i = 0; i < 8; ++i) Xs.push_back({1.0, xs[i]}), ys.push_back(yv[i]), ws.push_back(1.0), xbar += xs[i], ybar += yv[i];
        xbar /= 8, ybar /= 8;
        double sxx = 0, sxy = 0;
        for (int i = 0; i < 8; ++i) sxx += (xs[i] - xbar) * (xs[i] - xbar), sxy += (xs[i] - xbar) * (yv[i] - ybar);
        const double slope = sxy / sxx, icpt = ybar - slope * xbar;
        double ssr = 0;
        for (int i = 0; i < 8; ++i) ssr += (yv[i] - icpt - slope * xs[i]) * (yv[i] - icpt - slope * xs[i]);
        const double se_slope = std::sqrt(ssr / 6.0 / sxx);
        const LsqFit fs = weighted_least_squares(Xs, ys, ws);
        const bool ok_c = fs.ok && rel(fs.beta[1], slope) < 1e-12 && rel(fs.beta[0], icpt) < 1e-12 && rel(fs.se(1), se_slope) < 1e-10;
        report("7c. equal-weight simple regression: slope and its standard error match the textbook formulas", ok_c,
               fmt("slope=%.12f (%.12f)  se=%.12f (%.12f)", fs.ok ? fs.beta[1] : 0.0, slope, fs.se(1), se_slope));

        // 7d. デルタ法：a = 10, b = 2, Var a = 1, Var b = 0.04, 無相関 → Var(a/b) = 1/4 + 100·0.04/16 = 0.5
        const RatioEstimate q = ratio_with_se(10.0, 2.0, 1.0, 0.04, 0.0), q2 = ratio_with_se(10.0, 2.0, 1.0, 0.04, 0.1);
        const bool ok_d = std::fabs(q.value - 5.0) < 1e-15 && rel(q.se, std::sqrt(0.5)) < 1e-14 && rel(q2.se, std::sqrt(0.25)) < 1e-14;
        report("7d. delta-method standard error of a ratio (with and without covariance)", ok_d,
               fmt("se=%.15f (%.15f), with cov=%.15f (0.5)", q.se, std::sqrt(0.5), q2.se));

        // 7e. 点が足りない・共線の列・0 以下の重みは ok = false
        const std::vector<std::vector<double>> Xc = {{1, 2, 4}, {1, 3, 6}, {1, 5, 10}, {1, 7, 14}};
        const std::vector<double> yc = {1, 2, 3, 4};
        const bool ok_e = !weighted_least_squares({{1, 2, 3}, {1, 3, 5}, {1, 4, 9}}, {1, 2, 3}, {1, 1, 1}).ok &&
                          !weighted_least_squares(Xc, yc, {1, 1, 1, 1}).ok &&
                          !weighted_least_squares(Xs, ys, std::vector<double>(8, 0.0)).ok;
        report("7e. too few points, collinear columns and non-positive weights are rejected (ok = false)", ok_e, "");
    }

    // =====================================================================
    // 8. 素数表の上限 4×10^6
    // =====================================================================
    {
        // 8a. 表そのもの（π(4×10^6) = 283,146、π(10^6) = 78,498、π(2×10^6) = 148,933。表は 2 を含まない）
        const std::vector<std::uint64_t>& t = odd_primes_table();
        const auto count_le = [&](std::uint64_t x) {
            return static_cast<std::size_t>(std::upper_bound(t.begin(), t.end(), x) - t.begin());
        };
        const auto is_prime_td = [](std::uint64_t n) {
            if (n < 2) return false;
            for (std::uint64_t d = 2; d * d <= n; ++d)
                if (n % d == 0) return false;
            return true;
        };
        std::size_t bad_td = 0, checked = 0;
        // 表の先頭・2×10^6 の前後・表の上限の前後は全数、それ以外は乱数で試し割りと照合する
        auto chk = [&](std::uint64_t n) {
            ++checked;
            const bool in_t = n % 2 == 1 && std::binary_search(t.begin(), t.end(), n);
            bad_td += in_t != (n % 2 == 1 && is_prime_td(n));
        };
        for (std::uint64_t n = 0; n <= 20000; ++n) chk(n);
        for (std::uint64_t n = 1990000; n <= 2010000; ++n) chk(n);
        for (std::uint64_t n = 3980000; n <= kOddPrimesLimit; ++n) chk(n);
        for (int i = 0; i < (quick ? 20000 : 200000); ++i) chk(g() % (kOddPrimesLimit + 1));
        const bool ok_a = t.size() == 283145 && t.front() == 3 && t.back() == 3999971 && max_table_prime() == 3999971 &&
                          count_le(1000000) == 78497 && count_le(2000000) == 148932 &&
                          std::adjacent_find(t.begin(), t.end(), std::greater_equal<>()) == t.end() && bad_td == 0;
        report("8a. odd prime table up to 4e6: 283,145 primes, last 3,999,971, pi(1e6) and pi(2e6) match, agrees with trial division",
               ok_a,
               fmt("size=%zu last=%llu pi(1e6)-1=%zu pi(2e6)-1=%zu, %zu numbers vs trial division, wrong=%zu", t.size(),
                   (unsigned long long)t.back(), count_le(1000000), count_le(2000000), checked, bad_td));

        // 8b. clamp_bound の範囲は [11, 表の最後の素数]
        const bool ok_b = clamp_bound(0.0) == 11 && clamp_bound(1.5e6) == 1500000 && clamp_bound(3999971.0) == 3999971 &&
                          clamp_bound(1e12) == 3999971;
        report("8b. clamp_bound clamps to [11, 3,999,971] (was [11, 999,983])", ok_b,
               fmt("clamp(0)=%llu clamp(1.5e6)=%llu clamp(1e12)=%llu", (unsigned long long)clamp_bound(0.0),
                   (unsigned long long)clamp_bound(1.5e6), (unsigned long long)clamp_bound(1e12)));

        // 8c. B を表の上限（と 2×10^6）にした生成器
        const std::uint64_t Bmax = max_table_prime();
        HybridL0L1Generator hmax(Bmax, true), h2m(1999993, true);
        IncrementalSieveOpenSSL omax(Bmax);
        mpz_t start, out, expect;
        mpz_inits(start, out, expect, nullptr);
        std::uint64_t searches = 0, bad = 0;
        std::string first;
        auto one = [&](auto& gen, const char* name, const char* where) {
            ++searches;
            if (!next_prime_ok(gen, out, start, expect)) {
                ++bad;
                if (first.empty()) first = fmt(" first: %s at %s", name, where);
            }
        };
        auto run3 = [&](const char* where) {
            if (mpz_cmp_ui(start, 2) <= 0) mpz_set_ui(expect, 2);
            else {
                mpz_sub_ui(expect, start, 1);
                mpz_nextprime(expect, expect);
            }
            one(hmax, "hybrid(B=3999971)", where), one(h2m, "hybrid(B=1999993)", where), one(omax, "openssl(B=3999971)", where);
        };
        const bool ok_bounds = hmax.bound() == Bmax && h2m.bound() == 1999993;
        // 小さい開始点（篩の素数 p 自身を落とさないか）、2×10^6 と表の上限の前後
        for (unsigned long s0 = 0; s0 <= 200; ++s0) mpz_set_ui(start, s0), run3("small start");
        for (unsigned long s0 = 1999900; s0 <= 2000100; s0 += 3) mpz_set_ui(start, s0), run3("near 2e6");
        for (unsigned long s0 = 3999900; s0 <= 4000100; ++s0) mpz_set_ui(start, s0), run3("near 4e6");
        // 256bit の乱数の開始点
        gmp_randstate_t rs8;
        gmp_randinit_mt(rs8);
        gmp_randseed_ui(rs8, static_cast<unsigned long>(cfg.seed + 8));
        for (int i = 0; i < (quick ? 10 : 50); ++i) {
            mpz_urandomb(start, rs8, 256);
            mpz_setbit(start, 255);
            run3("256-bit start");
        }
        gmp_randclear(rs8);
        mpz_clears(start, out, expect, nullptr);
        report("8c. generators with B = 1,999,993 and B = 3,999,971 return the smallest prime >= start (FN = 0)",
               bad == 0 && ok_bounds,
               fmt("%llu searches (start 0..200, around 2e6 and 4e6, random 256-bit), wrong=%llu, bound()=%llu%s",
                   (unsigned long long)searches, (unsigned long long)bad, (unsigned long long)hmax.bound(), first.c_str()));
    }

    // =====================================================================
    // 9. 補正した最適な上界 B* = E/(D + I/S)
    // =====================================================================
    {
        // 9a. ∏_{p ≤ B}(1 − 1/p)：素朴な積との一致と Mertens の定理（∏ · ln B → e^{−γ}）
        double worst = 0;
        for (double B : {1.0, 2.0, 3.0, 10.0, 11.0, 1000.0, 65537.0, 1e6, 3999971.0}) {
            double prod = B >= 2 ? 0.5 : 1.0;
            for (std::uint64_t p : odd_primes_table()) {
                if (static_cast<double>(p) > B) break;
                prod *= 1.0 - 1.0 / static_cast<double>(p);
            }
            worst = std::max(worst, std::fabs(prime_sieve_survival(B) / prod - 1.0));
        }
        const double gamma = 0.57721566490153286;
        const double mertens = prime_sieve_survival(3999971.0) * std::log(3999971.0) * std::exp(gamma);
        const double s2048 = l1_survivors_per_search(2048, 1e6);
        const bool ok_a = worst < 1e-12 && std::fabs(mertens - 1.0) < 1e-3 && prime_sieve_survival(1e12) == prime_sieve_survival(3999971.0) &&
                          std::fabs(s2048 / (2048 * std::log(2.0) * std::exp(-gamma) / std::log(1e6)) - 1.0) < 1e-2;
        report("9a. prod_{p<=B}(1-1/p) matches the direct product and Mertens' theorem; S(B) = k ln2 prod", ok_a,
               fmt("max rel. diff=%.1e, prod*ln(B)*e^gamma at 4e6=%.6f, S(2048, 1e6)=%.2f", worst, mertens, s2048));

        // 9b. 不動点：I = 0 → E/D、I > 0 → B = E/(D + I/S(B))、I について単調減少、上限で頭打ち
        const double E = 1.4e6, D = 0.6;
        const double b0 = corrected_cutoff(E, D, 0.0, 2048);
        bool ok_b = std::fabs(b0 - std::min(E / D, static_cast<double>(max_table_prime()))) < 1e-9 * b0;
        double prev = b0, resid = 0;
        for (double I : {1.0, 5.0, 15.0, 40.0}) {
            const double b = corrected_cutoff(E, D, I, 2048);
            resid = std::max(resid, std::fabs(b - E / (D + I / l1_survivors_per_search(2048, b))) / b);
            ok_b = ok_b && b < prev;
            prev = b;
        }
        const double b_small = corrected_cutoff(2500.0, 2.8, 4.0, 128);  // Xeon の 128bit の大きさ
        ok_b = ok_b && resid < 1e-10 && b_small > 11 && b_small < 2500.0 / 2.8 &&
               corrected_cutoff(1e12, 1.0, 1.0, 4096) == static_cast<double>(max_table_prime()) &&
               corrected_cutoff(10.0, 1.0, 5.0, 128) == 11.0 && corrected_cutoff(0.0, 1.0, 1.0, 128) == 0.0;
        report("9b. corrected_cutoff solves B = E/(D + I/S(B)): I = 0 gives E/D, decreasing in I, clamped to [11, 3,999,971]", ok_b,
               fmt("E/D=%.0f -> I=40: %.0f, max fixed-point residual=%.1e, 128-bit example %.1f (E/D=%.1f)", b0, prev, resid,
                   b_small, 2500.0 / 2.8));

        // 9c. 較正の I は正の有限値で、B*_corr は E/D より小さい
        gmp_randstate_t rs9;
        gmp_randinit_mt(rs9);
        gmp_randseed_ui(rs9, static_cast<unsigned long>(cfg.seed + 9));
        const EDCalibration c = calibrate_E_D(256, rs9, quick ? 10 : 30);
        gmp_randclear(rs9);
        const bool ok_c = std::isfinite(c.I_ns) && c.I_ns > 0 && c.B_star_corr() < c.B_star() && c.B_star_corr() >= 11;
        report("9c. calibrate_E_D measures I > 0 and B*_corr = E/(D + I/S) < E/D (256-bit)", ok_c,
               fmt("E=%.0f ns D=%.3f ns I=%.2f ns/prime  E/D=%.0f  B*_corr=%.0f", c.E_ns, c.D_ns, c.I_ns, c.B_star(),
                   c.B_star_corr()));
    }

    std::printf("\n%s (%d failure(s), %.1f s)\n", g_failures ? "FAILED" : "ALL PASSED", g_failures, total.elapsed_s());
    return g_failures ? 1 : 0;
}
