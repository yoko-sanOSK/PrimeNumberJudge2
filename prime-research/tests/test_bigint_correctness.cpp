// test_bigint_correctness.cpp
//
// Phase 4 の正しさの検証（1 つでも失敗すれば終了コード 1）
//   1. 畳み込みフィルタ：filter_gmp_word_folding_34lsub1 と filter_mod210_single_word_folding が
//      mpz_gcd_ui と 100% 一致（ランダム 10 万サンプル。1〜40 limb、小さい数、小さい素数の倍数、全ビット 1 を含む）。
//      畳み込んだ値そのものも mpz_fdiv_ui と合同であること。PP53・素朴な試し割りも直接の割り算と一致
//   2. 次の素数：128 / 256 / 512 / 1024bit のランダムな開始点から、mpz_nextprime・mpz_probab_prime_p・
//      ebpsw_mpz_std・ebpsw_mpz_crosslayer・khashin_mpz_std・khashin_mpz_crosslayer・
//      khashin_mpz_orig_std・khashin_mpz_orig_crosslayer（Khashin の原論文版）と、
//      全ての候補生成器（OpenSSL 型・法 30 / 法 210 のみ・ハイブリッド・PP53・畳み込み）が同じ素数を返す
//   3. 判定：ランダムな数・素数・半素数・素数の平方（Wieferich 素数の平方を含む）・カーマイケル数・メルセンヌ数・
//      limb 境界で、全ての判定法が mpz_probab_prime_p(n, 50) と一致。層間連携版のパラメータが標準版と一致
//   4. CollectMetrics = false では計測用の構造体に書き込まない（読み取り専用のページで確認）。
//      true では段ごとの時間と回数が記録される
//
//   ./test_bigint_correctness [--quick] [--seed=S]

#include <gmp.h>
#include <setjmp.h>
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <new>
#include <random>
#include <string>
#include <vector>

#include "bigint/bpsw_mpz.hpp"
#include "bigint/khashin_mpz.hpp"
#include "bigint/pipeline_mpz.hpp"
#include "bigint/prefilters_mpz.hpp"
#include "common/timer.hpp"
#include "common/types.hpp"

using namespace prime_research;

namespace {

int g_failures = 0;

void report(const std::string& name, bool ok, const std::string& detail = "") {
    std::printf("[%s] %s%s%s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.empty() ? "" : "\n       ", detail.c_str());
    std::fflush(stdout);
    if (!ok) ++g_failures;
}

std::string fmt(const char* f, auto... a) {
    char buf[1024];
    std::snprintf(buf, sizeof buf, f, a...);
    return buf;
}

struct Mpz {
    mpz_t v;
    Mpz() { mpz_init(v); }
    ~Mpz() { mpz_clear(v); }
    Mpz(const Mpz&) = delete;
    Mpz& operator=(const Mpz&) = delete;
};

void random_bits(mpz_ptr n, gmp_randstate_t rs, unsigned long bits) {
    mpz_urandomb(n, rs, bits);
    mpz_setbit(n, bits - 1);
}

// 前段なし（偶数だけ落とす）
FilterVerdict filter_odd_only(mpz_srcptr x) { return mpz_even_p(x) ? FilterVerdict::Composite : FilterVerdict::Pass; }

sigjmp_buf g_jmp;
volatile sig_atomic_t g_segv = 0;
void on_segv(int) {
    g_segv = 1;
    siglongjmp(g_jmp, 1);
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
    Stopwatch total;
    gmp_randstate_t rs;
    gmp_randinit_mt(rs);
    gmp_randseed_ui(rs, static_cast<unsigned long>(cfg.seed));
    std::mt19937_64 rng(cfg.seed);
    std::printf("test_bigint_correctness (quick=%d, GMP %s)\n", quick ? 1 : 0, gmp_version);

    // =====================================================================
    // 1. 畳み込みフィルタ
    // =====================================================================
    {
        const std::uint64_t P48 = 2ull * 3 * 5 * 7 * 13 * 17 * 97 * 241 * 257 * 673;  // 2 と 2^48 − 1 の素因数の積
        const std::array<std::uint64_t, 10> small48 = {2, 3, 5, 7, 13, 17, 97, 241, 257, 673};
        Mpz n;
        std::uint64_t bad34 = 0, bad210 = 0, badfold = 0, badpp = 0, badnaive = 0;
        const int samples = 100000;
        for (int i = 0; i < samples; ++i) {
            const int kind = i % 10;
            if (kind <= 5) {  // ランダム 1〜40 limb
                random_bits(n.v, rs, 1 + rng() % (64 * 40));
            } else if (kind == 6) {  // 小さい数（0〜10^6）
                mpz_set_ui(n.v, rng() % 1000001);
            } else if (kind == 7) {  // 小さい素数の倍数
                random_bits(n.v, rs, 1 + rng() % 1000);
                mpz_mul_ui(n.v, n.v, small48[rng() % small48.size()]);
            } else if (kind == 8) {  // 全ビット 1（2^k − 1）
                mpz_set_ui(n.v, 1);
                mpz_mul_2exp(n.v, n.v, 1 + rng() % 2560);
                mpz_sub_ui(n.v, n.v, 1);
            } else {  // 小さい素数そのもの・その付近
                mpz_set_ui(n.v, small48[rng() % small48.size()] + (rng() % 3) - 1);
            }
            const bool is_small_prime48 = mpz_cmp_ui(n.v, 1000) < 0 && [&] {
                for (auto p : small48)
                    if (mpz_cmp_ui(n.v, p) == 0) return true;
                return false;
            }();
            const unsigned long g48 = mpz_gcd_ui(nullptr, n.v, P48);
            FilterVerdict want = FilterVerdict::Pass;
            if (mpz_cmp_ui(n.v, 2) < 0) want = FilterVerdict::Composite;
            else if (is_small_prime48) want = FilterVerdict::Prime;
            else if (g48 != 1) want = FilterVerdict::Composite;
            bad34 += filter_gmp_word_folding_34lsub1(n.v) != want;

            const unsigned long g210 = mpz_gcd_ui(nullptr, n.v, 210);
            FilterVerdict want210 = FilterVerdict::Pass;
            if (mpz_cmp_ui(n.v, 2) < 0) want210 = FilterVerdict::Composite;
            else if (mpz_cmp_ui(n.v, 2) == 0 || mpz_cmp_ui(n.v, 3) == 0 || mpz_cmp_ui(n.v, 5) == 0 || mpz_cmp_ui(n.v, 7) == 0)
                want210 = FilterVerdict::Prime;
            else if (g210 != 1) want210 = FilterVerdict::Composite;
            bad210 += filter_mod210_single_word_folding(n.v) != want210;

            // 畳み込んだ値が合同であること
            const std::size_t sz = mpz_size(n.v);
            if (sz) {
                badfold += fold_mod_2p48m1(mpz_limbs_read(n.v), sz) % kMask48 != mpz_fdiv_ui(n.v, kMask48);
                badfold += fold_mod105(mpz_limbs_read(n.v), sz) % 105 != mpz_fdiv_ui(n.v, 105);
            }
            // PP53：2..53 の素数と比べる
            {
                FilterVerdict w = FilterVerdict::Pass;
                if (mpz_cmp_ui(n.v, 2) < 0) w = FilterVerdict::Composite;
                else if (mpz_even_p(n.v)) w = mpz_cmp_ui(n.v, 2) == 0 ? FilterVerdict::Prime : FilterVerdict::Composite;
                else
                    for (auto p : kPrimes3to53)
                        if (mpz_divisible_ui_p(n.v, p)) {
                            w = mpz_cmp_ui(n.v, p) == 0 ? FilterVerdict::Prime : FilterVerdict::Composite;
                            break;
                        }
                badpp += filter_gmp_primorial53(n.v) != w;
            }
            if (i % 10 == 0) {  // 素朴な試し割り（B = 1000）
                FilterVerdict w = FilterVerdict::Pass;
                if (mpz_cmp_ui(n.v, 2) < 0) w = FilterVerdict::Composite;
                else if (mpz_even_p(n.v)) w = mpz_cmp_ui(n.v, 2) == 0 ? FilterVerdict::Prime : FilterVerdict::Composite;
                else
                    for (std::uint64_t p : odd_primes_table()) {
                        if (p > 1000) break;
                        if (mpz_divisible_ui_p(n.v, p)) {
                            w = mpz_cmp_ui(n.v, p) == 0 ? FilterVerdict::Prime : FilterVerdict::Composite;
                            break;
                        }
                    }
                badnaive += filter_naive_trial_div(n.v, 1000) != w;
            }
        }
        report("1. word-folding filters == mpz_gcd_ui (100,000 random samples)", bad34 == 0 && bad210 == 0 && badfold == 0,
               fmt("34lsub1 mismatches=%llu, mod210 mismatches=%llu, folded values not congruent=%llu",
                   (unsigned long long)bad34, (unsigned long long)bad210, (unsigned long long)badfold));
        report("1b. primorial-53 and naive trial-division filters == direct divisibility", badpp == 0 && badnaive == 0,
               fmt("pp53 mismatches=%llu, naive(B=1000) mismatches=%llu", (unsigned long long)badpp, (unsigned long long)badnaive));
    }

    // =====================================================================
    // 2. 次の素数
    // =====================================================================
    {
        struct Size {
            unsigned long bits;
            int starts;
        };
        const std::vector<Size> sizes = quick ? std::vector<Size>{{128, 25}, {256, 25}, {512, 10}, {1024, 5}}
                                              : std::vector<Size>{{128, 100}, {256, 100}, {512, 50}, {1024, 20}};
        Mpz start, ref, out;
        L2Tester gmp_l2(L2Kind::GmpProbab), es(L2Kind::EbpswStd), ex(L2Kind::EbpswCross), ks(L2Kind::KhashinStd),
            kx(L2Kind::KhashinCross), mk(L2Kind::Mr2KhashinCross), kos(L2Kind::KhashinOrigStd), kox(L2Kind::KhashinOrigCross);
        std::uint64_t searches = 0, mism = 0;
        std::string first;
        Stopwatch sw;
        for (const Size& s : sizes) {
            IncrementalSieveOpenSSL ossl(openssl_bound_for_bits(s.bits));
            ProposalMod30Only p30;
            ProposalMod210Only p210;
            HybridL0L1Generator hyb(1000, true);
            PerCandidateFilterGenerator<filter_gmp_primorial53> pp53;
            PerCandidateFilterGenerator<filter_gmp_word_folding_34lsub1> f34;
            PerCandidateFilterGenerator<filter_mod210_single_word_folding> f105;
            PerCandidateFilterGenerator<filter_odd_only> odd;  // 前段なし（奇数のみ）
            for (int i = 0; i < s.starts; ++i) {
                random_bits(start.v, rs, s.bits);
                mpz_sub_ui(ref.v, start.v, 1);
                mpz_nextprime(ref.v, ref.v);  // start 以上の最小の素数
                auto run = [&](auto& gen, L2Tester& l2, const char* label) {
                    search_next_prime(gen, out.v, start.v,
                                      [&](mpz_srcptr x, const CrossLayerState& st) { return l2.test(x, st); });
                    if (mpz_cmp(out.v, ref.v) != 0) {
                        ++mism;
                        if (first.empty()) first = fmt("%lu bits: %s", s.bits, label);
                    }
                    ++searches;
                };
                run(odd, gmp_l2, "odd+mpz_probab_prime_p");
                run(odd, es, "odd+ebpsw_mpz_std");
                run(hyb, ex, "hybrid+ebpsw_mpz_crosslayer");
                run(odd, ks, "odd+khashin_mpz_std");
                run(hyb, kx, "hybrid+khashin_mpz_crosslayer");
                run(hyb, mk, "hybrid+mr2+khashin_crosslayer");
                run(odd, kos, "odd+khashin_mpz_orig_std");
                run(hyb, kox, "hybrid+khashin_mpz_orig_crosslayer");
                run(ossl, es, "openssl_sieve+ebpsw");
                run(p30, ex, "mod30_only+ebpsw_crosslayer");
                run(p210, ex, "mod210_only+ebpsw_crosslayer");
                run(pp53, es, "pp53+ebpsw");
                run(f34, es, "fold34lsub1+ebpsw");
                run(f105, ex, "fold105+ebpsw_crosslayer");
            }
        }
        report("2. next prime from random starts: every method and generator returns the same prime as mpz_nextprime",
               mism == 0,
               fmt("%llu searches (128..1024 bit, 14 method/generator pairs each), mismatches=%llu %s (%.1f s)",
                   (unsigned long long)searches, (unsigned long long)mism, first.c_str(), sw.elapsed_s()));
    }

    // =====================================================================
    // 3. 判定（構造のある数）とパラメータの一致
    // =====================================================================
    {
        std::vector<std::pair<std::string, Mpz*>> samples;
        std::vector<Mpz*> owned;
        auto add = [&](const std::string& label, mpz_srcptr v) {
            Mpz* z = new Mpz;
            mpz_set(z->v, v);
            owned.push_back(z);
            samples.emplace_back(label, z);
        };
        Mpz n, a, b;
        const int R = quick ? 1 : 4;
        for (unsigned long bits : {65ul, 96ul, 128ul, 192ul, 256ul, 512ul, 1024ul}) {
            for (int i = 0; i < 150 * R; ++i) {
                random_bits(n.v, rs, bits);
                mpz_setbit(n.v, 0);
                add("random", n.v);
                mpz_nextprime(n.v, n.v);
                add("prime", n.v);
            }
            for (int i = 0; i < 30 * R; ++i) {
                random_bits(a.v, rs, bits / 2);
                mpz_nextprime(a.v, a.v);
                random_bits(b.v, rs, bits / 2);
                mpz_nextprime(b.v, b.v);
                mpz_mul(n.v, a.v, b.v);
                add("semiprime", n.v);
                mpz_mul(n.v, a.v, a.v);
                add("prime_square", n.v);
            }
        }
        // Wieferich 素数の平方（底 2 の強擬素数でもある平方数）と、その大きい倍数でない形
        for (unsigned long w : {1093ul, 3511ul}) {
            mpz_set_ui(n.v, w);
            mpz_mul_ui(n.v, n.v, w);
            add("wieferich_square", n.v);
        }
        // カーマイケル数 (6k+1)(12k+1)(18k+1)（3 つとも素数）。k は 2^40 付近から
        int carm = 0;
        for (unsigned long k = 1ul << 40; carm < 10 * R; ++k) {
            mpz_set_ui(a.v, 6 * k + 1);
            if (!mpz_probab_prime_p(a.v, 30)) continue;
            mpz_set_ui(b.v, 12 * k + 1);
            if (!mpz_probab_prime_p(b.v, 30)) continue;
            mpz_set_ui(n.v, 18 * k + 1);
            if (!mpz_probab_prime_p(n.v, 30)) continue;
            mpz_mul(n.v, n.v, a.v);
            mpz_mul(n.v, n.v, b.v);
            add("carmichael", n.v);
            ++carm;
        }
        // メルセンヌ数と limb 境界
        for (unsigned long p : {61ul, 67ul, 89ul, 101ul, 107ul, 127ul, 257ul, 521ul, 523ul, 607ul, 1279ul}) {
            mpz_set_ui(n.v, 1);
            mpz_mul_2exp(n.v, n.v, p);
            mpz_sub_ui(n.v, n.v, 1);
            add("mersenne", n.v);
        }
        for (unsigned long m = 1; m <= 3; ++m)
            for (long d = -150; d <= 150; ++d) {
                mpz_set_ui(n.v, 1);
                mpz_mul_2exp(n.v, n.v, 64 * m);
                if (d < 0) mpz_sub_ui(n.v, n.v, static_cast<unsigned long>(-d));
                else mpz_add_ui(n.v, n.v, static_cast<unsigned long>(d));
                if (mpz_odd_p(n.v)) add("limb_boundary", n.v);
            }

        MpzWorkspace w;
        MpzPhaseMetrics m;
        std::uint64_t bad = 0, primes = 0, sel_cmp = 0, sel_bad = 0;
        std::string first;
        Stopwatch sw;
        for (auto& [label, z] : samples) {
            mpz_srcptr x = z->v;
            const bool ref = mpz_probab_prime_p(x, 50) != 0;
            primes += ref;
            const CrossLayerState s30 = crosslayer_state_mpz(x, false), s210 = crosslayer_state_mpz(x, true);
            const bool r[10] = {ebpsw_mpz_std(x, w),
                               ebpsw_mpz_crosslayer(x, s30, w, m),
                               ebpsw_mpz_crosslayer(x, s210, w, m),
                               khashin_mpz_std(x, w),
                               khashin_mpz_crosslayer(x, s30, w, m),
                               khashin_mpz_crosslayer(x, s210, w, m),
                               mr2_then_khashin_mpz_crosslayer(x, s210, w, m),
                               khashin_mpz_orig_std(x, w),
                               khashin_mpz_orig_crosslayer(x, s30, w, m),
                               khashin_mpz_orig_crosslayer(x, s210, w, m)};
            for (bool v : r)
                if (v != ref) {
                    ++bad;
                    if (first.empty()) first = label;
                }
            // 結果を知っている構造との照合
            const bool must_be_composite = label == "semiprime" || label == "prime_square" ||
                                           label == "wieferich_square" || label == "carmichael";
            if ((must_be_composite && ref) || (label == "prime" && !ref)) {
                ++bad;
                if (first.empty()) first = "reference oracle vs structure: " + label;
            }
            // パラメータの一致（2^64 以上で層間連携版がパラメータを選ぶもの）
            if (!mpz_fits_u64(x)) {
                for (const CrossLayerState& st : {s30, s210}) {
                    if (!crosslayer_residues_admissible(st)) continue;
                    ++sel_cmp;
                    const LucasSelection ls = select_lucas_params_mpz_std(x), lx = select_lucas_params_mpz_crosslayer(x, st, m);
                    const KhashinSelection ks = select_khashin_c_mpz_std(x), kx = select_khashin_c_mpz_crosslayer(x, st, m);
                    const KhashinSelection kos = select_khashin_c_mpz_orig_std(x),
                                           kox = select_khashin_c_mpz_orig_crosslayer(x, st, m);
                    if (!(ls == lx) || !(ks == kx) || !(kos == kox)) ++sel_bad;
                }
            }
        }
        for (Mpz* z : owned) delete z;
        report("3a. all mpz tests == mpz_probab_prime_p(n, 50) on structured samples", bad == 0,
               fmt("%zu samples (%llu primes; random, primes, semiprimes, prime squares incl. 1093^2 and 3511^2, "
                   "%d Carmichael numbers ~2^130, Mersenne numbers, limb boundaries) x 10 tests, mismatches=%llu %s (%.1f s)",
                   samples.size(), (unsigned long long)primes, carm, (unsigned long long)bad, first.c_str(), sw.elapsed_s()));
        report("3b. cross-layer parameter choice == standard (multi-precision)", sel_bad == 0 && sel_cmp > 0,
               fmt("compared %llu selections, mismatches=%llu", (unsigned long long)sel_cmp, (unsigned long long)sel_bad));
    }

    // =====================================================================
    // 4. CollectMetrics
    // =====================================================================
    {
        const long page = sysconf(_SC_PAGESIZE);
        void* mem = nullptr;
        volatile bool ok = posix_memalign(&mem, static_cast<std::size_t>(page), static_cast<std::size_t>(page)) == 0 &&
                           sizeof(MpzPhaseMetrics) <= static_cast<std::size_t>(page);
        MpzPhaseMetrics* volatile mp = ok ? new (mem) MpzPhaseMetrics{} : nullptr;
        MpzWorkspace w;
        Mpz n;
        mpz_set_ui(n.v, 1);
        mpz_mul_2exp(n.v, n.v, 255);
        volatile std::uint64_t calls = 0;
        if (ok && mprotect(mem, static_cast<std::size_t>(page), PROT_READ) == 0) {
            struct sigaction sa {}, old {};
            sa.sa_handler = on_segv;
            sigemptyset(&sa.sa_mask);
            sigaction(SIGSEGV, &sa, &old);
            sigaction(SIGBUS, &sa, nullptr);
            if (sigsetjmp(g_jmp, 1) == 0) {
                for (int i = 0; i < 400; ++i) {
                    mpz_add_ui(n.v, n.v, 2);
                    const CrossLayerState st = crosslayer_state_mpz(n.v, true);
                    (void)ebpsw_mpz_std<false>(n.v, w, mp);
                    (void)ebpsw_mpz_crosslayer<false>(n.v, st, w, *mp);
                    (void)khashin_mpz_std<false>(n.v, w, mp);
                    (void)khashin_mpz_crosslayer<false>(n.v, st, w, *mp);
                    (void)khashin_mpz_orig_std<false>(n.v, w, mp);
                    (void)khashin_mpz_orig_crosslayer<false>(n.v, st, w, *mp);
                    calls = calls + 6;
                }
            }
            sigaction(SIGSEGV, &old, nullptr);
            mprotect(mem, static_cast<std::size_t>(page), PROT_READ | PROT_WRITE);
        } else {
            ok = false;
        }
        bool counted = false;
        if (mp) {
            mpz_nextprime(n.v, n.v);
            const CrossLayerState st = crosslayer_state_mpz(n.v, true);
            (void)ebpsw_mpz_crosslayer<true>(n.v, st, w, *mp);
            counted = mp->calls == 1 && mp->ns_mr2 > 0 && mp->ns_lucas_or_frob > 0 && mp->counts.param_selections == 1;
            mp->~MpzPhaseMetrics();
        }
        std::free(mem);
        report("4. CollectMetrics=false never writes the metrics; =true records phase times", ok && !g_segv && counted,
               fmt("%llu calls on a read-only page: %s; true path recorded mr2/param/lucas times: %s", (unsigned long long)calls,
                   g_segv ? "WRITE DETECTED" : "no write", counted ? "yes" : "no"));
    }

    gmp_randclear(rs);
    std::printf("\n%s (%d failure(s), %.1f s)\n", g_failures ? "FAILED" : "ALL PASSED", g_failures, total.elapsed_s());
    return g_failures ? 1 : 0;
}
