// test_u64_correctness.cpp
//
// Phase 2 の正しさの検証（1 つでも失敗すれば終了コード 1）
//   1. n ∈ [0, 10^6] の全整数で、エラトステネスの篩と次の判定が 100% 一致（FN = FP = 0）
//        MR(Sinclair 7 底)、Enhanced BPSW（標準・層間連携 法 30 / 法 210）、
//        Khashin 奇素数版・原論文版（標準・層間連携 法 30 / 法 210）、QFT
//   2. 層間連携版が選んだパラメータ（D, P, Q / c）が標準版と 100% 一致
//      （層間連携版がパラメータを選ぶ全ての入力 = 128 以上で 2, 3, 5（7）と互いに素な n。それ以外の n は
//        層間連携版が前段の剰余から O(1) で合成数と判定し、パラメータを選ばない）
//   3. 既知の難敵合成数（カーマイケル数・底 2 の強擬素数・強リュカ擬素数・完全平方数）の棄却。
//      あわせて、それらが本当に「難敵」であること（底 2 を通る・強リュカ条件を通る）を確かめる。
//      10^6 未満の底 2 の強擬素数・強リュカ擬素数（方法 A*）・V 条件だけを通る合成数を全部作って棄却を確かめる
//   4. 2^64 近傍：2^64 − 59, −83, −95 が素数、[2^64 − 10^4, 2^64) の全整数で独立な区間篩と全判定が一致
//   5. ヤコビ記号の省略率（O(1) でパラメータが決まった割合）
//        Enhanced BPSW（法 210）: 75%（1/2 + 1/4）
//        Khashin 奇素数版（法 30 / 法 210）: 75% / 87.5%
//        Khashin 原論文版（法 30 / 法 210）: 93.75% / 96.875%（c = −1, 2 を z = 2 + √c で使う）
//   6. CollectMetrics = false のとき計測のコードが消えている（Metrics を読み取り専用のページに置いても書き込みが起きない）
//   7. 仕様書の Khashin の系列（c = −1, 2, 3, …）を z = 1 + √c で使うと c = −1 で底 2 のオイラーの判定に
//      退化することの実証。原論文版（c = −1, 2 では z = 2 + √c）ではこの退化が起きず、10^6 未満で誤判定 0
//
//   ./test_u64_correctness [--quick]

#include <signal.h>
#include <setjmp.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <new>
#include <string>
#include <vector>

#include "common/timer.hpp"
#include "common/types.hpp"
#include "u64/bpsw64.hpp"
#include "u64/khashin64.hpp"
#include "u64/miller_rabin64.hpp"
#include "u64/montgomery64.hpp"
#include "u64/nibble_mask.hpp"
#include "u64/qft64.hpp"
#include "u64/sieve_nibble.hpp"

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

// 判定法の一覧（名前と関数）
struct Method {
    const char* name;
    std::function<bool(std::uint64_t)> f;
};
std::vector<Method> all_methods() {
    static Metrics sink;  // CollectMetrics = false なので書き込まれない
    return {
        {"mr_det64", [](std::uint64_t n) { return is_prime_mr_det64(n); }},
        {"ebpsw_std", [](std::uint64_t n) { return is_prime_ebpsw_std(n); }},
        {"ebpsw_cross_mod30", [](std::uint64_t n) { return is_prime_ebpsw_crosslayer(n, CrossLayerState::from_n(n, false), sink); }},
        {"ebpsw_cross_mod210", [](std::uint64_t n) { return is_prime_ebpsw_crosslayer(n, CrossLayerState::from_n(n, true), sink); }},
        {"khashin_std", [](std::uint64_t n) { return is_prime_khashin_u64(n); }},
        {"khashin_cross_mod30", [](std::uint64_t n) { return is_prime_khashin_crosslayer(n, CrossLayerState::from_n(n, false), sink); }},
        {"khashin_cross_mod210", [](std::uint64_t n) { return is_prime_khashin_crosslayer(n, CrossLayerState::from_n(n, true), sink); }},
        {"khashin_orig_std", [](std::uint64_t n) { return is_prime_khashin_orig_u64(n); }},
        {"khashin_orig_cross_mod30", [](std::uint64_t n) { return is_prime_khashin_orig_crosslayer(n, CrossLayerState::from_n(n, false), sink); }},
        {"khashin_orig_cross_mod210", [](std::uint64_t n) { return is_prime_khashin_orig_crosslayer(n, CrossLayerState::from_n(n, true), sink); }},
        {"qft", [](std::uint64_t n) { return is_prime_qft_u64(n); }},
    };
}

// 独立な区間篩：[lo, lo + W) の素数（奇数のみ）。2^32 未満の素数を区分篩で作りながら倍数を消す
std::vector<bool> window_sieve(std::uint64_t lo, std::uint64_t W) {
    std::vector<bool> is_p(static_cast<std::size_t>(W), false);
    for (std::uint64_t i = 0; i < W; ++i) is_p[static_cast<std::size_t>(i)] = ((lo + i) & 1) != 0 && lo + i > 2;
    const std::uint64_t root = isqrt_u64(lo + (W - 1)) + 1;
    const auto base = small_odd_primes(isqrt_u64(root) + 1);
    const std::uint64_t seg = std::uint64_t{1} << 22;  // 奇数 2^22 個 = 2^23 の範囲
    std::vector<std::uint8_t> comp(static_cast<std::size_t>(seg));
    for (std::uint64_t s = 3; s <= root; s += 2 * seg) {  // [s, s + 2 seg) の奇数
        std::fill(comp.begin(), comp.end(), 0);
        const std::uint64_t e = std::min(root + 1, s + 2 * seg);
        for (std::uint64_t q : base) {
            if (q * q >= e) break;
            std::uint64_t st = std::max(q * q, (s + q - 1) / q * q);
            if ((st & 1) == 0) st += q;
            for (std::uint64_t mlt = st; mlt < e; mlt += 2 * q) comp[static_cast<std::size_t>((mlt - s) / 2)] = 1;
        }
        for (std::uint64_t x = s; x < e; x += 2) {
            if (comp[static_cast<std::size_t>((x - s) / 2)]) continue;
            // x は素数。x^2 < lo なので窓の中の x の倍数は全て合成数
            const std::uint64_t off = lo % x == 0 ? 0 : x - lo % x;
            for (std::uint64_t k = off; k < W; k += x) is_p[static_cast<std::size_t>(k)] = false;
        }
    }
    return is_p;
}

// 仕様書の Khashin の系列（c = −1, 2, 3, 4, …）。比較のためにテストの中だけに置く
std::int64_t spec_sequence_c(std::uint64_t n) {  // n は 128 以上の奇数で平方数でない。0 なら合成数と判明
    for (std::int64_t c = -1;; ++c) {
        if (c == 0 || c == 1) continue;
        const int j = jacobi_u64(c, n);
        if (j == -1) return c;
        if (j == 0) return 0;
    }
}

// Korselt の判定法：n はカーマイケル数 ⇔ 合成数・平方因子なし・各素因数 p で (p − 1) | (n − 1)
bool is_carmichael_korselt(std::uint64_t n) {
    std::uint64_t m = n, factors = 0;
    for (std::uint64_t p = 2; p * p <= m; ++p) {
        if (m % p) continue;
        m /= p;
        if (m % p == 0) return false;
        if ((n - 1) % (p - 1)) return false;
        ++factors;
    }
    if (m > 1) {
        if ((n - 1) % (m - 1)) return false;
        ++factors;
    }
    return factors >= 2;
}

// 6. の検査用：読み取り専用のページへの書き込みを捕まえる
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
    Stopwatch total;
    const std::uint64_t N1 = 1000000;
    std::printf("test_u64_correctness (quick=%d)\n", cfg.quick ? 1 : 0);
    const auto methods = all_methods();
    const std::vector<bool> sieve = build_full_sieve(N1);

    // =====================================================================
    // 1. [0, 10^6] の全数
    // =====================================================================
    {
        Stopwatch sw;
        std::vector<std::uint64_t> fp(methods.size(), 0), fn(methods.size(), 0);
        for (std::uint64_t n = 0; n <= N1; ++n) {
            const bool t = sieve[static_cast<std::size_t>(n)];
            for (std::size_t i = 0; i < methods.size(); ++i) {
                const bool r = methods[i].f(n);
                fp[i] += r && !t;
                fn[i] += !r && t;
            }
        }
        bool ok = true;
        std::string d;
        for (std::size_t i = 0; i < methods.size(); ++i) {
            ok &= fp[i] == 0 && fn[i] == 0;
            d += fmt("%s FP=%llu FN=%llu  ", methods[i].name, (unsigned long long)fp[i], (unsigned long long)fn[i]);
        }
        report("1. all integers in [0, 10^6] agree with the sieve", ok, d + fmt("(%.1f s)", sw.elapsed_s()));
    }

    // =====================================================================
    // 2. パラメータの一致
    // =====================================================================
    {
        Metrics m;
        std::uint64_t compared_d = 0, compared_c = 0, bad = 0;
        std::string first_bad;
        for (std::uint64_t n = kSmallPrimeLimit + 1; n <= N1; n += 2) {
            const LucasSelection ls = select_lucas_params_std(n);
            const KhashinSelection ks = select_khashin_c_std(n);
            const KhashinSelection ko = select_khashin_c_orig_std(n);
            for (bool m210 : {false, true}) {
                const CrossLayerState st = CrossLayerState::from_n(n, m210);
                if (!crosslayer_residues_admissible(st)) continue;  // 層間連携版はパラメータを選ばない
                const LucasSelection lx = select_lucas_params_crosslayer(n, st, m);
                const KhashinSelection kx = select_khashin_c_crosslayer(n, st, m);
                const KhashinSelection kox = select_khashin_c_orig_crosslayer(n, st, m);
                ++compared_d;
                compared_c += 2;
                if (!(lx == ls) || !(kx == ks) || !(kox == ko)) {
                    ++bad;
                    if (first_bad.empty())
                        first_bad = fmt("n=%llu mod%s: D std=%lld cross=%lld, c std=%lld cross=%lld, c(orig) std=%lld cross=%lld",
                                        (unsigned long long)n, m210 ? "210" : "30", (long long)ls.params.D,
                                        (long long)lx.params.D, (long long)ks.c, (long long)kx.c, (long long)ko.c,
                                        (long long)kox.c);
                }
            }
        }
        report("2. cross-layer parameter choice == standard (D,P,Q for EBPSW; c for both Khashin variants)", bad == 0,
               fmt("compared %llu (D,P,Q) and %llu c selections over n in [129, 10^6] (mod30 and mod210 states), "
                   "mismatches=%llu %s",
                   (unsigned long long)compared_d, (unsigned long long)compared_c, (unsigned long long)bad,
                   first_bad.c_str()));
    }

    // =====================================================================
    // 3. 既知の難敵合成数
    // =====================================================================
    {
        struct Hard {
            std::uint64_t n;
            const char* kind;
        };
        const std::uint64_t sq31 = (std::uint64_t{1} << 31 | 1) * (std::uint64_t{1} << 31 | 1);
        const std::vector<Hard> hard = {
            {561, "carmichael"},     {1105, "carmichael"},   {1729, "carmichael"},       {2465, "carmichael"},
            {2821, "carmichael"},    {6601, "carmichael"},   {8911, "carmichael"},       {41041, "carmichael"},
            {2047, "spsp2"},         {1373653, "spsp2"},     {25326001, "spsp2"},        {3215031751ull, "spsp2"},
            {2152302898747ull, "spsp2"}, {3474749660383ull, "spsp2"}, {341550071728321ull, "spsp2"},
            {5459, "slpsp"},         {5777, "slpsp"},        {10877, "slpsp"},
            {49, "square"},          {121, "square"},        {169, "square"},            {289, "square"},
            {sq31, "square"},        {1194649, "square_spsp2"}, {12327121, "square_spsp2"},  // 1093^2, 3511^2（Wieferich）
            {3825123056546413051ull, "spsp2_all_bases_to_23"},
        };
        bool ok = true;
        std::string d;
        for (const Hard& h : hard) {
            // 「難敵」であることの確認
            bool genuinely_hard = true;
            const std::string kind = h.kind;
            if (kind.rfind("spsp2", 0) == 0 || kind == "square_spsp2")
                genuinely_hard = mr_single_base(h.n, 2, Montgomery64(h.n));
            if (kind == "carmichael") genuinely_hard = is_carmichael_korselt(h.n);
            if (kind == "slpsp") genuinely_hard = is_strong_lucas_prp_selfridge(h.n);
            if (kind.find("square") != std::string::npos) genuinely_hard = genuinely_hard && is_perfect_square_u64(h.n);
            if (!genuinely_hard) {
                ok = false;
                d += fmt("%llu is not a %s! ", (unsigned long long)h.n, h.kind);
            }
            for (const Method& mt : methods)
                if (mt.f(h.n)) {
                    ok = false;
                    d += fmt("%s accepted %llu (%s) ", mt.name, (unsigned long long)h.n, h.kind);
                }
        }
        report("3a. known hard composites are rejected by every method (and are genuinely hard)", ok,
               d.empty() ? fmt("%zu numbers x %zu methods", hard.size(), methods.size()) : d);

        // 10^6 未満の擬素数を全部作る
        std::uint64_t spsp2 = 0, slpsp_astar = 0, vpsp = 0, eulerq = 0, rejected_all = 0, classes = 0;
        bool ok2 = true;
        for (std::uint64_t n = kSmallPrimeLimit + 1; n <= N1; n += 2) {
            if (sieve[static_cast<std::size_t>(n)] || is_perfect_square_u64(n)) continue;
            const EbpswTrace t = ebpsw_trace(n);
            const bool a = t.base2;
            const bool found = t.selection.status == ParamStatus::Found;
            const bool b = found && t.lucas.strong, c = found && t.lucas.v_ok, e = found && t.lucas.euler_ok;
            if (a || b || c || e) {
                ++classes;
                spsp2 += a;
                slpsp_astar += b;
                vpsp += c;
                eulerq += e;
                bool all_reject = true;
                for (const Method& mt : methods) all_reject &= !mt.f(n);
                rejected_all += all_reject;
                ok2 &= all_reject;
            }
        }
        report("3b. every composite < 10^6 that passes some EBPSW sub-test is rejected by all methods", ok2,
               fmt("spsp(2)=%llu, strong-Lucas psp (A*)=%llu, V_{n+1}=2Q psp=%llu, Euler-Q psp=%llu; "
                   "%llu such composites, all rejected: %llu",
                   (unsigned long long)spsp2, (unsigned long long)slpsp_astar, (unsigned long long)vpsp,
                   (unsigned long long)eulerq, (unsigned long long)classes, (unsigned long long)rejected_all));
    }

    // =====================================================================
    // 4. 2^64 近傍
    // =====================================================================
    {
        const std::uint64_t top = ~std::uint64_t{0};
        bool ok = true;
        std::string d;
        for (std::uint64_t k : {59ull, 83ull, 95ull})
            for (const Method& mt : methods)
                if (!mt.f(top - k + 1)) {
                    ok = false;
                    d += fmt("%s rejected 2^64-%llu ", mt.name, (unsigned long long)k);
                }
        report("4a. 2^64-59, 2^64-83, 2^64-95 are prime for every method", ok, d);

        Stopwatch sw;
        const std::uint64_t W = 10000, lo = top - W + 1;
        const std::vector<bool> truth = window_sieve(lo, W);
        const double t_sieve = sw.elapsed_s();
        std::vector<std::uint64_t> mism(methods.size(), 0);
        std::uint64_t primes = 0;
        for (std::uint64_t i = 0; i < W; ++i) {
            const std::uint64_t n = lo + i;
            const bool t = truth[static_cast<std::size_t>(i)];
            primes += t;
            for (std::size_t j = 0; j < methods.size(); ++j) mism[j] += methods[j].f(n) != t;
        }
        bool ok2 = primes > 0 && truth[static_cast<std::size_t>(W - 59)] && truth[static_cast<std::size_t>(W - 83)] &&
                   truth[static_cast<std::size_t>(W - 95)];
        std::string d2 = fmt("[2^64-%llu, 2^64): %llu primes by an independent window sieve (%.1f s); mismatches:",
                             (unsigned long long)W, (unsigned long long)primes, t_sieve);
        for (std::size_t j = 0; j < methods.size(); ++j) {
            ok2 &= mism[j] == 0;
            d2 += fmt(" %s=%llu", methods[j].name, (unsigned long long)mism[j]);
        }
        report("4b. all 10,000 integers below 2^64 agree with an independent sieve", ok2, d2);
    }

    // =====================================================================
    // 5. ヤコビ記号の省略率
    // =====================================================================
    {
        const std::uint64_t L = 10000000, span = cfg.quick ? 4000000 : 40000000;
        Metrics eb210, eb30, kh30, kh210, ko30, ko210;
        for (std::uint64_t n = L | 1; n < L + span; n += 2) {
            const CrossLayerState s30 = CrossLayerState::from_n(n, false), s210 = CrossLayerState::from_n(n, true);
            if (crosslayer_residues_admissible(s210)) {
                (void)is_prime_ebpsw_crosslayer<true>(n, s210, eb210);
                (void)select_khashin_c_crosslayer<true>(n, s210, kh210);
                (void)select_khashin_c_orig_crosslayer<true>(n, s210, ko210);
            }
            if (crosslayer_residues_admissible(s30)) {
                (void)is_prime_ebpsw_crosslayer<true>(n, s30, eb30);
                (void)select_khashin_c_crosslayer<true>(n, s30, kh30);
                (void)select_khashin_c_orig_crosslayer<true>(n, s30, ko30);
            }
        }
        auto rate = [](std::uint64_t a, std::uint64_t b) { return b ? static_cast<double>(a) / static_cast<double>(b) : 0.0; };
        const double r_eb210 = rate(eb210.jacobi_skipped_d5 + eb210.jacobi_skipped_d7, eb210.param_selections);
        const double r_eb30 = rate(eb30.jacobi_skipped_d5 + eb30.jacobi_skipped_d7, eb30.param_selections);
        auto kh_rate = [&](const Metrics& m) {
            std::uint64_t fast = 0;
            for (std::size_t i = 0; i < 5; ++i) fast += m.khashin_decided[i];
            return rate(fast, fast + m.khashin_decided[5]);
        };
        const double r_kh30 = kh_rate(kh30), r_kh210 = kh_rate(kh210), r_ko30 = kh_rate(ko30), r_ko210 = kh_rate(ko210);
        const double tol = 0.005;
        report("5a. EBPSW (mod 210): D decided in O(1) for ~75% of selections", std::abs(r_eb210 - 0.75) < tol,
               fmt("measured %.4f over %llu selections in [1e7, 1e7+%.0e) (D=5: %llu, D=-7: %llu, D=9 skipped: %llu); "
                   "mod 30 state: %.4f (D=-7 needs a Jacobi symbol there)",
                   r_eb210, (unsigned long long)eb210.param_selections, static_cast<double>(span),
                   (unsigned long long)eb210.jacobi_skipped_d5, (unsigned long long)eb210.jacobi_skipped_d7,
                   (unsigned long long)eb210.jacobi_skipped_d9, r_eb30));
        report("5b. Khashin (odd-prime c): c decided in O(1) for ~75% (mod 30) / ~87.5% (mod 210) of candidates",
               std::abs(r_kh30 - 0.75) < tol && std::abs(r_kh210 - 0.875) < tol,
               fmt("measured %.4f (mod 30, %llu candidates) / %.4f (mod 210, %llu candidates). "
                   "93.75%% / 96.875%% need c = -1 and c = 2, which require z = 2 + sqrt(c) (see 5d and 7.)",
                   r_kh30, (unsigned long long)(kh30.khashin_decided[0] + kh30.khashin_decided[1] + kh30.khashin_decided[5]),
                   r_kh210,
                   (unsigned long long)(kh210.khashin_decided[0] + kh210.khashin_decided[1] + kh210.khashin_decided[2] +
                                        kh210.khashin_decided[5])));
        // 平方数の判定は O(1) 確定のときは行わない
        report("5c. square checks only on the fallback path (Khashin cross-layer, both variants)",
               kh210.square_checks == kh210.khashin_decided[5] && kh30.square_checks == kh30.khashin_decided[5] &&
                   ko210.square_checks == ko210.khashin_decided[5] && ko30.square_checks == ko30.khashin_decided[5],
               fmt("square checks %llu / %llu (odd-prime, mod 210 / 30), %llu / %llu (original, mod 210 / 30)",
                   (unsigned long long)kh210.square_checks, (unsigned long long)kh30.square_checks,
                   (unsigned long long)ko210.square_checks, (unsigned long long)ko30.square_checks));
        report("5d. Khashin (original, z = 2 + sqrt(c) for c = -1, 2): c decided in O(1) for ~93.75% (mod 30) / ~96.875% (mod 210)",
               std::abs(r_ko30 - 0.9375) < tol && std::abs(r_ko210 - 0.96875) < tol,
               fmt("measured %.5f (mod 30) / %.5f (mod 210); mod 210 by step: c=-1 %llu, c=2 %llu, c=3 %llu, c=5 %llu, "
                   "c=7 %llu, search %llu",
                   r_ko30, r_ko210, (unsigned long long)ko210.khashin_decided[0], (unsigned long long)ko210.khashin_decided[1],
                   (unsigned long long)ko210.khashin_decided[2], (unsigned long long)ko210.khashin_decided[3],
                   (unsigned long long)ko210.khashin_decided[4], (unsigned long long)ko210.khashin_decided[5]));
    }

    // =====================================================================
    // 6. CollectMetrics = false で計測のコードが消えていること
    // =====================================================================
    {
        const long page = sysconf(_SC_PAGESIZE);
        void* mem = nullptr;
        // sigsetjmp をまたいで使う変数は volatile にする
        volatile bool ok = posix_memalign(&mem, static_cast<std::size_t>(page), static_cast<std::size_t>(page)) == 0;
        Metrics* volatile mp = ok ? new (mem) Metrics{} : nullptr;
        volatile std::uint64_t calls = 0;
        if (ok && mprotect(mem, static_cast<std::size_t>(page), PROT_READ) == 0) {
            struct sigaction sa {}, old {};
            sa.sa_handler = on_segv;
            sigemptyset(&sa.sa_mask);
            sigaction(SIGSEGV, &sa, &old);
            sigaction(SIGBUS, &sa, nullptr);
            if (sigsetjmp(g_jmp, 1) == 0) {
                for (std::uint64_t n = 1000001; n < 1060001; n += 2) {
                    const CrossLayerState s = CrossLayerState::from_n(n, true);
                    (void)is_prime_mr_det64<false>(n, mp);
                    (void)is_prime_ebpsw_std<false>(n, mp);
                    (void)is_prime_ebpsw_crosslayer<false>(n, s, *mp);
                    (void)is_prime_khashin_u64<false>(n, mp);
                    (void)is_prime_khashin_crosslayer<false>(n, s, *mp);
                    (void)is_prime_khashin_orig_u64<false>(n, mp);
                    (void)is_prime_khashin_orig_crosslayer<false>(n, s, *mp);
                    (void)is_prime_qft_u64<false>(n, kQftDefaultSeed, mp);
                    calls = calls + 8;
                }
            }
            sigaction(SIGSEGV, &old, nullptr);
            mprotect(mem, static_cast<std::size_t>(page), PROT_READ | PROT_WRITE);
        } else {
            ok = false;
        }
        // CollectMetrics = true なら書き込まれる
        bool counted = false;
        if (mp) {
            const CrossLayerState s = CrossLayerState::from_n(1000003, true);
            (void)is_prime_ebpsw_crosslayer<true>(1000003, s, *mp);
            (void)is_prime_khashin_crosslayer<true>(1000003, s, *mp);
            counted = mp->param_selections == 2 && mp->at(Stage::StrongBase2).entered == 1;
            mp->~Metrics();
        }
        std::free(mem);
        report("6. CollectMetrics=false never writes Metrics (read-only page); CollectMetrics=true does",
               ok && !g_segv && counted,
               fmt("%llu calls with Metrics on a PROT_READ page: %s; true-path counters updated: %s",
                   (unsigned long long)calls, g_segv ? "WRITE DETECTED" : "no write", counted ? "yes" : "no"));
    }

    // =====================================================================
    // 7. 仕様書の Khashin の系列（c = −1, 2, 3, …）の退化
    // =====================================================================
    {
        std::uint64_t fp = 0, checked_m1 = 0, equiv_bad = 0, fp_z2 = 0, fn_z2 = 0, checked_z2 = 0;
        std::vector<std::uint64_t> examples;
        for (std::uint64_t n = kSmallPrimeLimit + 1; n <= N1; n += 2) {
            if (is_perfect_square_u64(n)) continue;
            const std::int64_t c = spec_sequence_c(n);
            if (c == 0) continue;
            const Montgomery64 M(n);
            const bool pass = khashin_power_check(M, c);
            const bool prime = sieve[static_cast<std::size_t>(n)];
            if (pass && !prime) {
                ++fp;
                if (examples.size() < 5) examples.push_back(n);
            }
            // 同じ c で、原論文どおり c = −1, 2 では z = 2 + √c にしたとき
            const bool pass_z2 = khashin_power_check_z(M, c, khashin_orig_z_real(c));
            fp_z2 += pass_z2 && !prime;
            fn_z2 += !pass_z2 && prime;
            checked_z2 += c == -1 || c == 2;
            if (c == -1) {
                // c = −1（n ≡ 3 mod 4）では (1+i)^n ≡ 1−i ⇔ 2^{(n−1)/2} ≡ (2/n) (mod n)
                ++checked_m1;
                const std::uint64_t e = powmod_u128(2, (n - 1) / 2, n);
                const bool euler2 = jacobi_u64(2, n) == 1 ? e == 1 : e == n - 1;
                equiv_bad += pass != euler2;
            }
        }
        std::string ex;
        for (auto e : examples) ex += std::to_string(e) + " ";
        report("7. specification's Khashin sequence (c = -1, 2, 3, ...) with z = 1 + sqrt(c) degenerates to the base-2 Euler test",
               equiv_bad == 0 && fp > 0,
               fmt("with c = -1 the test equals 2^((n-1)/2) == (2/n) for all %llu cases (mismatches %llu); "
                   "that variant accepts %llu composites below 10^6, e.g. %s",
                   (unsigned long long)checked_m1, (unsigned long long)equiv_bad, (unsigned long long)fp, ex.c_str()));
        report("7b. the same sequence with z = 2 + sqrt(c) for c = -1, 2 (Khashin 2018, Def. 2.1) has no errors below 10^6",
               fp_z2 == 0 && fn_z2 == 0 && checked_z2 > 0,
               fmt("FPP %llu, FN %llu; %llu of the inputs use c = -1 or c = 2", (unsigned long long)fp_z2,
                   (unsigned long long)fn_z2, (unsigned long long)checked_z2));
    }

    std::printf("\n%s (%d failure(s), %.1f s)\n", g_failures ? "FAILED" : "ALL PASSED", g_failures, total.elapsed_s());
    return g_failures ? 1 : 0;
}
