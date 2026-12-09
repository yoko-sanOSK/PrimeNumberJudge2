// bench_u64.cpp
//
// Phase 3：64bit 域の「前段フィルタ × 後段判定法」の全組み合わせのベンチマーク（論文 5.1 節用）
//
//   ワークロード
//     A：[11, nmax] の連続走査（既定 nmax = 10^7、--nmax で変更）
//     B：[2^64 − span, 2^64 − 1] の連続走査（既定 span = 10^7、--bspan で変更）
//     C：2^64 直下の素数 cprimes 個（既定 10^5、--cprimes）に対する後段だけのレイテンシ。
//        層間連携版の CrossLayerState は計測の外で用意する（パイプラインでは前段がついでに作るため）
//     D：[2^32 − span, 2^32 − 1] の連続走査（既定 span = 10^7、--dspan で変更）。B と同じく基準は
//        nibble_mod210 + mr_det7 で求め、A と同じ独立な篩（区間篩）とも照合する
//   前段：odd_only / trial_div_30 / trial_div_210 / trial_div_small_B（B = 13, 31, 53, 149）/
//         nibble_mod30 / nibble_mod210
//   後段：mr_base2 / mr_det7 / ebpsw_std / ebpsw_cross / khashin_std / khashin_cross /
//         khashin_orig_std / khashin_orig_cross（Khashin の原論文版。c = −1, 2 で z = 2 + √c）/ qft_1round
//         （*_cross は CrossLayerState を作る nibble_mod30 / nibble_mod210 とだけ組み合わせる）
//
//   計測：組み合わせごとに、前段と後段をテンプレートで個別にコンパイルしたループを
//         ウォームアップ 1 回 → trials 回（CollectMetrics = false）計測する。
//         計数（ヤコビ記号の呼び出し回数など）は、計測と別に CollectMetrics = true で 1 回だけ走らせて集める。
//   検査：mr_base2 以外の全組み合わせで、素数の個数と XOR チェックサムが一致すること
//         （ワークロード A は独立な篩とも照合）。mr_base2（底 2 のみ）は擬素数を通すので、
//         通過した数を mr_det7 で確かめて偽陽性の数を数え、素数を 1 つも落としていないことを確かめる。
//         満たさなければ終了コード 1。
//
//   ./bench_u64 [--workload A|B|C|D|all] [--trials 7] [--out results/bench_u64.csv]
//               [--nmax 1e7] [--bspan 1e7] [--cprimes 100000] [--dspan 1e7]
//   （--workload は A,D のようにカンマ区切りでも指定できる。all は A, B, C, D）

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/csv_writer.hpp"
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

[[noreturn]] void die(const std::string& msg) {
    std::fprintf(stderr, "ERROR: %s\n", msg.c_str());
    std::exit(1);
}

std::string fmt(const char* f, auto... a) {
    char buf[512];
    std::snprintf(buf, sizeof buf, f, a...);
    return buf;
}

std::uint64_t parse_u64_sci(const std::string& s) {  // 1e7 も可
    const auto e = s.find_first_of("eE");
    if (e == std::string::npos) return std::stoull(s);
    std::uint64_t v = std::stoull(s.substr(0, e));
    for (int i = std::stoi(s.substr(e + 1)); i > 0; --i) v *= 10;
    return v;
}

// ===========================================================================
// 前段
// ===========================================================================

enum class Pre : std::uint8_t { OddOnly, TD30, TD210, TDB13, TDB31, TDB53, TDB149, Nib30, Nib210 };
constexpr std::array<Pre, 9> kAllPre = {Pre::OddOnly, Pre::TD30, Pre::TD210, Pre::TDB13, Pre::TDB31,
                                        Pre::TDB53,   Pre::TDB149, Pre::Nib30, Pre::Nib210};

constexpr const char* pre_name(Pre p) {
    switch (p) {
        case Pre::OddOnly: return "odd_only";
        case Pre::TD30: return "trial_div_30";
        case Pre::TD210: return "trial_div_210";
        case Pre::TDB13:
        case Pre::TDB31:
        case Pre::TDB53:
        case Pre::TDB149: return "trial_div_small_B";
        case Pre::Nib30: return "nibble_mod30";
        case Pre::Nib210: return "nibble_mod210";
    }
    return "?";
}
constexpr std::uint64_t pre_bound(Pre p) {
    switch (p) {
        case Pre::TD30: return 5;
        case Pre::TD210: return 7;
        case Pre::TDB13: return 13;
        case Pre::TDB31: return 31;
        case Pre::TDB53: return 53;
        case Pre::TDB149: return 149;
        case Pre::Nib30: return 5;
        case Pre::Nib210: return 7;
        default: return 2;
    }
}
constexpr bool pre_has_state(Pre p) { return p == Pre::Nib30 || p == Pre::Nib210; }

// B 以下の奇素数（コンパイル時の定数）
template <std::uint64_t B>
constexpr auto odd_primes_upto() {
    constexpr std::size_t count = [] {
        std::size_t c = 0;
        for (std::uint64_t n = 3; n <= B; n += 2) {
            bool p = true;
            for (std::uint64_t d = 3; d * d <= n; d += 2)
                if (n % d == 0) p = false;
            c += p;
        }
        return c;
    }();
    std::array<std::uint64_t, count> a{};
    std::size_t i = 0;
    for (std::uint64_t n = 3; n <= B; n += 2) {
        bool p = true;
        for (std::uint64_t d = 3; d * d <= n; d += 2)
            if (n % d == 0) p = false;
        if (p) a[i++] = n;
    }
    return a;
}

// 定数の素数で割る試し割り（コンパイラが割り算を乗算に置き換えられる最も速い形）。n == p は通す
template <std::uint64_t B, std::size_t... I>
constexpr bool td_fold(std::uint64_t n, std::index_sequence<I...>) {
    constexpr auto P = odd_primes_upto<B>();
    return ((n % P[I] != 0 || n == P[I]) && ...);
}
template <std::uint64_t B>
constexpr bool passes_td(std::uint64_t n) {
    return td_fold<B>(n, std::make_index_sequence<odd_primes_upto<B>().size()>{});
}

// [lo, hi]（lo ≥ 11）の候補を昇順に f(n, state) へ。state はニブル前段のときだけ意味を持つ
template <Pre P, class F>
void scan(std::uint64_t lo, std::uint64_t hi, F&& f) {
    if constexpr (P == Pre::Nib30) {
        for_each_candidate_mod30(lo, hi, f);
    } else if constexpr (P == Pre::Nib210) {
        for_each_candidate_mod210(lo, hi, f);
    } else {
        static constexpr CrossLayerState kNoState{};
        for (std::uint64_t n = lo | 1; n <= hi; n += 2) {
            bool pass;
            if constexpr (P == Pre::OddOnly) pass = true;
            else if constexpr (P == Pre::TD30) pass = n % 3 != 0 && n % 5 != 0;
            else if constexpr (P == Pre::TD210) pass = n % 3 != 0 && n % 5 != 0 && n % 7 != 0;
            else pass = passes_td<pre_bound(P)>(n);
            if (pass) f(n, kNoState);
            if (hi - n < 2) break;  // 2^64 − 1 であふれない
        }
    }
}

// 前段を通る割合の理論値（全整数に対して）
double pre_survival_theory(Pre p) {
    double r = 0.5;
    const std::uint64_t B = pre_bound(p);
    for (std::uint64_t q = 3; q <= B; q += 2) {
        bool prime = true;
        for (std::uint64_t d = 3; d * d <= q; d += 2)
            if (q % d == 0) prime = false;
        if (prime) r *= 1.0 - 1.0 / static_cast<double>(q);
    }
    return r;
}

// ===========================================================================
// 後段
// ===========================================================================

enum class Back : std::uint8_t { MrBase2, MrDet7, EbpswStd, EbpswCross, KhashinStd, KhashinCross, KhashinOrigStd, KhashinOrigCross, Qft };
constexpr std::array<Back, 9> kAllBack = {Back::MrBase2,        Back::MrDet7,          Back::EbpswStd,
                                          Back::EbpswCross,     Back::KhashinStd,      Back::KhashinCross,
                                          Back::KhashinOrigStd, Back::KhashinOrigCross, Back::Qft};
constexpr const char* back_name(Back b) {
    switch (b) {
        case Back::MrBase2: return "mr_base2";
        case Back::MrDet7: return "mr_det7";
        case Back::EbpswStd: return "ebpsw_std";
        case Back::EbpswCross: return "ebpsw_cross";
        case Back::KhashinStd: return "khashin_std";
        case Back::KhashinCross: return "khashin_cross";
        case Back::KhashinOrigStd: return "khashin_orig_std";
        case Back::KhashinOrigCross: return "khashin_orig_cross";
        case Back::Qft: return "qft_1round";
    }
    return "?";
}
constexpr bool back_is_cross(Back b) { return b == Back::EbpswCross || b == Back::KhashinCross || b == Back::KhashinOrigCross; }
constexpr bool back_uses_jacobi(Back b) { return b != Back::MrBase2 && b != Back::MrDet7; }
// 層間連携版と比べる標準版
constexpr Back back_std_of(Back b) {
    return b == Back::EbpswCross ? Back::EbpswStd : b == Back::KhashinOrigCross ? Back::KhashinOrigStd : Back::KhashinStd;
}
// Khashin の O(1) 確定の回数（奇素数版は [0]〜[2]、原論文版は [0]〜[4] を使う。使わない添字は 0）
inline std::uint64_t khashin_o1(const Metrics& m) {
    return m.khashin_decided[0] + m.khashin_decided[1] + m.khashin_decided[2] + m.khashin_decided[3] + m.khashin_decided[4];
}

template <Back B, bool C>
inline bool test(std::uint64_t n, const CrossLayerState& st, Metrics& m) {
    if constexpr (B == Back::MrBase2) {
        if (n < kSmallPrimeLimit) return is_small_prime(n);
        if ((n & 1) == 0) return false;
        const bool ok = mr_single_base(n, 2, Montgomery64(n));
        if constexpr (C) m.record(Stage::StrongBase2, !ok);
        return ok;
    } else if constexpr (B == Back::MrDet7) {
        return is_prime_mr_det64<C>(n, &m);
    } else if constexpr (B == Back::EbpswStd) {
        return is_prime_ebpsw_std<C>(n, &m);
    } else if constexpr (B == Back::EbpswCross) {
        return is_prime_ebpsw_crosslayer<C>(n, st, m);
    } else if constexpr (B == Back::KhashinStd) {
        return is_prime_khashin_u64<C>(n, &m);
    } else if constexpr (B == Back::KhashinCross) {
        return is_prime_khashin_crosslayer<C>(n, st, m);
    } else if constexpr (B == Back::KhashinOrigStd) {
        return is_prime_khashin_orig_u64<C>(n, &m);
    } else if constexpr (B == Back::KhashinOrigCross) {
        return is_prime_khashin_orig_crosslayer<C>(n, st, m);
    } else {
        return is_prime_qft_u64<C>(n, kQftDefaultSeed, &m);
    }
}

// ===========================================================================
// 1 回の実行
// ===========================================================================

struct RunResult {
    std::uint64_t l0_passed = 0, primes = 0, checksum = 0;
    std::uint64_t false_positives = 0;  // mr_base2 の計数パスでだけ数える
};

template <Pre P, Back B, bool C>
[[gnu::noinline]] RunResult run_scan(std::uint64_t lo, std::uint64_t hi, Metrics& m) {
    RunResult r;
    scan<P>(lo, hi, [&](std::uint64_t n, const CrossLayerState& st) {
        ++r.l0_passed;
        if (test<B, C>(n, st, m)) {
            ++r.primes;
            r.checksum ^= n;
            if constexpr (C && B == Back::MrBase2) r.false_positives += !is_prime_mr_det64(n);
        }
    });
    return r;
}

template <Back B, bool C>
[[gnu::noinline]] RunResult run_list(const std::vector<std::uint64_t>& ns, const std::vector<CrossLayerState>& sts,
                                     Metrics& m) {
    RunResult r;
    for (std::size_t i = 0; i < ns.size(); ++i) {
        ++r.l0_passed;
        if (test<B, C>(ns[i], sts[i], m)) {
            ++r.primes;
            r.checksum ^= ns[i];
            if constexpr (C && B == Back::MrBase2) r.false_positives += !is_prime_mr_det64(ns[i]);
        }
    }
    return r;
}

// 実行時の (Pre, Back) をテンプレートに振り分ける
template <class F>
void dispatch_pre(Pre p, F&& f) {
    switch (p) {
        case Pre::OddOnly: f(std::integral_constant<Pre, Pre::OddOnly>{}); break;
        case Pre::TD30: f(std::integral_constant<Pre, Pre::TD30>{}); break;
        case Pre::TD210: f(std::integral_constant<Pre, Pre::TD210>{}); break;
        case Pre::TDB13: f(std::integral_constant<Pre, Pre::TDB13>{}); break;
        case Pre::TDB31: f(std::integral_constant<Pre, Pre::TDB31>{}); break;
        case Pre::TDB53: f(std::integral_constant<Pre, Pre::TDB53>{}); break;
        case Pre::TDB149: f(std::integral_constant<Pre, Pre::TDB149>{}); break;
        case Pre::Nib30: f(std::integral_constant<Pre, Pre::Nib30>{}); break;
        case Pre::Nib210: f(std::integral_constant<Pre, Pre::Nib210>{}); break;
    }
}
template <class F>
void dispatch_back(Back b, F&& f) {
    switch (b) {
        case Back::MrBase2: f(std::integral_constant<Back, Back::MrBase2>{}); break;
        case Back::MrDet7: f(std::integral_constant<Back, Back::MrDet7>{}); break;
        case Back::EbpswStd: f(std::integral_constant<Back, Back::EbpswStd>{}); break;
        case Back::EbpswCross: f(std::integral_constant<Back, Back::EbpswCross>{}); break;
        case Back::KhashinStd: f(std::integral_constant<Back, Back::KhashinStd>{}); break;
        case Back::KhashinCross: f(std::integral_constant<Back, Back::KhashinCross>{}); break;
        case Back::KhashinOrigStd: f(std::integral_constant<Back, Back::KhashinOrigStd>{}); break;
        case Back::KhashinOrigCross: f(std::integral_constant<Back, Back::KhashinOrigCross>{}); break;
        case Back::Qft: f(std::integral_constant<Back, Back::Qft>{}); break;
    }
}

// 対数積分による素数密度の理論値：(Li(hi) − Li(lo)) / (hi − lo + 1)
double prime_density_theory(std::uint64_t lo, std::uint64_t hi) {
    const double a = std::log(static_cast<double>(lo)), b = std::log(static_cast<double>(hi));
    const int steps = 20000;  // ∫ e^u / u du（u = ln t）をシンプソン法で
    const double h = (b - a) / steps;
    double s = 0;
    for (int i = 0; i <= steps; ++i) {
        const double u = a + h * i;
        const double w = (i == 0 || i == steps) ? 1 : (i % 2 ? 4 : 2);
        s += w * std::exp(u) / u;
    }
    const double li = (b > a) ? s * h / 3 : 0.0;
    return li / (static_cast<double>(hi - lo) + 1.0);
}

// ===========================================================================
// 計測と出力
// ===========================================================================

struct Row {
    std::string workload, prefilter, backend, state;
    std::uint64_t B = 0, lo = 0, hi = 0, integers = 0;
    Summary time_ms;
    RunResult res;
    Metrics metrics;
    bool agrees = false;
    double precision = 0, precision_theory = 0;
    double jacobi_skip_rate = std::numeric_limits<double>::quiet_NaN();  // ヤコビ記号を使わない後段では NaN
    double param_o1_rate = std::numeric_limits<double>::quiet_NaN();
};

struct Ctx {
    int trials = 7;
    CsvWriter* csv = nullptr;
    bool failed = false;
};

void write_row(Ctx& ctx, const Row& r) {
    const double med = r.time_ms.median;
    const auto& mt = r.metrics;
    const std::uint64_t skipped = mt.jacobi_skipped_d5 + mt.jacobi_skipped_d7 + mt.jacobi_skipped_d9;
    ctx.csv->write_row(r.workload, r.lo, r.hi, r.integers, r.prefilter, r.B, r.backend, r.state, ctx.trials, med,
                       r.time_ms.p75 - r.time_ms.p25, r.time_ms.mean, r.time_ms.min,
                       med * 1e6 / static_cast<double>(r.integers),
                       r.res.primes ? med * 1e6 / static_cast<double>(r.res.primes) : 0.0, r.res.primes, r.res.checksum,
                       r.agrees, r.res.l0_passed, static_cast<double>(r.res.l0_passed) / static_cast<double>(r.integers),
                       r.precision, r.precision_theory, r.res.false_positives, mt.jacobi_calls, skipped,
                       r.jacobi_skip_rate, r.param_o1_rate, mt.param_selections, mt.square_checks,
                       mt.at(Stage::StrongBase2).entered, mt.at(Stage::StrongBase2).rejected);
    std::printf("  %-6s %-18s B=%-4llu %-14s %-8s %11.3f ms (IQR %8.3f)  %8.3f ns/int  primes=%llu l0=%llu%s%s%s\n",
                r.workload.c_str(), r.prefilter.c_str(), (unsigned long long)r.B, r.backend.c_str(), r.state.c_str(), med,
                r.time_ms.p75 - r.time_ms.p25, med * 1e6 / static_cast<double>(r.integers), (unsigned long long)r.res.primes,
                (unsigned long long)r.res.l0_passed,
                r.res.false_positives ? fmt(" FP=%llu", (unsigned long long)r.res.false_positives).c_str() : "",
                r.jacobi_skip_rate > 0 ? fmt(" jacobi_cut=%.1f%%", 100 * r.jacobi_skip_rate).c_str() : "",
                r.agrees ? "" : "  <== MISMATCH");
    std::fflush(stdout);
}

template <class RunFast, class RunCount>
Row measure_combo(Ctx& ctx, RunFast&& fast, RunCount&& count) {
    Row row;
    (void)fast();  // ウォームアップ
    std::vector<double> ms;
    RunResult last;
    for (int t = 0; t < ctx.trials; ++t) {
        Stopwatch sw;
        last = fast();
        ms.push_back(sw.elapsed_ms());
        do_not_optimize(last);
    }
    row.time_ms = summarize(ms);
    // 計数は別の 1 回（CollectMetrics = true）
    const RunResult counted = count(row.metrics);
    row.res = last;
    row.res.false_positives = counted.false_positives;
    if (counted.primes != last.primes || counted.checksum != last.checksum)
        die("CollectMetrics=true and =false runs disagree");  // 計測計装が結果を変えていないこと
    return row;
}

// ワークロード A / B：連続走査
void run_scan_workload(Ctx& ctx, const std::string& wname, std::uint64_t lo, std::uint64_t hi, bool have_ref,
                       std::uint64_t ref_primes, std::uint64_t ref_xor) {
    const std::uint64_t integers = hi - lo + 1;
    const double density = prime_density_theory(lo, hi);
    std::printf("\n== workload %s: [%llu, %llu] (%llu integers, theoretical prime density %.5f) ==\n", wname.c_str(),
                (unsigned long long)lo, (unsigned long long)hi, (unsigned long long)integers, density);
    if (!have_ref) {  // 基準：計測の前に nibble_mod210 + mr_det7 で求める（mr_base2 の行より先に要るため）
        Metrics dummy;
        const RunResult ref = run_scan<Pre::Nib210, Back::MrDet7, false>(lo, hi, dummy);
        ref_primes = ref.primes;
        ref_xor = ref.checksum;
        have_ref = true;
    }
    std::printf("reference: %llu primes, XOR checksum 0x%016llx\n", (unsigned long long)ref_primes,
                (unsigned long long)ref_xor);
    std::map<std::pair<Pre, Back>, Metrics> std_metrics;
    for (Pre p : kAllPre) {
        for (Back b : kAllBack) {
            if (back_is_cross(b) && !pre_has_state(p)) continue;  // 層間連携版はニブル前段とだけ
            Row row;
            dispatch_pre(p, [&](auto pt) {
                dispatch_back(b, [&](auto bt) {
                    constexpr Pre P = decltype(pt)::value;
                    constexpr Back BB = decltype(bt)::value;
                    row = measure_combo(
                        ctx,
                        [&] {
                            Metrics dummy;
                            return run_scan<P, BB, false>(lo, hi, dummy);
                        },
                        [&](Metrics& m) { return run_scan<P, BB, true>(lo, hi, m); });
                });
            });
            row.workload = wname;
            row.prefilter = pre_name(p);
            row.B = pre_bound(p);
            row.backend = back_name(b);
            row.state = back_is_cross(b) ? (p == Pre::Nib210 ? "mod210" : "mod30") : "-";
            row.lo = lo;
            row.hi = hi;
            row.integers = integers;
            if (b == Back::MrBase2) {
                // 擬素数を通すので、偽陽性を引けば素数の個数が一致し（FN = 0）、偽陽性があればチェックサムは変わる
                row.agrees = row.res.primes - row.res.false_positives == ref_primes &&
                             (row.res.false_positives > 0 || row.res.checksum == ref_xor);
            } else {
                row.agrees = row.res.primes == ref_primes && row.res.checksum == ref_xor;
            }
            row.precision = static_cast<double>(ref_primes) / static_cast<double>(row.res.l0_passed);
            row.precision_theory = density / pre_survival_theory(p);
            if (back_uses_jacobi(b)) {
                if (back_is_cross(b)) {
                    const Metrics& sm = std_metrics[{p, back_std_of(b)}];
                    row.jacobi_skip_rate = sm.jacobi_calls
                                               ? 1.0 - static_cast<double>(row.metrics.jacobi_calls) /
                                                           static_cast<double>(sm.jacobi_calls)
                                               : 0.0;
                    const std::uint64_t o1 = b == Back::EbpswCross
                                                 ? row.metrics.jacobi_skipped_d5 + row.metrics.jacobi_skipped_d7
                                                 : khashin_o1(row.metrics);
                    row.param_o1_rate = row.metrics.param_selections
                                            ? static_cast<double>(o1) / static_cast<double>(row.metrics.param_selections)
                                            : 0.0;
                } else {
                    row.jacobi_skip_rate = 0.0;
                    std_metrics[{p, b}] = row.metrics;
                }
            }
            if (!row.agrees) ctx.failed = true;
            write_row(ctx, row);
        }
    }
}

// ワークロード C：2^64 直下の素数のリスト
void run_list_workload(Ctx& ctx, std::uint64_t count) {
    const std::uint64_t top = ~std::uint64_t{0};
    std::vector<std::uint64_t> primes;
    for (std::uint64_t span = count * 60;; span *= 2) {  // 素数の密度は約 1/44
        primes.clear();
        for_each_candidate_mod210(top - span + 1, top, [&](std::uint64_t n, const CrossLayerState&) {
            if (is_prime_mr_det64(n)) primes.push_back(n);
        });
        if (primes.size() >= count) break;
    }
    primes.erase(primes.begin(), primes.end() - static_cast<std::ptrdiff_t>(count));  // 2^64 に近い count 個
    std::uint64_t ref_xor = 0;
    for (auto p : primes) ref_xor ^= p;
    std::vector<CrossLayerState> s30(count), s210(count), none(count);
    for (std::size_t i = 0; i < count; ++i) {
        s30[i] = CrossLayerState::from_n(primes[i], false);
        s210[i] = CrossLayerState::from_n(primes[i], true);
    }
    std::printf("\n== workload C: %llu primes in [%llu, %llu] (backend latency only; states prepared outside timing) ==\n",
                (unsigned long long)count, (unsigned long long)primes.front(), (unsigned long long)primes.back());

    std::map<Back, Metrics> std_metrics;
    struct Case {
        Back b;
        const char* state;
        const std::vector<CrossLayerState>* sts;
    };
    std::vector<Case> cases;
    for (Back b : kAllBack) {
        if (back_is_cross(b)) {
            cases.push_back({b, "mod30", &s30});
            cases.push_back({b, "mod210", &s210});
        } else {
            cases.push_back({b, "-", &none});
        }
    }
    for (const Case& cs : cases) {
        Row row;
        dispatch_back(cs.b, [&](auto bt) {
            constexpr Back BB = decltype(bt)::value;
            row = measure_combo(
                ctx,
                [&] {
                    Metrics dummy;
                    return run_list<BB, false>(primes, *cs.sts, dummy);
                },
                [&](Metrics& m) { return run_list<BB, true>(primes, *cs.sts, m); });
        });
        row.workload = "C";
        row.prefilter = "none(prime_list)";
        row.backend = back_name(cs.b);
        row.state = cs.state;
        row.lo = primes.front();
        row.hi = primes.back();
        row.integers = count;
        row.agrees = row.res.primes == count && row.res.checksum == ref_xor && row.res.false_positives == 0;
        row.precision = 1.0;
        row.precision_theory = 1.0;
        if (back_uses_jacobi(cs.b)) {
            if (back_is_cross(cs.b)) {
                const Metrics& sm = std_metrics[back_std_of(cs.b)];
                row.jacobi_skip_rate =
                    sm.jacobi_calls ? 1.0 - static_cast<double>(row.metrics.jacobi_calls) / static_cast<double>(sm.jacobi_calls)
                                    : 0.0;
                const std::uint64_t o1 = cs.b == Back::EbpswCross
                                             ? row.metrics.jacobi_skipped_d5 + row.metrics.jacobi_skipped_d7
                                             : khashin_o1(row.metrics);
                row.param_o1_rate = row.metrics.param_selections
                                        ? static_cast<double>(o1) / static_cast<double>(row.metrics.param_selections)
                                        : 0.0;
            } else {
                row.jacobi_skip_rate = 0.0;
                std_metrics[cs.b] = row.metrics;
            }
        }
        if (!row.agrees) ctx.failed = true;
        write_row(ctx, row);
    }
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
    auto extra = [&](const char* k, const char* def) {
        const std::string* v = cfg.find_extra(k);
        return v ? *v : std::string(def);
    };
    const std::string workload = extra("workload", "all");
    const std::string out = cfg.output_csv.empty() ? extra("out", "results/bench_u64.csv") : cfg.output_csv;
    Ctx ctx;
    ctx.trials = std::stoi(extra("trials", "7"));
    const std::uint64_t nmax = parse_u64_sci(extra("nmax", "10000000"));
    const std::uint64_t bspan = parse_u64_sci(extra("bspan", "10000000"));
    const std::uint64_t cprimes = parse_u64_sci(extra("cprimes", "100000"));
    const std::uint64_t dspan = parse_u64_sci(extra("dspan", "10000000"));
    if (ctx.trials < 1) die("--trials must be >= 1");
    if (nmax < 1000) die("--nmax must be >= 1000");
    if (dspan < 1000 || dspan > (std::uint64_t{1} << 31)) die("--dspan must be in [1000, 2^31]");
    // --workload：A, B, C, D, all、または A,D のようなカンマ区切り
    std::set<std::string> wls;
    {
        std::stringstream ss(workload);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (tok == "all") {
                wls.insert({"A", "B", "C", "D"});
            } else if (tok == "A" || tok == "B" || tok == "C" || tok == "D") {
                wls.insert(tok);
            } else {
                die("--workload must be A, B, C, D, all, or a comma-separated list of them");
            }
        }
        if (wls.empty()) die("--workload must not be empty");
    }
    auto want = [&](const char* w) { return wls.count(w) > 0; };

    CsvWriter csv(out, {"workload",        "lo",           "hi",
                        "integers",        "prefilter",    "B",
                        "backend",         "state",        "trials",
                        "median_ms",       "iqr_ms",       "mean_ms",
                        "min_ms",          "ns_per_int",   "ns_per_prime",
                        "total_primes",    "checksum_xor", "agrees",
                        "l0_passed",       "l0_pass_rate", "precision",
                        "precision_theory", "false_positives", "jacobi_calls",
                        "jacobi_skipped",  "jacobi_skip_rate", "param_o1_rate",
                        "param_selections", "square_checks", "sprp2_entered",
                        "sprp2_rejected"});
    ctx.csv = &csv;
    std::printf("bench_u64: workload=%s trials=%d (+1 warm-up, +1 counting run with CollectMetrics=true) out=%s\n",
                workload.c_str(), ctx.trials, out.c_str());
#ifdef PR_BUILD_FLAGS
    std::printf("build: %s [%s] %s\n", PR_BUILD_TYPE, PR_BUILD_FLAGS, PR_COMPILER_ID);
#endif
    Stopwatch total;

    if (want("A")) {
        // 独立な篩で基準を作る
        const std::vector<bool> sieve = build_full_sieve(nmax);
        std::uint64_t cnt = 0, x = 0;
        for (std::uint64_t n = 11; n <= nmax; ++n)
            if (sieve[static_cast<std::size_t>(n)]) {
                ++cnt;
                x ^= n;
            }
        run_scan_workload(ctx, "A", 11, nmax, true, cnt, x);
    }
    if (want("B")) {
        const std::uint64_t top = ~std::uint64_t{0};
        run_scan_workload(ctx, "B", top - bspan + 1, top, false, 0, 0);
    }
    if (want("C")) run_list_workload(ctx, cprimes);
    if (want("D")) {
        // 2^32 直下。独立な区間篩（√(2^32) = 65536 までの素数で消す）で基準を作る
        const std::uint64_t hi = (std::uint64_t{1} << 32) - 1, lo = hi - dspan + 1;
        std::vector<std::uint8_t> is_p(static_cast<std::size_t>(dspan), 1);
        for (std::uint64_t p = 2; p * p <= hi; ++p) {
            bool pp = true;
            for (std::uint64_t d = 2; d * d <= p; ++d)
                if (p % d == 0) {
                    pp = false;
                    break;
                }
            if (!pp) continue;
            for (std::uint64_t m = (lo + p - 1) / p * p; m <= hi; m += p) is_p[static_cast<std::size_t>(m - lo)] = 0;
        }
        std::uint64_t cnt = 0, x = 0;
        for (std::uint64_t n = lo; n <= hi; ++n)
            if (is_p[static_cast<std::size_t>(n - lo)]) {
                ++cnt;
                x ^= n;
            }
        run_scan_workload(ctx, "D", lo, hi, true, cnt, x);
    }

    csv.close();
    std::printf("\n%s; wrote %s (%.1f s)\n",
                ctx.failed ? "FAILED: prime counts / checksums differ between combinations"
                           : "all combinations agree on the prime count and XOR checksum",
                out.c_str(), total.elapsed_s());
    return ctx.failed ? 1 : 0;
}
