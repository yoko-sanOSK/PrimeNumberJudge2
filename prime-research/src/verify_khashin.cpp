// verify_khashin.cpp
//
// Khashin の Frobenius テストの全数検証：区間 [lo, hi] の奇数をすべて判定し、独立な区間篩と照合する
//
//   判定する定義（u64/khashin64.hpp）
//     odd   : 奇素数版（Khashin 2013, Def. 1.1）。c は (c/n) = −1 となる最小の奇素数、z = 1 + √c
//     orig  : 原論文版（Khashin 2018/2020, Def. 2.1）。c は −1, 2, 3, 5, 7, … の最初、z = 2 + √c（c = −1, 2）
//     orig_cross210 : 原論文版の層間連携版（法 210 の状態。2, 3, 5, 7 の倍数は前段で落ちるので、それ以外だけ）
//   数えるもの
//     FPP（合成数なのに素数と判定した数。Frobenius 擬素数）と FN（素数なのに合成数と判定した数）。
//     どちらも 0 であることを要求する（1 つでもあれば終了コード 1。例を最大 20 個表示する）。
//     層間連携版は、標準版と c が一致すること（select_khashin_c_orig_* の一致）も確かめる。
//
//   ./verify_khashin [--lo 3] [--hi 2^32] [--threads 0（= ハードウェアの並列数）] [--chunk 2^22] [--quick]
//     --hi は 2^40 まで。--quick は [3, 10^7]
//     数値は 1e9、2^32 のような書き方も受け付ける
//
//   実行時間の目安：1 整数あたり 2 定義 × 約 0.15〜0.3 µs。[3, 2^32] は 4 スレッドで数分〜十数分

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "common/timer.hpp"
#include "common/types.hpp"
#include "u64/bpsw64.hpp"
#include "u64/khashin64.hpp"
#include "u64/sieve_nibble.hpp"

using namespace prime_research;

namespace {

[[noreturn]] void die(const std::string& m) {
    std::fprintf(stderr, "verify_khashin: %s\n", m.c_str());
    std::exit(2);
}

// 1e9、2^32、12345 を受け付ける
std::uint64_t parse_num(const std::string& s) {
    if (const auto p = s.find('^'); p != std::string::npos) {
        const std::uint64_t b = std::stoull(s.substr(0, p));
        const int e = std::stoi(s.substr(p + 1));
        std::uint64_t v = 1;
        for (int i = 0; i < e; ++i) v *= b;
        return v;
    }
    if (const auto p = s.find_first_of("eE"); p != std::string::npos) {
        std::uint64_t v = std::stoull(s.substr(0, p));
        for (int i = std::stoi(s.substr(p + 1)); i > 0; --i) v *= 10;
        return v;
    }
    return std::stoull(s);
}

struct Tally {
    std::uint64_t tested = 0, primes = 0;
    std::uint64_t fpp_odd = 0, fn_odd = 0, fpp_orig = 0, fn_orig = 0, fpp_cross = 0, fn_cross = 0, param_mismatch = 0;
    std::uint64_t cross_tested = 0;
    std::array<std::uint64_t, 6> c_hist{};  // 原論文版で選ばれた c：[0] −1, [1] 2, [2] 3, [3] 5, [4] 7, [5] それ以外
    void add(const Tally& o) {
        tested += o.tested, primes += o.primes;
        fpp_odd += o.fpp_odd, fn_odd += o.fn_odd, fpp_orig += o.fpp_orig, fn_orig += o.fn_orig;
        fpp_cross += o.fpp_cross, fn_cross += o.fn_cross, param_mismatch += o.param_mismatch;
        cross_tested += o.cross_tested;
        for (std::size_t i = 0; i < c_hist.size(); ++i) c_hist[i] += o.c_hist[i];
    }
};

}  // namespace

int main(int argc, char** argv) {
    std::uint64_t lo = 3, hi = std::uint64_t{1} << 32, chunk = std::uint64_t{1} << 22;
    unsigned threads = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> std::string {
            if (const auto eq = a.find('='); eq != std::string::npos) return a.substr(eq + 1);
            if (i + 1 >= argc) die("missing value for " + a);
            return argv[++i];
        };
        if (a == "--quick") {
            lo = 3, hi = 10000000;
        } else if (a.rfind("--lo", 0) == 0) {
            lo = parse_num(val());
        } else if (a.rfind("--hi", 0) == 0) {
            hi = parse_num(val());
        } else if (a.rfind("--threads", 0) == 0) {
            threads = static_cast<unsigned>(std::stoul(val()));
        } else if (a.rfind("--chunk", 0) == 0) {
            chunk = parse_num(val());
        } else {
            die("unknown argument " + a + " (use --lo, --hi, --threads, --chunk, --quick)");
        }
    }
    if (hi > (std::uint64_t{1} << 40)) die("--hi must be at most 2^40");
    if (lo < 3) lo = 3;
    if (lo > hi) die("--lo must not exceed --hi");
    if (chunk < 4096) chunk = 4096;
    chunk &= ~std::uint64_t{1};
    if (threads == 0) threads = std::max(1u, std::thread::hardware_concurrency());

    // 区間篩の素数（√hi 以下）
    const std::vector<std::uint64_t> base = small_odd_primes(isqrt_u64(hi) + 1);
    std::printf("verify_khashin: [%llu, %llu], %u threads, chunk %llu, %zu sieving primes\n", (unsigned long long)lo,
                (unsigned long long)hi, threads, (unsigned long long)chunk, base.size());
    std::fflush(stdout);

    std::atomic<std::uint64_t> next{lo};
    std::mutex mu;
    Tally total;
    std::vector<std::string> examples;
    Stopwatch sw;
    std::atomic<std::uint64_t> done_numbers{0};

    auto worker = [&] {
        std::vector<std::uint8_t> is_p;
        Metrics sink;
        for (;;) {
            const std::uint64_t a = next.fetch_add(chunk);
            if (a > hi) break;
            const std::uint64_t b = std::min(hi, a + chunk - 1);
            // [a, b] の区間篩（is_p[i] ⇔ a + i が素数）
            is_p.assign(static_cast<std::size_t>(b - a + 1), 1);
            for (std::uint64_t i = a; i <= std::min<std::uint64_t>(b, 1); ++i) is_p[static_cast<std::size_t>(i - a)] = 0;
            for (std::uint64_t m = (a + 1) / 2 * 2; m <= b; m += 2)
                if (m != 2) is_p[static_cast<std::size_t>(m - a)] = 0;
            for (std::uint64_t p : base) {
                if (p * p > b) break;
                std::uint64_t m = std::max(p * p, (a + p - 1) / p * p);
                for (; m <= b; m += p) is_p[static_cast<std::size_t>(m - a)] = 0;
            }
            Tally t;
            std::vector<std::string> ex;
            for (std::uint64_t n = a | 1; n <= b; n += 2) {
                const bool prime = is_p[static_cast<std::size_t>(n - a)] != 0;
                ++t.tested;
                t.primes += prime;
                const bool r_odd = is_prime_khashin_u64(n);
                const bool r_orig = is_prime_khashin_orig_u64(n);
                if (r_odd && !prime) {
                    ++t.fpp_odd;
                    if (ex.size() < 20) ex.push_back("odd-prime variant FPP " + std::to_string(n));
                }
                if (!r_odd && prime) ++t.fn_odd;
                if (r_orig && !prime) {
                    ++t.fpp_orig;
                    if (ex.size() < 20) ex.push_back("original variant FPP " + std::to_string(n));
                }
                if (!r_orig && prime) ++t.fn_orig;
                if (n >= kSmallPrimeLimit) {
                    const KhashinSelection s = select_khashin_c_orig_std(n);
                    if (s.status == ParamStatus::Found) {
                        const std::int64_t c = s.c;
                        ++t.c_hist[c == -1 ? 0 : c == 2 ? 1 : c == 3 ? 2 : c == 5 ? 3 : c == 7 ? 4 : 5];
                    }
                    const std::uint64_t r = n % 10;
                    if (r == 1 || r == 3 || r == 7 || r == 9) {
                        const CrossLayerState st = CrossLayerState::from_n(n, true);
                        if (crosslayer_residues_admissible(st)) {
                            ++t.cross_tested;
                            const KhashinSelection x = select_khashin_c_orig_crosslayer(n, st, sink);
                            if (!(x == s)) ++t.param_mismatch;
                            const bool r_x = is_prime_khashin_orig_crosslayer(n, st, sink);
                            if (r_x && !prime) ++t.fpp_cross;
                            if (!r_x && prime) ++t.fn_cross;
                        }
                    }
                }
            }
            {
                std::lock_guard<std::mutex> g(mu);
                total.add(t);
                for (auto& e : ex)
                    if (examples.size() < 20) examples.push_back(e);
            }
            const std::uint64_t d = done_numbers.fetch_add(b - a + 1) + (b - a + 1);
            const std::uint64_t span = hi - lo + 1;
            const std::uint64_t step = std::max<std::uint64_t>(span / 20, 1);
            if ((d - (b - a + 1)) / step != d / step) {
                std::lock_guard<std::mutex> g(mu);
                std::printf("  %5.1f%% (%.0f s)\n", 100.0 * static_cast<double>(d) / static_cast<double>(span), sw.elapsed_s());
                std::fflush(stdout);
            }
        }
    };
    std::vector<std::thread> pool;
    for (unsigned i = 0; i < threads; ++i) pool.emplace_back(worker);
    for (auto& th : pool) th.join();

    const auto u = [](std::uint64_t v) { return static_cast<unsigned long long>(v); };
    std::printf("\nodd integers tested: %llu (primes %llu), elapsed %.1f s\n", u(total.tested), u(total.primes), sw.elapsed_s());
    std::printf("odd-prime variant (Khashin 2013)          : FPP %llu, FN %llu\n", u(total.fpp_odd), u(total.fn_odd));
    std::printf("original variant  (Khashin 2018, z = 2+√c): FPP %llu, FN %llu\n", u(total.fpp_orig), u(total.fn_orig));
    std::printf("original variant, cross-layer (mod 210)   : FPP %llu, FN %llu, c mismatches vs standard %llu (%llu tested)\n",
                u(total.fpp_cross), u(total.fn_cross), u(total.param_mismatch), u(total.cross_tested));
    std::uint64_t ch = 0;
    for (auto v : total.c_hist) ch += v;
    std::printf("original variant, chosen c (n >= 128, non-square): -1 %.4f, 2 %.4f, 3 %.4f, 5 %.4f, 7 %.4f, other %.4f\n",
                total.c_hist[0] / double(ch), total.c_hist[1] / double(ch), total.c_hist[2] / double(ch),
                total.c_hist[3] / double(ch), total.c_hist[4] / double(ch), total.c_hist[5] / double(ch));
    for (auto& e : examples) std::printf("  %s\n", e.c_str());
    const bool ok = total.fpp_odd == 0 && total.fn_odd == 0 && total.fpp_orig == 0 && total.fn_orig == 0 &&
                    total.fpp_cross == 0 && total.fn_cross == 0 && total.param_mismatch == 0;
    std::printf("%s\n", ok ? "OK: no Frobenius pseudoprimes and no false negatives" : "FAILED");
    return ok ? 0 : 1;
}
