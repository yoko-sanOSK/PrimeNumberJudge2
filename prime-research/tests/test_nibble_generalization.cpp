// test_nibble_generalization.cpp
//
// 分解型ニブルマスクの一般化（任意の p ∤ 10）の数値確認（1 つでも失敗すれば終了コード 1）
//
//   命題（n = 10q + r、r ∈ {1, 3, 7, 9}、p は 2, 5 以外の素数）
//     (i)   p | n ⇔ q ≡ c_p(r) := −r·10^{−1} (mod p)。q mod p ごとに p の倍数になる r の集合 R_p(q mod p) が決まる
//     (ii)  p = 3 では |R_3(t)| = 2（t = 0, 2）、0（t = 1）。p ≥ 7 では |R_p(t)| ≤ 1 で、|R_p(t)| = 1 の t はちょうど 4 個
//     (iii) 素数の集合 P、M = ∏P について、マスク m(t) = AND_p ¬R_p(t mod p) は q mod M だけで決まり、
//           m(q mod M) の r ビットが立つ ⇔ gcd(10q + r, M) = 1。max P より大きい素数を落とさない（FN = 0）
//     (iv)  1 周期（M decade）の立っているビットの総数は 4·∏(p − 1)（平均 4·∏(1 − 1/p) bit/decade）
//   P = {3}, {3, 7}, {3, 7, 11}, {3, 7, 11, 13}（法 30, 210, 2310, 30030）で確かめる。
//   (iii) は n ≤ N の全整数（既定 N = 10^8、--quick で 10^7）で gcd と素数表に照合する。
//   あわせて、法 2310 の固定長 160/77 bit/decade と、空きビット数ごとの decade の数（周期内）を表示する。
//
//   ./test_nibble_generalization [--quick]

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <string>
#include <vector>

#include "common/timer.hpp"
#include "common/types.hpp"
#include "u64/nibble_mask.hpp"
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

}  // namespace

int main(int argc, char** argv) {
    bool quick = false;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--quick") quick = true;
    const std::uint64_t N = quick ? 10000000 : 100000000;
    Stopwatch total;

    // =====================================================================
    // (i)(ii) 素数ごとの規則
    // =====================================================================
    {
        bool ok = true;
        std::string d;
        for (std::uint64_t p : {3ull, 7ull, 11ull, 13ull, 17ull, 19ull, 23ull, 29ull, 31ull, 37ull, 97ull, 101ull, 9973ull}) {
            const std::vector<std::uint8_t> m = build_prime_nibble_mask(p);
            std::array<std::uint64_t, 5> by_removed{};  // 消えるビットの数ごとの類の数
            for (std::uint64_t t = 0; t < p; ++t) {
                // 直接の定義：r ビットが消える ⇔ p | 10t + r
                unsigned expect = 0;
                for (unsigned i = 0; i < 4; ++i)
                    if ((10 * t + BIT_TO_RESIDUE[i]) % p != 0) expect |= 1u << i;
                ok &= m[static_cast<std::size_t>(t)] == expect;
                ++by_removed[static_cast<std::size_t>(4 - std::popcount(static_cast<unsigned>(m[static_cast<std::size_t>(t)])))];
            }
            if (p == 3) {
                ok &= by_removed[2] == 2 && by_removed[0] == 1;
            } else {
                ok &= by_removed[1] == 4 && by_removed[0] == p - 4 && by_removed[2] == 0 && by_removed[3] == 0 && by_removed[4] == 0;
            }
            if (p <= 13)
                d += fmt("p=%llu: classes losing 0/1/2 bits = %llu/%llu/%llu  ", (unsigned long long)p,
                         (unsigned long long)by_removed[0], (unsigned long long)by_removed[1], (unsigned long long)by_removed[2]);
        }
        report("(i)(ii) per-prime rule: p = 3 removes 2 bits in 2 classes; every p >= 7 removes 1 bit in exactly 4 classes", ok, d);
    }

    // =====================================================================
    // (iii)(iv) 合成マスク
    // =====================================================================
    const std::vector<bool> sieve = build_full_sieve(N);
    const std::vector<std::vector<std::uint64_t>> sets = {{3}, {3, 7}, {3, 7, 11}, {3, 7, 11, 13}};
    for (const auto& P : sets) {
        std::uint64_t M = 1, phi = 1;
        for (auto p : P) M *= p, phi *= p - 1;
        const std::vector<std::uint8_t> mask = build_composed_nibble_mask(P);
        const std::string name = fmt("mod %llu", (unsigned long long)(10 * M));

        // (iv) 1 周期の立っているビットの総数と、空きビット数ごとの decade の数
        std::uint64_t bits = 0;
        std::array<std::uint64_t, 5> by_free{};
        for (auto v : mask) {
            bits += static_cast<std::uint64_t>(std::popcount(static_cast<unsigned>(v)));
            ++by_free[static_cast<std::size_t>(std::popcount(static_cast<unsigned>(v)))];
        }
        const std::uint64_t g = std::gcd(4 * phi, M);
        report("(iv) " + name + ": bits per period == 4*prod(p-1)", bits == 4 * phi,
               fmt("%llu bits in %llu decades = %llu/%llu = %.6f bit/decade; decades with 0/1/2/3/4 free bits: "
                   "%llu/%llu/%llu/%llu/%llu",
                   (unsigned long long)bits, (unsigned long long)M, (unsigned long long)(4 * phi / g),
                   (unsigned long long)(M / g), static_cast<double>(bits) / static_cast<double>(M),
                   (unsigned long long)by_free[0], (unsigned long long)by_free[1], (unsigned long long)by_free[2],
                   (unsigned long long)by_free[3], (unsigned long long)by_free[4]));

        // CRT：合成マスクは素数ごとのマスクの AND（長さ M の表と、素数ごとの表の AND を q で直接比べる）
        // (iii) 全整数で gcd と素数表に照合（q の剰余は加算だけで進める）
        std::uint64_t mism_gcd = 0, fn = 0, tp = 0, fp = 0;
        std::vector<std::uint64_t> qmod(P.size(), 1 % P[0]);
        for (std::size_t j = 0; j < P.size(); ++j) qmod[j] = 1 % P[j];
        std::vector<std::vector<std::uint8_t>> per(P.size());
        for (std::size_t j = 0; j < P.size(); ++j) per[j] = build_prime_nibble_mask(P[j]);
        std::uint64_t t = 1 % M;
        std::uint64_t crt_bad = 0;
        const std::uint64_t pmax = P.back();
        for (std::uint64_t q = 1; 10 * q + 9 <= N; ++q) {
            unsigned m_and = 0b1111;
            for (std::size_t j = 0; j < P.size(); ++j) m_and &= per[j][static_cast<std::size_t>(qmod[j])];
            const unsigned mq = mask[static_cast<std::size_t>(t)];
            crt_bad += mq != m_and;
            for (unsigned i = 0; i < 4; ++i) {
                const std::uint64_t n = 10 * q + BIT_TO_RESIDUE[i];
                const bool keep = (mq >> i) & 1u;
                const bool coprime = std::gcd(n, M) == 1;
                mism_gcd += keep != coprime;
                const bool prime = sieve[static_cast<std::size_t>(n)];
                if (n > pmax) {
                    fn += prime && !keep;
                    tp += prime && keep;
                    fp += !prime && keep;
                }
            }
            if (++t == M) t = 0;
            for (std::size_t j = 0; j < P.size(); ++j)
                if (++qmod[j] == P[j]) qmod[j] = 0;
        }
        report("(iii) " + name + ": mask bit set <=> gcd(n, M) = 1 for all n <= N; FN = 0 for primes > max P",
               mism_gcd == 0 && fn == 0 && crt_bad == 0,
               fmt("N = %llu: gcd mismatches %llu, CRT (table vs AND of per-prime masks) mismatches %llu, FN %llu, "
                   "TP %llu, FP %llu, precision %.4f%%",
                   (unsigned long long)N, (unsigned long long)mism_gcd, (unsigned long long)crt_bad, (unsigned long long)fn,
                   (unsigned long long)tp, (unsigned long long)fp, 100.0 * static_cast<double>(tp) / static_cast<double>(tp + fp)));
    }

    // 法 210 の表が仕様の MASK_MOD3 & MASK_MOD7 と一致すること
    {
        const std::vector<std::uint8_t> m = build_composed_nibble_mask({3, 7});
        bool ok = m.size() == 21;
        for (std::size_t k = 0; ok && k < 21; ++k) ok &= m[k] == MASK_MOD210_TABLE[k];
        report("mod 210: composed mask == MASK_MOD3 & MASK_MOD7 (the table used by the scanner)", ok);
    }

    std::printf("\n%s (%d failure(s), %.1f s)\n", g_failures ? "FAILED" : "ALL PASSED", g_failures, total.elapsed_s());
    return g_failures ? 1 : 0;
}
