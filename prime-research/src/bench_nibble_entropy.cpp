// bench_nibble_entropy.cpp
//
// Phase 1 の実験：ニブル符号化の圧縮・エントロピー、篩との照合の速さ、π(x) の復元
//
//   各 N（既定 300,000 と 10^8）について、n ≤ N、decade q = 1 .. K（K = ⌊N/10⌋）を対象に
//   （Caraccioli (2026) のコード nibble_decena と同じく、最後の decade は N で切る。N = 300,000 では
//     decade 30000 の 300001〜300009 は範囲外なので空のニブルになる）
//   1. 法 30（周期 3）、法 210（周期 21）、法 2310（周期 231）の類ごとのニブル頻度・規約違反の数（0 を要求）・
//      理論ビット長（4.0 / 8/3 / 48/21 / 160/77 bit/decade）・実測シャノンエントロピー H
//      N = 300,000 では Caraccioli (2026) の頻度表とエントロピー（平均 2.4241 bit/decade）と比べる
//      法 2310 は一般化（P = {3, 7, 11} の分解型マスクの AND 合成。build_composed_nibble_mask）の確認用
//   2. フィルタ（法 30 / 法 210）と真の素数表の照合（混同行列）を 5 通りで行い、時間と高速化倍率を測る
//        vector_bool  : std::vector<bool> の篩を 1 整数ずつ引く（従来法）
//        nibble_u8    : 1 decade = 1 バイトのニブル表とマスクの AND + popcount
//        word_u64     : 16 decade = 1 ワードと 64bit マスクの AND + popcount（提案）
//        odd_bits_u64 : 奇数のみ 1bit の表（128 整数 / ワード）と周期マスクの AND + popcount（基準）
//        wheel30_u64  : 法 30 ホイールのバイト表（240 整数 / ワード）と法 7 の周期マスクの AND + popcount（基準）。
//                       3 の倍数は表にないので、その数（すべて TN）は閉じた式で足す
//      5 通りの混同行列が一致し、FN = 0 であることを要求する
//   3. π(x) の復元：既知の値・全数（2×10^6 まで）・ランダム 10^6 点で誤差 0 を要求し、
//      ランダム 10^6 回の問い合わせの平均レイテンシ [ns] を測る（ニブル表・奇数のみ 1bit・法 30 ホイール）
//
//   出力：results/nibble_entropy.csv（--csv で変更）。列は section,N,nmax,scheme,class,item,value,unit,note
//
//   ./bench_nibble_entropy [--quick] [--csv=PATH] [--runs=N] [--warmup=N] [--seed=S] [--sizes=300000,100000000]

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "common/csv_writer.hpp"
#include "common/timer.hpp"
#include "common/types.hpp"
#include "u64/nibble_mask.hpp"
#include "u64/sieve_nibble.hpp"
#include "u64/sieve_wheel.hpp"

using namespace prime_research;

namespace {

// Release（-DNDEBUG）でも有効な検査。失敗したら理由を出して終了コード 1
[[noreturn]] void fail(const std::string& what) {
    std::fprintf(stderr, "REQUIREMENT FAILED: %s\n", what.c_str());
    std::exit(1);
}
#define REQUIRE(cond, msg)                                       \
    do {                                                         \
        if (!(cond)) fail(std::string(#cond) + " :: " + (msg));  \
    } while (0)

std::string fmt(const char* f, auto... a) {
    char buf[512];
    std::snprintf(buf, sizeof buf, f, a...);
    return buf;
}

std::vector<std::uint64_t> parse_list(const std::string& s) {
    std::vector<std::uint64_t> out;
    std::string cur;
    for (char c : s + ",") {
        if (c == ',') {
            if (!cur.empty()) {
                // 1e8 のような指数表記も受け付ける
                const auto e = cur.find_first_of("eE");
                if (e == std::string::npos) {
                    out.push_back(std::stoull(cur));
                } else {
                    std::uint64_t v = std::stoull(cur.substr(0, e));
                    for (int i = std::stoi(cur.substr(e + 1)); i > 0; --i) v *= 10;
                    out.push_back(v);
                }
            }
            cur.clear();
        } else {
            cur += c;
        }
    }
    return out;
}

double shannon_entropy(const std::array<std::uint64_t, 16>& h) {
    std::uint64_t tot = 0;
    for (auto x : h) tot += x;
    double e = 0;
    for (auto x : h)
        if (x) {
            const double p = static_cast<double>(x) / static_cast<double>(tot);
            e -= p * std::log2(p);
        }
    return e;
}

// Caraccioli (2026) Table（N = 300,000、30,000 decade、論文のビット順の 16 進）
constexpr std::array<std::array<std::uint64_t, 16>, 3> kPaperCounts = {{
    {4535, 0, 2235, 0, 0, 0, 0, 0, 2214, 0, 1016, 0, 0, 0, 0, 0},                                  // k ≡ 0
    {1914, 1036, 1023, 511, 1061, 472, 522, 213, 1029, 502, 506, 218, 513, 206, 205, 69},          // k ≡ 1
    {4485, 2266, 0, 0, 2255, 994, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},                                   // k ≡ 2
}};
constexpr std::array<double, 3> kPaperEntropy = {1.8174, 3.6352, 1.8198};
constexpr double kPaperMeanEntropy = 2.4241;

struct Confusion {
    std::uint64_t tp = 0, fp = 0, tn = 0, fn = 0;
    bool operator==(const Confusion&) const = default;
    std::uint64_t sum() const { return tp + fp + tn + fn; }
};

}  // namespace

int main(int argc, char** argv) {
    BenchmarkConfig cfg;
    try {
        cfg = BenchmarkConfig::from_args(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 2;
    }
    const std::string* sizes_arg = cfg.find_extra("sizes");
    const auto sizes = parse_list(sizes_arg ? *sizes_arg : (cfg.quick ? "300000,10000000" : "300000,100000000"));
    const std::string csv_path = cfg.output_csv.empty() ? "results/nibble_entropy.csv" : cfg.output_csv;
    CsvWriter csv(csv_path, {"section", "N", "nmax", "scheme", "class", "item", "value", "unit", "note"});

    const double res_ns = timer_resolution_ns(), ovh_ns = timer_overhead_ns();
    std::printf("bench_nibble_entropy: sizes=%s runs=%zu warmup=%zu csv=%s\n", sizes_arg ? sizes_arg->c_str() : "default",
                cfg.measured_runs, cfg.warmup_runs, csv_path.c_str());
    std::printf("timer: resolution %.1f ns, overhead %.1f ns\n", res_ns, ovh_ns);
#ifdef PR_BUILD_FLAGS
    csv.write_row("env", 0, 0, "", "", "build", PR_BUILD_TYPE, "", std::string(PR_BUILD_FLAGS) + " / " + PR_COMPILER_ID);
#endif
    csv.write_row("env", 0, 0, "", "", "timer_resolution", res_ns, "ns", "");
    csv.write_row("env", 0, 0, "", "", "timer_overhead", ovh_ns, "ns", "");
    csv.write_row("env", 0, 0, "", "", "runs", cfg.measured_runs, "", fmt("warmup=%zu", cfg.warmup_runs));

    for (const std::uint64_t N : sizes) {
        const std::uint64_t K = N / 10;  // decade 1 .. K（decade K は N 以下の桁だけ）
        const std::uint64_t nmax = N;
        const unsigned last_digits = DIGIT_PREFIX_MASK[N - 10 * K];  // decade K で範囲内の候補
        const std::uint64_t n_candidates = 4 * (K - 1) + static_cast<std::uint64_t>(std::popcount(last_digits));
        REQUIRE(K >= 21, "N must be at least 210");
        std::printf("\n== N = %llu (decades 1..%llu, numbers 11..N; %llu candidates) ==\n", (unsigned long long)N,
                    (unsigned long long)K, (unsigned long long)n_candidates);

        // ---- 篩の構築 ----
        Stopwatch sw;
        const std::vector<bool> full = build_full_sieve(nmax);
        const double t_full = sw.elapsed_ms();
        sw.restart();
        const PackedNibbleSieve db = build_nibble_sieve_packed(nmax);
        const double t_packed = sw.elapsed_ms();
        // 1 decade = 1 バイトの表（照合の比較用。構築は計測しない）
        std::vector<std::uint8_t> nib8(static_cast<std::size_t>(K + 1));
        for (std::uint64_t q = 0; q <= K; ++q) nib8[static_cast<std::size_t>(q)] = static_cast<std::uint8_t>(db.nibble(q));
        // 比較基準の表（奇数のみ 1bit、法 30 ホイールのバイト表）。vector<bool> から写す（構築は計測しない）
        const OddBitSieve odd_db = build_odd_bit_sieve(full);
        const Wheel30Sieve w30_db = build_wheel30_sieve(full);
        // 2 つの篩が一致するか（全数）
        {
            std::uint64_t mism = 0;
            for (std::uint64_t n = 0; n <= nmax; ++n) mism += full[static_cast<std::size_t>(n)] != db.is_prime(n);
            REQUIRE(mism == 0, fmt("packed nibble sieve disagrees with vector<bool> at %llu numbers", (unsigned long long)mism));
        }
        std::printf("build: vector<bool> %.1f ms (%zu bytes), packed nibble %.1f ms (%zu bytes incl. cumulative popcount)\n",
                    t_full, static_cast<std::size_t>(nmax / 8 + 1), t_packed, db.bytes());
        csv.write_row("build", N, nmax, "vector_bool", "", "build_time", t_full, "ms", "");
        csv.write_row("build", N, nmax, "packed_nibble", "", "build_time", t_packed, "ms", "");
        csv.write_row("build", N, nmax, "vector_bool", "", "bytes", nmax / 8 + 1, "bytes", "1 bit per integer");
        csv.write_row("build", N, nmax, "nibble_u8", "", "bytes", K + 1, "bytes", "1 byte per decade");
        csv.write_row("build", N, nmax, "packed_nibble", "", "bytes", db.words.size() * 8, "bytes", "4 bit per decade");
        csv.write_row("build", N, nmax, "packed_nibble", "", "bytes_cumulative", db.cum.size() * 8, "bytes",
                      "prefix popcount per word (for O(1) pi)");
        csv.write_row("build", N, nmax, "odd_bits", "", "bytes", odd_db.bytes_table(), "bytes", "1 bit per odd integer");
        csv.write_row("build", N, nmax, "odd_bits", "", "bytes_cumulative", odd_db.bytes_cumulative(), "bytes",
                      "prefix popcount per word (128 integers)");
        csv.write_row("build", N, nmax, "wheel30", "", "bytes", w30_db.bytes_table(), "bytes",
                      "1 byte per 30 integers (residues coprime to 30)");
        csv.write_row("build", N, nmax, "wheel30", "", "bytes_cumulative", w30_db.bytes_cumulative(), "bytes",
                      "prefix popcount per word (240 integers)");

        // =================================================================
        // 1. 頻度・規約違反・エントロピー
        // =================================================================
        struct EntropyScheme {
            const char* name;
            std::vector<std::uint8_t> masks;  // 長さ = 周期（decade 数）
            double fixed;
            const char* fixed_note;
            unsigned clear_q1;  // decade 1 で数えないビット（P に含まれる素数 11 自身。2, 3, 5, 7 と同じく別に持つ）
        };
        const std::vector<EntropyScheme> ent_schemes = {
            {"mod30", std::vector<std::uint8_t>(MASK_MOD3.begin(), MASK_MOD3.end()), BITS_PER_DECADE_MOD30,
             "8/3 (2+4+2 bits per 3 decades)", 0u},
            {"mod210", std::vector<std::uint8_t>(MASK_MOD210_TABLE.begin(), MASK_MOD210_TABLE.end()), BITS_PER_DECADE_MOD210,
             "48/21 (only bits allowed by mod 210)", 0u},
            {"mod2310", build_composed_nibble_mask({3, 7, 11}), 160.0 / 77.0,
             "160/77 = 4(2/3)(6/7)(10/11) (only bits allowed by mod 2310; the prime 11 itself is not counted)",
             RESIDUE_TO_MASK[1]},
        };
        for (const EntropyScheme& es : ent_schemes) {
            const char* sname = es.name;
            const auto period = static_cast<unsigned>(es.masks.size());
            std::vector<std::array<std::uint64_t, 16>> hist(period);
            for (auto& h : hist) h.fill(0);
            unsigned cls = 1 % period;  // q = 1 の類。以降は加算で進める
            for (std::uint64_t q = 1; q <= K; ++q) {
                ++hist[cls][nib8[static_cast<std::size_t>(q)] & (q == 1 ? ~es.clear_q1 & 0xFu : 0xFu)];
                if (++cls == period) cls = 0;
            }
            double mean_h = 0;
            std::uint64_t total = 0, violations = 0;
            for (unsigned c = 0; c < period; ++c) {
                const unsigned mask = es.masks[c];
                std::uint64_t tot = 0, viol = 0;
                for (unsigned v = 0; v < 16; ++v) {
                    tot += hist[c][v];
                    viol += hist[c][v] * static_cast<std::uint64_t>(std::popcount(v & ~mask & 0xFu));
                    if (hist[c][v] || (v & ~mask) == 0)  // 現れた値と、許される値は 0 回でも書く
                        csv.write_row("histogram", N, nmax, sname, std::to_string(c), fmt("nibble_0x%X", v), hist[c][v],
                                      "decades", fmt("paper_order=0x%X", reverse_nibble(static_cast<std::uint8_t>(v))));
                }
                const double H = shannon_entropy(hist[c]);
                mean_h += H * static_cast<double>(tot);
                total += tot;
                violations += viol;
                csv.write_row("entropy", N, nmax, sname, std::to_string(c), "entropy", H, "bits/decade",
                              fmt("decades=%llu free_bits=%d violations=%llu", (unsigned long long)tot,
                                  std::popcount(mask), (unsigned long long)viol));
            }
            mean_h /= static_cast<double>(total);
            REQUIRE(violations == 0, fmt("%s: %llu primes outside the allowed mask", sname, (unsigned long long)violations));
            csv.write_row("entropy", N, nmax, sname, "all", "entropy_weighted_mean", mean_h, "bits/decade", "");
            csv.write_row("entropy", N, nmax, sname, "all", "violations", violations, "primes", "must be 0");
            csv.write_row("entropy", N, nmax, sname, "all", "theoretical_bits_raw", BITS_PER_DECADE_RAW, "bits/decade",
                          "4-bit nibble");
            csv.write_row("entropy", N, nmax, sname, "all", "theoretical_bits_fixed", es.fixed, "bits/decade", es.fixed_note);
            std::printf("%s: H = %.4f bits/decade (fixed %.3f, raw 4.000), violations = %llu\n", sname, mean_h, es.fixed,
                        (unsigned long long)violations);

            // Caraccioli (2026) との比較（N = 300,000、法 30）
            if (period == 3 && N == 300000) {
                std::uint64_t mismatched_cells = 0;
                for (unsigned c = 0; c < 3; ++c)
                    for (unsigned v = 0; v < 16; ++v) {
                        const std::uint64_t ours = hist[c][reverse_nibble(static_cast<std::uint8_t>(v))];
                        if (ours != kPaperCounts[c][v]) {
                            ++mismatched_cells;
                            std::printf("  paper table differs: k≡%u nibble(paper)=0x%X ours=%llu paper=%llu\n", c, v,
                                        (unsigned long long)ours, (unsigned long long)kPaperCounts[c][v]);
                        }
                    }
                double max_dh = 0;
                for (unsigned c = 0; c < 3; ++c) {
                    const double H = shannon_entropy(hist[c]);
                    max_dh = std::max(max_dh, std::abs(H - kPaperEntropy[c]));
                    csv.write_row("paper", N, nmax, sname, std::to_string(c), "entropy_paper", kPaperEntropy[c],
                                  "bits/decade", fmt("ours=%.6f diff=%.2e", H, H - kPaperEntropy[c]));
                }
                csv.write_row("paper", N, nmax, sname, "all", "entropy_weighted_mean_paper", kPaperMeanEntropy, "bits/decade",
                              fmt("ours=%.6f diff=%.2e", mean_h, mean_h - kPaperMeanEntropy));
                csv.write_row("paper", N, nmax, sname, "all", "histogram_cells_differing_from_paper", mismatched_cells,
                              "cells", "48 cells (3 classes x 16 nibble values)");
                // 論文の類別エントロピーは、最後の decade K を N で切らずに（10K + 9 まで）数えた値と一致する。
                // その場合の値も記録しておく（論文の頻度表は N で切った値）。
                {
                    auto trial_prime = [](std::uint64_t n) {
                        if (n < 2) return false;
                        for (std::uint64_t d = 2; d * d <= n; ++d)
                            if (n % d == 0) return false;
                        return true;
                    };
                    unsigned full_last = 0;
                    for (unsigned i = 0; i < 4; ++i)
                        if (trial_prime(10 * K + BIT_TO_RESIDUE[i])) full_last |= 1u << i;
                    auto h2 = hist;
                    const unsigned ck = static_cast<unsigned>(K % 3);
                    --h2[ck][nib8[static_cast<std::size_t>(K)]];
                    ++h2[ck][full_last];
                    double m2 = 0;
                    for (unsigned c = 0; c < 3; ++c) {
                        const double H = shannon_entropy(h2[c]);
                        m2 += H / 3.0;
                        csv.write_row("paper", N, nmax, sname, std::to_string(c), "entropy_if_last_decade_untruncated", H,
                                      "bits/decade",
                                      fmt("counting decade %llu up to %llu; paper=%.4f", (unsigned long long)K,
                                          (unsigned long long)(10 * K + 9), kPaperEntropy[c]));
                    }
                    csv.write_row("paper", N, nmax, sname, "all", "entropy_weighted_mean_if_last_decade_untruncated", m2,
                                  "bits/decade",
                                  "the paper's per-class entropies match this variant; its frequency table matches the truncated one");
                    std::printf("  (if decade %llu is counted up to %llu: per-class H = %.6f / %.6f / %.6f, mean %.6f)\n",
                                (unsigned long long)K, (unsigned long long)(10 * K + 9), shannon_entropy(h2[0]),
                                shannon_entropy(h2[1]), shannon_entropy(h2[2]), m2);
                }
                std::printf("paper check: mean H %.6f vs 2.4241 (diff %.1e), per-class max |diff| %.1e, "
                            "histogram cells differing from the paper: %llu / 48\n",
                            mean_h, mean_h - kPaperMeanEntropy, max_dh, (unsigned long long)mismatched_cells);
                // 受け入れ条件：論文の報告値（小数 4 桁）と一致
                REQUIRE(std::abs(mean_h - kPaperMeanEntropy) < 5e-5, fmt("mean entropy %.6f != 2.4241", mean_h));
                REQUIRE(mismatched_cells == 0, "frequency table must reproduce Caraccioli (2026) exactly");
            }
        }

        // =================================================================
        // 2. 照合（混同行列）の 5 方式
        // =================================================================
        // 奇数のみ 1bit の表の周期マスク（ワード w のビット b ⇔ 奇数 n = 2(64w + b) + 1。64 ≡ 4 (mod 5)、
        // 64 ≡ 1 (mod 3)、64 ≡ 1 (mod 7) なので、パターンは w mod 5 / 3 / 7 で決まる）
        std::array<std::uint64_t, 5> odd_v5{};  // 5 の倍数でない（= 候補）
        std::array<std::uint64_t, 3> odd_f3{};  // 3 の倍数でない
        std::array<std::uint64_t, 7> odd_f7{};  // 7 の倍数でない
        for (unsigned j = 0; j < 5; ++j)
            for (unsigned b = 0; b < 64; ++b)
                if ((2 * (64 * j + b) + 1) % 5 != 0) odd_v5[j] |= std::uint64_t{1} << b;
        for (unsigned j = 0; j < 3; ++j)
            for (unsigned b = 0; b < 64; ++b)
                if ((2 * (64 * j + b) + 1) % 3 != 0) odd_f3[j] |= std::uint64_t{1} << b;
        for (unsigned j = 0; j < 7; ++j)
            for (unsigned b = 0; b < 64; ++b)
                if ((2 * (64 * j + b) + 1) % 7 != 0) odd_f7[j] |= std::uint64_t{1} << b;
        // 法 30 ホイールの表の法 7 の周期マスク（ワード w のスロット 8j + k ⇔ 240w + 30j + WHEEL30_RESIDUES[k]。
        // 240 ≡ 2 (mod 7)。パターンは w mod 7 で決まる）
        std::array<std::uint64_t, 7> w30_f7{};
        for (unsigned j = 0; j < 7; ++j)
            for (unsigned byte = 0; byte < 8; ++byte)
                for (unsigned k = 0; k < 8; ++k)
                    if ((240 * j + 30 * byte + WHEEL30_RESIDUES[k]) % 7 != 0) w30_f7[j] |= std::uint64_t{1} << (8 * byte + k);
        // 候補（10 と互いに素、11 ≤ n ≤ N）のうち 3 の倍数の数（n mod 30 ∈ {3, 9, 21, 27}）。ホイールの表にない分
        auto mult3_candidates_upto = [](std::uint64_t x) {
            std::uint64_t c = 4 * (x / 30);
            for (unsigned r : {3u, 9u, 21u, 27u}) c += (x % 30) >= r;
            return c;
        };
        const std::uint64_t w30_tn_mult3 = mult3_candidates_upto(nmax) - mult3_candidates_upto(10);
        for (int scheme = 0; scheme < 2; ++scheme) {
            const bool m210 = scheme == 1;
            const char* sname = m210 ? "mod210" : "mod30";

            auto by_vector_bool = [&]() {
                Confusion c;
                CrossLayerState st = CrossLayerState::from_n(11, m210);  // decade 1
                std::uint64_t base = 10;
                for (std::uint64_t q = 1; q <= K; ++q) {
                    unsigned mask = MASK_MOD3[st.a_mod3];
                    if (m210) mask &= MASK_MOD7[st.b_mod7];
                    const unsigned valid = q == K ? last_digits : 0xFu;
                    for (unsigned i = 0; i < 4; ++i) {
                        if (!((valid >> i) & 1u)) continue;
                        const bool pred = (mask >> i) & 1u;
                        const bool truth = full[static_cast<std::size_t>(base + BIT_TO_RESIDUE[i])];
                        c.tp += pred && truth;
                        c.fp += pred && !truth;
                        c.fn += !pred && truth;
                        c.tn += !pred && !truth;
                    }
                    st = st.next_decade();
                    base += 10;
                }
                return c;
            };
            auto by_nibble_u8 = [&]() {
                Confusion c;
                CrossLayerState st = CrossLayerState::from_n(11, m210);
                const std::uint8_t* t = nib8.data();
                for (std::uint64_t q = 1; q <= K; ++q) {
                    unsigned mask = MASK_MOD3[st.a_mod3];
                    if (m210) mask &= MASK_MOD7[st.b_mod7];
                    const unsigned valid = q == K ? last_digits : 0xFu;
                    const unsigned tr = t[q] & valid;
                    mask &= valid;
                    c.tp += static_cast<std::uint64_t>(std::popcount(tr & mask));
                    c.fn += static_cast<std::uint64_t>(std::popcount(tr & ~mask));
                    c.fp += static_cast<std::uint64_t>(std::popcount(mask & ~tr));
                    c.tn += static_cast<std::uint64_t>(std::popcount(valid & ~(mask | tr)));
                    st = st.next_decade();
                }
                return c;
            };
            auto by_word_u64 = [&]() {
                Confusion c;
                const std::size_t nw = static_cast<std::size_t>(K / 16 + 1);
                // 最後のワード：decade K より前は全部、decade K は N 以下の桁だけが有効
                const unsigned last_sh = 4 * static_cast<unsigned>(K & 15);
                const std::uint64_t last_valid = (last_sh ? (std::uint64_t{1} << last_sh) - 1 : 0) |
                                                 (static_cast<std::uint64_t>(last_digits) << last_sh);
                WordMaskCursor cur = WordMaskCursor::at(0);
                for (std::size_t w = 0; w < nw; ++w) {
                    std::uint64_t valid = ~std::uint64_t{0};
                    if (w == 0) valid &= ~std::uint64_t{0xF};  // decade 0（n < 10）は対象外
                    if (w == nw - 1) valid &= last_valid;
                    const std::uint64_t M = (m210 ? cur.mod210() : cur.mod30()) & valid, T = db.words[w] & valid;
                    c.tp += static_cast<std::uint64_t>(std::popcount(T & M));
                    c.fn += static_cast<std::uint64_t>(std::popcount(T & ~M));
                    c.fp += static_cast<std::uint64_t>(std::popcount(M & ~T));
                    c.tn += static_cast<std::uint64_t>(std::popcount(valid & ~(M | T)));
                    cur.next();
                }
                return c;
            };

            auto by_odd_bits = [&]() {
                Confusion c;
                const std::uint64_t i_max = (nmax - 1) / 2;  // 2i + 1 ≤ N
                const std::size_t nw = static_cast<std::size_t>(i_max / 64 + 1);
                const unsigned last_b = static_cast<unsigned>(i_max & 63);
                const std::uint64_t last_valid = last_b == 63 ? ~std::uint64_t{0} : (std::uint64_t{2} << last_b) - 1;
                unsigned j5 = 0, j3 = 0, j7 = 0;
                for (std::size_t w = 0; w < nw; ++w) {
                    std::uint64_t valid = odd_v5[j5];
                    if (w == 0) valid &= ~std::uint64_t{0x1F};  // n = 1, 3, 5, 7, 9 は対象外
                    if (w == nw - 1) valid &= last_valid;
                    std::uint64_t M = valid & odd_f3[j3];
                    if (m210) M &= odd_f7[j7];
                    const std::uint64_t T = odd_db.words[w] & valid;
                    c.tp += static_cast<std::uint64_t>(std::popcount(T & M));
                    c.fn += static_cast<std::uint64_t>(std::popcount(T & ~M));
                    c.fp += static_cast<std::uint64_t>(std::popcount(M & ~T));
                    c.tn += static_cast<std::uint64_t>(std::popcount(valid & ~(M | T)));
                    j5 = j5 == 4 ? 0 : j5 + 1;
                    j3 = j3 == 2 ? 0 : j3 + 1;
                    j7 = j7 == 6 ? 0 : j7 + 1;
                }
                return c;
            };
            auto by_wheel30 = [&]() {
                Confusion c;
                const std::size_t nw = static_cast<std::size_t>(nmax / 240 + 1);
                const std::uint64_t last_valid = WHEEL30_WORD_PREFIX[nmax - 240 * (nw - 1)];
                unsigned j7 = 0;
                for (std::size_t w = 0; w < nw; ++w) {
                    std::uint64_t valid = ~std::uint64_t{0};
                    if (w == 0) valid &= ~std::uint64_t{0x3};  // n = 1, 7 は対象外
                    if (w == nw - 1) valid &= last_valid;
                    const std::uint64_t M = m210 ? (valid & w30_f7[j7]) : valid;  // 法 30 のフィルタは表の全スロットを通す
                    const std::uint64_t T = w30_db.words[w] & valid;
                    c.tp += static_cast<std::uint64_t>(std::popcount(T & M));
                    c.fn += static_cast<std::uint64_t>(std::popcount(T & ~M));
                    c.fp += static_cast<std::uint64_t>(std::popcount(M & ~T));
                    c.tn += static_cast<std::uint64_t>(std::popcount(valid & ~(M | T)));
                    j7 = j7 == 6 ? 0 : j7 + 1;
                }
                c.tn += w30_tn_mult3;  // 3 の倍数の候補（表にない。すべて合成数でフィルタも落とす）
                return c;
            };

            const Confusion c1 = by_vector_bool(), c2 = by_nibble_u8(), c3 = by_word_u64(), c4 = by_odd_bits(),
                            c5 = by_wheel30();
            REQUIRE(c1 == c2 && c1 == c3 && c1 == c4 && c1 == c5, fmt("%s: confusion matrices differ between methods", sname));
            REQUIRE(c1.fn == 0, fmt("%s: FN = %llu (primes rejected by the filter)", sname, (unsigned long long)c1.fn));
            REQUIRE(c1.sum() == n_candidates, "every candidate 10 <= n <= N must be counted exactly once");
            csv.write_row("verify", N, nmax, sname, "all", "TP", c1.tp, "count", "");
            csv.write_row("verify", N, nmax, sname, "all", "FP", c1.fp, "count", "");
            csv.write_row("verify", N, nmax, sname, "all", "TN", c1.tn, "count", "");
            csv.write_row("verify", N, nmax, sname, "all", "FN", c1.fn, "count", "must be 0");

            struct Method {
                const char* name;
                Measurement m;
            };
            std::vector<Method> ms;
            auto checksum = [](const Confusion& c) { return c.tp * 3 + c.fp * 5 + c.tn * 7 + c.fn * 11; };
            ms.push_back({"vector_bool", measure(cfg, [&] { return checksum(by_vector_bool()); })});
            ms.push_back({"nibble_u8", measure(cfg, [&] { return checksum(by_nibble_u8()); })});
            ms.push_back({"word_u64", measure(cfg, [&] { return checksum(by_word_u64()); })});
            ms.push_back({"odd_bits_u64", measure(cfg, [&] { return checksum(by_odd_bits()); })});
            ms.push_back({"wheel30_u64", measure(cfg, [&] { return checksum(by_wheel30()); })});
            const double base_ms = ms[0].m.summary.median / 1e6;
            const double word_ms = ms[2].m.summary.median / 1e6;
            std::printf("verify %s: TP=%llu FP=%llu TN=%llu FN=%llu\n", sname, (unsigned long long)c1.tp,
                        (unsigned long long)c1.fp, (unsigned long long)c1.tn, (unsigned long long)c1.fn);
            for (const Method& m : ms) {
                const Summary& s = m.m.summary;
                const double med_ms = s.median / 1e6;
                std::printf("  %-13s median %10.4f ms  (95%% CI of median [%.4f, %.4f], cv %.3f, batch %llu)  x%.1f\n",
                            m.name, med_ms, s.ci95_median_lo / 1e6, s.ci95_median_hi / 1e6, s.cv,
                            (unsigned long long)m.m.batch, base_ms / med_ms);
                csv.write_row("verify", N, nmax, sname, "all", std::string("time_") + m.name, med_ms, "ms",
                              fmt("median of %zu runs; ci95_median=[%.6g, %.6g] mean=%.6g sd=%.3g batch=%llu", s.n,
                                  s.ci95_median_lo / 1e6, s.ci95_median_hi / 1e6, s.mean / 1e6, s.stddev / 1e6,
                                  (unsigned long long)m.m.batch));
                csv.write_row("verify", N, nmax, sname, "all", std::string("speedup_") + m.name, base_ms / med_ms, "x",
                              "relative to vector_bool (median)");
                csv.write_row("verify", N, nmax, sname, "all", std::string("ratio_to_word_u64_") + m.name, med_ms / word_ms, "x",
                              "time / time of word_u64 (median; > 1 means slower than the nibble word table)");
            }
        }

        // =================================================================
        // 3. π(x)
        // =================================================================
        {
            std::uint64_t checked = 0, max_err = 0, max_err_odd = 0, max_err_w30 = 0;
            auto check = [&](std::uint64_t x, std::uint64_t ref) {
                const std::uint64_t v = pi_from_nibble_packed(x, db);
                max_err = std::max(max_err, v > ref ? v - ref : ref - v);
                const std::uint64_t vo = pi_from_odd_bits(x, odd_db), vw = pi_from_wheel30(x, w30_db);
                max_err_odd = std::max(max_err_odd, vo > ref ? vo - ref : ref - vo);
                max_err_w30 = std::max(max_err_w30, vw > ref ? vw - ref : ref - vw);
                ++checked;
            };
            // 既知の値
            const std::uint64_t known[] = {0, 4, 25, 168, 1229, 9592, 78498, 664579, 5761455, 50847534, 455052511};
            std::uint64_t p10 = 1;
            for (int e = 1; e <= 10; ++e) {
                p10 *= 10;
                if (p10 > nmax) break;
                check(p10, known[e]);
            }
            // 全数（2×10^6 まで）
            {
                std::uint64_t c = 0;
                const std::uint64_t lim = std::min<std::uint64_t>(nmax, 2000000);
                for (std::uint64_t x = 0; x <= lim; ++x) {
                    c += full[static_cast<std::size_t>(x)];
                    check(x, c);
                }
            }
            // ランダム 10^6 点（昇順に並べ、篩を 1 回なめながら比べる）
            std::mt19937_64 rng(cfg.seed ^ N);
            std::vector<std::uint64_t> xs(1000000);
            for (auto& x : xs) x = rng() % (nmax + 1);
            std::vector<std::uint64_t> sorted = xs;
            std::sort(sorted.begin(), sorted.end());
            {
                std::uint64_t c = 0, pos = 0;
                for (std::uint64_t x : sorted) {
                    while (pos <= x) c += full[static_cast<std::size_t>(pos++)];
                    check(x, c);
                }
            }
            REQUIRE(max_err == 0, fmt("pi(x) error %llu", (unsigned long long)max_err));
            REQUIRE(max_err_odd == 0 && max_err_w30 == 0, fmt("pi(x) error of the baselines: odd bits %llu, wheel30 %llu",
                                                             (unsigned long long)max_err_odd, (unsigned long long)max_err_w30));
            // レイテンシ（ランダムな順のまま）
            const Measurement lat = measure(cfg, [&] {
                std::uint64_t s = 0;
                for (std::uint64_t x : xs) s += pi_from_nibble_packed(x, db);
                return s;
            });
            const double per_mean = lat.summary.mean / static_cast<double>(xs.size());
            const double per_med = lat.summary.median / static_cast<double>(xs.size());
            std::printf("pi(x): %llu checks, max |error| = %llu; 10^6 random queries: mean %.2f ns/query (median %.2f)\n",
                        (unsigned long long)checked, (unsigned long long)max_err, per_mean, per_med);
            csv.write_row("pi", N, nmax, "packed_nibble", "all", "checks", checked, "count",
                          "known pi(10^k), all x <= 2e6, 1e6 random x vs vector<bool>");
            csv.write_row("pi", N, nmax, "packed_nibble", "all", "max_abs_error", max_err, "count", "must be 0");
            csv.write_row("pi", N, nmax, "packed_nibble", "all", "latency_mean", per_mean, "ns/query",
                          fmt("1e6 random queries x %zu runs", lat.summary.n));
            csv.write_row("pi", N, nmax, "packed_nibble", "all", "latency_median", per_med, "ns/query", "");
            // 比較基準（奇数のみ 1bit、法 30 ホイール）の π(x)。同じ問い合わせ列
            for (int bi = 0; bi < 2; ++bi) {
                const char* bname = bi == 0 ? "odd_bits" : "wheel30";
                const Measurement lb = measure(cfg, [&] {
                    std::uint64_t s2 = 0;
                    if (bi == 0) {
                        for (std::uint64_t x : xs) s2 += pi_from_odd_bits(x, odd_db);
                    } else {
                        for (std::uint64_t x : xs) s2 += pi_from_wheel30(x, w30_db);
                    }
                    return s2;
                });
                const double bm = lb.summary.mean / static_cast<double>(xs.size());
                const double bmed = lb.summary.median / static_cast<double>(xs.size());
                std::printf("pi(x) baseline %-8s: mean %.2f ns/query (median %.2f), max |error| = 0\n", bname, bm, bmed);
                csv.write_row("pi", N, nmax, bname, "all", "max_abs_error", 0, "count", "must be 0 (same checks)");
                csv.write_row("pi", N, nmax, bname, "all", "latency_mean", bm, "ns/query",
                              fmt("1e6 random queries x %zu runs", lb.summary.n));
                csv.write_row("pi", N, nmax, bname, "all", "latency_median", bmed, "ns/query", "");
            }
        }
    }
    std::printf("\nall requirements satisfied; wrote %s\n", csv_path.c_str());
    return 0;
}
