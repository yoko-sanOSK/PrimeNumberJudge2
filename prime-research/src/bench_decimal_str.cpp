// bench_decimal_str.cpp
//
// Phase 5：10 進文字列入力の基数変換前スクリーニングの実験。結果は results/decimal_screening.csv
//
// ワークロード（桁数 d ∈ {50, 100, 300, 617, 1234}、固定シード）
//   random_list : 一様な乱数の d 桁の文字列（先頭は 1〜9）を 10,000 件
//   digit_edit  : 1 桁書き換えによる桁編集探索。末尾が {1, 3, 7, 9} の d 桁の元の数を 20 個以上作り、それぞれ
//                 右の桁から順に各桁を他の 9 通りの数字に書き換えた文字列を、合計 10,000 件になるよう同数ずつとる
//                 （元の数 1 個あたり約 500 件 ≒ 右から約 56 桁。d = 50 では全桁の 449 件 × 23 個）。
//                 末尾を偶数や 5 にしたまま探索することはないので、元の数の末尾は {1, 3, 7, 9} とする。
//                 このとき大半の候補は r が変わらないので、変換スキップ率の期待値は 1/3（法 30）・3/7（法 210）
//                 に近く、一様な乱数列の 73.3% / 77.1% より低い（末尾を書き換える候補の割合 f から理論値を出す）。
//
// 方式（in_spec = 1 が仕様の 4 方式）
//   1 baseline_parse_then_gmp         : mpz_set_str → mpz_probab_prime_p(n, 25)
//   2 baseline_parse_then_ebpsw       : mpz_set_str → filter_gmp_primorial53 → ebpsw_mpz_std
//   3 proposal_str_mod30_then_ebpsw   : screen_decimal_mod30 → 通過分だけ mpz_set_str → PP53 → ebpsw_mpz_crosslayer
//   4 proposal_str_mod210_then_ebpsw  : screen_decimal_mod210 → 通過分だけ mpz_set_str → PP53 → ebpsw_mpz_crosslayer
//   要因の切り分け（in_spec = 0）
//   5 proposal_str_mod210_then_gmp    : screen_decimal_mod210 → mpz_set_str → mpz_probab_prime_p（1 と対にする）
//     ※ mpz_probab_prime_p は内部で 3..53 の積に加えビット長までの素数で試し割りするため、PP53 だけの 2–4 より
//       MR に進む数が少ない。スクリーニングの効果は 2 と 3・4、1 と 5 の組で比べる
//   6 baseline_incremental_bin_then_ebpsw   : （digit_edit のみ）元の数を 1 回だけ変換し、n = base + δ·10^j を
//                                             多倍長の加減算で作る → PP53 → ebpsw_mpz_std
//   7 proposal_incremental_mod210_then_ebpsw: （digit_edit のみ）DecimalEditScreen の O(1) 判定 → 6 と同じ
//                                             増分の構成 → PP53 → ebpsw_mpz_crosslayer
//
// 計測
//   total_ms     : 全文字列の処理時間。試行ごとに方式の順番をずらして交互に測り、最小値をとる
//   frontend_ms  : L2（ebpsw / mpz_probab_prime_p）を呼ばずに、その手前まで（スクリーニング・変換・PP53）を測った時間
//   conversions  : 2 進の多倍長整数を作った回数（mpz_set_str または増分の構成）。parse_skipped_rate = 1 − conversions / 件数
//   正しさ       : 全方式の素数と判定した文字列の集合が完全に一致すること。加えて全文字列で、スクリーニング結果が
//                  gcd(n, 30) = 1 / gcd(n, 210) = 1 と一致し、通過時の状態が crosslayer_state_mpz(n) と一致すること、
//                  増分の判定・状態・2 進の値が文字列からのものと一致することを確かめる（計測とは別の走査）
//   起動時に n ∈ [10, 2·10^6] の全数と 64bit の乱数 10^6 個で、文字列版と u64 版（is_probable_prime_mod30/210）を照合する
//
//   ./bench_decimal_str [--quick] [--digits 50,100,300,617,1234] [--count 10000] [--workload random|edit|all]
//                       [--trials N] [--out results/decimal_screening.csv] [--seed S]
//   --quick は件数を減らし、既定の出力先を results/quick/decimal_screening.csv にする。
//   終了コード：すべての照合が通れば 0、そうでなければ 1。

#include <gmp.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "bigint/bpsw_mpz.hpp"
#include "bigint/prefilters_mpz.hpp"
#include "common/csv_writer.hpp"
#include "common/timer.hpp"
#include "common/types.hpp"
#include "decimal/str_screening.hpp"
#include "u64/nibble_mask.hpp"

using namespace prime_research;

namespace {

[[noreturn]] void die(const std::string& msg) {
    std::fprintf(stderr, "bench_decimal_str: %s\n", msg.c_str());
    std::exit(2);
}

std::string fx(double v, int prec = 3) {
    char b[64];
    std::snprintf(b, sizeof b, "%.*f", prec, v);
    return b;
}

bool same_state(const CrossLayerState& a, const CrossLayerState& b) {
    return a.q_mod4 == b.q_mod4 && a.r == b.r && a.a_mod3 == b.a_mod3 && a.b_mod7 == b.b_mod7 && a.has_mod7 == b.has_mod7;
}

// mpz_t の固定長配列
class MpzVec {
public:
    explicit MpzVec(std::size_t n) : v_(n) {
        for (auto& z : v_) mpz_init(&z);
    }
    ~MpzVec() {
        for (auto& z : v_) mpz_clear(&z);
    }
    MpzVec(const MpzVec&) = delete;
    MpzVec& operator=(const MpzVec&) = delete;
    mpz_ptr operator[](std::size_t i) { return &v_[i]; }
    mpz_srcptr operator[](std::size_t i) const { return &v_[i]; }
    [[nodiscard]] std::size_t size() const { return v_.size(); }

private:
    std::vector<__mpz_struct> v_;
};

// ===========================================================================
// ワークロード
// ===========================================================================

struct Workload {
    std::string name;
    unsigned digits = 0;
    std::size_t count = 0;
    std::vector<char> buf;  // count × (digits + 1)。各文字列は NUL 終端（mpz_set_str にそのまま渡す）
    // digit_edit のみ
    std::vector<std::string> bases;
    std::vector<std::uint32_t> base_of, pos_of;
    std::vector<std::uint8_t> digit_of;
    double last_edit_fraction = 0;  // 末尾の桁を書き換える候補の割合

    [[nodiscard]] const char* cstr(std::size_t i) const { return buf.data() + i * (digits + 1); }
    [[nodiscard]] std::string_view str(std::size_t i) const { return {cstr(i), digits}; }
    [[nodiscard]] bool is_edit() const { return !bases.empty(); }
};

void make_random_list(Workload& w, unsigned d, std::size_t count, std::uint64_t seed) {
    w.name = "random_list";
    w.digits = d;
    w.count = count;
    w.buf.assign(count * (d + 1), '\0');
    std::mt19937_64 g(seed);
    for (std::size_t i = 0; i < count; ++i) {
        char* p = w.buf.data() + i * (d + 1);
        p[0] = static_cast<char>('1' + g() % 9);
        for (unsigned j = 1; j < d; ++j) p[j] = static_cast<char>('0' + g() % 10);
    }
}

void make_digit_edit(Workload& w, unsigned d, std::size_t count, std::uint64_t seed) {
    w.name = "digit_edit";
    w.digits = d;
    w.count = count;
    std::mt19937_64 g(seed);
    std::size_t last = 0;
    // 元の数は 20 個以上（1 個の元の数の残差に結果が偏らないように）。1 個あたり per 件を右の桁から
    const std::size_t per_base_max = 9 * static_cast<std::size_t>(d) - 1;
    const std::size_t nb = std::max<std::size_t>(20, (count + per_base_max - 1) / per_base_max);
    const std::size_t per = (count + nb - 1) / nb;
    while (w.base_of.size() < count) {
        const std::size_t limit = std::min(count, w.base_of.size() + per);
        std::string base(d, '0');
        base[0] = static_cast<char>('1' + g() % 9);
        for (unsigned j = 1; j + 1 < d; ++j) base[j] = static_cast<char>('0' + g() % 10);
        base[d - 1] = "1379"[g() % 4];
        const auto b = static_cast<std::uint32_t>(w.bases.size());
        w.bases.push_back(base);
        for (std::size_t i = 0; i < d && w.base_of.size() < limit; ++i) {  // 右の桁から
            const std::size_t p = d - 1 - i;
            for (unsigned c = 0; c < 10 && w.base_of.size() < limit; ++c) {
                if (c == static_cast<unsigned>(base[p] - '0') || (p == 0 && c == 0)) continue;
                w.base_of.push_back(b);
                w.pos_of.push_back(static_cast<std::uint32_t>(p));
                w.digit_of.push_back(static_cast<std::uint8_t>(c));
                last += p == d - 1;
            }
        }
    }
    w.buf.assign(count * (d + 1), '\0');
    for (std::size_t k = 0; k < count; ++k) {
        char* p = w.buf.data() + k * (d + 1);
        std::memcpy(p, w.bases[w.base_of[k]].data(), d);
        p[w.pos_of[k]] = static_cast<char>('0' + w.digit_of[k]);
    }
    w.last_edit_fraction = static_cast<double>(last) / static_cast<double>(count);
}

// 変換スキップ率の理論値（スクリーニングは正確なので、残差が一様なときの期待値）
double skip_theory(const Workload& w, bool mod210) {
    if (!w.is_edit()) return mod210 ? 1.0 - 48.0 / 210.0 : 1.0 - 8.0 / 30.0;
    // 末尾以外の書き換え：r ∈ {1,3,7,9} のまま q の残差だけが変わる → 3 で 1/3、さらに 7 で (2/3)(1/7)
    // 末尾の書き換え：新しい r は元以外の 9 通り（6 通りは偶数か 5、3 通りは {1,3,7,9}）
    const double f = w.last_edit_fraction;
    const double inner = mod210 ? 1.0 - (2.0 / 3.0) * (6.0 / 7.0) : 1.0 / 3.0;
    const double last = 6.0 / 9.0 + (3.0 / 9.0) * inner;
    return (1.0 - f) * inner + f * last;
}

// ===========================================================================
// 方式
// ===========================================================================

enum class M : std::uint8_t { ParseGmp, ParseEbpsw, Str30Ebpsw, Str210Ebpsw, Str210Gmp, IncBinEbpsw, Inc210Ebpsw };

struct MethodInfo {
    M id;
    const char* name;
    bool in_spec;
    bool edit_only;
    M paired;  // 比べる相手（自分自身なら対なし）
    int screen;  // 0 なし、30 / 210 文字列、-210 増分
};

constexpr MethodInfo kMethods[] = {
    {M::ParseGmp, "baseline_parse_then_gmp", true, false, M::ParseGmp, 0},
    {M::ParseEbpsw, "baseline_parse_then_ebpsw", true, false, M::ParseEbpsw, 0},
    {M::Str30Ebpsw, "proposal_str_mod30_then_ebpsw", true, false, M::ParseEbpsw, 30},
    {M::Str210Ebpsw, "proposal_str_mod210_then_ebpsw", true, false, M::ParseEbpsw, 210},
    {M::Str210Gmp, "proposal_str_mod210_then_gmp", false, false, M::ParseGmp, 210},
    {M::IncBinEbpsw, "baseline_incremental_bin_then_ebpsw", false, true, M::ParseEbpsw, 0},
    {M::Inc210Ebpsw, "proposal_incremental_mod210_then_ebpsw", false, true, M::IncBinEbpsw, -210},
};

const MethodInfo& info(M m) {
    for (const auto& i : kMethods)
        if (i.id == m) return i;
    die("unknown method");
}

struct Out {
    std::uint64_t set_str_calls = 0, conversions = 0, l2_calls = 0;
    std::vector<std::uint32_t> primes;
};

struct Engine {
    const Workload& w;
    const MpzVec* pow10 = nullptr;  // digit_edit：10^j（j < d）
    mpz_t n, tmp, base_n, base_check;
    MpzWorkspace ws;
    MpzPhaseMetrics pm;  // CollectMetrics = false なので書かれない
    DecimalEditScreen es;
    std::uint64_t sink = 0;
    explicit Engine(const Workload& wl) : w(wl) { mpz_inits(n, tmp, base_n, base_check, nullptr); }
    ~Engine() { mpz_clears(n, tmp, base_n, base_check, nullptr); }
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
};

// n ができた後：PP53 → ebpsw（WithL2 = false のときは L2 の手前で止めて呼び出し回数だけ数える）
template <bool WithL2, bool Cross>
inline void pp53_then_ebpsw(Engine& e, Out& o, std::uint32_t i, const CrossLayerState& st) {
    const FilterVerdict v = filter_gmp_primorial53(e.n);
    if (v == FilterVerdict::Composite) return;
    if (v == FilterVerdict::Prime) {  // n ≤ 53（d ≥ 2 の短い入力でだけ起こる）
        o.primes.push_back(i);
        return;
    }
    ++o.l2_calls;
    if constexpr (!WithL2) {
        e.sink += mpz_getlimbn(e.n, 0);
    } else {
        bool p;
        if constexpr (Cross) p = ebpsw_mpz_crosslayer<false>(e.n, st, e.ws, e.pm);
        else p = ebpsw_mpz_std<false>(e.n, e.ws);
        if (p) o.primes.push_back(i);
    }
}

template <bool WithL2>
inline void gmp_test(Engine& e, Out& o, std::uint32_t i) {
    ++o.l2_calls;
    if constexpr (!WithL2) {
        e.sink += mpz_getlimbn(e.n, 0);
    } else {
        if (mpz_probab_prime_p(e.n, 25)) o.primes.push_back(i);
    }
}

// 桁編集：n = base + δ·10^j（元の数が変わったら 1 回だけ mpz_set_str）
inline void build_incremental(Engine& e, Out& o, std::size_t k, std::uint32_t& cur_base) {
    const Workload& w = e.w;
    const std::uint32_t b = w.base_of[k];
    if (b != cur_base) {
        mpz_set_str(e.base_n, w.bases[b].c_str(), 10);
        ++o.set_str_calls;
        cur_base = b;
    }
    const std::uint32_t pos = w.pos_of[k];
    const int delta = static_cast<int>(w.digit_of[k]) - (w.bases[b][pos] - '0');
    const std::size_t j = w.digits - 1 - pos;
    mpz_mul_ui(e.tmp, (*e.pow10)[j], static_cast<unsigned long>(delta < 0 ? -delta : delta));
    if (delta > 0) mpz_add(e.n, e.base_n, e.tmp);
    else mpz_sub(e.n, e.base_n, e.tmp);
    ++o.conversions;
}

template <bool WithL2>
void run(M m, Engine& e, Out& o) {
    const Workload& w = e.w;
    const auto N = static_cast<std::uint32_t>(w.count);
    CrossLayerState st{};
    switch (m) {
        case M::ParseGmp:
            for (std::uint32_t i = 0; i < N; ++i) {
                mpz_set_str(e.n, w.cstr(i), 10);
                ++o.set_str_calls, ++o.conversions;
                gmp_test<WithL2>(e, o, i);
            }
            break;
        case M::ParseEbpsw:
            for (std::uint32_t i = 0; i < N; ++i) {
                mpz_set_str(e.n, w.cstr(i), 10);
                ++o.set_str_calls, ++o.conversions;
                pp53_then_ebpsw<WithL2, false>(e, o, i, st);
            }
            break;
        case M::Str30Ebpsw:
            for (std::uint32_t i = 0; i < N; ++i) {
                if (!screen_decimal_mod30(w.str(i), &st)) continue;
                mpz_set_str(e.n, w.cstr(i), 10);
                ++o.set_str_calls, ++o.conversions;
                pp53_then_ebpsw<WithL2, true>(e, o, i, st);
            }
            break;
        case M::Str210Ebpsw:
            for (std::uint32_t i = 0; i < N; ++i) {
                if (!screen_decimal_mod210(w.str(i), &st)) continue;
                mpz_set_str(e.n, w.cstr(i), 10);
                ++o.set_str_calls, ++o.conversions;
                pp53_then_ebpsw<WithL2, true>(e, o, i, st);
            }
            break;
        case M::Str210Gmp:
            for (std::uint32_t i = 0; i < N; ++i) {
                if (!screen_decimal_mod210(w.str(i), nullptr)) continue;
                mpz_set_str(e.n, w.cstr(i), 10);
                ++o.set_str_calls, ++o.conversions;
                gmp_test<WithL2>(e, o, i);
            }
            break;
        case M::IncBinEbpsw: {
            std::uint32_t cur = ~0u;
            for (std::uint32_t k = 0; k < N; ++k) {
                build_incremental(e, o, k, cur);
                pp53_then_ebpsw<WithL2, false>(e, o, k, st);
            }
            break;
        }
        case M::Inc210Ebpsw: {
            std::uint32_t cur = ~0u, cur_screen = ~0u;
            for (std::uint32_t k = 0; k < N; ++k) {
                const std::uint32_t b = w.base_of[k];
                if (b != cur_screen) {
                    e.es.reset(w.bases[b]);  // O(d)、元の数ごとに 1 回
                    cur_screen = b;
                }
                if (!e.es.screen_edit<true>(w.pos_of[k], w.digit_of[k], &st)) continue;
                build_incremental(e, o, k, cur);
                pp53_then_ebpsw<WithL2, true>(e, o, k, st);
            }
            break;
        }
    }
}

// ===========================================================================
// 照合
// ===========================================================================

// 起動時：n ∈ [10, 2·10^6] の全数と 64bit の乱数で、文字列版と u64 版を照合する
std::uint64_t self_test_u64(std::uint64_t seed) {
    std::uint64_t bad = 0;
    char buf[32];
    auto check = [&](std::uint64_t n) {
        const auto res = std::to_chars(buf, buf + sizeof buf, n);
        const std::string_view s(buf, static_cast<std::size_t>(res.ptr - buf));
        CrossLayerState a{}, b{};
        const bool s30 = screen_decimal_mod30(s, &a), s210 = screen_decimal_mod210(s, &b);
        const bool u30 = n >= 11 && is_probable_prime_mod30(n), u210 = n >= 11 && is_probable_prime_mod210(n);
        if (s30 != u30 || s210 != u210) ++bad;
        if (s30 && !same_state(a, CrossLayerState::from_n(n, false))) ++bad;
        if (s210 && !same_state(b, CrossLayerState::from_n(n, true))) ++bad;
    };
    for (std::uint64_t n = 10; n <= 2000000; ++n) check(n);
    std::mt19937_64 g(seed);
    for (int i = 0; i < 1000000; ++i) check(std::max<std::uint64_t>(10, g() >> (g() % 60)));
    return bad;
}

// 全文字列で、スクリーニング結果・状態・増分の判定と値を照合する（計測とは別）
std::uint64_t validate(const Workload& w, const MpzVec* pow10) {
    std::uint64_t bad = 0;
    Engine e(w);
    DecimalEditScreen es;
    std::uint32_t cur = ~0u, cur_screen = ~0u;
    Out dummy;
    for (std::size_t i = 0; i < w.count; ++i) {
        const std::string_view s = w.str(i);
        mpz_set_str(e.n, w.cstr(i), 10);
        CrossLayerState a{}, b{};
        const bool s30 = screen_decimal_mod30(s, &a), s210 = screen_decimal_mod210(s, &b);
        const bool g30 = mpz_gcd_ui(nullptr, e.n, 30) == 1, g210 = mpz_gcd_ui(nullptr, e.n, 210) == 1;
        if (s30 != g30 || s210 != g210) ++bad;
        if (s30 && !same_state(a, crosslayer_state_mpz(e.n, false))) ++bad;
        if (s210 && !same_state(b, crosslayer_state_mpz(e.n, true))) ++bad;
        if (w.is_edit()) {
            const std::uint32_t base = w.base_of[i];
            if (base != cur_screen) {
                es.reset(w.bases[base]);
                cur_screen = base;
            }
            CrossLayerState c{}, d{};
            const bool i30 = es.screen_edit<false>(w.pos_of[i], w.digit_of[i], &c);
            const bool i210 = es.screen_edit<true>(w.pos_of[i], w.digit_of[i], &d);
            if (i30 != s30 || i210 != s210) ++bad;
            if (i30 && !same_state(c, a)) ++bad;
            if (i210 && !same_state(d, b)) ++bad;
            mpz_set(e.base_check, e.n);  // 文字列から変換した値（build_incremental は n と tmp を書き換える）
            e.pow10 = pow10;
            build_incremental(e, dummy, i, cur);
            if (mpz_cmp(e.n, e.base_check) != 0) ++bad;
        }
    }
    return bad;
}

// ===========================================================================
// 計測
// ===========================================================================

struct Ctx {
    bool quick = false;
    int trials_override = 0;
    std::uint64_t seed = 20261130;
    std::size_t count = 10000;
    bool failed = false;
};

struct MethodResult {
    M id;
    double total_ns = 1e300, front_ns = 1e300, screen_ns = 0;
    Out out;
};

void run_workload(Ctx& ctx, Workload& w, CsvWriter& csv, int trials) {
    // 10^j の表（digit_edit の増分の構成に使う。d ごとに 1 回）
    std::unique_ptr<MpzVec> pow10;
    if (w.is_edit()) {
        pow10 = std::make_unique<MpzVec>(w.digits);
        mpz_set_ui((*pow10)[0], 1);
        for (std::size_t j = 1; j < w.digits; ++j) mpz_mul_ui((*pow10)[j], (*pow10)[j - 1], 10);
    }
    Stopwatch sw_all;
    const std::uint64_t bad = validate(w, pow10.get());
    if (bad) {
        std::printf("  ** %s d=%u: %llu screening/state/incremental mismatches **\n", w.name.c_str(), w.digits,
                    (unsigned long long)bad);
        ctx.failed = true;
    }

    std::vector<MethodResult> res;
    for (const auto& mi : kMethods)
        if (!mi.edit_only || w.is_edit()) {
            MethodResult r;
            r.id = mi.id;
            res.push_back(std::move(r));
        }
    const std::size_t Mn = res.size();
    Engine e(w);
    e.pow10 = pow10.get();
    // 本計測（L2 まで）：試行ごとに順番をずらして交互に
    for (int t = 0; t < trials; ++t)
        for (std::size_t j = 0; j < Mn; ++j) {
            MethodResult& r = res[(j + static_cast<std::size_t>(t)) % Mn];
            Out o;
            Stopwatch sw;
            run<true>(r.id, e, o);
            r.total_ns = std::min(r.total_ns, sw.elapsed_ns());
            if (t == 0) r.out = std::move(o);
        }
    // 前段だけ（L2 の手前まで）
    const int ftrials = std::max(trials, ctx.quick ? 3 : 5);
    for (int t = 0; t < ftrials; ++t)
        for (std::size_t j = 0; j < Mn; ++j) {
            MethodResult& r = res[(j + static_cast<std::size_t>(t)) % Mn];
            Out o;
            Stopwatch sw;
            run<false>(r.id, e, o);
            r.front_ns = std::min(r.front_ns, sw.elapsed_ns());
            do_not_optimize(o.l2_calls);  // 前段の結果を使ったことにする（計算が消されないように。計測区間の外）
            do_not_optimize(e.sink);
        }
    // スクリーニング単体・変換単体
    double scr30 = 1e300, scr210 = 1e300, scr_inc = 1e300, parse = 1e300;
    for (int t = 0; t < ftrials; ++t) {
        CrossLayerState st{};
        std::uint64_t pass = 0;
        Stopwatch sw;
        for (std::size_t i = 0; i < w.count; ++i) pass += screen_decimal_mod30(w.str(i), &st);
        scr30 = std::min(scr30, sw.elapsed_ns());
        sw.restart();
        for (std::size_t i = 0; i < w.count; ++i) pass += screen_decimal_mod210(w.str(i), &st);
        scr210 = std::min(scr210, sw.elapsed_ns());
        if (w.is_edit()) {
            DecimalEditScreen es;
            std::uint32_t cur = ~0u;
            sw.restart();
            for (std::size_t k = 0; k < w.count; ++k) {
                if (w.base_of[k] != cur) {
                    es.reset(w.bases[w.base_of[k]]);
                    cur = w.base_of[k];
                }
                pass += es.screen_edit<true>(w.pos_of[k], w.digit_of[k], &st);
            }
            scr_inc = std::min(scr_inc, sw.elapsed_ns());
        }
        sw.restart();
        for (std::size_t i = 0; i < w.count; ++i) {
            mpz_set_str(e.n, w.cstr(i), 10);
            pass += mpz_getlimbn(e.n, 0) & 1;
        }
        parse = std::min(parse, sw.elapsed_ns());
        do_not_optimize(pass);
    }
    for (MethodResult& r : res) {
        const int sc = info(r.id).screen;
        r.screen_ns = sc == 30 ? scr30 : sc == 210 ? scr210 : sc == -210 ? scr_inc : 0.0;
    }

    // 素数の集合の照合
    const std::vector<std::uint32_t>& ref = res[0].out.primes;
    auto find = [&](M m) -> const MethodResult& {
        for (const auto& r : res)
            if (r.id == m) return r;
        die("missing method");
    };
    const double t_gmp = find(M::ParseGmp).total_ns, t_eb = find(M::ParseEbpsw).total_ns;
    const double dn = static_cast<double>(w.count);
    const auto bits = static_cast<unsigned>(std::ceil(w.digits * std::log2(10.0)));
    std::printf("  %-11s d=%-4u (~%u bit) strings=%zu trials=%d%s  mpz_set_str=%.2f us/string\n", w.name.c_str(), w.digits,
                bits, w.count, trials,
                w.is_edit() ? (" last-digit edits=" + fx(100 * w.last_edit_fraction, 2) + "%").c_str() : "", parse / dn / 1e3);
    for (const MethodResult& r : res) {
        const MethodInfo& mi = info(r.id);
        const MethodResult& pr = find(mi.paired);
        const bool agrees = r.out.primes == ref;
        if (!agrees) ctx.failed = true;
        const double skip = 1.0 - static_cast<double>(r.out.conversions) / dn;
        const double theory = mi.screen == 0 ? 0.0 : skip_theory(w, mi.screen != 30);
        csv.write_row(w.name, w.digits, bits, w.count, mi.name, mi.in_spec ? 1 : 0, info(mi.paired).name, trials,
                      fx(r.total_ns / 1e6, 3), fx(r.total_ns / dn / 1e3, 3), r.out.set_str_calls, r.out.conversions, fx(skip, 5),
                      fx(theory, 5), r.out.l2_calls, r.out.primes.size(), fx(t_gmp / r.total_ns, 4), fx(t_eb / r.total_ns, 4),
                      fx(pr.total_ns / r.total_ns, 4), fx(r.front_ns / 1e6, 4), fx(r.front_ns / dn / 1e3, 4),
                      fx(pr.front_ns / r.front_ns, 4), fx(r.front_ns / r.total_ns, 5), fx(r.screen_ns / dn, 2), fx(parse / dn, 2), fx(w.last_edit_fraction, 5),
                      agrees ? 1 : 0);
        std::printf("    %-40s %10.2f ms  x%.4f vs pair  skip=%6.2f%% (theory %6.2f%%)  front-end x%6.3f  L2=%llu primes=%zu%s\n",
                    mi.name, r.total_ns / 1e6, pr.total_ns / r.total_ns, 100 * skip, 100 * theory, pr.front_ns / r.front_ns,
                    (unsigned long long)r.out.l2_calls, r.out.primes.size(), agrees ? "" : "  ** PRIME SET MISMATCH **");
    }
    std::printf("    (%.1f s)\n", sw_all.elapsed_s());
    std::fflush(stdout);
}

std::vector<unsigned> parse_list(const std::string& s) {
    std::vector<unsigned> v;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        char* end = nullptr;
        const unsigned long d = std::strtoul(tok.c_str(), &end, 10);
        if (*end != '\0' || d < 20 || d > 100000) die("--digits: expected comma-separated digit counts in [20, 100000]: " + s);
        v.push_back(static_cast<unsigned>(d));
    }
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    BenchmarkConfig cfg;
    try {
        cfg = BenchmarkConfig::from_args(argc, argv);
    } catch (const std::exception& e) {
        die(e.what());
    }
    auto extra = [&](const char* k, const char* def) {
        const std::string* v = cfg.find_extra(k);
        return v ? *v : std::string(def);
    };
    Ctx ctx;
    ctx.quick = cfg.quick;
    ctx.seed = cfg.seed;
    ctx.trials_override = std::atoi(extra("trials", "0").c_str());
    const std::vector<unsigned> digits = parse_list(extra("digits", "50,100,300,617,1234"));
    const std::string workload = extra("workload", "all");
    if (workload != "random" && workload != "edit" && workload != "all") die("--workload must be random, edit or all");
    const std::string* cnt = cfg.find_extra("count");
    const std::string out = cfg.output_csv.empty()
                                ? extra("out", ctx.quick ? "results/quick/decimal_screening.csv" : "results/decimal_screening.csv")
                                : cfg.output_csv;

    std::printf("bench_decimal_str: quick=%d workload=%s seed=%llu out=%s GMP %s\n", ctx.quick ? 1 : 0, workload.c_str(),
                (unsigned long long)ctx.seed, out.c_str(), gmp_version);
#ifdef PR_BUILD_FLAGS
    std::printf("build: %s [%s] %s\n", PR_BUILD_TYPE, PR_BUILD_FLAGS, PR_COMPILER_ID);
#endif
    Stopwatch total;
    {
        Stopwatch sw;
        const std::uint64_t bad = self_test_u64(ctx.seed);
        std::printf("self-test: decimal screening == u64 mod30/mod210 for n in [10, 2e6] and 1e6 random 64-bit n: %s (%.1f s)\n",
                    bad ? "FAILED" : "ok", sw.elapsed_s());
        if (bad) ctx.failed = true;
    }

    CsvWriter csv(out, {"workload",
                        "digits",
                        "approx_bits",
                        "strings",
                        "method",
                        "in_spec",
                        "paired_baseline",
                        "trials",
                        "total_ms",
                        "us_per_string",
                        "mpz_set_str_calls",
                        "conversions",
                        "parse_skipped_rate",
                        "parse_skipped_rate_theory",
                        "l2_calls",
                        "primes_found",
                        "speedup_vs_parse_then_gmp",
                        "speedup_vs_parse_then_ebpsw",
                        "speedup_vs_paired",
                        "frontend_ms",
                        "frontend_us_per_string",
                        "frontend_speedup_vs_paired",
                        "frontend_share_of_total",
                        "screen_ns_per_string",
                        "parse_ns_per_string",
                        "last_digit_edit_fraction",
                        "prime_set_agrees"});
    for (unsigned d : digits) {
        std::size_t n;
        if (cnt) n = std::stoul(*cnt);
        else if (!ctx.quick) n = ctx.count;
        else n = d <= 300 ? 2000 : d <= 700 ? 500 : 200;
        const int trials = ctx.trials_override > 0 ? ctx.trials_override : d <= 100 ? 3 : d <= 300 ? 2 : 1;
        if (workload == "random" || workload == "all") {
            Workload w;
            make_random_list(w, d, n, ctx.seed * 1000003 + d);
            run_workload(ctx, w, csv, trials);
        }
        if (workload == "edit" || workload == "all") {
            Workload w;
            make_digit_edit(w, d, n, ctx.seed * 1000033 + d);
            run_workload(ctx, w, csv, trials);
        }
    }
    csv.close();
    std::printf("\n%s; wrote %s (%.1f s)\n",
                ctx.failed ? "FAILED: a check did not pass" : "all checks passed (prime sets identical across methods)",
                out.c_str(), total.elapsed_s());
    return ctx.failed ? 1 : 0;
}
