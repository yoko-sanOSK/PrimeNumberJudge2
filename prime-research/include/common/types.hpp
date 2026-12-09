// types.hpp
//
// 研究プロジェクト全体で共有する型
//   - CrossLayerState : 前段（法 30 / 法 210 のニブルフィルタ）から後段（Enhanced BPSW / Khashin）へ渡す剰余状態
//   - Stage / StageCounters / Metrics : パイプラインの段ごとの通過数・除外数・時間
//   - BenchmarkConfig : 計測の設定（ウォームアップ・標本数・1 標本の最小時間・乱数の種・出力先）
//
// 記号：判定対象 n = 10q + r（q = ⌊n/10⌋、r = n mod 10 ∈ {1, 3, 7, 9}）。
//       q を「10 進ブロック（decade）の番号」と呼ぶ。

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace prime_research {

// ===========================================================================
// CrossLayerState
// ===========================================================================
//
// 前段のフィルタが decade 番号 q の剰余を持ち回り（割り算なしの加算で更新できる）、後段へ渡す。
// 5 バイトの集成体（aggregate）。データの並びは仕様どおりで、関数はすべて constexpr のメンバ関数。
//
// この 4 つの値から求まる n の剰余（10 ≡ 2 (mod 8), 10 ≡ 1 (mod 3), 10 ≡ 0 (mod 5), 10 ≡ 3 (mod 7)）
//   n mod 8 = (2·q_mod4 + r) mod 8      … 2q mod 8 は q mod 4 だけで決まる
//   n mod 3 = (a_mod3 + r) mod 3
//   n mod 5 = r mod 5                   … r ∈ {1,3,7,9} なので 0 にならない
//   n mod 7 = (3·b_mod7 + r) mod 7       … has_mod7 のときだけ有効
// これらから、後段の D / c の探索に必要な小さいヤコビ記号 (−1/n), (2/n), (3/n), (5/n), (7/n) が
// n 全体を読まずに O(1) で求まる（多倍長の n では mpz_jacobi の 1 パス分を省ける）。

struct CrossLayerState {
    std::uint8_t q_mod4;  // (n / 10) % 4 ∈ {0, 1, 2, 3}
    std::uint8_t r;       // n % 10 ∈ {1, 3, 7, 9}
    std::uint8_t a_mod3;  // (n / 10) % 3 ∈ {0, 1, 2}
    std::uint8_t b_mod7;  // (n / 10) % 7 ∈ {0, 1, ..., 6}
    bool has_mod7;        // 法210拡張が有効な場合 true、法30のみの場合 false

    // ---- 生成 ----

    // n から直接作る（割り算あり。検算・単発判定用）。r が {1,3,7,9} でなければ is_valid() が false になる。
    [[nodiscard]] static constexpr CrossLayerState from_n(std::uint64_t n, bool with_mod7) noexcept {
        const std::uint64_t q = n / 10;
        return CrossLayerState{static_cast<std::uint8_t>(q % 4), static_cast<std::uint8_t>(n % 10),
                               static_cast<std::uint8_t>(q % 3),
                               static_cast<std::uint8_t>(with_mod7 ? q % 7 : 0), with_mod7};
    }

    // 同じ decade の別の下1桁
    [[nodiscard]] constexpr CrossLayerState with_digit(std::uint8_t digit) const noexcept {
        CrossLayerState s = *this;
        s.r = digit;
        return s;
    }

    // 次の decade（q → q + 1）。割り算を使わず、各剰余を 1 進めるだけ。
    [[nodiscard]] constexpr CrossLayerState next_decade() const noexcept {
        CrossLayerState s = *this;
        s.q_mod4 = static_cast<std::uint8_t>(q_mod4 == 3 ? 0 : q_mod4 + 1);
        s.a_mod3 = static_cast<std::uint8_t>(a_mod3 == 2 ? 0 : a_mod3 + 1);
        if (has_mod7) s.b_mod7 = static_cast<std::uint8_t>(b_mod7 == 6 ? 0 : b_mod7 + 1);
        return s;
    }

    // ---- 不変条件 ----

    [[nodiscard]] constexpr bool is_valid() const noexcept {
        const bool digit_ok = r == 1 || r == 3 || r == 7 || r == 9;
        return digit_ok && q_mod4 < 4 && a_mod3 < 3 && b_mod7 < 7 && (has_mod7 || b_mod7 == 0);
    }

    // ---- n の剰余（is_valid() を前提とする）----

    [[nodiscard]] constexpr unsigned n_mod4() const noexcept { return (2u * q_mod4 + r) % 4u; }
    [[nodiscard]] constexpr unsigned n_mod8() const noexcept { return (2u * q_mod4 + r) % 8u; }
    [[nodiscard]] constexpr unsigned n_mod3() const noexcept { return (static_cast<unsigned>(a_mod3) + r) % 3u; }
    [[nodiscard]] constexpr unsigned n_mod5() const noexcept { return r % 5u; }
    // has_mod7 == false のときは意味を持たない（呼び出し側で has_mod7 を確かめること）
    [[nodiscard]] constexpr unsigned n_mod7() const noexcept { return (3u * b_mod7 + r) % 7u; }

    // n mod 120（= 8·3·5）と n mod 840（= 8·3·5·7）を中国剰余定理で組み立てる
    [[nodiscard]] constexpr unsigned n_mod120() const noexcept {
        // 120 = 8·15。x ≡ n8 (mod 8), x ≡ n15 (mod 15)。15·7 ≡ 1 (mod 8), 8·2 ≡ 1 (mod 15)
        const unsigned n15 = crt_3_5(n_mod3(), n_mod5());
        return (n_mod8() * 105u + n15 * 16u) % 120u;
    }
    [[nodiscard]] constexpr unsigned n_mod840() const noexcept {
        // 840 = 120·7。120 ≡ 1 (mod 7) なので x = n120 + 120·((n7 − n120) mod 7)
        const unsigned n120 = n_mod120();
        const unsigned t = (n_mod7() + 7u - n120 % 7u) % 7u;
        return n120 + 120u * t;
    }

    // ---- 前段の判定 ----

    // 法 30：n は 2, 3, 5 で割り切れない（r ∈ {1,3,7,9} で 2, 5 は済み）
    [[nodiscard]] constexpr bool passes_mod30() const noexcept { return n_mod3() != 0; }
    // 法 210：さらに 7 で割り切れない（has_mod7 == false なら法 30 と同じ）
    [[nodiscard]] constexpr bool passes_mod210() const noexcept {
        return passes_mod30() && (!has_mod7 || n_mod7() != 0);
    }

    // ---- 小さいヤコビ記号（n は奇数、is_valid() を前提）----
    // 戻り値は −1, 0, +1。0 は n がその素数で割り切れる場合。

    [[nodiscard]] constexpr int jacobi_minus1() const noexcept { return n_mod4() == 1 ? 1 : -1; }
    [[nodiscard]] constexpr int jacobi_2() const noexcept {
        const unsigned m = n_mod8();
        return (m == 1 || m == 7) ? 1 : -1;
    }
    // (3/n) = (n/3)·(−1)^{(n−1)/2}（3 ≡ 3 (mod 4) の相互法則）
    [[nodiscard]] constexpr int jacobi_3() const noexcept {
        const unsigned m = n_mod3();
        const int leg = m == 0 ? 0 : (m == 1 ? 1 : -1);
        return n_mod4() == 3 ? -leg : leg;
    }
    // (5/n) = (n/5)（5 ≡ 1 (mod 4)）。平方剰余 mod 5 は {1, 4}
    [[nodiscard]] constexpr int jacobi_5() const noexcept {
        const unsigned m = n_mod5();
        return (m == 1 || m == 4) ? 1 : -1;
    }
    // (7/n) = (n/7)·(−1)^{(n−1)/2}（7 ≡ 3 (mod 4)）。平方剰余 mod 7 は {1, 2, 4}。has_mod7 が必要
    [[nodiscard]] constexpr int jacobi_7() const noexcept {
        const unsigned m = n_mod7();
        const int leg = m == 0 ? 0 : ((m == 1 || m == 2 || m == 4) ? 1 : -1);
        return n_mod4() == 3 ? -leg : leg;
    }

private:
    // x ≡ a (mod 3), x ≡ b (mod 5) の 0 ≤ x < 15
    static constexpr unsigned crt_3_5(unsigned a, unsigned b) noexcept {
        // 5·2 ≡ 1 (mod 3), 3·2 ≡ 1 (mod 5)
        return (a * 10u + b * 6u) % 15u;
    }
};

static_assert(sizeof(CrossLayerState) == 5, "CrossLayerState must stay a packed 5-byte record");
static_assert(std::is_trivially_copyable_v<CrossLayerState>);
static_assert(std::is_standard_layout_v<CrossLayerState>);
static_assert(std::is_aggregate_v<CrossLayerState>);

namespace detail {
// コンパイル時の自己検査：n = 11 .. 11 + 2·840 の全ての候補で、導出した剰余とヤコビ記号が直接計算と一致する
constexpr int jacobi_small(std::int64_t a, std::uint64_t n) noexcept {  // n は正の奇数
    std::uint64_t x = static_cast<std::uint64_t>(((a % static_cast<std::int64_t>(n)) + static_cast<std::int64_t>(n)) %
                                                 static_cast<std::int64_t>(n));
    int t = 1;
    while (x != 0) {
        while ((x & 1) == 0) {
            x >>= 1;
            if (n % 8 == 3 || n % 8 == 5) t = -t;
        }
        const std::uint64_t tmp = x;
        x = n;
        n = tmp;
        if (x % 4 == 3 && n % 4 == 3) t = -t;
        x %= n;
    }
    return n == 1 ? t : 0;
}
constexpr bool cross_layer_state_self_test() noexcept {
    for (std::uint64_t n = 11; n < 11 + 2 * 840; ++n) {
        const std::uint64_t r = n % 10;
        if (r != 1 && r != 3 && r != 7 && r != 9) continue;
        const CrossLayerState s = CrossLayerState::from_n(n, true);
        if (!s.is_valid()) return false;
        if (s.n_mod4() != n % 4 || s.n_mod8() != n % 8 || s.n_mod3() != n % 3 || s.n_mod5() != n % 5 ||
            s.n_mod7() != n % 7 || s.n_mod120() != n % 120 || s.n_mod840() != n % 840)
            return false;
        if (s.passes_mod210() != (n % 3 != 0 && n % 7 != 0)) return false;
        if (s.jacobi_minus1() != jacobi_small(-1, n) || s.jacobi_2() != jacobi_small(2, n) ||
            s.jacobi_3() != jacobi_small(3, n) || s.jacobi_5() != jacobi_small(5, n) ||
            s.jacobi_7() != jacobi_small(7, n))
            return false;
        // 次の decade への更新が from_n と一致する
        if (n % 10 == 9 && s.next_decade().with_digit(1).n_mod840() != (n + 2) % 840) return false;
    }
    return true;
}
static_assert(cross_layer_state_self_test(), "CrossLayerState residue identities are broken");
}  // namespace detail

// ===========================================================================
// Stage / StageCounters / Metrics
// ===========================================================================

// パイプラインの段（研究の層構成に対応）
enum class Stage : std::uint8_t {
    Mod30Filter = 0,   // L0：法 30 のニブルマスク
    Mod210Filter,      // L0：法 210 の拡張（法 7 の分解マスク）
    SmallPrimeSieve,   // L1：小さい素数による篩・試し割り
    StrongBase2,       // L2：底 2 の強擬素数テスト
    FinalTest,         // L3：Enhanced BPSW の強リュカ部分 / Khashin の Frobenius テスト
};
inline constexpr std::size_t kNumStages = 5;

[[nodiscard]] constexpr std::string_view stage_name(Stage s) noexcept {
    switch (s) {
        case Stage::Mod30Filter: return "mod30_filter";
        case Stage::Mod210Filter: return "mod210_filter";
        case Stage::SmallPrimeSieve: return "small_prime_sieve";
        case Stage::StrongBase2: return "strong_base2";
        case Stage::FinalTest: return "final_test";
    }
    return "unknown";
}

struct StageCounters {
    std::uint64_t entered = 0;   // この段に入った候補の数
    std::uint64_t rejected = 0;  // この段で合成数と判定した数
    double elapsed_ns = 0.0;     // この段で使った時間の合計（計測しない場合は 0 のまま）

    [[nodiscard]] constexpr std::uint64_t passed() const noexcept { return entered - rejected; }
    [[nodiscard]] constexpr double reject_rate() const noexcept {
        return entered ? static_cast<double>(rejected) / static_cast<double>(entered) : 0.0;
    }
};

struct Metrics {
    std::uint64_t candidates = 0;       // パイプラインに入力した整数の数
    std::uint64_t probable_primes = 0;  // 最後まで通過した（素数と判定した）数
    double total_ns = 0.0;
    std::array<StageCounters, kNumStages> stages{};

    // ---- 後段のパラメータ選択の計数（Phase 2 で追加。上の項目と既存の関数は変更していない）----
    std::uint64_t param_selections = 0;   // D / c を選んだ回数
    std::uint64_t jacobi_calls = 0;       // ヤコビ記号を実際に計算した回数
    std::uint64_t square_checks = 0;      // 完全平方数の判定を実行した回数
    std::uint64_t jacobi_skipped_d5 = 0;  // Enhanced BPSW：r ∈ {3,7} から D = 5 を O(1) で確定
    std::uint64_t jacobi_skipped_d7 = 0;  // Enhanced BPSW：n mod 7 ∈ {3,5,6} から D = −7 を O(1) で確定
    std::uint64_t jacobi_skipped_d9 = 0;  // Enhanced BPSW：D = 9（gcd(n,3) = 1 なら必ず +1）を計算せずに飛ばした
    // Khashin：O(1) で c を確定した回数。奇素数版は [0] c = 3、[1] c = 5、[2] c = 7（[3]・[4] は 0）、
    // 原論文版は [0] c = −1、[1] c = 2、[2] c = 3、[3] c = 5、[4] c = 7。[5] はヤコビ記号の探索に戻った回数
    std::array<std::uint64_t, 6> khashin_decided{};

    [[nodiscard]] StageCounters& at(Stage s) noexcept { return stages[static_cast<std::size_t>(s)]; }
    [[nodiscard]] const StageCounters& at(Stage s) const noexcept { return stages[static_cast<std::size_t>(s)]; }

    void record(Stage s, bool rejected, double ns = 0.0) noexcept {
        StageCounters& c = at(s);
        ++c.entered;
        if (rejected) ++c.rejected;
        c.elapsed_ns += ns;
    }

    void merge(const Metrics& o) noexcept {
        candidates += o.candidates;
        probable_primes += o.probable_primes;
        total_ns += o.total_ns;
        for (std::size_t i = 0; i < kNumStages; ++i) {
            stages[i].entered += o.stages[i].entered;
            stages[i].rejected += o.stages[i].rejected;
            stages[i].elapsed_ns += o.stages[i].elapsed_ns;
        }
        param_selections += o.param_selections;
        jacobi_calls += o.jacobi_calls;
        square_checks += o.square_checks;
        jacobi_skipped_d5 += o.jacobi_skipped_d5;
        jacobi_skipped_d7 += o.jacobi_skipped_d7;
        jacobi_skipped_d9 += o.jacobi_skipped_d9;
        for (std::size_t i = 0; i < khashin_decided.size(); ++i) khashin_decided[i] += o.khashin_decided[i];
    }

    // 段の通過数の整合性：使われた段（entered > 0）だけを順に見て、
    // 前の段を通過した数 == 次の段に入った数、最後の段を通過した数 == probable_primes。
    // 前段で確定的に素数と分かって途中で抜ける候補がある設計では、呼び出し側で別に数えること。
    [[nodiscard]] bool is_consistent() const noexcept {
        std::uint64_t expected = candidates;
        bool any = false;
        for (const StageCounters& c : stages) {
            if (c.entered == 0) continue;
            if (c.rejected > c.entered || c.entered != expected) return false;
            expected = c.passed();
            any = true;
        }
        return !any || expected == probable_primes;
    }
};

// ===========================================================================
// BenchmarkConfig
// ===========================================================================

struct BenchmarkConfig {
    std::size_t warmup_runs = 3;          // 計測前の空回し（キャッシュ・分岐予測・周波数を安定させる）
    std::size_t measured_runs = 30;       // 標本数
    double min_sample_ns = 1.0e6;         // 1 標本の最小時間。短い処理は batch 回まとめて 1 標本にする
    std::uint64_t max_batch = 1ull << 30; // batch の上限
    std::uint64_t seed = 20261130;        // 乱数の種（入力データの生成に使う）
    std::string label;                    // 実験・条件の名前（CSV の列に入れる）
    std::string output_csv;               // 出力先（空なら出力しない）
    bool quick = false;                   // 短縮版（問題サイズを小さくする。各実験で解釈する）
    // 実験ごとの追加の引数（--key=value のうち上記以外）
    std::vector<std::pair<std::string, std::string>> extra;

    // 値の範囲を確かめる。おかしければ std::invalid_argument
    void validate() const {
        if (measured_runs == 0) throw std::invalid_argument("BenchmarkConfig: measured_runs must be >= 1");
        if (!(min_sample_ns >= 0.0)) throw std::invalid_argument("BenchmarkConfig: min_sample_ns must be >= 0");
        if (max_batch == 0) throw std::invalid_argument("BenchmarkConfig: max_batch must be >= 1");
    }

    [[nodiscard]] const std::string* find_extra(std::string_view key) const noexcept {
        for (const auto& [k, v] : extra)
            if (k == key) return &v;
        return nullptr;
    }

    // --warmup=N --runs=N --min-sample-ms=X --max-batch=N --seed=N --label=S --csv=PATH --quick
    // （--key value の形も可）。それ以外の --key=value は extra に入る。
    [[nodiscard]] static BenchmarkConfig from_args(int argc, const char* const* argv) {
        BenchmarkConfig c;
        for (int i = 1; i < argc; ++i) {
            std::string_view a = argv[i];
            if (a.substr(0, 2) != "--") throw std::invalid_argument("unexpected argument: " + std::string(a));
            a.remove_prefix(2);
            std::string key, value;
            const auto eq = a.find('=');
            if (eq != std::string_view::npos) {
                key = std::string(a.substr(0, eq));
                value = std::string(a.substr(eq + 1));
            } else {
                key = std::string(a);
                if (i + 1 < argc && std::string_view(argv[i + 1]).substr(0, 2) != "--") value = argv[++i];
                else value = "1";
            }
            if (key == "warmup") c.warmup_runs = static_cast<std::size_t>(parse_u64(value, key));
            else if (key == "runs") c.measured_runs = static_cast<std::size_t>(parse_u64(value, key));
            else if (key == "min-sample-ms") c.min_sample_ns = parse_double(value, key) * 1.0e6;
            else if (key == "max-batch") c.max_batch = parse_u64(value, key);
            else if (key == "seed") c.seed = parse_u64(value, key);
            else if (key == "label") c.label = value;
            else if (key == "csv") c.output_csv = value;
            else if (key == "quick") c.quick = value != "0" && value != "false";
            else c.extra.emplace_back(std::move(key), std::move(value));
        }
        c.validate();
        return c;
    }

private:
    static std::uint64_t parse_u64(const std::string& s, const std::string& key) {
        std::size_t pos = 0;
        unsigned long long v = 0;
        try {
            v = std::stoull(s, &pos, 10);
        } catch (const std::exception&) {
            throw std::invalid_argument("--" + key + ": not an unsigned integer: " + s);
        }
        if (pos != s.size() || (!s.empty() && s[0] == '-'))
            throw std::invalid_argument("--" + key + ": not an unsigned integer: " + s);
        return static_cast<std::uint64_t>(v);
    }
    static double parse_double(const std::string& s, const std::string& key) {
        std::size_t pos = 0;
        double v = 0;
        try {
            v = std::stod(s, &pos);
        } catch (const std::exception&) {
            throw std::invalid_argument("--" + key + ": not a number: " + s);
        }
        if (pos != s.size()) throw std::invalid_argument("--" + key + ": not a number: " + s);
        return v;
    }
};

}  // namespace prime_research
