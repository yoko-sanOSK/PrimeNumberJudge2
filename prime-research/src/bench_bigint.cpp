// bench_bigint.cpp
//
// Phase 4 の多倍長ベンチマーク。3 つの CSV を出力する（既定の出力先 results/、--quick では results/quick/）。
//
//   3-A  bigint_nextprime_comparison.csv
//        k ∈ {65, 128, 256, 512, 1024, 2048} bit、固定シードの開始点 200 個（2048bit は 50 個）から次の素数を
//        見つけるまでの総時間・L2 の呼び出し回数を方式ごとに比べる。全方式の答えを mpz_nextprime と照合する。
//        仕様の 9 方式（in_spec = 1。Khashin は奇素数版と原論文版の両方）に、差の要因を切り分けるための 5 方式
//        （in_spec = 0）を加える：
//          mod210_fold105+ebpsw                        : 提案法の単発判定版（法 105 の畳み込み）を 1 個ずつ
//          openssl_sieve_Bstar+ebpsw                   : OpenSSL 型の篩を B*_corr まで（上界の効果）
//          hybrid_L0_mod210_L1_openssl_bound+ebpsw_crosslayer : OpenSSL と同じ上界のハイブリッド（L0 の効果）
//          hybrid_L0_mod210_L1_ED+ebpsw_crosslayer     : 上界を補正前の E/D にしたハイブリッド（補正の効果）
//          hybrid_L0_mod210_L1_adaptive+mr2_khashin_crosslayer : 底 2 の MR の後に Khashin
//        "adaptive" の上界は、OpenSSL がビット長の表（openssl_bound_for_bits）、ハイブリッドがその場で測った
//        補正版 B*_corr = E/(D + I/S)（3-B と同じ式）。CSV の B_star_theory は従来どおり E/D、I_ns と B_star_corr に
//        補正版の値を記録する。上界はどちらも素数表の上限 3,999,971 で頭打ちにする（clamp_bound）。
//        gmp_nextprime_ref の L2 呼び出し回数などは GMP の内部で観測できないため −1 とする。
//
//   3-B  bigint_cutoff_sweep.csv
//        k ∈ {128, …, 2048} で L1 の上界 B を掃引する。B = 5 は法 30 のニブル走査のみ、B = 7 は法 210 のみ、
//        B ≥ 11 は法 210 + L1（11 ≤ p ≤ B）。L2 は ebpsw_crosslayer。仕様の 12 点（grid = spec）に、
//        理論値 B*（grid = B_star）と、B* が 10000 を超える場合の確認点（grid = extended：3×10^4, 10^5, 3×10^5,
//        999,983。B* が 3×10^5 を超える場合はさらに 1,999,993 と素数表の上限 3,999,971）を加える。
//        B と B* は素数表の上限 3,999,971 で頭打ちにする（clamp_bound）。
//        E（底 2 の MR 1 回）と D（単精度の剰余チェック 1 回）はその場で測る。初期剰余の費用 I（L1 の素数 1 個・探索 1 回
//        あたり）も測り、補正した理論値 B*_corr = E/(D + I/S)（grid = B_star_corr）も格子に加える。CSV の I_ns と
//        B_star_corr にその値を記録する（B_star_theory は従来どおり E/D）。
//        T_model = L2 呼び出し回数 · E + L1 のチェック回数 · D（L0 と最後の素数のリュカ検定を除く簡単なモデル）
//        さらに B ≥ 11 の行で T = c + E·L2 + D·(L1 チェック) を相対誤差の重み付き最小二乗（重み 1/T²）で当てはめ、
//        その場の E_fit / D_fit（D_fit は初期剰余の計算の償却分を含む実効値）と B*_fit = E_fit / D_fit、それぞれの
//        標準誤差（B*_fit はデルタ法）を記録する。fit_ok = 1 は E_fit, D_fit > 0 かつ B*_fit の標準誤差が B*_fit の
//        25% 以下のとき。0 のときの B*_fit は参考値（E_fit か D_fit が 0 以下なら −1）
//
//   3-C  bigint_crosslayer_breakdown.csv
//        k ∈ {128, …, 2048} の確定素数 1,000 個（Pocklington の定理で素数性を証明したもの。64bit 以下の段は
//        決定的 MR）に対し、ebpsw / khashin の標準版と層間連携版（法 30・法 210 の状態）の段ごとの時間
//        （CollectMetrics = true）と、計測なし（false）の 1 回あたりの時間、ヤコビ記号の呼び出し削減率を記録する。
//        Khashin は奇素数版（family = khashin）と原論文版（family = khashin_orig。c = −1, 2 で z = 2 + √c）の両方。
//
//   ./bench_bigint [--quick] [--part A|B|C|all] [--outdir results] [--trials N] [--bits 128,256] [--seed S]
//     --quick  : 開始点・素数の数を減らす（数十秒以内）。既定の出力先は results/quick
//     --trials : 3-A / 3-B の繰り返し回数（既定は k ≤ 256 で 5、512 で 3、1024 で 2（--quick では 1）、2048 で 1。
//                ただし 3-B の 2048bit は 3（--quick では 1）。L1 の項が探索時間の 1 割ほどしかなく、1 回だけでは
//                一時的な遅れで D_fit が決まらないため）。
//                1 回の試行で全方式（3-B では全ての B）を順番をずらしながら交互に測り、開始点ごとに trials 回の
//                最小値をとった和を総時間とする（共有環境で数十 ms 続く一時的な遅れを除くため）
//
// 終了コード：全方式の答えが一致し、3-C の全素数で全判定が素数を返せば 0、そうでなければ 1。

#include <gmp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "bigint/bpsw_mpz.hpp"
#include "bigint/khashin_mpz.hpp"
#include "bigint/pipeline_mpz.hpp"
#include "bigint/prefilters_mpz.hpp"
#include "common/csv_writer.hpp"
#include "common/fit.hpp"
#include "common/timer.hpp"
#include "common/types.hpp"
#include "u64/miller_rabin64.hpp"

using namespace prime_research;

namespace {

[[noreturn]] void die(const std::string& msg) {
    std::fprintf(stderr, "bench_bigint: %s\n", msg.c_str());
    std::exit(2);
}

std::string fx(double v, int prec = 3) {
    char b[64];
    std::snprintf(b, sizeof b, "%.*f", prec, v);
    return b;
}

double median_of(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return quantile_sorted(v, 0.5);
}

// mpz_t の固定長配列（作った後に大きさを変えない）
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

// 固定シードの k bit の開始点と、その答え（start 以上の最小の素数。mpz_nextprime による）
struct StartSet {
    unsigned long bits;
    MpzVec starts, refs;
    StartSet(unsigned long b, std::size_t n, std::uint64_t seed) : bits(b), starts(n), refs(n) {
        gmp_randstate_t rs;
        gmp_randinit_mt(rs);
        gmp_randseed_ui(rs, static_cast<unsigned long>(seed));
        for (std::size_t i = 0; i < n; ++i) {
            mpz_urandomb(starts[i], rs, bits);
            mpz_setbit(starts[i], bits - 1);
            mpz_sub_ui(refs[i], starts[i], 1);
            mpz_nextprime(refs[i], refs[i]);
        }
        gmp_randclear(rs);
    }
    [[nodiscard]] std::size_t size() const { return starts.size(); }
};

// ===========================================================================
// 探索の計測
// ===========================================================================

struct RunStats {
    double total_ns = 0;          // 全開始点の合計時間（開始点ごとに trials 回の最小値をとった和）
    double median_search_ns = 0;  // 1 回の探索時間（同じく最小値）の中央値
    long long l2_calls = 0, examined = 0, l1_checks = 0;  // 観測できなければ −1
    bool agrees = true;
    int trials = 0;
};

// 1 つの方式（生成器 + L2、または mpz_nextprime）。search は L2 の呼び出し回数を返す（観測できなければ −1）
class SearchRunner {
public:
    virtual ~SearchRunner() = default;
    virtual long long search(mpz_srcptr start, mpz_ptr out) = 0;
    [[nodiscard]] virtual GeneratorStats gen_stats() const { return {}; }
    [[nodiscard]] virtual bool observable() const { return true; }
};

// 生成器 + L2（CollectMetrics = false）。L2 が状態を使わないなら生成器に状態を作らせない
template <class Gen>
class GenRunner final : public SearchRunner {
public:
    template <class... A>
    GenRunner(L2Kind k, bool need_state, A&&... a) : gen_(std::forward<A>(a)...), l2_(k), need_state_(need_state) {}
    long long search(mpz_srcptr start, mpz_ptr out) override {
        long long calls = 0;
        gen_.init(start);
        for (;;) {
            gen_.next(out, need_state_ ? &st_ : nullptr);
            ++calls;
            if (l2_.test<false>(out, st_)) return calls;
        }
    }
    [[nodiscard]] GeneratorStats gen_stats() const override { return gen_.stats; }

private:
    Gen gen_;
    L2Tester l2_;
    bool need_state_;
    CrossLayerState st_{};
};

class GmpNextprimeRunner final : public SearchRunner {
public:
    long long search(mpz_srcptr start, mpz_ptr out) override {
        mpz_sub_ui(out, start, 1);
        mpz_nextprime(out, out);  // start 以上の最小の素数
        return -1;
    }
    [[nodiscard]] bool observable() const override { return false; }
};

// 全方式を交互に測る。試行 t では方式の順番を t だけずらし、各方式で全開始点を 1 回ずつ探索する。
// 同じ方式の試行の間に他の方式の時間が挟まるので、数十 ms 続く一時的な遅れが同じ開始点の全試行に重なりにくい。
// 開始点ごとに trials 回の最小値をとり、その和を総時間とする。回数と答えの照合は最初の試行で行う
std::vector<RunStats> measure_interleaved(std::vector<std::unique_ptr<SearchRunner>>& runners, const StartSet& s, int trials) {
    const std::size_t M = runners.size(), n = s.size();
    std::vector<std::vector<double>> best(M, std::vector<double>(n, 1e300));
    std::vector<RunStats> res(M);
    mpz_t out;
    mpz_init(out);
    if (n >= 10)
        for (auto& r : runners) (void)r->search(s.starts[0], out);  // ウォームアップ
    for (int t = 0; t < trials; ++t) {
        for (std::size_t j = 0; j < M; ++j) {
            const std::size_t m = (j + static_cast<std::size_t>(t)) % M;
            SearchRunner& run = *runners[m];
            RunStats& r = res[m];
            for (std::size_t i = 0; i < n; ++i) {
                Stopwatch sw;
                const long long calls = run.search(s.starts[i], out);
                best[m][i] = std::min(best[m][i], sw.elapsed_ns());
                if (t == 0) {
                    if (run.observable()) {
                        const GeneratorStats g = run.gen_stats();
                        r.l2_calls += calls;
                        r.examined += static_cast<long long>(g.examined);
                        r.l1_checks += static_cast<long long>(g.l1_checks);
                    }
                    if (mpz_cmp(out, s.refs[i]) != 0) r.agrees = false;
                }
            }
        }
    }
    mpz_clear(out);
    for (std::size_t m = 0; m < M; ++m) {
        RunStats& r = res[m];
        r.trials = trials;
        if (!runners[m]->observable()) r.l2_calls = r.examined = r.l1_checks = -1;
        r.total_ns = std::accumulate(best[m].begin(), best[m].end(), 0.0);
        r.median_search_ns = median_of(best[m]);
    }
    return res;
}

// 上界 B 以下の最大の素数（B < 3 なら 2）
std::uint64_t largest_prime_le(std::uint64_t B) {
    std::uint64_t q = 2;
    for (std::uint64_t p : odd_primes_table()) {
        if (p > B) break;
        q = p;
    }
    return q;
}

// ===========================================================================
// 確定素数（Pocklington の定理による証明つき）
// ===========================================================================
//
// n − 1 = 2R·q（q は証明済みの素数、q^2 > n）で、ある a について a^{n−1} ≡ 1 (mod n) かつ
// gcd(a^{2R} − 1, n) = 1 なら、n の素因数 p はすべて p ≡ 1 (mod q) を満たし p > q > √n なので n は素数。
// q は同じ方法で再帰的に作り、64bit 以下は決定的 MR（Sinclair の 7 底。2^64 未満の全数で正しい）で確かめる。
struct ProofWork {
    mpz_t q, R, lo, hi, x, y, g, e;
    ProofWork() { mpz_inits(q, R, lo, hi, x, y, g, e, nullptr); }
    ~ProofWork() { mpz_clears(q, R, lo, hi, x, y, g, e, nullptr); }
    ProofWork(const ProofWork&) = delete;
    ProofWork& operator=(const ProofWork&) = delete;
};

void proven_prime(mpz_ptr n, unsigned long bits, gmp_randstate_t rs) {
    if (bits <= 64) {
        for (;;) {
            std::uint64_t v = gmp_urandomb_ui(rs, bits);
            v |= std::uint64_t{1} << (bits - 1);
            v |= 1;
            if (is_prime_mr_det64(v)) {
                mpz_set_ui(n, v);
                return;
            }
        }
    }
    ProofWork w;  // 再帰の段ごとに確保（素数 1 個あたり数段。探索の費用に比べて小さい）
    const unsigned long qbits = (bits + 3) / 2;  // q ≥ 2^{qbits−1}、q^2 ≥ 2^{2·qbits−2} ≥ 2^bits > n
    proven_prime(w.q, qbits, rs);
    // n = 2Rq + 1 ∈ [2^{bits−1}, 2^bits − 1]
    mpz_mul_2exp(w.e, w.q, 1);  // e = 2q
    mpz_set_ui(w.lo, 1);
    mpz_mul_2exp(w.lo, w.lo, bits - 1);
    mpz_sub_ui(w.lo, w.lo, 1);
    mpz_cdiv_q(w.lo, w.lo, w.e);  // ⌈(2^{bits−1} − 1)/2q⌉
    mpz_set_ui(w.hi, 1);
    mpz_mul_2exp(w.hi, w.hi, bits);
    mpz_sub_ui(w.hi, w.hi, 2);
    mpz_fdiv_q(w.hi, w.hi, w.e);  // ⌊(2^bits − 2)/2q⌋
    mpz_sub(w.hi, w.hi, w.lo);
    mpz_add_ui(w.hi, w.hi, 1);  // 個数
    for (;;) {
        mpz_urandomm(w.R, rs, w.hi);
        mpz_add(w.R, w.R, w.lo);
        mpz_mul(n, w.R, w.e);
        mpz_add_ui(n, n, 1);
        if (filter_gmp_primorial53(n) != FilterVerdict::Pass) continue;
        if (filter_naive_trial_div(n, 2000) != FilterVerdict::Pass) continue;
        mpz_mul_2exp(w.g, w.R, 1);  // 2R
        for (unsigned long a : {2ul, 3ul, 5ul, 7ul, 11ul, 13ul, 17ul, 19ul, 23ul, 29ul}) {
            mpz_set_ui(w.x, a);
            mpz_powm(w.x, w.x, w.g, n);  // x = a^{2R}
            mpz_powm(w.y, w.x, w.q, n);  // y = a^{n−1}
            if (mpz_cmp_ui(w.y, 1) != 0) break;  // フェルマーの判定で合成数
            mpz_sub_ui(w.y, w.x, 1);
            mpz_gcd(w.y, w.y, n);
            if (mpz_cmp_ui(w.y, 1) == 0) return;  // 証明できた
            if (mpz_cmp(w.y, n) != 0) break;       // 自明でない約数：合成数
            // x ≡ 1：この a では決まらない。次の a へ
        }
    }
}

// ===========================================================================
// 設定
// ===========================================================================

struct Ctx {
    bool quick = false;
    int trials_override = 0;
    std::uint64_t seed = 20261130;
    std::vector<unsigned long> bits_filter;
    std::map<unsigned long, EDCalibration> cal;
    bool failed = false;

    [[nodiscard]] bool want(unsigned long k) const {
        return bits_filter.empty() || std::find(bits_filter.begin(), bits_filter.end(), k) != bits_filter.end();
    }
    [[nodiscard]] int trials_for(unsigned long k) const {
        if (trials_override > 0) return trials_override;
        if (k <= 256) return 5;
        if (k <= 512) return 3;
        return quick || k > 1024 ? 1 : 2;
    }
    // 3-B（上界の掃引）の繰り返し回数。2048bit では L1 の項が探索時間の 1 割ほどしかなく、開始点 16 個を 1 回測る
    // だけでは一時的な遅れ（数 %）に埋もれて D_fit が決まらない（共有 Xeon で残差 4.8% → 3 回の最小値で 1.4%）
    [[nodiscard]] int sweep_trials_for(unsigned long k) const {
        if (trials_override > 0) return trials_override;
        if (!quick && k >= 2048) return 3;
        return trials_for(k);
    }
    const EDCalibration& calibration(unsigned long k) {
        auto it = cal.find(k);
        if (it != cal.end()) return it->second;
        gmp_randstate_t rs;
        gmp_randinit_mt(rs);
        gmp_randseed_ui(rs, static_cast<unsigned long>(seed + 7 * k));
        const EDCalibration c = calibrate_E_D(k, rs, quick ? 15 : 40);
        gmp_randclear(rs);
        return cal.emplace(k, c).first->second;
    }
};

std::size_t count_l1_primes(std::uint64_t B) {
    std::size_t c = 0;
    for (std::uint64_t p : odd_primes_table()) {
        if (p > B) break;
        if (p >= 11) ++c;
    }
    return c;
}

// ===========================================================================
// 3-A
// ===========================================================================

struct RowA {
    std::string method;
    bool in_spec;
    std::string l0, filter;
    std::uint64_t B;
    std::string l2;
    RunStats r{};
};

void experiment_A(Ctx& ctx, const std::filesystem::path& out) {
    CsvWriter csv(out, {"k",
                        "method",
                        "in_spec",
                        "l0",
                        "filter",
                        "B",
                        "l2",
                        "starts",
                        "trials",
                        "total_ms",
                        "mean_us_per_search",
                        "median_us_per_search",
                        "l2_calls_total",
                        "l2_calls_per_search",
                        "candidates_examined_per_search",
                        "l1_checks_per_search",
                        "slowdown_vs_openssl_adaptive",
                        "slowdown_vs_gmp_nextprime",
                        "slowdown_vs_best",
                        "E_ns",
                        "D_ns",
                        "B_star_theory",
                        "I_ns",
                        "B_star_corr",
                        "agrees"});
    std::printf("\n=== 3-A next-prime comparison -> %s\n", out.string().c_str());
    const std::vector<unsigned long> ks = {65, 128, 256, 512, 1024, 2048};
    for (unsigned long k : ks) {
        if (!ctx.want(k)) continue;
        const std::size_t n = ctx.quick ? (k <= 128 ? 40 : k == 256 ? 20 : k == 512 ? 10 : k == 1024 ? 4 : 1)
                                        : (k == 2048 ? 50 : 200);
        const int trials = ctx.trials_for(k);
        Stopwatch sw_k;
        const StartSet s(k, n, ctx.seed * 1000003 + k);
        const EDCalibration& cal = ctx.calibration(k);
        const std::uint64_t Bstar = clamp_bound(cal.B_star());  // 補正前の E/D（要因の切り分け用）
        const std::uint64_t Bcorr = clamp_bound(cal.B_star_corr());  // ハイブリッドの上界 E/(D + I/S)
        const std::uint64_t Bossl = openssl_bound_for_bits(k);
        const std::uint64_t Bstar_p = largest_prime_le(Bstar);
        const std::uint64_t Bcorr_p = largest_prime_le(Bcorr);
        using P53 = PerCandidateFilterGenerator<filter_gmp_primorial53>;
        using F34 = PerCandidateFilterGenerator<filter_gmp_word_folding_34lsub1>;
        using F105 = PerCandidateFilterGenerator<filter_mod210_single_word_folding>;
        std::vector<RowA> rows;
        std::vector<std::unique_ptr<SearchRunner>> runners;
        auto add = [&](RowA row, std::unique_ptr<SearchRunner> run) {
            rows.push_back(std::move(row));
            runners.push_back(std::move(run));
        };
        add({"gmp_nextprime_ref", true, "gmp_internal", "gmp_internal", 0, "gmp_internal"}, std::make_unique<GmpNextprimeRunner>());
        add({"proposal_mod30_only+ebpsw", true, "nibble_mod30", "none", 5, "ebpsw"},
            std::make_unique<GenRunner<ProposalMod30Only>>(L2Kind::EbpswStd, false));
        add({"proposal_mod210_only+ebpsw", true, "nibble_mod210", "none", 7, "ebpsw"},
            std::make_unique<GenRunner<ProposalMod210Only>>(L2Kind::EbpswStd, false));
        add({"gmp_pp53+ebpsw", true, "odd", "primorial53_per_candidate", 53, "ebpsw"},
            std::make_unique<GenRunner<P53>>(L2Kind::EbpswStd, false));
        add({"word_fold_34lsub1+ebpsw", true, "odd", "fold_2^48-1_per_candidate(9_primes)", 673, "ebpsw"},
            std::make_unique<GenRunner<F34>>(L2Kind::EbpswStd, false));
        add({"openssl_sieve_adaptive+ebpsw", true, "odd", "incremental_sieve(openssl_table)", Bossl, "ebpsw"},
            std::make_unique<GenRunner<IncrementalSieveOpenSSL>>(L2Kind::EbpswStd, false, Bossl));
        add({"hybrid_L0_mod210_L1_adaptive+ebpsw_crosslayer", true, "nibble_mod210", "L1_incremental(B*corr=E/(D+I/S))",
             Bcorr_p, "ebpsw_crosslayer"},
            std::make_unique<GenRunner<HybridL0L1Generator>>(L2Kind::EbpswCross, true, Bcorr, true));
        add({"hybrid_L0_mod210_L1_adaptive+khashin_crosslayer", true, "nibble_mod210", "L1_incremental(B*corr=E/(D+I/S))",
             Bcorr_p, "khashin_crosslayer"},
            std::make_unique<GenRunner<HybridL0L1Generator>>(L2Kind::KhashinCross, true, Bcorr, true));
        add({"hybrid_L0_mod210_L1_adaptive+khashin_orig_crosslayer", true, "nibble_mod210",
             "L1_incremental(B*corr=E/(D+I/S))", Bcorr_p, "khashin_orig_crosslayer"},
            std::make_unique<GenRunner<HybridL0L1Generator>>(L2Kind::KhashinOrigCross, true, Bcorr, true));
        // ---- 要因の切り分け（仕様外）----
        add({"mod210_fold105+ebpsw", false, "odd", "fold_105_per_candidate", 7, "ebpsw"},
            std::make_unique<GenRunner<F105>>(L2Kind::EbpswStd, false));
        add({"openssl_sieve_Bstar+ebpsw", false, "odd", "incremental_sieve(B*corr=E/(D+I/S))", Bcorr_p, "ebpsw"},
            std::make_unique<GenRunner<IncrementalSieveOpenSSL>>(L2Kind::EbpswStd, false, Bcorr));
        add({"hybrid_L0_mod210_L1_openssl_bound+ebpsw_crosslayer", false, "nibble_mod210", "L1_incremental(openssl_table)",
             Bossl, "ebpsw_crosslayer"},
            std::make_unique<GenRunner<HybridL0L1Generator>>(L2Kind::EbpswCross, true, Bossl, true));
        add({"hybrid_L0_mod210_L1_ED+ebpsw_crosslayer", false, "nibble_mod210", "L1_incremental(B*=E/D)", Bstar_p,
             "ebpsw_crosslayer"},
            std::make_unique<GenRunner<HybridL0L1Generator>>(L2Kind::EbpswCross, true, Bstar, true));
        add({"hybrid_L0_mod210_L1_adaptive+mr2_khashin_crosslayer", false, "nibble_mod210", "L1_incremental(B*corr=E/(D+I/S))",
             Bcorr_p, "mr2+khashin_crosslayer"},
            std::make_unique<GenRunner<HybridL0L1Generator>>(L2Kind::Mr2KhashinCross, true, Bcorr, true));
        const std::vector<RunStats> stats = measure_interleaved(runners, s, trials);
        for (std::size_t i = 0; i < rows.size(); ++i) rows[i].r = stats[i];

        double t_ossl = 0, t_gmp = 0, t_best = 1e300;
        for (const RowA& r : rows) {
            if (r.method == "openssl_sieve_adaptive+ebpsw") t_ossl = r.r.total_ns;
            if (r.method == "gmp_nextprime_ref") t_gmp = r.r.total_ns;
            t_best = std::min(t_best, r.r.total_ns);
        }
        const double dn = static_cast<double>(n);
        std::printf("  k=%-4lu starts=%-3zu trials=%d  E=%.0f ns D=%.2f ns I=%.2f ns B*=E/D=%.0f B*corr=%.0f "
                    "(L1 bound %llu, E/D bound %llu, openssl %llu)\n",
                    k, n, trials, cal.E_ns, cal.D_ns, cal.I_ns, cal.B_star(), cal.B_star_corr(), (unsigned long long)Bcorr,
                    (unsigned long long)Bstar, (unsigned long long)Bossl);
        for (const RowA& r : rows) {
            const bool obs = r.r.l2_calls >= 0;
            csv.write_row(k, r.method, r.in_spec ? 1 : 0, r.l0, r.filter, r.B, r.l2, n, r.r.trials, fx(r.r.total_ns / 1e6, 4),
                          fx(r.r.total_ns / dn / 1e3, 3), fx(r.r.median_search_ns / 1e3, 3), r.r.l2_calls,
                          obs ? fx(static_cast<double>(r.r.l2_calls) / dn, 3) : std::string("-1"),
                          obs ? fx(static_cast<double>(r.r.examined) / dn, 3) : std::string("-1"),
                          obs ? fx(static_cast<double>(r.r.l1_checks) / dn, 3) : std::string("-1"), fx(r.r.total_ns / t_ossl, 4),
                          fx(r.r.total_ns / t_gmp, 4), fx(r.r.total_ns / t_best, 4), fx(cal.E_ns, 1), fx(cal.D_ns, 3),
                          fx(cal.B_star(), 1), fx(cal.I_ns, 3), fx(cal.B_star_corr(), 1), r.r.agrees ? 1 : 0);
            std::printf("    %-52s %10.3f ms  x%-7.3f vs openssl  L2/search %8s %s\n", r.method.c_str(), r.r.total_ns / 1e6,
                        r.r.total_ns / t_ossl, obs ? fx(static_cast<double>(r.r.l2_calls) / dn, 1).c_str() : "n/a",
                        r.r.agrees ? "" : "  ** MISMATCH **");
            if (!r.r.agrees) ctx.failed = true;
        }
        std::printf("    (%.1f s)\n", sw_k.elapsed_s());
        std::fflush(stdout);
    }
}

// ===========================================================================
// 3-B
// ===========================================================================

struct RowB {
    std::uint64_t B;
    std::string grid;
    std::string l0;
    std::size_t l1_primes = 0;
    RunStats r;
    double model_ns = 0;
};

void experiment_B(Ctx& ctx, const std::filesystem::path& out) {
    CsvWriter csv(out, {"k",
                        "B",
                        "grid",
                        "l0",
                        "l1_primes",
                        "starts",
                        "trials",
                        "E_ns",
                        "D_ns",
                        "B_star_theory",
                        "I_ns",
                        "B_star_corr",
                        "T_total_ms",
                        "T_us_per_search",
                        "T_rel_to_opt",
                        "l2_calls_per_search",
                        "l0_candidates_per_search",
                        "l1_checks_per_search",
                        "T_model_us_per_search",
                        "B_opt_measured",
                        "B_opt_model",
                        "E_fit_ns",
                        "D_fit_ns",
                        "B_star_fit",
                        "fit_r2",
                        "E_fit_se_ns",
                        "D_fit_se_ns",
                        "B_star_fit_se",
                        "fit_ok",
                        "is_opt",
                        "agrees"});
    std::printf("\n=== 3-B cutoff sweep -> %s\n", out.string().c_str());
    const std::vector<std::uint64_t> spec = {5, 7, 13, 31, 53, 149, 311, 719, 1619, 2657, 5000, 10000};
    for (unsigned long k : {128ul, 256ul, 512ul, 1024ul, 2048ul}) {
        if (!ctx.want(k)) continue;
        const std::size_t n = ctx.quick ? (k == 128 ? 40 : k == 256 ? 20 : k == 512 ? 8 : k == 1024 ? 3 : 1)
                                        : (k <= 256 ? 200 : k == 512 ? 100 : k == 1024 ? 40 : 16);
        const int trials = ctx.sweep_trials_for(k);
        Stopwatch sw_k;
        const StartSet s(k, n, ctx.seed * 1000033 + k);
        const EDCalibration& cal = ctx.calibration(k);
        const std::uint64_t Bstar = clamp_bound(cal.B_star());

        std::vector<std::pair<std::uint64_t, std::string>> grid;
        for (auto b : spec) grid.emplace_back(b, "spec");
        grid.emplace_back(Bstar, "B_star");
        grid.emplace_back(clamp_bound(cal.B_star_corr()), "B_star_corr");
        if (cal.B_star() > 10000) {
            std::vector<std::uint64_t> ext = ctx.quick ? std::vector<std::uint64_t>{100000}
                                                       : std::vector<std::uint64_t>{30000, 100000, 300000, 999983};
            // E/D が 3×10^5 を超える（2048bit）ときは 10^6 より右も測る。最適点が格子の右端に張り付かないように、
            // 素数表の上限（4×10^6 未満の最大の素数）まで広げる
            if (!ctx.quick && cal.B_star() > 300000) {
                ext.push_back(1999993);
                ext.push_back(max_table_prime());
            }
            for (auto b : ext) grid.emplace_back(b, "extended");
        }
        std::stable_sort(grid.begin(), grid.end(), [](auto& a, auto& b) { return a.first < b.first; });
        grid.erase(std::unique(grid.begin(), grid.end(), [](auto& a, auto& b) { return a.first == b.first; }), grid.end());

        std::vector<RowB> rows;
        std::vector<std::unique_ptr<SearchRunner>> runners;
        for (const auto& [B, label] : grid) {
            RowB row;
            row.B = B;
            row.grid = label;
            row.l0 = B < 7 ? "nibble_mod30" : "nibble_mod210";
            if (B < 7) {
                runners.push_back(std::make_unique<GenRunner<ProposalMod30Only>>(L2Kind::EbpswCross, true));
            } else if (B < 11) {
                runners.push_back(std::make_unique<GenRunner<ProposalMod210Only>>(L2Kind::EbpswCross, true));
            } else {
                row.l1_primes = count_l1_primes(B);
                runners.push_back(std::make_unique<GenRunner<HybridL0L1Generator>>(L2Kind::EbpswCross, true, B, true));
            }
            rows.push_back(std::move(row));
        }
        const std::vector<RunStats> stats = measure_interleaved(runners, s, trials);
        for (std::size_t i = 0; i < rows.size(); ++i) {
            rows[i].r = stats[i];
            rows[i].model_ns =
                static_cast<double>(rows[i].r.l2_calls) * cal.E_ns + static_cast<double>(rows[i].r.l1_checks) * cal.D_ns;
        }
        std::size_t opt = 0, opt_model = 0;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            if (rows[i].r.total_ns < rows[opt].r.total_ns) opt = i;
            if (rows[i].model_ns < rows[opt_model].model_ns) opt_model = i;
        }
        const double dn = static_cast<double>(n);
        // その場の当てはめ：L0 が同じ B ≥ 11 の行で、1 回の探索時間 = c + E·(L2 呼び出し) + D·(L1 チェック)。
        // D_fit は初期剰余の計算（L1 の素数の個数に比例し、チェック回数とほぼ共線）の償却分も含む実効値。
        // 揺らぎは時間に比例するので相対誤差で重み付けする（重みなしでは B の小さい、時間の長い点が当てはめを支配する）。
        // B*_fit の標準誤差が 25% を超えるときは決まらないとみなす（fit_ok = 0）
        constexpr double kFitRelSeMax = 0.25;
        double E_fit = 0, D_fit = 0, E_se = 0, D_se = 0, r2 = 0, B_fit = -1.0, B_se = -1.0;
        bool fit_ok = false;
        {
            std::vector<std::vector<double>> X;
            std::vector<double> y, w;
            for (const RowB& r : rows) {
                if (r.B < 11) continue;
                const double t = r.r.total_ns / dn;
                X.push_back({1.0, static_cast<double>(r.r.l2_calls) / dn, static_cast<double>(r.r.l1_checks) / dn});
                y.push_back(t);
                w.push_back(1.0 / (t * t));
            }
            const LsqFit fit = weighted_least_squares(X, y, w);
            if (fit.ok) {
                E_fit = fit.beta[1], D_fit = fit.beta[2], E_se = fit.se(1), D_se = fit.se(2), r2 = fit.r2;
                if (E_fit > 0 && D_fit > 0) {
                    const RatioEstimate q = ratio_with_se(E_fit, D_fit, fit.cov[1][1], fit.cov[2][2], fit.cov[1][2]);
                    B_fit = q.value, B_se = q.se;
                    fit_ok = B_se <= kFitRelSeMax * B_fit;
                }
            }
        }
        const double B_corr = cal.B_star_corr();
        std::printf("  k=%-4lu starts=%-3zu trials=%d  E=%.0f ns D=%.2f ns  B*=E/D=%.0f  B_opt(measured)=%llu  B_opt(model)=%llu\n"
                    "         init: I=%.2f ns/prime  S(B*_corr)=%.1f  I/S=%.3f ns  B*_corr=E/(D+I/S)=%.0f\n"
                    "         fit (weighted 1/T^2): E=%.0f±%.0f ns D_eff=%.3f±%.3f ns  B*_fit=%.0f±%.0f  R^2=%.4f  %s\n",
                    k, n, trials, cal.E_ns, cal.D_ns, cal.B_star(), (unsigned long long)rows[opt].B,
                    (unsigned long long)rows[opt_model].B, cal.I_ns, l1_survivors_per_search(k, B_corr),
                    cal.I_ns / l1_survivors_per_search(k, B_corr), B_corr, E_fit, E_se, D_fit, D_se, B_fit, B_se, r2,
                    fit_ok ? "ok" : "** B*_fit not determined (SE > 25% or D_fit <= 0) **");
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const RowB& r = rows[i];
            csv.write_row(k, r.B, r.grid, r.l0, r.l1_primes, n, r.r.trials, fx(cal.E_ns, 1), fx(cal.D_ns, 3), fx(cal.B_star(), 1),
                          fx(cal.I_ns, 3), fx(B_corr, 1), fx(r.r.total_ns / 1e6, 4), fx(r.r.total_ns / dn / 1e3, 3), fx(r.r.total_ns / rows[opt].r.total_ns, 4),
                          fx(static_cast<double>(r.r.l2_calls) / dn, 3), fx(static_cast<double>(r.r.examined) / dn, 3),
                          fx(static_cast<double>(r.r.l1_checks) / dn, 3), fx(r.model_ns / dn / 1e3, 3), rows[opt].B,
                          rows[opt_model].B, fx(E_fit, 1), fx(D_fit, 3), fx(B_fit, 1), fx(r2, 5), fx(E_se, 1), fx(D_se, 4),
                          fx(B_se, 1), fit_ok ? 1 : 0, i == opt ? 1 : 0, r.r.agrees ? 1 : 0);
            std::printf("    B=%-7llu %-8s T/search=%11.3f us (x%.3f)  L2/search=%7.2f  model=%11.3f us%s\n", (unsigned long long)r.B,
                        r.grid.c_str(), r.r.total_ns / dn / 1e3, r.r.total_ns / rows[opt].r.total_ns,
                        static_cast<double>(r.r.l2_calls) / dn, r.model_ns / dn / 1e3, r.r.agrees ? "" : "  ** MISMATCH **");
            if (!r.r.agrees) ctx.failed = true;
        }
        std::printf("    (%.1f s)\n", sw_k.elapsed_s());
        std::fflush(stdout);
    }
}

// ===========================================================================
// 3-C
// ===========================================================================

struct Variant {
    const char* method;
    const char* family;
    const char* state;
};
constexpr int kNumVariants = 9;
constexpr Variant kVariants[kNumVariants] = {
    {"ebpsw_mpz_std", "ebpsw", "none"},           {"ebpsw_mpz_crosslayer", "ebpsw", "mod30"},
    {"ebpsw_mpz_crosslayer", "ebpsw", "mod210"},  {"khashin_mpz_std", "khashin", "none"},
    {"khashin_mpz_crosslayer", "khashin", "mod30"}, {"khashin_mpz_crosslayer", "khashin", "mod210"},
    // Khashin の原論文版（c = −1, 2 で z = 2 + √c）。family を分けて、既存の図表（khashin）に混ざらないようにする
    {"khashin_mpz_orig_std", "khashin_orig", "none"},           {"khashin_mpz_orig_crosslayer", "khashin_orig", "mod30"},
    {"khashin_mpz_orig_crosslayer", "khashin_orig", "mod210"},
};
// 層間連携版と比べる標準版の添字（0 = ebpsw、3 = khashin、6 = khashin_orig）
constexpr int variant_base(int v) { return v / 3 * 3; }

template <bool C>
bool run_variant(int v, mpz_srcptr n, const CrossLayerState& s30, const CrossLayerState& s210, MpzWorkspace& w,
                 MpzPhaseMetrics& m) {
    switch (v) {
        case 0: return ebpsw_mpz_std<C>(n, w, &m);
        case 1: return ebpsw_mpz_crosslayer<C>(n, s30, w, m);
        case 2: return ebpsw_mpz_crosslayer<C>(n, s210, w, m);
        case 3: return khashin_mpz_std<C>(n, w, &m);
        case 4: return khashin_mpz_crosslayer<C>(n, s30, w, m);
        case 5: return khashin_mpz_crosslayer<C>(n, s210, w, m);
        case 6: return khashin_mpz_orig_std<C>(n, w, &m);
        case 7: return khashin_mpz_orig_crosslayer<C>(n, s30, w, m);
        default: return khashin_mpz_orig_crosslayer<C>(n, s210, w, m);
    }
}

void experiment_C(Ctx& ctx, const std::filesystem::path& out) {
    CsvWriter csv(out, {"k",
                        "method",
                        "family",
                        "state",
                        "primes",
                        "prime_source",
                        "ns_total_mean",
                        "ns_total_median",
                        "ns_mr2",
                        "ns_param_search",
                        "ns_lucas_or_frob",
                        "ns_phase_sum",
                        "param_search_share",
                        "jacobi_calls_total",
                        "jacobi_calls_per_prime",
                        "jacobi_reduction_rate",
                        "param_search_time_reduction",
                        "total_time_reduction",
                        "param_o1_rate",
                        "square_checks_per_prime",
                        "all_returned_prime"});
    std::printf("\n=== 3-C cross-layer breakdown -> %s\n", out.string().c_str());
    for (unsigned long k : {128ul, 256ul, 512ul, 1024ul, 2048ul}) {
        if (!ctx.want(k)) continue;
        const std::size_t N = ctx.quick ? (k == 128 ? 200 : k == 256 ? 100 : k == 512 ? 50 : k == 1024 ? 10 : 3) : 1000;
        Stopwatch sw_k;
        MpzVec primes(N);
        gmp_randstate_t rs;
        gmp_randinit_mt(rs);
        gmp_randseed_ui(rs, static_cast<unsigned long>(ctx.seed * 1000037 + k));
        std::size_t gmp_disagree = 0;
        for (std::size_t i = 0; i < N; ++i) {
            proven_prime(primes[i], k, rs);
            if (mpz_sizeinbase(primes[i], 2) != k) die("proven_prime returned a number of the wrong size");
            if (mpz_probab_prime_p(primes[i], 30) == 0) ++gmp_disagree;  // 証明と食い違えば実装の誤り
        }
        gmp_randclear(rs);
        const double t_gen = sw_k.elapsed_s();
        if (gmp_disagree) {
            std::printf("  ** %zu proven primes rejected by mpz_probab_prime_p **\n", gmp_disagree);
            ctx.failed = true;
        }

        MpzWorkspace w;
        MpzPhaseMetrics acc[kNumVariants], dummy;
        std::vector<double> ns[kNumVariants];
        bool all_true[kNumVariants];
        std::fill(std::begin(all_true), std::end(all_true), true);
        for (std::size_t i = 0; i < N; ++i) {
            mpz_srcptr x = primes[i];
            const CrossLayerState s30 = crosslayer_state_mpz(x, false), s210 = crosslayer_state_mpz(x, true);
            for (int j = 0; j < kNumVariants; ++j) {  // 順番による偏りを避けるため、素数ごとに先頭の方式をずらす
                const int v = static_cast<int>((static_cast<std::size_t>(j) + i) % kNumVariants);
                Stopwatch sw;
                const bool r = run_variant<false>(v, x, s30, s210, w, dummy);
                ns[v].push_back(sw.elapsed_ns());
                const bool r2 = run_variant<true>(v, x, s30, s210, w, acc[v]);
                if (!r || !r2) all_true[v] = false;
            }
        }
        const double dN = static_cast<double>(N);
        std::printf("  k=%-4lu primes=%zu (Pocklington-proven, generated in %.1f s)\n", k, N, t_gen);
        for (int v = 0; v < kNumVariants; ++v) {
            const MpzPhaseMetrics& m = acc[v];
            const int base = variant_base(v);
            const MpzPhaseMetrics& ms = acc[base];
            const double mean = std::accumulate(ns[v].begin(), ns[v].end(), 0.0) / dN;
            const double mean_std = std::accumulate(ns[base].begin(), ns[base].end(), 0.0) / dN;
            const double phase = (m.ns_mr2 + m.ns_param_search + m.ns_lucas_or_frob) / dN;
            const double jc = static_cast<double>(m.counts.jacobi_calls);
            const double jc_std = static_cast<double>(ms.counts.jacobi_calls);
            const double o1 = v < 3 ? static_cast<double>(m.counts.jacobi_skipped_d5 + m.counts.jacobi_skipped_d7) / dN
                                    : static_cast<double>(m.counts.khashin_decided[0] + m.counts.khashin_decided[1] +
                                                          m.counts.khashin_decided[2] + m.counts.khashin_decided[3] +
                                                          m.counts.khashin_decided[4]) /
                                          dN;
            csv.write_row(k, kVariants[v].method, kVariants[v].family, kVariants[v].state, N, "pocklington_proven", fx(mean, 1),
                          fx(median_of(ns[v]), 1), fx(m.ns_mr2 / dN, 1), fx(m.ns_param_search / dN, 1),
                          fx(m.ns_lucas_or_frob / dN, 1), fx(phase, 1), fx(m.ns_param_search / dN / phase, 6), m.counts.jacobi_calls,
                          fx(jc / dN, 4), fx(jc_std > 0 ? 1.0 - jc / jc_std : 0.0, 4),
                          fx(1.0 - m.ns_param_search / ms.ns_param_search, 4), fx(1.0 - mean / mean_std, 4), fx(o1, 4),
                          fx(static_cast<double>(m.counts.square_checks) / dN, 4), all_true[v] ? 1 : 0);
            std::printf("    %-24s %-6s total=%12.1f ns  mr2=%11.1f  param=%8.1f  %s=%11.1f  jacobi/prime=%.3f (-%5.1f%%)  O(1)=%5.1f%%%s\n",
                        kVariants[v].method, kVariants[v].state, mean, m.ns_mr2 / dN, m.ns_param_search / dN,
                        v < 3 ? "lucas" : "frob ", m.ns_lucas_or_frob / dN, jc / dN, jc_std > 0 ? 100.0 * (1.0 - jc / jc_std) : 0.0,
                        100.0 * o1, all_true[v] ? "" : "  ** NOT ALL PRIME **");
            if (!all_true[v]) ctx.failed = true;
        }
        std::printf("    (%.1f s)\n", sw_k.elapsed_s());
        std::fflush(stdout);
    }
}

std::vector<unsigned long> parse_bits(const std::string& s) {
    std::vector<unsigned long> v;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        char* end = nullptr;
        const unsigned long b = std::strtoul(tok.c_str(), &end, 10);
        if (*end != '\0' || b < 65 || b > 4096) die("--bits: expected comma-separated sizes in [65, 4096]: " + s);
        v.push_back(b);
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
    ctx.bits_filter = parse_bits(extra("bits", ""));
    const std::string part = extra("part", "all");
    // --quick の既定の出力先は results/quick（本番の results/ の CSV を上書きしない）
    const std::filesystem::path outdir = extra("outdir", ctx.quick ? "results/quick" : "results");
    if (part != "A" && part != "B" && part != "C" && part != "all") die("--part must be A, B, C or all");

    std::printf("bench_bigint: quick=%d part=%s seed=%llu outdir=%s GMP %s\n", ctx.quick ? 1 : 0, part.c_str(),
                (unsigned long long)ctx.seed, outdir.string().c_str(), gmp_version);
#ifdef PR_BUILD_FLAGS
    std::printf("build: %s [%s] %s\n", PR_BUILD_TYPE, PR_BUILD_FLAGS, PR_COMPILER_ID);
#endif
    Stopwatch total;
    if (part == "A" || part == "all") experiment_A(ctx, outdir / "bigint_nextprime_comparison.csv");
    if (part == "B" || part == "all") experiment_B(ctx, outdir / "bigint_cutoff_sweep.csv");
    if (part == "C" || part == "all") experiment_C(ctx, outdir / "bigint_crosslayer_breakdown.csv");
    std::printf("\n%s (%.1f s)\n", ctx.failed ? "FAILED: some method disagreed" : "all methods agree", total.elapsed_s());
    return ctx.failed ? 1 : 0;
}
