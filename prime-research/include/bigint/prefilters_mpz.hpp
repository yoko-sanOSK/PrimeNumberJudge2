// prefilters_mpz.hpp
//
// 多倍長（GMP）の前段フィルタと、次の素数を探すための候補生成器
//
// 単発判定向けフィルタ（戻り値 FilterVerdict：Composite / Pass / Prime。Prime は n 自身が調べた小さい素数のとき）
//   filter_naive_trial_div(n, B)          : B 以下の素数で mpz_fdiv_ui を 1 個ずつ
//   filter_gmp_primorial53(n)             : PP = 3·5·…·53 で mpz_fdiv_ui を 1 回、あとは単精度（GMP pprime_p.c 相当）
//   filter_gmp_word_folding_34lsub1(n)    : 2^48 ≡ 1 を使って 48bit ずつ足し込む（mpn_mod_34lsub1 と同じ考え方の自前実装）。
//                                           2^48 − 1 = 3^2·5·7·13·17·97·241·257·673 の 9 個の素数（と 2）を除く
//   filter_mod210_single_word_folding(n)  : 2^64 ≡ 16, 2^128 ≡ 46, 2^192 ≡ 1 (mod 105) で limb を重み 1, 16, 46 の周期で
//                                           1 語に畳み込み、3, 5, 7 の割り切れを逆元の乗算で判定する（除算命令なし）
//
// 連続探索向けの候補生成器（start 以上の候補を昇順に返す。next(out, st) は候補を out に入れ、st があれば
// CrossLayerState も入れる。多倍長の加算は返す候補についてだけ行う）
//   IncrementalSieveOpenSSL(B)  : OpenSSL の probable_prime と同じ。奇素数 p ≤ B の mods[i] = n0 mod p_i を 1 回求め、
//                                 delta を 2 ずつ進めて (mods[i] + delta) mod p_i ≠ 0 を確かめる
//                                 （初期剰余は L1 と同じく素数の積にまとめて求める）
//   ProposalMod30Only / ProposalMod210Only : q0 = ⌊n0/10⌋ の剰余（q0 mod 84 の 1 回の mpz_fdiv_ui）だけを多倍長で求め、
//                                 以降は 64bit の decade 差分 delta_q とニブルマスクで走査（L1 なし。単純置換の検証用）
//   HybridL0L1Generator(B)      : L0 = 法 210（B < 7 なら法 30）のニブル走査（CrossLayerState を保持）、
//                                 L1 = 11 ≤ p ≤ B の単精度剰余 mods[i] = 10 q0 mod p_i を L0 の通過分にだけ確かめる。
//                                 mods は 64bit に収まる素数の積にまとめて mpz_fdiv_ui を減らして求める
//
// 次の素数の探索は search_next_prime(gen, start, test) で行う。

#pragma once

#include <gmp.h>

#include <array>
#include <bit>
#include <cstdint>
#include <vector>

#include "common/types.hpp"
#include "u64/montgomery64.hpp"
#include "u64/nibble_mask.hpp"
#include "u64/sieve_nibble.hpp"

namespace prime_research {

enum class FilterVerdict : std::uint8_t { Composite, Pass, Prime };

// ===========================================================================
// 小さい素数の表
// ===========================================================================

// 2 を含まない奇素数（3, 5, 7, …）。上限 kOddPrimesLimit（L1 の上界と試し割りに使う）
//   2048bit では E/D が 10^6 を超えるため（Apple M2 で 1.4〜1.9×10^6）、上限を 4×10^6 にしている。
//   表は 283,145 個（最後の素数 3,999,971）、約 2.3 MB。最初に使うときに 1 回だけ篩で作る
inline constexpr std::uint64_t kOddPrimesLimit = 4000000;
inline const std::vector<std::uint64_t>& odd_primes_table() {
    static const std::vector<std::uint64_t> p = small_odd_primes(kOddPrimesLimit);
    return p;
}
// 表の最後の素数（L1 の上界 B の上限）
inline std::uint64_t max_table_prime() { return odd_primes_table().back(); }

// n が小さい素数 p と等しいか（n は 2 limb 以上なら必ず違う）
inline bool mpz_equals_u64(mpz_srcptr n, std::uint64_t p) { return mpz_cmp_ui(n, p) == 0; }

// ===========================================================================
// 単発判定向けフィルタ
// ===========================================================================

inline FilterVerdict filter_naive_trial_div(mpz_srcptr n, std::uint64_t B) {
    if (mpz_cmp_ui(n, 2) < 0) return FilterVerdict::Composite;
    if (mpz_even_p(n)) return mpz_equals_u64(n, 2) ? FilterVerdict::Prime : FilterVerdict::Composite;
    for (std::uint64_t p : odd_primes_table()) {
        if (p > B) break;
        if (mpz_fdiv_ui(n, p) == 0) return mpz_equals_u64(n, p) ? FilterVerdict::Prime : FilterVerdict::Composite;
    }
    return FilterVerdict::Pass;
}

inline constexpr std::uint64_t kPrimorial53 = 16294579238595022365ull;  // 3·5·7·…·53
inline constexpr std::array<std::uint64_t, 15> kPrimes3to53 = {3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53};
static_assert([] {
    uint128_t p = 1;
    for (auto q : kPrimes3to53) p *= q;
    return p == kPrimorial53;
}());

inline FilterVerdict filter_gmp_primorial53(mpz_srcptr n) {
    if (mpz_cmp_ui(n, 2) < 0) return FilterVerdict::Composite;
    if (mpz_even_p(n)) return mpz_equals_u64(n, 2) ? FilterVerdict::Prime : FilterVerdict::Composite;
    const std::uint64_t r = mpz_fdiv_ui(n, kPrimorial53);  // 多倍長の剰余はこの 1 回だけ
    for (std::uint64_t p : kPrimes3to53)
        if (r % p == 0) return mpz_equals_u64(n, p) ? FilterVerdict::Prime : FilterVerdict::Composite;
    return FilterVerdict::Pass;
}

// ---- 2^48 − 1 による畳み込み ----

inline constexpr std::uint64_t kMask48 = (std::uint64_t{1} << 48) - 1;
inline constexpr std::array<std::uint64_t, 9> kPrimes48 = {3, 5, 7, 13, 17, 97, 241, 257, 673};
static_assert(9ull * 5 * 7 * 13 * 17 * 97 * 241 * 257 * 673 == kMask48, "2^48 - 1 = 3^2·5·7·13·17·97·241·257·673");

// limb 列を 48bit ずつ足す（2^48 ≡ 1 (mod 2^48 − 1)）。除算命令を使わない。結果は 2^48 − 1 以下
inline std::uint64_t fold_mod_2p48m1(const mp_limb_t* p, std::size_t n) noexcept {
    uint128_t acc = 0;
    std::size_t i = 0;
    for (; i + 3 <= n; i += 3) {  // 3 limb = 192bit = 4 個の 48bit
        const std::uint64_t a = p[i], b = p[i + 1], c = p[i + 2];
        acc += a & kMask48;
        acc += (a >> 48) | ((b & 0xFFFFFFFFull) << 16);
        acc += (b >> 32) | ((c & 0xFFFFull) << 32);
        acc += c >> 16;
    }
    std::uint64_t rest[3] = {0, 0, 0};
    for (std::size_t j = 0; i + j < n; ++j) rest[j] = p[i + j];
    acc += rest[0] & kMask48;
    acc += (rest[0] >> 48) | ((rest[1] & 0xFFFFFFFFull) << 16);
    acc += (rest[1] >> 32) | ((rest[2] & 0xFFFFull) << 32);
    acc += rest[2] >> 16;
    while (acc >> 48) acc = (acc & kMask48) + (acc >> 48);
    return static_cast<std::uint64_t>(acc);
}

// x が奇数の定数 d で割り切れるか（除算なし：x · d^{-1} mod 2^64 ≤ ⌊(2^64 − 1)/d⌋）
template <std::uint64_t D>
[[nodiscard]] constexpr bool divisible_by(std::uint64_t x) noexcept {
    static_assert(D & 1, "D must be odd");
    constexpr std::uint64_t inv = [] {
        std::uint64_t v = D;
        for (int i = 0; i < 5; ++i) v *= 2 - D * v;
        return v;
    }();
    constexpr std::uint64_t limit = ~std::uint64_t{0} / D;
    return x * inv <= limit;
}
static_assert(divisible_by<3>(9) && !divisible_by<3>(10) && divisible_by<673>(673 * 12345) && !divisible_by<7>(15));

inline FilterVerdict filter_gmp_word_folding_34lsub1(mpz_srcptr n) {
    if (mpz_cmp_ui(n, 2) < 0) return FilterVerdict::Composite;
    if (mpz_even_p(n)) return mpz_equals_u64(n, 2) ? FilterVerdict::Prime : FilterVerdict::Composite;
    const std::uint64_t r = fold_mod_2p48m1(mpz_limbs_read(n), mpz_size(n));
    auto hit = [&](std::uint64_t p) { return mpz_equals_u64(n, p) ? FilterVerdict::Prime : FilterVerdict::Composite; };
    if (divisible_by<3>(r)) return hit(3);
    if (divisible_by<5>(r)) return hit(5);
    if (divisible_by<7>(r)) return hit(7);
    if (divisible_by<13>(r)) return hit(13);
    if (divisible_by<17>(r)) return hit(17);
    if (divisible_by<97>(r)) return hit(97);
    if (divisible_by<241>(r)) return hit(241);
    if (divisible_by<257>(r)) return hit(257);
    if (divisible_by<673>(r)) return hit(673);
    return FilterVerdict::Pass;
}

// ---- 法 105 の畳み込み ----

// 2^64 ≡ 16, 2^128 ≡ 46, 2^192 ≡ 1 (mod 105)
inline constexpr std::array<std::uint64_t, 3> kWeight105 = {1, 16, 46};
static_assert((uint128_t{1} << 64) % 105 == 16 && ((uint128_t{1} << 64) % 105) * 16 % 105 == 46 && 46 * 16 % 105 == 1);

// n ≡ Σ limb_i · w_{i mod 3} (mod 105) を 64bit に畳む（除算なし）
inline std::uint64_t fold_mod105(const mp_limb_t* p, std::size_t n) noexcept {
    uint128_t acc = 0;  // 2048bit（32 limb）でも 32 · 46 · 2^64 < 2^75
    for (std::size_t i = 0; i < n; ++i) acc += static_cast<uint128_t>(p[i]) * kWeight105[i % 3];
    // 2^64 ≡ 16 で上位を折り返す（加算と乗算だけ）
    while (acc >> 64) acc = (acc & ~std::uint64_t{0}) + (acc >> 64) * 16;
    return static_cast<std::uint64_t>(acc);
}

inline FilterVerdict filter_mod210_single_word_folding(mpz_srcptr n) {
    if (mpz_cmp_ui(n, 2) < 0) return FilterVerdict::Composite;
    if (mpz_even_p(n)) return mpz_equals_u64(n, 2) ? FilterVerdict::Prime : FilterVerdict::Composite;
    const std::uint64_t r = fold_mod105(mpz_limbs_read(n), mpz_size(n));
    if (divisible_by<3>(r)) return mpz_equals_u64(n, 3) ? FilterVerdict::Prime : FilterVerdict::Composite;
    if (divisible_by<5>(r)) return mpz_equals_u64(n, 5) ? FilterVerdict::Prime : FilterVerdict::Composite;
    if (divisible_by<7>(r)) return mpz_equals_u64(n, 7) ? FilterVerdict::Prime : FilterVerdict::Composite;
    return FilterVerdict::Pass;
}

// ===========================================================================
// CrossLayerState を多倍長の n から作る（mpz_fdiv_ui を 1 回）
// ===========================================================================

// q = ⌊n/10⌋ について q mod 84 = ⌊(n mod 840)/10⌋（840 = 10 · 84 = 10 · 4 · 3 · 7）
inline CrossLayerState crosslayer_state_mpz(mpz_srcptr n, bool with_mod7) {
    const std::uint64_t r840 = mpz_fdiv_ui(n, 840);
    const std::uint64_t q84 = r840 / 10;
    return CrossLayerState{static_cast<std::uint8_t>(q84 % 4), static_cast<std::uint8_t>(r840 % 10),
                           static_cast<std::uint8_t>(q84 % 3), static_cast<std::uint8_t>(with_mod7 ? q84 % 7 : 0),
                           with_mod7};
}

// ===========================================================================
// 素数の積のグループ（L1 の剰余を少ない mpz_fdiv_ui で求める）
// ===========================================================================

struct PrimeGroup {
    std::uint64_t product;
    std::vector<std::uint64_t> primes;
};
inline std::vector<PrimeGroup> make_prime_groups(const std::vector<std::uint64_t>& primes) {
    std::vector<PrimeGroup> g;
    PrimeGroup cur{1, {}};
    for (std::uint64_t p : primes) {
        if (static_cast<uint128_t>(cur.product) * p > ~std::uint64_t{0}) {
            g.push_back(cur);
            cur = PrimeGroup{1, {}};
        }
        cur.product *= p;
        cur.primes.push_back(p);
    }
    if (!cur.primes.empty()) g.push_back(cur);
    return g;
}

// ===========================================================================
// 候補生成器
// ===========================================================================

// 生成器が返す統計
struct GeneratorStats {
    std::uint64_t examined = 0;  // 調べた奇数（または L0 の候補）の数
    std::uint64_t emitted = 0;   // L2 に渡した数
    std::uint64_t l1_checks = 0; // 単精度の剰余チェックの回数
};

// 小さい開始点（start ≤ B）の扱い（Phase 7 の監査で修正）
//   L1 の剰余が 0 でも、候補が篩の素数 p そのもの（n = p）なら素数なので落とさない。
//   L0（ニブル走査）と奇数の走査には現れない基底素数 2, 3, 5, 7 は、start ≤ 10 のとき先に返す。
//   この比較は候補が篩の上界以下のあいだだけ行う（small_ フラグ。大きい start では分岐 1 回だけ）。

// ---- OpenSSL 型 ----
// 初期剰余は L1（HybridL0L1Generator）と同じく 64bit に収まる素数の積にまとめて求める。
// 実際の OpenSSL は素数ごとに BN_mod_word を呼ぶが、上界 B を揃えた比較で初期化の方法の差（2048bit・
// B ≈ 6×10^5 で約 1.3 ms/探索）が L0 の効果に混ざらないようにする（Phase 7 の監査で修正）。
class IncrementalSieveOpenSSL {
public:
    explicit IncrementalSieveOpenSSL(std::uint64_t B) {
        for (std::uint64_t p : odd_primes_table()) {
            if (p > B) break;
            primes_.push_back(p);
        }
        groups_ = make_prime_groups(primes_);
        mods_.resize(primes_.size());
        mpz_init(base_);
    }
    ~IncrementalSieveOpenSSL() { mpz_clear(base_); }
    IncrementalSieveOpenSSL(const IncrementalSieveOpenSSL&) = delete;
    IncrementalSieveOpenSSL& operator=(const IncrementalSieveOpenSSL&) = delete;

    void init(mpz_srcptr start) {
        emit_two_ = mpz_cmp_ui(start, 2) <= 0;  // 2 は奇数の走査に現れない
        mpz_set(base_, start);
        if (mpz_cmp_ui(base_, 3) < 0) mpz_set_ui(base_, 3);  // 0, 1, 2 の次の奇数の候補は 3
        else if (mpz_even_p(base_)) mpz_add_ui(base_, base_, 1);
        std::size_t k = 0;
        for (const PrimeGroup& g : groups_) {
            const std::uint64_t r = mpz_fdiv_ui(base_, g.product);
            for (std::uint64_t p : g.primes) mods_[k++] = r % p;
        }
        small_ = !primes_.empty() && mpz_cmp_ui(base_, primes_.back()) <= 0;
        base_u64_ = small_ ? mpz_get_ui(base_) : 0;
        delta_ = 0;
        stats = {};
    }
    bool next(mpz_ptr out, CrossLayerState* st) {
        if (emit_two_) {
            emit_two_ = false;
            mpz_set_ui(out, 2);
            if (st) *st = CrossLayerState::from_n(2, true);
            ++stats.emitted;
            return true;
        }
        for (;;) {
            ++stats.examined;
            bool ok = true;
            if (!small_) {
                for (std::size_t i = 0; i < primes_.size(); ++i) {
                    ++stats.l1_checks;
                    if ((mods_[i] + delta_) % primes_[i] == 0) {
                        ok = false;
                        break;
                    }
                }
            } else {
                const std::uint64_t n = base_u64_ + delta_;  // 篩の上界以下：n = p は素数なので通す
                for (std::size_t i = 0; i < primes_.size(); ++i) {
                    ++stats.l1_checks;
                    if ((mods_[i] + delta_) % primes_[i] == 0 && n != primes_[i]) {
                        ok = false;
                        break;
                    }
                }
                if (n >= primes_.back()) small_ = false;
            }
            const std::uint64_t d = delta_;
            delta_ += 2;
            if (!ok) continue;
            mpz_add_ui(out, base_, d);
            if (st) *st = crosslayer_state_mpz(out, true);
            ++stats.emitted;
            return true;
        }
    }
    std::uint64_t bound() const { return primes_.empty() ? 2 : primes_.back(); }
    GeneratorStats stats;

private:
    std::vector<std::uint64_t> primes_, mods_;
    std::vector<PrimeGroup> groups_;
    mpz_t base_;
    std::uint64_t delta_ = 0, base_u64_ = 0;
    bool small_ = false, emit_two_ = false;
};

// ---- ニブル走査（L0）+ 単精度の剰余（L1）----
// Mod210 = false なら L0 は法 30。L1Bound < 11 なら L1 なし（ProposalMod30Only / ProposalMod210Only）
class HybridL0L1Generator {
public:
    HybridL0L1Generator(std::uint64_t B, bool mod210) : mod210_(mod210) {
        std::vector<std::uint64_t> l1;
        for (std::uint64_t p : odd_primes_table()) {
            if (p > B) break;
            if (p >= 11) l1.push_back(p);
        }
        primes_ = l1;
        groups_ = make_prime_groups(l1);
        mods_.resize(primes_.size());
        mpz_inits(base10_, start11_, nullptr);
    }
    ~HybridL0L1Generator() { mpz_clears(base10_, start11_, nullptr); }
    HybridL0L1Generator(const HybridL0L1Generator&) = delete;
    HybridL0L1Generator& operator=(const HybridL0L1Generator&) = delete;

    void init(mpz_srcptr start_in) {
        // start ≤ 10：基底素数 2, 3, 5, 7 のうち start 以上のものを先に返し、走査は 11 から
        // （decade 0 の候補 1, 3, 7, 9 のうち 3, 7 は L0 のマスクで落ちるため）
        npending_ = ipending_ = 0;
        mpz_srcptr start = start_in;
        if (mpz_cmp_ui(start_in, 10) <= 0) {
            const unsigned long s0 = mpz_sgn(start_in) > 0 ? mpz_get_ui(start_in) : 0;
            for (unsigned p : {2u, 3u, 5u, 7u})
                if (p >= s0) pending_[npending_++] = p;
            mpz_set_ui(start11_, 11);
            start = start11_;
        }
        // base10 = 10 q0（q0 = ⌊start/10⌋）。q0 mod 84 は 1 回の mpz_fdiv_ui で
        mpz_fdiv_q_ui(base10_, start, 10);
        const std::uint64_t q84 = mpz_fdiv_ui(base10_, 84);
        mpz_mul_ui(base10_, base10_, 10);
        st_ = CrossLayerState{static_cast<std::uint8_t>(q84 % 4), 1, static_cast<std::uint8_t>(q84 % 3),
                              static_cast<std::uint8_t>(mod210_ ? q84 % 7 : 0), mod210_};
        // L1 の剰余 mods[i] = base10 mod p_i（積にまとめて少ない回数で）
        std::size_t k = 0;
        for (const PrimeGroup& g : groups_) {
            const std::uint64_t r = mpz_fdiv_ui(base10_, g.product);
            for (std::uint64_t p : g.primes) mods_[k++] = r % p;
        }
        small_ = !primes_.empty() && mpz_cmp_ui(base10_, primes_.back()) < 0;
        base10_u64_ = small_ ? mpz_get_ui(base10_) : 0;
        delta_q_ = 0;
        const auto first_digit = static_cast<std::uint64_t>(mpz_fdiv_ui(start, 10));
        // 最初の decade では start 未満の桁を落とす
        low_cut_ = first_digit > 0 ? DIGIT_PREFIX_MASK[first_digit - 1] : 0;
        load_mask();
        stats = {};
    }

    bool next(mpz_ptr out, CrossLayerState* st) {
        if (ipending_ < npending_) {  // 基底素数（start ≤ 10 のときだけ）
            const unsigned p = pending_[ipending_++];
            mpz_set_ui(out, p);
            if (st) *st = CrossLayerState::from_n(p, mod210_);
            ++stats.emitted;
            return true;
        }
        for (;;) {
            while (mask_ == 0) {
                st_ = st_.next_decade();
                ++delta_q_;
                load_mask();
            }
            const auto bit = static_cast<unsigned>(std::countr_zero(mask_));
            mask_ &= mask_ - 1;
            const std::uint64_t r = BIT_TO_RESIDUE[bit];
            const std::uint64_t offset = 10 * delta_q_ + r;
            ++stats.examined;
            bool ok = true;
            if (!small_) {
                for (std::size_t i = 0; i < primes_.size(); ++i) {
                    ++stats.l1_checks;
                    if ((mods_[i] + offset) % primes_[i] == 0) {
                        ok = false;
                        break;
                    }
                }
            } else {
                const std::uint64_t n = base10_u64_ + offset;  // L1 の上界以下：n = p は素数なので通す
                for (std::size_t i = 0; i < primes_.size(); ++i) {
                    ++stats.l1_checks;
                    if ((mods_[i] + offset) % primes_[i] == 0 && n != primes_[i]) {
                        ok = false;
                        break;
                    }
                }
                if (n >= primes_.back()) small_ = false;
            }
            if (!ok) continue;
            mpz_add_ui(out, base10_, offset);  // L1 を通ったときだけ多倍長の加算
            if (st) *st = st_.with_digit(static_cast<std::uint8_t>(r));
            ++stats.emitted;
            return true;
        }
    }
    std::uint64_t bound() const { return primes_.empty() ? (mod210_ ? 7 : 5) : primes_.back(); }
    GeneratorStats stats;

private:
    void load_mask() {
        unsigned m = MASK_MOD3[st_.a_mod3];
        if (mod210_) m &= MASK_MOD7[st_.b_mod7];
        m &= ~low_cut_;
        low_cut_ = 0;
        mask_ = m;
    }
    bool mod210_;
    std::vector<std::uint64_t> primes_, mods_;
    std::vector<PrimeGroup> groups_;
    mpz_t base10_, start11_;
    CrossLayerState st_{};
    std::uint64_t delta_q_ = 0, base10_u64_ = 0;
    unsigned mask_ = 0, low_cut_ = 0;
    bool small_ = false;
    std::array<unsigned, 4> pending_{};
    unsigned npending_ = 0, ipending_ = 0;
};

class ProposalMod30Only : public HybridL0L1Generator {
public:
    ProposalMod30Only() : HybridL0L1Generator(0, false) {}
};
class ProposalMod210Only : public HybridL0L1Generator {
public:
    ProposalMod210Only() : HybridL0L1Generator(0, true) {}
};

// ---- 1 個ずつ前段フィルタにかける（GMP 型・畳み込み型の比較用）----
// フィルタは n が調べた小さい素数そのものなら Prime を返すので n = p は落ちない。2 は奇数の走査に現れないので先に返す
template <FilterVerdict (*Filter)(mpz_srcptr)>
class PerCandidateFilterGenerator {
public:
    PerCandidateFilterGenerator() { mpz_init(cur_); }
    ~PerCandidateFilterGenerator() { mpz_clear(cur_); }
    PerCandidateFilterGenerator(const PerCandidateFilterGenerator&) = delete;
    PerCandidateFilterGenerator& operator=(const PerCandidateFilterGenerator&) = delete;
    void init(mpz_srcptr start) {
        emit_two_ = mpz_cmp_ui(start, 2) <= 0;
        mpz_set(cur_, start);
        if (mpz_cmp_ui(cur_, 3) < 0) mpz_set_ui(cur_, 3);
        else if (mpz_even_p(cur_)) mpz_add_ui(cur_, cur_, 1);
        stats = {};
    }
    bool next(mpz_ptr out, CrossLayerState* st) {
        if (emit_two_) {
            emit_two_ = false;
            mpz_set_ui(out, 2);
            if (st) *st = CrossLayerState::from_n(2, true);
            ++stats.emitted;
            return true;
        }
        for (;;) {
            ++stats.examined;
            const FilterVerdict v = Filter(cur_);
            if (v != FilterVerdict::Composite) {
                mpz_set(out, cur_);
                mpz_add_ui(cur_, cur_, 2);
                if (st) *st = crosslayer_state_mpz(out, true);
                ++stats.emitted;
                return true;
            }
            mpz_add_ui(cur_, cur_, 2);
        }
    }
    GeneratorStats stats;

private:
    mpz_t cur_;
    bool emit_two_ = false;
};

// ===========================================================================
// 次の素数の探索
// ===========================================================================

struct SearchOutcome {
    std::uint64_t l2_calls = 0;
};

// gen.init(start) の後、候補を test(n, st) にかけ、最初に通ったものを out に入れる
template <class Gen, class Test>
SearchOutcome search_next_prime(Gen& gen, mpz_ptr out, mpz_srcptr start, Test&& test) {
    SearchOutcome o;
    gen.init(start);
    CrossLayerState st{};
    for (;;) {
        gen.next(out, &st);
        ++o.l2_calls;
        if (test(static_cast<mpz_srcptr>(out), st)) return o;
    }
}

}  // namespace prime_research
