// miller_rabin64.hpp
//
// 64bit 用のミラー・ラビン法（強擬素数テスト）
//   - mr_single_base(n, base, mont) : 1 つの底による強擬素数テスト（base ≡ 0 (mod n) なら通過扱い）
//   - is_prime_mr_det64<C>(n)       : Jim Sinclair の 7 底 {2, 325, 9375, 28178, 450775, 9780504, 1795265022}。
//                                     2^64 未満の全ての n で正しいことが知られている（文献値。tests/ で
//                                     10^6 までの全数と 2^64 直下の窓を独立な篩と照合している）。
//
// 共通の約束（u64/ の判定関数すべて）
//   - n < 128 は素数表で判定する（小さい n での例外処理を判定法の本体から外すため）
//   - template <bool CollectMetrics = false>：false のときは if constexpr により計測のコードが生成されない

#pragma once

#include <array>
#include <bit>
#include <cstdint>

#include "common/types.hpp"
#include "u64/montgomery64.hpp"

namespace prime_research {

// ===========================================================================
// 小さい n（< 128）
// ===========================================================================

inline constexpr std::uint64_t kSmallPrimeLimit = 128;
inline constexpr std::array<std::uint64_t, 2> kSmallPrimeBits = [] {
    std::array<std::uint64_t, 2> b{};
    for (std::uint64_t n = 2; n < kSmallPrimeLimit; ++n) {
        bool p = true;
        for (std::uint64_t d = 2; d * d <= n; ++d)
            if (n % d == 0) p = false;
        if (p) b[n >> 6] |= std::uint64_t{1} << (n & 63);
    }
    return b;
}();
[[nodiscard]] constexpr bool is_small_prime(std::uint64_t n) noexcept {
    return n < kSmallPrimeLimit && ((kSmallPrimeBits[n >> 6] >> (n & 63)) & 1);
}

// ===========================================================================
// 強擬素数テスト
// ===========================================================================

struct Nm1Split {
    std::uint64_t d;  // 奇数
    unsigned s;       // n − 1 = 2^s d
};
[[nodiscard]] constexpr Nm1Split split_nm1(std::uint64_t n) noexcept {
    const std::uint64_t m = n - 1;
    const auto s = static_cast<unsigned>(std::countr_zero(m));
    return {m >> s, s};
}

// n は 3 以上の奇数、mont は Montgomery64(n)
[[nodiscard]] inline bool mr_single_base(std::uint64_t n, std::uint64_t base, const Montgomery64& mont) noexcept {
    const std::uint64_t a = base % n;
    if (a == 0) return true;  // 底が n の倍数のときは通過扱い（Sinclair の底の約束）
    const Nm1Split sp = split_nm1(n);
    std::uint64_t x = mont.pow(mont.to_mont(a), sp.d);
    const std::uint64_t m1 = mont.minus_one();
    if (x == mont.one || x == m1) return true;
    for (unsigned i = 1; i < sp.s; ++i) {
        x = mont.sqr(x);
        if (x == m1) return true;
        if (x == mont.one) return false;  // −1 を経ずに 1 になった
    }
    return false;
}

inline constexpr std::array<std::uint64_t, 7> kSinclairBases = {2, 325, 9375, 28178, 450775, 9780504, 1795265022};

// m があれば、底 2 を Stage::StrongBase2、残り 6 底を Stage::FinalTest として数える
template <bool CollectMetrics = false>
[[nodiscard]] bool is_prime_mr_det64(std::uint64_t n, Metrics* m = nullptr) noexcept {
    if (n < kSmallPrimeLimit) return is_small_prime(n);
    if ((n & 1) == 0) return false;
    const Montgomery64 mont(n);
    const bool base2 = mr_single_base(n, 2, mont);
    if constexpr (CollectMetrics) {
        if (m) m->record(Stage::StrongBase2, !base2);
    }
    if (!base2) return false;
    bool ok = true;
    for (std::size_t i = 1; i < kSinclairBases.size() && ok; ++i) ok = mr_single_base(n, kSinclairBases[i], mont);
    if constexpr (CollectMetrics) {
        if (m) m->record(Stage::FinalTest, !ok);
    }
    return ok;
}

}  // namespace prime_research
