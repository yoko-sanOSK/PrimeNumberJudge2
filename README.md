# PrimeNumberJudge2

10 進の下 1 桁と商 $q$ の剰余を使う素数判定の前段フィルタ（ニブル符号化）を、実装・評価するリポジトリです。

| 場所 | 内容 | 言語・依存 |
|---|---|---|
| [`probable_prime.cpp`](probable_prime.cpp) | 商 $q$ の $\bmod 3$ を用いた概素数の高速走査と精度評価（1 ファイルのプログラム） | C++17 |
| [`setup.md`](setup.md) | `probable_prime` の初心者向けの準備・実行ガイド | — |
| [`prime-research/`](prime-research/) | 卒業研究の実験コード：分解型ニブル符号化（法 30 / 法 210）と層間連携によるハイブリッド素数判定パイプライン、ベンチマーク、テスト、論文用の図表を自動生成するスクリプト | C++20、GNU GMP、Python 3.11+ |

---

## 1. probable_prime：概素数の高速走査と精度評価

11 以上 $N$ 以下で下1桁が $r \in \{1, 3, 7, 9\}$ の整数 $n = 10q + r$ を、$a = q \bmod 3$ により判定する。

| $a$ | 概素数 | 合成数 |
|---|---|---|
| 0 | $10q+1,\ 10q+7$ | $10q+3,\ 10q+9$ |
| 1 | $10q+1,\ 10q+3,\ 10q+7,\ 10q+9$ | なし |
| 2 | $10q+3,\ 10q+9$ | $10q+1,\ 10q+7$ |

> 初めての方は、準備から実行・結果の見方までを詳しく説明した **[実行準備・実行方法ガイド（setup.md）](setup.md)** をご覧ください。

### ビルド

```sh
make            # g++ -std=c++17 -O3 -march=native
```

### 使い方

```sh
./probable_prime 1000                 # 通常モード：概素数を1行1個で列挙
echo 1000 | ./probable_prime          # 上限値を標準入力から取得
./probable_prime 1e9 --eval           # 評価モード（-e でも可）
./probable_prime 1e11 -e --repeat 3 --sieve-cap 0   # Phase 1 のみ計測
```

評価モードのオプション：

- `--repeat K`：Phase 1 の計測反復回数（既定 5、最小値と中央値を表示）
- `--sieve-cap X`：Phase 2 で篩を構築する上限値（既定 $2^{35}$。必要メモリ ≈ $N/16$ バイト）

### 評価モードの内容

- **Phase 1**：I/O・篩参照なしで走査し、概素数の個数・XOR チェックサム・実行時間を計測（チェックサムは DCE 防止を兼ねる）。
- **Phase 2**：奇数のみ・ビット圧縮の区分篩で真の素数表を構築し、`judge_from_qa` による独立判定と照合。
  混同行列（TP/FP/TN/FN）、正答率・適合率・再現率・偽陽性率、下1桁別内訳、篩の構築時間を出力。
  Phase 1 との個数・チェックサム一致、および TP+FP+TN+FN = M を自動検算する。

### 計測例（4コア環境、`-O3 -march=native`）

| $N$ | 提案走査 | 1候補あたり | 篩構築 | 適合率 | 正答率 | FN |
|---|---|---|---|---|---|---|
| $10^9$ | 68 ms | 0.17 ns | 724 ms | 19.07 % | 46.05 % | 0 |
| $10^{10}$ | 709 ms | 0.18 ns | 9.0 s | 17.06 % | 44.71 % | 0 |

TP はいずれも $\pi(N) - 4$（2, 3, 5, 7 を除く）と一致する。

### 数学的な性質

$10 \equiv 1 \pmod 3$ より $n \equiv q + r \pmod 3$ であり、判定ルールは「$n$ が 3 の倍数か」と同値である。
したがって概素数は「30 と互いに素な 11 以上の整数」に一致し、

- 合成数と判定されるのは 3 の倍数のみなので **FN = 0**（再現率 100 %）
- 適合率は素数定理よりおよそ $\dfrac{30/8}{\ln N}$ で、$N \to \infty$ で 0 に近づく
- 偽陽性率は $2/3$ に近づく

---

## 2. prime-research：分解型ニブル符号化と層間連携によるハイブリッド素数判定パイプライン

Caraccioli (2026) のニブル符号化（下 1 桁 $r \in \{1,3,7,9\}$ を 4bit で表し、法 30 の制約で圧縮する方法）を、
Miller–Rabin（MR）や Enhanced BPSW などの確率的素数判定の**前段**として使うとき、どこまでが有効かを理論と実測で調べる実験コードです。

- **L0（ニブル走査）**：法 30 のマスクに、中国剰余定理で法 7 の制約（Septenary Constraint）を合成した**法 210 の分解型ニブルマスク**を加え、除算なしで候補を出す。素数を落とさない（FN = 0）
- **L1（単精度の剰余篩）**：$11 \le p \le B$ の素数で候補を絞る。上界 $B$ は最適化モデル $B^* = E/D$ で決める（$E$：底 2 の MR 1 回の時間、$D$：剰余チェック 1 回の時間）
- **L2（確率的素数判定）**：前段が持つ状態 $(q \bmod 4,\ r,\ q \bmod 3,\ q \bmod 7)$ を引き渡す**層間連携版**の Enhanced BPSW（Baillie–Fiori–Wagstaff 2021）と Khashin Frobenius テスト。Jacobi 記号の計算を状態から $O(1)$ で決める
- **10 進文字列のスクリーニング**：10 進の文字列のまま法 30 / 法 210 で判定し、2 進への変換（`mpz_set_str`）の前に合成数を落とす

### ディレクトリ構成

```
prime-research/
├── CMakeLists.txt
├── include/
│   ├── common/   types.hpp（CrossLayerState・計測用の構造体）, timer.hpp（計時・統計）, csv_writer.hpp, fit.hpp（重み付き最小二乗）
│   ├── u64/      montgomery64.hpp, nibble_mask.hpp（法 30 / 法 210 のマスクと候補生成、任意の法の合成マスク）,
│   │             sieve_nibble.hpp, sieve_wheel.hpp（比較基準：奇数のみ 1bit・法 30 ホイールのバイト表）,
│   │             miller_rabin64.hpp, bpsw64.hpp, khashin64.hpp（奇素数版・原論文版）, qft64.hpp
│   ├── bigint/   prefilters_mpz.hpp（GMP 型 PP53・2^48−1 の畳み込み・OpenSSL 型篩・L0+L1 ハイブリッド）,
│   │             bpsw_mpz.hpp, khashin_mpz.hpp, pipeline_mpz.hpp（E/D の実測と B* の決定）
│   └── decimal/  str_screening.hpp（10 進文字列のスクリーニングと 1 桁書き換えの O(1) 判定）
├── src/          bench_nibble_entropy.cpp, bench_u64.cpp, bench_bigint.cpp, bench_decimal_str.cpp,
│                 verify_khashin.cpp（Khashin の判定の全数検証）
├── tests/        test_u64_correctness.cpp, test_bigint_correctness.cpp, test_audit_regression.cpp,
│                 test_nibble_generalization.cpp
├── scripts/      run_all_benchmarks.py（一括実行）, analyze_and_plot.py（図表の生成）
└── results/      本番計測の CSV、figures/（PDF の図 6 点）、tables/（booktabs の表 6 点）
```

### 必要な環境

- C++20 に対応した GCC または Clang、CMake 3.20 以上（Ninja があれば使う）
- GNU GMP（6.x。pkg-config か標準的な場所から自動で探す）
- 図表の生成に Python 3.11 以上と pandas, numpy, scipy, matplotlib、日本語フォント
  （macOS は Hiragino Sans、Linux は Noto Sans CJK JP を優先し、なければ IPA ゴシックなどに切り替える）

```sh
# macOS（Homebrew）
brew install cmake ninja gmp
# Ubuntu / Debian
sudo apt install build-essential cmake ninja-build libgmp-dev pkg-config fonts-noto-cjk
# Python のライブラリ（共通）
python3 -m pip install pandas numpy scipy matplotlib
```

### ビルドとテスト

```sh
cd prime-research
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release   # -O3 -march=native
cmake --build build
ctest --test-dir build                                    # 4 本のテストを --quick で実行
./build/test_u64_correctness                              # 各テストは引数なしで本番の規模
```

| テスト | 内容 |
|---|---|
| `test_u64_correctness` | 64bit 域：$10^6$ までの全数・$2^{64}$ 直下・強擬素数やカーマイケル数で、全判定法（Khashin は奇素数版と原論文版）が正しいこと。層間連携版のパラメータが標準版と一致すること。O(1) の即決率（EBPSW 75%、Khashin 奇素数版 75% / 87.5%、原論文版 93.75% / 96.875%） |
| `test_bigint_correctness` | 多倍長：畳み込みフィルタが `mpz_gcd_ui` と 100% 一致（10 万件）。128〜1024bit で全方式・全候補生成器が同じ次の素数を返すこと |
| `test_audit_regression` | 監査の回帰：Montgomery の $n \ge 2^{63}$、平方数判定の 53bit 境界、$(−7/n) = (n/7)$、Khashin と平方数、小さい開始点や先頭 0 の入力での FN = 0、上界の当てはめ（`fit.hpp`）、$4\times10^6$ までの素数表と上界 $B$ を表の上限にした生成器、補正した上界 $E/(D + I/S)$ の不動点 |
| `test_nibble_generalization` | 分解型マスクの一般化（任意の $p \nmid 10$）：$p \ge 7$ では $q \bmod p$ のちょうど 4 類で 1 bit だけ消えること、法 30・210・2310・30030 の合成マスクが $\gcd(n, M) = 1$ と $10^8$ まで全数一致し FN = 0 であること、1 周期のビット数が $4\prod(p-1)$ であること |

Khashin の判定の全数検証（ベンチマークとは別の、時間のかかる検証）：

```sh
./build/verify_khashin --hi 2^32      # [3, 2^32] の奇数をすべて判定し、区間篩と照合（4 スレッドで十数分）
./build/verify_khashin --quick        # [3, 10^7]
```

奇素数版・原論文版・原論文版の層間連携版（法 210）の 3 つで、Frobenius 擬素数（合成数を素数と判定）と FN が 0 であること、層間連携版の $c$ が標準版と一致することを確かめます。

`-DCMAKE_BUILD_TYPE=Debug` でビルドすると、AddressSanitizer / UndefinedBehaviorSanitizer つきになります。

### ベンチマーク

`prime-research/` で実行します。結果の CSV は既定で `results/` に出ます。`bench_bigint` と `bench_decimal_str` は `--quick` で件数を減らし、既定の出力先が `results/quick/` になります（出力先は `--csv` / `--out` / `--outdir` で変更できます）。

| 実行ファイル | 実験 | 出力 |
|---|---|---|
| `bench_nibble_entropy` | 法 30 / 法 210 / 法 2310 のニブルのエントロピー、篩との照合の速さ（16 decade 並列。比較基準は `vector<bool>`・奇数のみ 1bit・法 30 ホイールのバイト表）、$\pi(x)$ の復元 | `nibble_entropy.csv` |
| `bench_u64` | 64bit 域の前段（試し割り・ニブル）× 後段（MR・EBPSW・Khashin 奇素数版／原論文版・QFT）の全組み合わせ。`--workload A\|B\|C\|D\|all --nmax --bspan --cprimes --dspan --trials`（A：$[11, n_{\max}]$、B：$2^{64}$ 直下、C：$2^{64}$ 直下の素数、D：$2^{32}$ 直下） | `bench_u64.csv` |
| `bench_bigint` | 64bit 域外（65〜2048bit）の次の素数の探索、上界 $B$ の掃引と $B^*$ の検証、層間連携の段別内訳。`--part A\|B\|C\|all --bits` | `bigint_*.csv`（3 種） |
| `bench_decimal_str` | 10 進文字列（50〜1234 桁）の変換前スクリーニング（乱数列と桁編集探索）。`--digits --count --workload` | `decimal_screening.csv` |

### 一括実行と図表の生成

```sh
python3 scripts/run_all_benchmarks.py --mode quick    # 開発確認用（1〜2 分）。結果は results/quick/
python3 scripts/run_all_benchmarks.py --mode full     # 論文用の本番計測（1 時間あまり）。結果は results/
python3 scripts/analyze_and_plot.py                   # 最新の実行の CSV から図表を作る
python3 scripts/analyze_and_plot.py --results-dir results   # 本番の結果を指定して作る
```

- `run_all_benchmarks.py` は、先に 4 本のテストを実行し、1 つでも失敗したらベンチマークを始めずに止まります。
  ベンチマークの間には `--cooldown` 秒（既定 5 秒）待ち、実行環境（CPU・OS・コンパイラ・GMP・git commit・各段の時間）を `env_metadata.json` に記録します。
- `analyze_and_plot.py` は `figures/` に PDF の図 6 点（フォント埋め込み、カラーユニバーサルデザイン）、`tables/` に booktabs 形式の LaTeX の表 6 点を出力します（表 2b は $2^{32}$ 直下 D のデータがあるときだけ）。表を `\input` する論文のプリアンブルには `\usepackage{booktabs}` と `\usepackage{amsmath}` が必要です。`\usepackage{graphicx}` もあれば、本文幅より広い表だけを自動で本文幅に縮めます（LuaLaTeX の ltjsarticle / jlreq、10〜12pt で確認）。

### 主な結果

`results/` の本番データからの要約です。64bit 域の 3 行と Khashin 原論文版の行は Apple M2（MacBook Air、2026-12-10、commit d401237）での値、そのほかの時間の値は以前の共有クラウド VM（Xeon 2.3 GHz・4 vCPU）での値です。図は `results/figures/`、表は `results/tables/` にあります。

| 観点 | 結果 |
|---|---|
| 法 210 への拡張 | 固定長の符号長 8/3 → 16/7 bit/decade、実測エントロピー 2.4241 → 2.1868。偽陽性 18.2% 減、FN = 0（$N = 10^8$ の全数） |
| 64bit 域・データ構造として | 16 decade を 64bit 語で並列照合すると `vector<bool>` 比 50〜55 倍、奇数のみ 1bit 表より 1.13〜1.18 倍速い。ただし法 30 ホイールのバイト表より 2.0 倍（法 210）〜5.1 倍（法 30）遅い（$N = 10^8$）。メモリはニブル 5.0 MB、奇数のみ 6.25 MB、ホイール 3.33 MB |
| 64bit 域・前段フィルタとして | ニブル法 210 は 3, 5, 7 の試し割りに比べ、$[11, 10^8]$ で 2〜9% 速く、$2^{32}$・$2^{64}$ 直下では 5% 速い〜7% 遅い。上界 149 の試し割りより 1.2〜2.1 倍遅い（QFT 以外） |
| 層間連携 | Jacobi 記号の呼び出しを EBPSW で 77%、Khashin 奇素数版で 88%、原論文版で 97% 削減（法 210）。判定全体の時間の差は −1.8〜+3.2% で、計測のばらつきと同程度 |
| Khashin 原論文版 | $[3, 2^{32}]$ の全奇数で擬素数 0（`verify_khashin`）。ニブル法 210 の前段と組むと奇素数版より 4〜13% 速いが、奇数のみの前段では 1.4〜1.5 倍遅い（$c = -1, 2$ で止まると、3 の倍数を Jacobi 記号 0 で落とせないため） |
| 64bit 域外・単純置換 | 前段を法 30 / 法 210 だけにすると、OpenSSL 型篩より 1.3〜3.6 倍遅い（65〜2048bit） |
| 最適な上界 | 実測の最適点が $B^* = E/D$ と一致（例：1024bit で 86,580、2048bit で 630,026）。$B^* \propto k^{2.37}$ |
| L0+L1 ハイブリッド | 上界を $B^*$ にすると OpenSSL 型より最大 33% 速い（2048bit）。ただし GMP の `mpz_nextprime`（区間篩）は、ハイブリッドより 7〜30% 短い時間で探索する |
| 10 進文字列 | 変換スキップ率 73.0%（法 30）/ 76.9%（法 210）で理論どおり。前段は 2.6〜3.6 倍速いが、全体は 1.00〜1.07 倍 |

### 実装上の注意

- **Khashin の $c$**：2 つの定義を実装しています。
  - 奇素数版（`khashin_std` / `khashin_cross`、Khashin 2013 の定義）：$(c/n) = -1$ となる最小の**奇素数**（3, 5, 7, …）と $z = 1 + \sqrt{c}$。O(1) の即決率は法 30 で 75%、法 210 で 87.5%。
  - 原論文版（`khashin_orig_std` / `khashin_orig_cross`、[Khashin 2018/2020](https://arxiv.org/abs/1807.07249) の Def. 2.1）：$c$ は $-1, 2, 3, 5, 7, \dots$ で $(c/n) = -1$ となる最初の数、$c = -1, 2$ では $z = 2 + \sqrt{c}$。即決率は法 30 で 93.75%、法 210 で 96.875%。同論文は「$2^{64}$ 未満にこの判定を通る合成数はない」と主張しています（Prop. 3.14）。
  - $c = -1, 2$ に $z = 1 + \sqrt{c}$ を使うと、$c = -1$ では判定が底 2 のオイラー判定と同値になり 2047 = 23·89 などを素数と誤り、$c = 2$ でも 1015429 = 521·1949 で誤ります（`test_u64_correctness` の 7. で実証）。$z = 2 + \sqrt{c}$ ではこの退化が起きません（同 7b.、`verify_khashin`）。
- **計測の公平性**：方式を交互に測って開始点ごとに最小値をとり、共有環境の一時的な遅れを除いています。ベースライン（OpenSSL 型）も提案法と同じ方法で初期剰余を求めます。
- **最適な上界の当てはめ**：上界の掃引（`bench_bigint --part B`）では、探索時間 $T = c + E\cdot(\text{L2 呼出}) + D\cdot(\text{L1 チェック})$ を相対誤差の重み付き最小二乗（重み $1/T^2$）で当てはめ、$B^*_{\mathrm{fit}} = E_{\mathrm{fit}}/D_{\mathrm{fit}}$ とその標準誤差（デルタ法）を CSV に出します。標準誤差が 25% を超えるときは決まらないとみなします（`fit_ok = 0`）。2048bit は L1 の項が探索時間の 1 割ほどしかないため、掃引を 3 回測って開始点ごとに最小値をとります。L1 の素数表は $4\times10^6$ まで（283,145 個、最後の素数 3,999,971）で、上界 $B$ と $B^*$ はこの値で頭打ちにします。2048bit では $E/D$ が $10^6$ を超える環境がある（Apple M2 で $1.4$〜$1.9\times10^6$）ため、$E/D > 3\times10^5$ のときは掃引の格子に 1,999,993 と 3,999,971 を加えます。また、各探索の初めに L1 の素数ごとに初期剰余を求める費用 $I$ を較正で測り、それを入れた補正版の理論値 $B^*_{\mathrm{corr}} = E/(D + I/S)$（$S$：探索 1 回あたりに L1 を通り抜ける候補の数の期待値 $k \ln 2 \prod_{p \le B}(1 - 1/p)$。$B$ について不動点として解く）を CSV の `I_ns`・`B_star_corr` に出し、掃引の格子（`grid = B_star_corr`）、図 4、表 5 にも加えます。`analyze_and_plot.py` は、$D$ を全ビット長で共通にした当てはめ（$B^* = E_k/D$）も計算し、図 4(b) と表 5（`tab5_cutoff_model.tex`）に出します。
- **次の素数の探索（`bench_bigint --part A`）の上界**：ハイブリッド（L0+L1）と `openssl_sieve_Bstar` の上界は、その場で測った補正版 $B^*_{\mathrm{corr}} = E/(D + I/S)$ です（素数表の上限 3,999,971 で頭打ち）。補正前の $E/D$ を上界にしたハイブリッドも `hybrid_L0_mod210_L1_ED+ebpsw_crosslayer`（`in_spec = 0`）として測り、上界の選び方の影響を比べます。Khashin は奇素数版と原論文版の両方のハイブリッドを測ります。CSV の `B_star_theory` は $E/D$、`I_ns` と `B_star_corr` は補正版の値です。
- **64bit 域の本番データ**：`results/bench_u64.csv` と `results/nibble_entropy.csv` は Apple M2 での計測です（2026-12-10、commit d401237、バッテリー駆動・低電力モードなし・スリープなし）。`bench_u64.csv` には $[11, 10^8]$（A）、$2^{64}$ 直下（B・C）、$2^{32}$ 直下（D）と Khashin の原論文版の行があります。
