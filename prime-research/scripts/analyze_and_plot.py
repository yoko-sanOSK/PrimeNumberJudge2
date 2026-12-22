#!/usr/bin/env python3
"""results/*.csv から卒業論文用の図（PDF）と表（booktabs 形式の .tex）を作る。

入力（--results-dir。既定 auto）
  auto は results/ と results/quick/ のうち env_metadata.json の実行日時が新しい方を使う
  （run_all_benchmarks.py --mode quick の直後なら results/quick/）。どちらにも記録がなければ、
  CSV がそろっている results/ を使う。
    nibble_entropy.csv, bench_u64.csv, bigint_nextprime_comparison.csv, bigint_cutoff_sweep.csv,
    bigint_crosslayer_breakdown.csv, decimal_screening.csv
出力
  <results-dir>/figures/fig1〜fig6_*.pdf と <results-dir>/tables/tab1〜tab5_*.tex
  （full の結果なら results/figures/ と results/tables/。quick の結果は results/quick/ の下に出し、
   論文用の図表を上書きしない）。--fig-dir / --tab-dir で変更できる。

図の体裁
  - PDF（ベクター形式）。フォントは TrueType（Type 42）で埋め込む
  - Okabe–Ito の配色（カラーユニバーサルデザイン）に、線種・マーカー・ハッチングを併用して
    グレースケール印刷でも区別できるようにする
  - 日本語フォントは macOS では Hiragino Sans、Linux では Noto Sans CJK JP を優先し、なければ
    IPAexGothic / IPAGothic などへ順に代替する（--font で指定も可）
表の体裁
  - \\usepackage{booktabs} と \\usepackage{amsmath} を前提とする（\\toprule / \\cmidrule、表 3・5 の \\text / \\dfrac）
  - 表 2・3・5 の注は卒業論文の節と定義を \\cref で引くので、\\usepackage{cleveref} と論文のラベル
    （sec:exp-crosslayer、sec:exp-cutoff、def:bcorr）を前提とする
  - \\usepackage{graphicx} があれば、本文幅（\\linewidth）より広い表だけを本文幅に縮める。なければ縮めずに置く
  - LuaLaTeX（ltjsarticle / jlreq、10〜12pt、A4）でコンパイルを確認済み
  - 数値は有効数字 3 桁を基本とし、4 桁以上の整数部は {,} で桁区切り、単位は列見出しに [ ] で書く

  python3 scripts/analyze_and_plot.py
  python3 scripts/analyze_and_plot.py --results-dir results          # 本番の結果から論文用の図表を作る
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import sys
import warnings
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

CSV_FILES = {
    "nibble": "nibble_entropy.csv",
    "u64": "bench_u64.csv",
    "nextprime": "bigint_nextprime_comparison.csv",
    "cutoff": "bigint_cutoff_sweep.csv",
    "breakdown": "bigint_crosslayer_breakdown.csv",
    "decimal": "decimal_screening.csv",
}

# Okabe & Ito (2008) のカラーユニバーサルデザインの配色
OI = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "gray": "#6E6E6E",
}

FULL_WIDTH = 6.3  # inch（LaTeX の本文幅 ≈ 16 cm）

# ===========================================================================
# 体裁
# ===========================================================================


def choose_font(preferred: str | None) -> str | None:
    available = {f.name for f in font_manager.fontManager.ttflist}
    if preferred:
        if preferred in available:
            return preferred
        warnings.warn(f"font '{preferred}' not found; falling back")
    if sys.platform == "darwin":
        order = ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "Hiragino Kaku Gothic Pro", "Noto Sans CJK JP",
                 "Noto Sans JP", "IPAexGothic", "IPAGothic"]
    else:
        order = ["Noto Sans CJK JP", "Noto Sans JP", "IPAexGothic", "IPAGothic", "IPAPGothic", "TakaoGothic",
                 "VL Gothic", "Yu Gothic", "Meiryo", "MS Gothic", "Hiragino Sans"]
    for name in order:
        if name in available:
            return name
    return None


def setup_style(font: str | None) -> None:
    family = [font, "DejaVu Sans"] if font else ["DejaVu Sans"]
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": family,
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.labelsize": 8.5,
        "legend.fontsize": 7.2,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "pdf.fonttype": 42,  # TrueType で埋め込む（Type 3 にしない）
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
        "mathtext.fontset": "dejavusans",
        "axes.grid": True,
        "grid.color": "0.85",
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.3,
        "lines.markersize": 4.5,
        "hatch.linewidth": 0.6,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    })


def savefig(fig: plt.Figure, path: Path, title: str, provenance: str) -> None:
    meta = {"Title": title, "Subject": provenance, "Creator": "scripts/analyze_and_plot.py", "CreationDate": None}
    try:
        fig.savefig(path, format="pdf", metadata=meta)
    except Exception as e:  # CFF のフォントなど Type 42 で埋め込めない場合は Type 3 で保存する
        warnings.warn(f"{path.name}: Type 42 embedding failed ({e}); retrying with Type 3 fonts")
        with plt.rc_context({"pdf.fonttype": 3}):
            fig.savefig(path, format="pdf", metadata=meta)
    plt.close(fig)


def panel_title(ax: plt.Axes, label: str, text: str) -> None:
    ax.set_title(f"({label}) {text}", loc="left", fontsize=8.5)


def log2_k_axis(ax: plt.Axes, ks: list[int]) -> None:
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(ks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(round(v))}"))
    ax.xaxis.set_minor_locator(NullLocator())


def pow10_label(v: float) -> str:
    e = math.log10(v) if v > 0 else 0
    if abs(e - round(e)) < 1e-9:
        return f"$10^{{{int(round(e))}}}$"
    return f"{v:,.0f}"


# ===========================================================================
# LaTeX の数値と表
# ===========================================================================


def _group(int_part: str) -> str:
    neg = int_part.startswith("-")
    digits = int_part[1:] if neg else int_part
    if len(digits) >= 4:
        parts = []
        while digits:
            parts.append(digits[-3:])
            digits = digits[:-3]
        digits = "{,}".join(reversed(parts))
    return ("-" if neg else "") + digits


def tnum(x: Any, sig: int = 3, dec: int | None = None) -> str:
    """有効数字 sig 桁（dec を与えれば小数点以下 dec 桁）。整数部 4 桁以上は {,} で区切る"""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "--"
    x = float(x)
    if dec is None:
        if x == 0:
            return "0"
        dec = max(0, sig - 1 - int(math.floor(math.log10(abs(x)))))
    s = f"{x:.{dec}f}"
    if "." in s:
        ip, fp = s.split(".")
        return f"{_group(ip)}.{fp}"
    return _group(s)


def tint(x: Any) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "--"
    return _group(str(int(round(float(x)))))


def tpct(x: Any, dec: int = 1) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "--"
    return f"{100 * float(x):.{dec}f}"


def write_table(path: Path, caption: str, label: str, colspec: str, header: list[str], body: list[str],
                notes: list[str], provenance: str, size: str = r"\small", colsep: str | None = None) -> None:
    # 表は \sbox0 に組んで幅を測り、\linewidth より広いときだけ \resizebox で本文幅に縮める
    # （graphicx がなければ縮めずにそのまま置く）。狭い表は大きさを変えない。
    lines = [
        "% Generated by scripts/analyze_and_plot.py -- do not edit by hand.",
        f"% {provenance}",
        "% Requires \\usepackage{booktabs}, \\usepackage{amsmath} and \\usepackage{cleveref} in the preamble.",
        "% With \\usepackage{graphicx}, a table wider than \\linewidth is shrunk to fit (otherwise it is left as is).",
        r"\begin{table}[tbp]",
        r"  \centering",
        f"  \\caption{{{caption}}}",
        f"  \\label{{{label}}}",
        f"  {size}",
        *([f"  \\setlength{{\\tabcolsep}}{{{colsep}}}"] if colsep else []),
        r"  \sbox0{%",
        f"  \\begin{{tabular}}{{{colspec}}}",
        r"    \toprule",
        *[f"    {h}" for h in header],
        r"    \midrule",
        *[f"    {b}" for b in body],
        r"    \bottomrule",
        r"  \end{tabular}}%",
        r"  \ifdim\wd0>\linewidth",
        r"    \ifdefined\resizebox\resizebox{\linewidth}{!}{\usebox0}\else\usebox0\fi",
        r"  \else",
        r"    \usebox0",
        r"  \fi",
    ]
    if notes:
        lines += [r"  \par\smallskip", r"  \begin{minipage}{0.95\linewidth}\footnotesize"]
        lines += [f"    {n}\\par" for n in notes]
        lines += [r"  \end{minipage}"]
    lines.append(r"\end{table}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ===========================================================================
# 入力
# ===========================================================================


def parse_time(s: str | None) -> dt.datetime | None:
    if not s:
        return None
    try:
        return dt.datetime.fromisoformat(s)
    except ValueError:
        return None


def choose_results_dir(arg: str) -> Path:
    if arg != "auto":
        return Path(arg).resolve()
    cands = [ROOT / "results", ROOT / "results" / "quick"]
    best, best_t = None, None
    for c in cands:
        m = c / "env_metadata.json"
        if m.exists():
            try:
                meta = json.loads(m.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            t = parse_time(meta.get("finished_at")) or parse_time(meta.get("started_at"))
            if t and (best_t is None or t > best_t):
                best, best_t = c, t
    if best is not None:
        return best
    for c in cands:
        if all((c / f).exists() for f in CSV_FILES.values()):
            return c
    return cands[0]


def load_data(rdir: Path) -> tuple[dict[str, pd.DataFrame | None], dict[str, Any] | None]:
    data: dict[str, pd.DataFrame | None] = {}
    for key, fname in CSV_FILES.items():
        p = rdir / fname
        data[key] = pd.read_csv(p) if p.exists() else None
    meta = None
    mp = rdir / "env_metadata.json"
    if mp.exists():
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            meta = None
    return data, meta


def provenance_text(rdir: Path, meta: dict[str, Any] | None) -> str:
    try:
        shown = rdir.relative_to(ROOT)
    except ValueError:
        shown = rdir
    if not meta:
        return f"data: {shown} (no env_metadata.json)"
    cpu = meta.get("cpu", {}).get("model", "?")
    commit = (meta.get("git") or {}).get("commit") or "no-git"
    return (f"data: {shown} (mode={meta.get('mode')}, run {meta.get('started_at')}, status={meta.get('status')}, "
            f"cpu={cpu}, commit={commit[:12]})")


# ===========================================================================
# 図 1：ニブル符号化のエントロピーと 16 デケード並列照合
# ===========================================================================

FREE_BITS_STYLE = {
    1: (OI["blue"], "////"),
    2: (OI["sky"], ""),
    3: (OI["orange"], "\\\\\\\\"),
    4: (OI["vermillion"], "xxx"),
}


def nibble_entropy_frames(nib: pd.DataFrame) -> tuple[int, pd.DataFrame, dict[tuple[str, str], float]]:
    ent = nib[nib.section == "entropy"].copy()
    ns = sorted(ent.N.unique())
    n_ent = 300000 if 300000 in ns else ns[0]  # Caraccioli (2026) と比べられる N = 300,000 を優先
    ent = ent[ent.N == n_ent]
    cls = ent[(ent["item"] == "entropy") & (ent["class"] != "all")].copy()
    cls["cls"] = cls["class"].astype(int)
    cls["value"] = cls.value.astype(float)
    cls["free_bits"] = cls.note.str.extract(r"free_bits=(\d)").astype(float).fillna(0).astype(int)
    summary = {}
    for _, r in ent[ent["class"] == "all"].iterrows():
        summary[(r["scheme"], r["item"])] = float(r["value"])
    return n_ent, cls, summary


def verify_frame(nib: pd.DataFrame) -> tuple[int, dict[tuple[str, str], float]]:
    ver = nib[nib.section == "verify"]
    n_ver = int(max(ver.N.unique()))
    d = {(r["scheme"], r["item"]): float(r["value"]) for _, r in ver[ver.N == n_ver].iterrows()}
    return n_ver, d


def fig1(nib: pd.DataFrame, out: Path, prov: str) -> None:
    n_ent, cls, summ = nibble_entropy_frames(nib)
    n_ver, ver = verify_frame(nib)
    fig = plt.figure(figsize=(FULL_WIDTH, 4.6))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1.15, 0.85], hspace=0.72)
    ax_a = fig.add_subplot(gs[0])
    ax_c = fig.add_subplot(gs[1])

    # (a) 類別エントロピー（法30 の 3 類と法210 の 21 類を 1 つの軸に並べる）
    groups = [("mod30", 0.0, "法 30（Caraccioli 2026）"), ("mod210", 4.5, "法 210 分解型マスク")]
    ticks, ticklabels = [], []
    for scheme, off, glabel in groups:
        c = cls[cls.scheme == scheme].sort_values("cls")
        xs = off + c.cls.to_numpy(dtype=float)
        for x, (_, r) in zip(xs, c.iterrows()):
            color, hatch = FREE_BITS_STYLE.get(int(r["free_bits"]), (OI["gray"], ""))
            ax_a.bar(x, float(r["value"]), width=0.75, color=color, hatch=hatch, edgecolor="black", linewidth=0.5)
        lo, hi = xs.min() - 0.5, xs.max() + 0.5
        h = summ.get((scheme, "entropy_weighted_mean"))
        fixed = summ.get((scheme, "theoretical_bits_fixed"))
        raw = summ.get((scheme, "theoretical_bits_raw"), 4.0)
        if h is not None:
            ax_a.hlines(h, lo, hi, colors="black", linestyles="-", linewidth=1.0)
        if fixed is not None:
            ax_a.hlines(fixed, lo, hi, colors="black", linestyles="--", linewidth=0.9)
        ax_a.hlines(raw, lo, hi, colors=OI["gray"], linestyles=":", linewidth=0.9)
        ticks += list(xs)
        ticklabels += [str(int(v)) for v in c.cls]
        ax_a.annotate(f"{glabel}（{len(c)} 類）", xy=((lo + hi) / 2, 0), xycoords=("data", "axes fraction"),
                      xytext=(0, -15), textcoords="offset points", ha="center", va="top", fontsize=7.5)
        if h is not None and fixed is not None:
            ax_a.text((lo + hi) / 2, 4.62, f"H = {h:.4f}\n固定長 = {fixed:.3f}", ha="center", va="top", fontsize=6.3)
    ax_a.set_xticks(ticks, ticklabels, fontsize=6.2)
    ax_a.set_xlim(-0.7, max(ticks) + 0.7)
    ax_a.set_ylim(0, 4.7)
    ax_a.set_ylabel("エントロピー [bit/decade]")
    ax_a.grid(axis="x", visible=False)
    panel_title(ax_a, "a", f"類（法 30 は q mod 3，法 210 は q mod 21）ごとのシャノンエントロピー，N = {n_ent:,}")
    handles = [Patch(facecolor=c, hatch=h, edgecolor="black", linewidth=0.5, label=f"自由ビット {k}")
               for k, (c, h) in FREE_BITS_STYLE.items()]
    handles += [Line2D([], [], color="black", ls="-", label="重み付き平均 H"),
                Line2D([], [], color="black", ls="--", label="固定長符号の長さ"),
                Line2D([], [], color=OI["gray"], ls=":", label="生ニブル 4 bit")]
    ax_a.legend(handles=handles, ncol=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=6.3,
                handlelength=1.5, columnspacing=0.8)

    # (b) 照合の高速化
    methods = [("speedup_vector_bool", "vector<bool>（1 整数ずつ）", OI["gray"], ""),
               ("speedup_nibble_u8", "1 デケード = 1 バイト", OI["sky"], "////"),
               ("speedup_word_u64", "16 デケード並列（64 bit 語）", OI["vermillion"], "xxx")]
    x = np.arange(2)
    w = 0.26
    for i, (item, lab, color, hatch) in enumerate(methods):
        vals = [ver.get((s, item), np.nan) for s in ("mod30", "mod210")]
        bars = ax_c.bar(x + (i - 1) * w, vals, width=w, color=color, hatch=hatch, edgecolor="black", linewidth=0.5,
                        label=lab)
        for bar, v in zip(bars, vals):
            if math.isfinite(v):
                ax_c.text(bar.get_x() + bar.get_width() / 2, v * 1.15, f"×{v:.3g}", ha="center", va="bottom",
                          fontsize=6.8)
    ax_c.set_yscale("log")
    ax_c.set_ylim(0.5, 3000)
    ax_c.set_xlim(-0.6, 1.6)
    ax_c.set_xticks(x, ["法 30（Caraccioli 2026）", "法 210 分解型"])
    ax_c.set_ylabel("高速化倍率 [×]")
    ax_c.grid(axis="x", visible=False)
    ax_c.legend(loc="upper left", ncol=3, fontsize=6.8)
    panel_title(ax_c, "b", f"篩との照合の速さ（vector<bool> 比，中央値），N = {pow10_label(n_ver)}")
    savefig(fig, out, "fig1 nibble compression", prov)


# ===========================================================================
# 図 2：64 bit 域のパイプライン
# ===========================================================================

U64_PREFILTERS = [
    ("odd_only", 2, "奇数のみ", OI["gray"], ""),
    ("trial_div_210", 7, "試し割り（$\\leq 7$）", OI["sky"], "////"),
    ("trial_div_small_B", 53, "試し割り（$\\leq 53$）", OI["green"], "...."),
    ("nibble_mod30", 5, "ニブル 法 30", OI["orange"], "\\\\\\\\"),
    ("nibble_mod210", 7, "ニブル 法 210", OI["vermillion"], "xxx"),
]
U64_BACKENDS = [
    ("mr_base2", "MR\n底 2"),
    ("mr_det7", "MR\n決定的 7 底"),
    ("ebpsw_std", "EBPSW\n標準"),
    ("ebpsw_cross", "EBPSW\n層間連携"),
    ("khashin_std", "Khashin\n2013 年版"),
    ("khashin_cross", "Khashin 2013 年版\n層間連携"),
    ("khashin_orig_std", "Khashin\n2018 年版"),
    ("khashin_orig_cross", "Khashin 2018 年版\n層間連携"),
    ("qft_1round", "QFT\n1 回"),
]
U64_PAIR_SHADED = (2, 6)  # 背景を塗る「標準版と層間連携版」の組の先頭（U64_BACKENDS の添字。隣の組と交互に塗る）


def u64_workload_title(df: pd.DataFrame, wl: str) -> str:
    r = df.iloc[0]
    lo, hi = int(r.lo), int(r.hi)
    if wl == "A":
        return f"連続走査 [11, {pow10_label(hi)}]"
    span = hi - lo + 1
    top = "32" if wl == "D" else "64"
    return f"$2^{{{top}}}$ 直下の連続走査（{pow10_label(span) if span > 0 else span} 個）"


def fig2(u64: pd.DataFrame, out: Path, prov: str) -> None:
    wls = [w for w in ("A", "D", "B") if w in set(u64.workload)]  # D（2^32 直下）は計測したときだけ
    fig, axes = plt.subplots(len(wls), 1, figsize=(FULL_WIDTH, 2.35 * len(wls) + 0.5), squeeze=False)
    nb = len(U64_PREFILTERS)
    w = 0.8 / nb
    for ax, wl, label in zip(axes[:, 0], wls, "abc"):
        d = u64[u64.workload == wl]
        x = np.arange(len(U64_BACKENDS))
        for j, (pf, B, lab, color, hatch) in enumerate(U64_PREFILTERS):
            vals, errs = [], []
            for be, _ in U64_BACKENDS:
                r = d[(d.prefilter == pf) & (d.B == B) & (d.backend == be)]
                if r.empty:
                    vals.append(np.nan)
                    errs.append(0.0)
                    continue
                r = r.iloc[0]
                thr = r.integers / (r.median_ms * 1e-3) / 1e6
                vals.append(thr)
                errs.append(thr * (float(r.iqr_ms) / 2) / r.median_ms if r.median_ms > 0 else 0.0)
            ax.bar(x + (j - (nb - 1) / 2) * w, vals, width=w, color=color, hatch=hatch, edgecolor="black",
                   linewidth=0.4, label=lab, yerr=errs, error_kw={"elinewidth": 0.6, "capsize": 1.5, "ecolor": "black"})
        for k in U64_PAIR_SHADED:  # 標準版と層間連携版の組を背景で示す（組が隣り合うので 1 組おきに塗る）
            ax.axvspan(k - 0.5, k + 1.5, color="0.93", zorder=0, lw=0)
        ax.set_xticks(x, [b[1] for b in U64_BACKENDS], fontsize=6.2)
        ax.set_xlim(-0.5, len(U64_BACKENDS) - 0.5)
        ax.set_ylabel("スループット\n[$10^6$ 整数/s]")
        ax.grid(axis="x", visible=False)
        trials = int(d.trials.iloc[0])
        panel_title(ax, label, f"{u64_workload_title(d, wl)}（中央値，誤差棒は IQR/2，{trials} 試行）")
    axes[0, 0].legend(ncol=5, loc="lower left", bbox_to_anchor=(0.0, 1.13), fontsize=6.8, columnspacing=1.0)
    fig.text(0.99, 0.005, "灰・白・灰の帯：同じ判定法の標準版と層間連携版の組（層間連携版は前段のニブル状態を使うため法 30／法 210 とのみ組み合わせる）",
             ha="right", va="bottom", fontsize=6.2)
    fig.tight_layout(h_pad=1.2, rect=(0, 0.018, 1, 1))
    savefig(fig, out, "fig2 u64 pipeline comparison", prov)


# ===========================================================================
# 図 3：次の素数の探索時間
# ===========================================================================

NEXTPRIME_STYLE = [
    ("gmp_nextprime_ref", "GMP mpz_nextprime", OI["black"], "-", "o", 1.2),
    ("openssl_sieve_adaptive+ebpsw", "OpenSSL 型（表の上界の篩）+ EBPSW", OI["blue"], "-", "s", 1.2),
    ("gmp_pp53+ebpsw", "GMP PP53 + EBPSW", OI["sky"], "--", "^", 1.1),
    ("word_fold_34lsub1+ebpsw", "畳み込み $2^{48}-1$ + EBPSW", OI["green"], "-.", "v", 1.1),
    ("proposal_mod30_only+ebpsw", "単純置換（法 30）+ EBPSW", OI["vermillion"], ":", "x", 1.4),
    ("proposal_mod210_only+ebpsw", "単純置換（法 210）+ EBPSW", OI["orange"], ":", "+", 1.4),
    ("hybrid_L0_mod210_L1_adaptive+ebpsw_crosslayer", "ハイブリッド + EBPSW 層間連携", OI["purple"], "-", "D", 2.0),
    ("hybrid_L0_mod210_L1_adaptive+khashin_crosslayer", "ハイブリッド + Khashin 2013 年版 層間連携（MR なし）", OI["gray"], "--", "P", 1.2),
    ("hybrid_L0_mod210_L1_adaptive+khashin_orig_crosslayer", "ハイブリッド + Khashin 2018 年版 層間連携（MR なし）", OI["gray"], "-", "X", 1.2),
]


def fig3(npd: pd.DataFrame, out: Path, prov: str) -> None:
    ks = sorted(int(k) for k in npd.k.unique())
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(FULL_WIDTH, 3.5))
    hyb_b = "$B^{*}_{\\mathrm{corr}}$" if "B_star_corr" in npd.columns else "$B^{*} = E/D$"
    for m, lab, color, ls, mk, lw in NEXTPRIME_STYLE:
        d = npd[npd.method == m].sort_values("k")
        if d.empty:
            continue
        if m == "hybrid_L0_mod210_L1_adaptive+ebpsw_crosslayer":  # L1 の上界を凡例に書く（Khashin の 2 本も同じ L0 + L1）
            lab = f"ハイブリッド L0+L1（{hyb_b}）+ EBPSW 層間連携"
        mfc = "white" if m.endswith("khashin_crosslayer") else color
        ax_a.plot(d.k, d.mean_us_per_search / 1e3, color=color, ls=ls, marker=mk, lw=lw, mfc=mfc, label=lab)
        ax_b.plot(d.k, d.slowdown_vs_openssl_adaptive, color=color, ls=ls, marker=mk, lw=lw, mfc=mfc)
    for ax in (ax_a, ax_b):
        log2_k_axis(ax, ks)
        ax.set_xlabel("ビット長 $k$")
    ax_a.set_yscale("log")
    ax_a.set_ylabel("1 回の探索時間 [ms]（平均）")
    panel_title(ax_a, "a", "次の素数の探索時間")
    ax_b.set_yscale("log", base=2)
    ax_b.yaxis.set_major_locator(FixedLocator([0.5, 0.75, 1, 1.5, 2, 3, 4]))
    ax_b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax_b.yaxis.set_minor_formatter(NullFormatter())
    ax_b.set_ylim(0.45, 4.6)
    ax_b.axhline(1.0, color="black", lw=0.7)
    ax_b.set_ylabel("OpenSSL 型に対する時間比 [×]")
    panel_title(ax_b, "b", "OpenSSL 型（表の上界）との時間比")
    kmax = ks[-1]
    d30 = npd[(npd.method == "proposal_mod30_only+ebpsw") & (npd.k == kmax)]
    dh = npd[(npd.method == "hybrid_L0_mod210_L1_adaptive+ebpsw_crosslayer") & (npd.k == kmax)]
    if not d30.empty and len(ks) >= 3:
        y = float(d30.slowdown_vs_openssl_adaptive.iloc[0])
        ax_b.annotate("単純置換の劣化（$B$ = 5, 7 に固定）", xy=(kmax, y), xytext=(ks[0], 3.9), fontsize=6.6,
                      arrowprops={"arrowstyle": "->", "lw": 0.6}, ha="left", va="center")
    if not dh.empty and len(ks) >= 3:
        y = float(dh.slowdown_vs_openssl_adaptive.iloc[0])
        # 3-A の CSV に B_star_corr の列があれば、ハイブリッドの上界は補正版 E/(D + I/S)（古い CSV では E/D）
        blab = "$B = B^{*}_{\\mathrm{corr}}$" if "B_star_corr" in npd.columns else "$B = B^{*} = E/D$"
        ax_b.annotate(f"L0+L1 で回復（{blab}）", xy=(kmax, y), xytext=(ks[0], 0.52), fontsize=6.6,
                      arrowprops={"arrowstyle": "->", "lw": 0.6}, ha="left", va="center")
    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.0), fontsize=6.6,
               columnspacing=1.2, handlelength=2.6)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.92, bottom=0.34, wspace=0.32)
    savefig(fig, out, "fig3 bigint next-prime scaling", prov)


# ===========================================================================
# 図 4：L1 の上界の掃引と最適点
# ===========================================================================

K_STYLE = [(OI["blue"], "o", "-"), (OI["orange"], "s", "--"), (OI["green"], "^", "-."), (OI["vermillion"], "v", ":"),
           (OI["purple"], "D", "-"), (OI["black"], "P", "--")]


def power_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """y = C x^α を log-log の最小二乗で当てはめる（α, C, R^2）"""
    res = stats.linregress(np.log(x), np.log(y))
    return float(res.slope), float(math.exp(res.intercept)), float(res.rvalue ** 2)


FIT_REL_SE_MAX = 0.25  # B*_fit の標準誤差がこれを超えたら「決まらない」とみなす（bench_bigint の fit_ok と同じ基準）


def _wls(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """重み付き最小二乗（include/common/fit.hpp と同じ式）。係数・共分散 σ̂²(XᵀWX)⁻¹・重み付き R²・残差を返す"""
    w = w / w.mean()
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    r = y - X @ beta
    m, p = X.shape
    s2 = float(np.sum(w * r ** 2) / (m - p))
    cov = s2 * np.linalg.inv((X * w[:, None]).T @ X)
    ybar = float(np.sum(w * y) / np.sum(w))
    r2 = 1.0 - float(np.sum(w * r ** 2) / np.sum(w * (y - ybar) ** 2))
    return beta, cov, r2, r


def _ratio_se(a: float, b: float, va: float, vb: float, cab: float) -> tuple[float, float]:
    """a / b とデルタ法による標準誤差"""
    v = va / b ** 2 - 2.0 * a * cab / b ** 3 + a * a * vb / b ** 4
    return a / b, math.sqrt(max(v, 0.0))


def cutoff_fits(cut: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """上界の掃引（実験 3-B）の当てはめを CSV の行から計算し直す（当てはめの列がない古い CSV でも同じ結果になる）。

    (1) ビット長ごと：T = c + E·(L2 呼出) + D·(L1 チェック) を相対誤差の重み 1/T² で当てはめ、B*_fit = E/D と
        デルタ法の標準誤差を求める。標準誤差が B*_fit の FIT_REL_SE_MAX を超えるか E, D ≤ 0 なら fit_ok = False
    (2) 共通 D：全ビット長の行を c_k + E_k·(L2 呼出) + D·(L1 チェック) で同時に当てはめる。D は 1 チェックあたりの
        実効的な費用（単精度の剰余 1 回 + 初期剰余の償却分）で、ビット長によらないので共通にする。2048bit のように
        L1 の項が探索時間の 1 割ほどしかないビット長でも、D を他のビット長から借りて B* = E_k / D が決まる。
        1 段目（重み 1/T²）の残差からビット長ごとの相対的な揺らぎ σ_k を求め、2 段目は重み 1/(σ_k T)² で当てはめ
        直す（揺らぎの大きいビット長の影響を下げる 2 段階の一般化最小二乗）
    返り値：ビット長ごとの DataFrame（k, E_D, I_cal, B_corr, B_opt, E_fit, D_fit, B_fit, B_fit_se, fit_ok, fit_r2, E_pool, B_pool,
            B_pool_se, rel_sd）と、共通 D の dict（D, D_se, r2。当てはめられなければ空）
    """
    d = cut[cut.B >= 11]
    ks = sorted(int(k) for k in d.k.unique())
    recs: list[dict[str, Any]] = []
    for k in ks:
        g = d[d.k == k]
        opt = cut[(cut.k == k) & (cut.is_opt == 1)]
        rec: dict[str, Any] = {"k": k, "E_D": float(g.B_star_theory.iloc[0]), "D_cal": float(g.D_ns.iloc[0]),
                               # 初期剰余の費用を入れた B* = E/(D + I/S)（I_ns・B_star_corr の列がない古い CSV では NaN）
                               "I_cal": float(g.I_ns.iloc[0]) if "I_ns" in g else float("nan"),
                               "B_corr": float(g.B_star_corr.iloc[0]) if "B_star_corr" in g else float("nan"),
                               "B_opt": float(opt.B.iloc[0]) if not opt.empty else float("nan"),
                               "E_fit": float("nan"), "D_fit": float("nan"), "fit_r2": float("nan"),
                               "B_fit": float("nan"), "B_fit_se": float("nan"), "fit_ok": False}
        y = g.T_us_per_search.to_numpy(dtype=float) * 1e3
        X = np.column_stack([np.ones(len(g)), g.l2_calls_per_search.to_numpy(dtype=float),
                             g.l1_checks_per_search.to_numpy(dtype=float)])
        if len(g) > X.shape[1]:
            beta, cov, r2, _ = _wls(X, y, 1.0 / y ** 2)
            rec.update(E_fit=float(beta[1]), D_fit=float(beta[2]), fit_r2=r2)
            if beta[1] > 0 and beta[2] > 0:
                b, se = _ratio_se(beta[1], beta[2], cov[1, 1], cov[2, 2], cov[1, 2])
                rec.update(B_fit=b, B_fit_se=se, fit_ok=bool(se <= FIT_REL_SE_MAX * b))
        recs.append(rec)
    fits = pd.DataFrame(recs)
    pooled: dict[str, float] = {}
    K = len(ks)
    if K >= 2 and len(d) > 2 * K + 1:
        y = d.T_us_per_search.to_numpy(dtype=float) * 1e3
        kk = d.k.to_numpy(dtype=int)
        l2 = d.l2_calls_per_search.to_numpy(dtype=float)
        X = np.zeros((len(d), 2 * K + 1))
        for j, k in enumerate(ks):
            m = kk == k
            X[m, j] = 1.0
            X[m, K + j] = l2[m]
        X[:, -1] = d.l1_checks_per_search.to_numpy(dtype=float)
        _, _, _, r = _wls(X, y, 1.0 / y ** 2)
        rel = r / y
        sd = {k: math.sqrt(float(np.sum(rel[kk == k] ** 2)) / max(int(np.sum(kk == k)) - 2, 1)) for k in ks}
        beta, cov, r2, _ = _wls(X, y, 1.0 / (np.array([sd[k] for k in kk]) ** 2 * y ** 2))
        D = float(beta[-1])
        pooled = {"D": D, "D_se": math.sqrt(float(cov[-1, -1])), "r2": r2}
        e_pool, b_pool, b_pool_se = [], [], []
        for j in range(K):
            e_pool.append(float(beta[K + j]))
            if D > 0:
                b, se = _ratio_se(beta[K + j], D, cov[K + j, K + j], cov[-1, -1], cov[K + j, -1])
            else:
                b, se = float("nan"), float("nan")
            b_pool.append(b)
            b_pool_se.append(se)
        fits["E_pool"], fits["B_pool"], fits["B_pool_se"] = e_pool, b_pool, b_pool_se
        fits["rel_sd"] = [sd[k] for k in ks]
    return fits, pooled


def fig4(cut: pd.DataFrame, npd: pd.DataFrame | None, out: Path, prov: str) -> None:
    ks = sorted(int(k) for k in cut.k.unique())
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(FULL_WIDTH, 3.0), gridspec_kw={"width_ratios": [1.35, 1]})
    for i, k in enumerate(ks):
        color, mk, ls = K_STYLE[i % len(K_STYLE)]
        d = cut[cut.k == k].sort_values("B")
        ax_a.plot(d.B, d.T_rel_to_opt, color=color, marker=mk, ls=ls, ms=3.2, lw=1.0, label=f"$k$ = {k}")
        opt = d[d.is_opt == 1]
        if not opt.empty:
            ax_a.plot(opt.B, opt.T_rel_to_opt, marker="*", ms=10, color=color, mec="black", mew=0.5, ls="none")
        bs = d[d.grid == "B_star"]
        if not bs.empty:
            ax_a.plot(bs.B, bs.T_rel_to_opt, marker="o", ms=9, mfc="none", mec=color, mew=1.2, ls="none")
        bc = d[d.grid == "B_star_corr"]
        if not bc.empty:
            ax_a.plot(bc.B, bc.T_rel_to_opt, marker="s", ms=7, mfc="none", mec=color, mew=1.0, ls="none")
    ax_a.set_xscale("log")
    ax_a.set_yscale("log", base=2)
    ax_a.yaxis.set_major_locator(FixedLocator([1, 1.25, 1.5, 2, 3, 4, 6]))
    ax_a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax_a.yaxis.set_minor_formatter(NullFormatter())
    ax_a.set_xlabel("L1 の上界 $B$")
    ax_a.set_ylabel("$T(B, k)\\,/\\,\\min_B T$")
    panel_title(ax_a, "a", "上界 $B$ の掃引（U 字曲線）")
    extra = [Line2D([], [], marker="*", ms=9, color="0.6", mec="black", mew=0.5, ls="none", label="実測の最適点 $B_{\\mathrm{opt}}$"),
             Line2D([], [], marker="o", ms=8, mfc="none", mec="black", ls="none", label="一次の理論値 $B^{*} = E/D$")]
    if (cut.grid == "B_star_corr").any():
        extra.append(Line2D([], [], marker="s", ms=6.5, mfc="none", mec="black", ls="none",
                            label="補正版 $B^{*}_{\\mathrm{corr}}$"))
    h, l = ax_a.get_legend_handles_labels()
    ax_a.legend(h + extra, l + [e.get_label() for e in extra], fontsize=6.4, loc="upper center", ncol=2,
                handlelength=2.2)

    # (b) ビット長に対する B*、B_opt、当てはめ（当てはめは CSV の行から計算し直す：cutoff_fits）
    fits, pooled = cutoff_fits(cut)
    kk = fits.k.to_numpy(dtype=float)
    bstar = fits.E_D.to_numpy(dtype=float)
    bopt = fits.B_opt.to_numpy(dtype=float)
    ax_b.plot(kk, bstar, color=OI["black"], marker="o", mfc="white", ls="-", label="一次の理論値 $B^{*} = E/D$")
    ax_b.plot(kk, bopt, color=OI["vermillion"], marker="*", ms=8, ls="none", label="実測 $B_{\\mathrm{opt}}$")
    bcorr = fits.B_corr.to_numpy(dtype=float)
    if np.isfinite(bcorr).any():
        ax_b.plot(kk, bcorr, color=OI["black"], marker="s", mfc="white", ms=4, ls="--", lw=0.9,
                  label="補正版 $B^{*}_{\\mathrm{corr}}$")
    ok = fits.fit_ok.to_numpy(dtype=bool)
    if ok.any():
        ax_b.errorbar(kk[ok], fits.B_fit.to_numpy(dtype=float)[ok], yerr=fits.B_fit_se.to_numpy(dtype=float)[ok],
                      color=OI["blue"], marker="^", ls="none", capsize=2, elinewidth=0.8,
                      label="当てはめ $B^{*}_{\\mathrm{fit}}$（$k$ ごと）")
    if pooled:
        ax_b.errorbar(kk * 1.06, fits.B_pool.to_numpy(dtype=float), yerr=fits.B_pool_se.to_numpy(dtype=float),
                      color=OI["green"], marker="D", ms=3.5, ls="--", lw=0.9, capsize=2, elinewidth=0.8,
                      label=f"共通 $D$（{pooled['D']:.2f} ns）")
    if npd is not None:
        os_b = (npd[npd.method == "openssl_sieve_adaptive+ebpsw"].groupby("k").B.first())
        os_b = os_b[os_b.index.isin(kk)]
        ax_b.plot(os_b.index, os_b.values, color=OI["gray"], marker="s", ls=":", label="OpenSSL の表の上界")
    alpha, c0, r2 = power_fit(kk, bstar)
    xs = np.geomspace(kk.min(), kk.max(), 50)
    ax_b.plot(xs, c0 * xs ** alpha, color=OI["black"], lw=0.6, ls=(0, (1, 2)))
    ax_b.text(0.04, 0.96, f"$E/D \\propto k^{{{alpha:.2f}}}$ ($R^2$ = {r2:.3f})", transform=ax_b.transAxes,
              va="top", fontsize=7)
    log2_k_axis(ax_b, [int(k) for k in kk])
    ax_b.set_yscale("log")
    ymax = np.nanmax(np.concatenate([bstar, bopt, fits.B_pool.to_numpy(dtype=float) if pooled else bstar]))
    ax_b.set_ylim(top=ymax * 40)  # 凡例と式の分の余白
    ax_b.set_xlabel("ビット長 $k$")
    ax_b.set_ylabel("上界 $B$")
    ax_b.legend(fontsize=6.0, loc="upper left", bbox_to_anchor=(0.0, 0.88))
    panel_title(ax_b, "b", "最適な上界のビット長依存性")
    fig.tight_layout()
    savefig(fig, out, "fig4 optimal cutoff fit", prov)


# ===========================================================================
# 図 5：層間連携の段別内訳
# ===========================================================================

PHASES = [("ns_mr2", "底 2 の MR", OI["blue"], ""), ("ns_param_search", "パラメータ探索（ヤコビ記号）", OI["vermillion"], ""),
          ("ns_lucas_or_frob", "Lucas / Frobenius", OI["sky"], "////")]
BREAKDOWN_BARS = [("ebpsw", "none", "EBPSW 標準"), ("ebpsw", "mod210", "EBPSW 層間"),
                  ("khashin", "none", "Khashin 標準"), ("khashin", "mod210", "Khashin 層間")]
# 3-C の CSV に Khashin 2018 年版（family = khashin_orig）の行があるときの棒（2013 年版と名前で区別する）
BREAKDOWN_BARS_ORIG = [("ebpsw", "none", "EBPSW 標準"), ("ebpsw", "mod210", "EBPSW 層間"),
                       ("khashin", "none", "Khashin 2013 年版 標準"), ("khashin", "mod210", "Khashin 2013 年版 層間"),
                       ("khashin_orig", "none", "Khashin 2018 年版 標準"), ("khashin_orig", "mod210", "Khashin 2018 年版 層間")]


def fig5(bd: pd.DataFrame, out: Path, prov: str) -> None:
    ks = sorted(int(k) for k in bd.k.unique())
    fig = plt.figure(figsize=(FULL_WIDTH, 5.0))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.15, 1], hspace=1.0, wspace=0.3)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    has_orig = bool((bd.family == "khashin_orig").any())
    bars = BREAKDOWN_BARS_ORIG if has_orig else BREAKDOWN_BARS

    # (a) 100% 積み上げ（同じ判定法の標準版の合計を 100%）
    nbar = len(bars)
    pos, labels = [], []
    for gi, k in enumerate(ks):
        for bi, (fam, st, lab) in enumerate(bars):
            r = bd[(bd.k == k) & (bd.family == fam) & (bd.state == st)]
            base = bd[(bd.k == k) & (bd.family == fam) & (bd.state == "none")]
            if r.empty or base.empty:
                continue
            r, total = r.iloc[0], float(base.iloc[0].ns_phase_sum)
            x = gi * (nbar + 1.2) + bi
            bottom = 0.0
            for col, _, color, hatch in PHASES:
                v = 100 * float(r[col]) / total
                ax_a.bar(x, v, bottom=bottom, width=0.8, color=color, hatch=hatch, edgecolor="black", linewidth=0.4)
                bottom += v
            pos.append(x)
            labels.append(lab)
    ax_a.set_xticks(pos, labels, fontsize=5.8, rotation=90)
    for gi, k in enumerate(ks):
        ax_a.text(gi * (nbar + 1.2) + (nbar - 1) / 2, 104, f"$k$ = {k}", ha="center", va="bottom", fontsize=7.2)
    ax_a.set_ylim(0, 116)
    ax_a.set_yticks([0, 25, 50, 75, 100])
    ax_a.set_ylabel("時間 [%]\n（標準版の合計 = 100）")
    ax_a.grid(axis="x", visible=False)
    ax_a.legend(handles=[Patch(facecolor=c, hatch=h, edgecolor="black", linewidth=0.4, label=l) for _, l, c, h in PHASES],
                ncol=3, loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=6.4, columnspacing=1.0, handlelength=1.4)
    panel_title(ax_a, "a", "段ごとの時間の内訳")

    # (b) パラメータ探索の時間（絶対値）
    w = 0.8 / nbar
    styles = [(OI["blue"], ""), (OI["blue"], "xxx"), (OI["orange"], ""), (OI["orange"], "xxx"), (OI["green"], ""),
              (OI["green"], "xxx")]
    for bi, ((fam, st, lab), (color, hatch)) in enumerate(zip(bars, styles)):
        vals = []
        for k in ks:
            r = bd[(bd.k == k) & (bd.family == fam) & (bd.state == st)]
            vals.append(float(r.iloc[0].ns_param_search) if not r.empty else np.nan)
        ax_b.bar(np.arange(len(ks)) + (bi - (nbar - 1) / 2) * w, vals, width=w, color=color, hatch=hatch, edgecolor="black",
                 linewidth=0.4, label=lab)
    ax_b.set_xticks(np.arange(len(ks)), [str(k) for k in ks])
    ax_b.set_xlabel("ビット長 $k$")
    ax_b.set_ylabel("パラメータ探索 [ns/素数]")
    ax_b.grid(axis="x", visible=False)
    ax_b.legend(fontsize=5.4 if has_orig else 6.2, ncol=2, loc="upper left", columnspacing=0.8, handlelength=1.5)
    ymax = np.nanmax(bd.ns_param_search.to_numpy(dtype=float))
    ax_b.set_ylim(0, ymax * (1.75 if has_orig else 1.55))  # 凡例が棒に重ならない余白
    panel_title(ax_b, "b", "パラメータ探索の時間")

    # (c) ヤコビ記号の呼び出しの削減率
    lines = [("ebpsw", "mod30", "EBPSW（法 30 の状態）", OI["blue"], "--", "o"),
             ("ebpsw", "mod210", "EBPSW（法 210 の状態）", OI["blue"], "-", "s"),
             ("khashin", "mod30", "Khashin（法 30 の状態）", OI["orange"], "--", "^"),
             ("khashin", "mod210", "Khashin（法 210 の状態）", OI["orange"], "-", "D")]
    if has_orig:  # 線が 6 本・基準線が 3 本になるので、凡例が線に重ならないよう名前を短くする
        lines = [("ebpsw", "mod30", "EBPSW 法 30", OI["blue"], "--", "o"),
                 ("ebpsw", "mod210", "EBPSW 法 210", OI["blue"], "-", "s"),
                 ("khashin", "mod30", "Khashin 2013 年版 法 30", OI["orange"], "--", "^"),
                 ("khashin", "mod210", "Khashin 2013 年版 法 210", OI["orange"], "-", "D"),
                 ("khashin_orig", "mod30", "Khashin 2018 年版 法 30", OI["green"], "--", "v"),
                 ("khashin_orig", "mod210", "Khashin 2018 年版 法 210", OI["green"], "-", "P")]
    for fam, st, lab, color, ls, mk in lines:
        d = bd[(bd.family == fam) & (bd.state == st)].sort_values("k")
        ax_c.plot(d.k, 100 * d.jacobi_reduction_rate, color=color, ls=ls, marker=mk, label=lab,
                  mfc="white" if ls == "--" else color)
    if has_orig:
        # 基準線は法 210 の状態での O(1) 即決率。色で判定法を示し、凡例が軸からはみ出さないよう名前を短くする
        ax_c.axhline(75.0, color=OI["blue"], lw=0.7, ls=":", label="即決率 75%")
        ax_c.axhline(87.5, color=OI["orange"], lw=0.7, ls=":", label="即決率 87.5%")
        ax_c.axhline(96.875, color=OI["green"], lw=0.7, ls=":", label="即決率 96.875%")
    else:
        ax_c.axhline(75.0, color=OI["blue"], lw=0.7, ls=":", label="O(1) 即決率 75%（EBPSW, 法 210）")
        ax_c.axhline(87.5, color=OI["orange"], lw=0.7, ls=":", label="O(1) 即決率 87.5%（Khashin, 法 210）")
    log2_k_axis(ax_c, ks)
    ax_c.set_ylim(0, 100)
    ax_c.set_xlabel("ビット長 $k$")
    ax_c.set_ylabel("ヤコビ呼出の削減率 [%]")
    ax_c.legend(fontsize=5.0 if has_orig else 5.6, loc="lower center", ncol=2, columnspacing=0.8, handlelength=1.6)
    panel_title(ax_c, "c", "ヤコビ記号の呼び出しの削減率（標準版比）")
    n = int(bd.primes.iloc[0])
    # 段ごとの時間は計測用のコード（CollectMetrics）を有効にした版で測る。題には平易な言葉で書く
    fig.suptitle(f"層間連携の段ごとの時間の内訳（各ビット長の素数 {n:,} 個，計測用のコードを有効にした版）", fontsize=9.5, y=1.0)
    savefig(fig, out, "fig5 cross-layer breakdown", prov)


# ===========================================================================
# 図 6：10 進文字列のスクリーニング
# ===========================================================================


def fig6(dec: pd.DataFrame, out: Path, prov: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(FULL_WIDTH, 4.7))
    (ax_a, ax_b), (ax_c, ax_d) = axes
    digits = sorted(int(d) for d in dec.digits.unique())

    def series(wl: str, method: str, col: str) -> tuple[np.ndarray, np.ndarray]:
        d = dec[(dec.workload == wl) & (dec.method == method)].sort_values("digits")
        return d.digits.to_numpy(dtype=float), d[col].to_numpy(dtype=float)

    spec_lines = [
        ("proposal_str_mod30_then_ebpsw", "法 30 → 変換 → EBPSW 層間", OI["orange"], "o"),
        ("proposal_str_mod210_then_ebpsw", "法 210 → 変換 → EBPSW 層間", OI["vermillion"], "s"),
        ("proposal_str_mod210_then_gmp", "法 210 → 変換 → GMP", OI["purple"], "^"),
    ]
    for ax, wl, label, ttl in ((ax_a, "random_list", "a", "一様な乱数列"), (ax_b, "digit_edit", "b", "1 桁書き換えの桁編集探索")):
        for m, lab, color, mk in spec_lines:
            x, y = series(wl, m, "speedup_vs_paired")
            ax.plot(x, y, color=color, marker=mk, ls="-", label=f"{lab}（全体）")
            x, y = series(wl, m, "frontend_speedup_vs_paired")
            if m != "proposal_str_mod210_then_gmp":
                ax.plot(x, y, color=color, marker=mk, ls="--", mfc="white", label=f"{lab}（前段のみ）")
        if wl == "digit_edit":
            x, y = series(wl, "baseline_incremental_bin_then_ebpsw", "frontend_speedup_vs_paired")
            ax.plot(x, y, color=OI["green"], marker="D", ls="--", mfc="white", label="2 進の増分更新（前段のみ）")
            x, y = series(wl, "baseline_incremental_bin_then_ebpsw", "speedup_vs_paired")
            ax.plot(x, y, color=OI["green"], marker="D", ls="-", label="2 進の増分更新（全体）")
        ax.axhline(1.0, color="black", lw=0.7)
        ax.set_xscale("log")
        ax.set_yscale("log", base=2)
        ax.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 4, 8, 16]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(0.7, 20)
        ax.xaxis.set_major_locator(FixedLocator(digits))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(round(v))}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("10 進の桁数 $d$")
        ax.set_ylabel("高速化倍率 [×]（対の基準比）")
        panel_title(ax, label, ttl)
    h_a, l_a = ax_a.get_legend_handles_labels()
    h_b, l_b = ax_b.get_legend_handles_labels()
    extra = [(h, l) for h, l in zip(h_b, l_b) if l not in l_a]
    fig.legend(h_a + [e[0] for e in extra], l_a + [e[1] for e in extra], ncol=3, loc="upper center",
               bbox_to_anchor=(0.5, 1.0), fontsize=6.4, columnspacing=1.0)

    # (c) 変換スキップ率
    for wl, mk_fill, ls in (("random_list", True, "-"), ("digit_edit", False, "--")):
        for m, lab, color, mk in (("proposal_str_mod30_then_ebpsw", "法 30", OI["orange"], "o"),
                                  ("proposal_str_mod210_then_ebpsw", "法 210", OI["vermillion"], "s")):
            x, y = series(wl, m, "parse_skipped_rate")
            _, t = series(wl, m, "parse_skipped_rate_theory")
            name = "乱数列" if wl == "random_list" else "桁編集"
            ax_c.plot(x, 100 * y, color=color, marker=mk, ls="none", mfc=color if mk_fill else "white",
                      label=f"{name} {lab}（実測）")
            ax_c.plot(x, 100 * t, color=color, ls=ls, lw=0.8, label=f"{name} {lab}（理論）")
    ax_c.set_xscale("log")
    ax_c.xaxis.set_major_locator(FixedLocator(digits))
    ax_c.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(round(v))}"))
    ax_c.xaxis.set_minor_locator(NullLocator())
    ax_c.set_ylim(0, 150)  # 上の余白に凡例を置き、点や線に重ねない
    ax_c.set_yticks([0, 20, 40, 60, 80])
    ax_c.set_xlabel("10 進の桁数 $d$")
    ax_c.set_ylabel("変換スキップ率 [%]")
    ax_c.legend(fontsize=5.6, ncol=2, loc="upper center", columnspacing=0.8)
    panel_title(ax_c, "c", "変換スキップ率")

    # (d) 1 件あたりの費用
    d0 = dec[(dec.workload == "random_list") & (dec.method == "proposal_str_mod210_then_ebpsw")].sort_values("digits")
    d1 = dec[(dec.workload == "random_list") & (dec.method == "proposal_str_mod30_then_ebpsw")].sort_values("digits")
    d2 = dec[(dec.workload == "digit_edit") & (dec.method == "proposal_incremental_mod210_then_ebpsw")].sort_values("digits")
    db = dec[(dec.workload == "random_list") & (dec.method == "baseline_parse_then_ebpsw")].sort_values("digits")
    ax_d.plot(db.digits, db.parse_ns_per_string, color=OI["black"], marker="o", ls="-", label="mpz_set_str（10→2 進変換）")
    ax_d.plot(d1.digits, d1.screen_ns_per_string, color=OI["orange"], marker="o", ls="--", mfc="white", label="文字列判定 法 30")
    ax_d.plot(d0.digits, d0.screen_ns_per_string, color=OI["vermillion"], marker="s", ls="--", mfc="white", label="文字列判定 法 210")
    ax_d.plot(d2.digits, d2.screen_ns_per_string, color=OI["green"], marker="D", ls=":", label="増分判定 O(1)（桁編集）")
    ax_d.plot(db.digits, db.us_per_string * 1e3, color=OI["blue"], marker="^", ls="-", label="全体（変換 → PP53 → EBPSW）")
    ax_d.set_xscale("log")
    ax_d.set_yscale("log")
    ax_d.xaxis.set_major_locator(FixedLocator(digits))
    ax_d.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(round(v))}"))
    ax_d.xaxis.set_minor_locator(NullLocator())
    ax_d.set_xlabel("10 進の桁数 $d$")
    ax_d.set_ylabel("1 件あたりの時間 [ns]")
    ax_d.legend(fontsize=5.8, loc="upper left")
    panel_title(ax_d, "d", "1 件あたりの費用（乱数列）")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    savefig(fig, out, "fig6 decimal screening speedup", prov)


# ===========================================================================
# 表
# ===========================================================================


def tab1(nib: pd.DataFrame, out: Path, prov: str) -> None:
    n_ent, cls, summ = nibble_entropy_frames(nib)
    n_ver, ver = verify_frame(nib)
    rows = []
    for scheme, name, period in (("mod30", r"法 30（Caraccioli 2026）", 3), ("mod210", r"法 210（分解型）", 21)):
        fp = ver.get((scheme, "FP"), np.nan)
        tn = ver.get((scheme, "TN"), np.nan)
        tp = ver.get((scheme, "TP"), np.nan)
        raw = summ.get((scheme, "theoretical_bits_raw"), 4.0)
        fixed = summ.get((scheme, "theoretical_bits_fixed"), np.nan)
        h = summ.get((scheme, "entropy_weighted_mean"), np.nan)
        prec = tp / (tp + fp)
        fp_red = tn / (fp + tn)  # 生ニブル（下 1 桁 1,3,7,9 の全合成数が偽陽性）に対する削減
        rows.append((name, period, raw, fixed, h, fp, prec, fp_red, ver.get((scheme, "speedup_word_u64"), np.nan)))
    body = []
    for name, period, raw, fixed, h, fp, prec, fp_red, sp in rows:
        body.append(f"{name} & {period} & {tnum(raw, dec=1)} & {tnum(fixed, dec=3)} & {tnum(h, dec=4)} & "
                    f"{tpct(1 - h / raw)} & {tint(fp)} & {tpct(prec)} & {tpct(fp_red)} & {tnum(sp)} \\\\")
    fp30, fp210 = rows[0][5], rows[1][5]
    header = [
        r" & & \multicolumn{4}{c}{符号長} & \multicolumn{4}{c}{篩との照合（$N = " + tint(n_ver) + r"$）} \\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
        r"方式 & 周期 & 生ニブル & 固定長 & 実測 $H$ & 圧縮 & 偽陽性 & 適合率 & 偽陽性 & 並列照合 \\",
        r" & [類] & [bit] & [bit] & [bit] & [\%] & [件] & [\%] & 削減 [\%] & [$\times$] \\",
    ]
    notes = [
        f"符号長は 1 decade（10 個の整数）あたり。実測 $H$ は $N = {tint(n_ent)}$ での類ごとのシャノンエントロピーの重み付き平均，"
        r"圧縮は生ニブル 4 bit に対する $1 - H/4$。",
        r"偽陽性削減は下 1 桁が 1, 3, 7, 9 の合成数（生ニブルの偽陽性）のうち除けた割合。"
        f"法 210 の偽陽性は法 30 より {tpct(1 - fp210 / fp30)}\\% 少ない。偽陰性は両方式とも 0。",
        r"並列照合は 16 decade を 64 bit 語 1 つで照合したときの，\texttt{std::vector<bool>} を 1 整数ずつ引く方法に対する高速化（中央値）。",
    ]
    write_table(out, r"ニブル符号化の法 30 と法 210 の比較", "tab:nibble_entropy", "lrrrrrrrrr", header, body, notes, prov,
                colsep="4pt")


def tab2(u64: pd.DataFrame, out: Path, prov: str, wl: str | None = None) -> None:
    # wl を省くと 2^64 直下（B）、なければ連続走査（A）。wl = "D" で 2^32 直下の表（tab2b）を作る
    if wl is None:
        wl = "B" if "B" in set(u64.workload) else "A"
    d = u64[u64.workload == wl]
    backends = [("mr_det7", "MR（決定的 7 底）"), ("ebpsw_std", "EBPSW 標準"), ("ebpsw_cross", "EBPSW 層間連携"),
                ("khashin_std", "Khashin 2013 年版 標準"), ("khashin_cross", "Khashin 2013 年版 層間連携"),
                ("khashin_orig_std", "Khashin 2018 年版 標準"), ("khashin_orig_cross", "Khashin 2018 年版 層間連携"),
                ("qft_1round", "QFT 1 回")]
    prefs = [("odd_only", 2, "奇数のみ"), ("trial_div_210", 7, r"試し割り（$\le 7$）"), ("nibble_mod30", 5, "ニブル 法 30"),
             ("nibble_mod210", 7, "ニブル 法 210")]
    body = []
    for bi, (be, bname) in enumerate(backends):
        first = True
        for pf, B, pname in prefs:
            r = d[(d.backend == be) & (d.prefilter == pf) & (d.B == B)]
            if r.empty:
                continue
            r = r.iloc[0]
            primes = float(r.total_primes)
            jc = float(r.jacobi_calls)
            skip = float(r.jacobi_skip_rate) if pd.notna(r.jacobi_skip_rate) else float("nan")
            jac = "--" if be in ("mr_det7", "qft_1round") else tnum(jc / primes, dec=2)
            jsk = "--" if be in ("mr_det7", "qft_1round") or not math.isfinite(skip) else tpct(skip)
            body.append(f"{bname if first else ''} & {pname} & {tnum(r.ns_per_int)} & {tnum(r.ns_per_prime)} & "
                        f"{jac} & {jsk} \\\\")
            first = False
        if bi < len(backends) - 1:
            body.append(r"\addlinespace[2pt]")
    r0 = d.iloc[0]
    if wl in ("B", "D"):
        top = "64" if wl == "B" else "32"
        rng = r"$[2^{" + top + r"} - " + tint(int(r0.hi) - int(r0.lo) + 1) + r",\ 2^{" + top + r"} - 1]$"
        caption = r"64 bit 域（$2^{" + top + r"}$ 近傍）での前段 $\times$ 後段の比較"
    else:
        rng = r"$[11,\ " + tint(r0.hi) + r"]$"
        caption = r"64 bit 域での前段 $\times$ 後段の比較（$2^{64}$ 近傍のデータがないため連続走査 A）"
    header = [r"後段 & 前段 & 時間 & 時間 & ヤコビ呼出 & ヤコビ \\",
              r" & & [ns/整数] & [ns/素数] & [回/素数] & 省略率 [\%] \\"]
    notes = [
        f"範囲 {rng} の全整数を走査（{tint(r0.integers)} 個，素数 {tint(r0.total_primes)} 個），{int(r0.trials)} 試行の中央値。",
        r"ヤコビ呼出は，後段に来たすべての数（合成数を含む）での呼び出しの合計を見つかった素数の個数で割った値"
        r"（\cref{sec:exp-crosslayer} の多倍長の値は素数だけを入力にしたもの）。",
        r"層間連携版は前段のニブル状態（CrossLayerState）を使うため，法 30 / 法 210 の前段とだけ組み合わせる。",
        r"ヤコビ省略率は，パラメータ探索で必要なヤコビ記号のうち状態から $O(1)$ で決めて計算を省いた割合。",
        r"Khashin の 2013 年版は $c$ を奇素数に限り $z = 1 + \sqrt{c}$，2018 年版は $c = -1, 2, 3, 5, \dots$ で"
        r" $c = -1, 2$ のとき $z = 2 + \sqrt{c}$（Khashin 2018/2020，Def.~2.1）。",
    ]
    label = "tab:u64_summary" if wl != "D" else "tab:u64_summary_2_32"
    write_table(out, caption, label, "llrrrr", header, body, notes, prov)


def tab3(npd: pd.DataFrame, cut: pd.DataFrame, out: Path, prov: str) -> None:
    ks = sorted(int(k) for k in cut.k.unique() if k in set(npd.k))
    fits, _ = cutoff_fits(cut)
    # ハイブリッドの上界が補正版 B*_corr の 3-A（B_star_corr の列あり）なら、上界の列も B*_corr を出す
    corr = "B_star_corr" in npd.columns and "B_star_corr" in cut.columns and cut.B_star_corr.notna().all()
    bcol = "B_star_corr" if corr else "B_star_theory"
    bhead = r"$B^{*}_{\mathrm{corr}}$" if corr else r"$B^{*} = E/D$"
    cols = [("gmp_nextprime_ref", None), ("openssl_sieve_adaptive+ebpsw", "o"), ("proposal_mod210_only+ebpsw", "p"),
            ("hybrid_L0_mod210_L1_adaptive+ebpsw_crosslayer", "h")]
    body = []
    for k in ks:
        cells = [str(k)]
        for m, _ in cols:
            r = npd[(npd.k == k) & (npd.method == m)]
            cells.append(tnum(float(r.iloc[0].mean_us_per_search) / 1e3) if not r.empty else "--")
        for m, _ in cols[1:]:
            r = npd[(npd.k == k) & (npd.method == m)]
            cells.append(tnum(float(r.iloc[0].l2_calls_per_search), dec=1) if not r.empty else "--")
        c = cut[cut.k == k]
        bopt = c[c.is_opt == 1].B
        cells.append(tint(bopt.iloc[0]) if not bopt.empty else "--")
        cells.append(tint(c[bcol].iloc[0]))
        f = fits[fits.k == k]
        cells.append(tint(f.B_fit.iloc[0]) if not f.empty and bool(f.fit_ok.iloc[0]) else "--")
        body.append(" & ".join(cells) + r" \\")
    header = [
        r" & \multicolumn{4}{c}{探索時間 [ms/探索]} & \multicolumn{3}{c}{後段の呼出 [回/探索]} & \multicolumn{3}{c}{篩の上界 $B$} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
        # 長い見出しは 2 行に分けて列幅を抑える（11 列を本文幅に収めるため）
        r"$k$ & GMP & OpenSSL & 単純 & ハイブリッド & OpenSSL & 単純 & ハイブリッド & "
        r"$B_{\mathrm{opt}}$ & " + bhead + r" & $B^{*}_{\mathrm{fit}}$ \\",
        r"{[bit]} & & 型 & 置換 & & 型 & 置換 & & & & \\",  # 行頭の [ は直前の \\ の省略可能引数と解釈されるので {} で囲む
    ]
    starts = npd[npd.k.isin(ks)].groupby("k").starts.first()
    notes = [
        r"探索時間は固定シードの開始点（" + ", ".join(f"{k} bit: {tint(starts[k])} 点" for k in ks) +
        r"）から次の素数を見つけるまでの平均。GMP は mpz\_nextprime，OpenSSL 型はビット長の表の上界の増分篩 + EBPSW，"
        r"単純置換は法 210 のニブル走査のみ + EBPSW，ハイブリッドは L0（法 210）+ L1（$B = " +
        (r"B^{*}_{\mathrm{corr}}" if corr else r"B^*") + r"$）+ EBPSW 層間連携。",
        r"$B_{\mathrm{opt}}$ は上界の掃引（\cref{sec:exp-cutoff}）で探索時間が最小の格子点，" +
        (r"$B^{*}_{\mathrm{corr}} = E/(D + I/S)$ は底 2 の MR 1 回の時間 $E$，単精度の剰余チェック 1 回の時間 $D$，"
         r"L1 の素数 1 個あたりの初期剰余の計算時間 $I$，探索 1 回あたりに L1 を通り抜ける候補の数 $S$ から求めた補正版の理論値"
         r"（補正前の $E/D$ は表 \ref{tab:cutoff_model}）"
         if corr else
         r"$B^{*} = E/D$ は底 2 の MR 1 回の時間 $E$ と単精度の剰余チェック 1 回の時間 $D$ の比") +
        r"，$B^{*}_{\mathrm{fit}}$ は掃引の時間を $c_{0} + E\cdot(\text{後段呼出}) + D\cdot(\text{チェック数})$ に"
        r"相対誤差の重み付き最小二乗で当てはめた値（標準誤差が 25\% を超えるか当てはめが成り立たない場合は --。表 \ref{tab:cutoff_model} も参照）。",
    ]
    write_table(out, r"多倍長（64 bit 超）での次の素数の探索と最適な篩の上界", "tab:bigint_comparison", "rrrrrrrrrrr", header, body,
                notes, prov, size=r"\footnotesize", colsep="4pt")


def tab4(dec: pd.DataFrame, out: Path, prov: str) -> None:
    body = []
    for wi, (wl, wname) in enumerate((("random_list", "一様な乱数列"), ("digit_edit", "1 桁書き換えの桁編集探索"))):
        d = dec[dec.workload == wl]
        if d.empty:
            continue
        n = int(d.strings.iloc[0])
        if wi > 0:
            body.append(r"\midrule")
        body.append(r"\multicolumn{10}{l}{\textit{" + wname + f"（{tint(n)} 件）" + r"}} \\")
        for dg in sorted(int(x) for x in d.digits.unique()):
            g = d[d.digits == dg]

            def get(method: str, col: str) -> float:
                r = g[g.method == method]
                return float(r.iloc[0][col]) if not r.empty else float("nan")

            m30, m210 = "proposal_str_mod30_then_ebpsw", "proposal_str_mod210_then_ebpsw"
            body.append(" & ".join([
                tint(dg), tint(get(m210, "approx_bits")),
                tpct(get(m30, "parse_skipped_rate")), tpct(get(m210, "parse_skipped_rate")),
                tpct(get(m210, "parse_skipped_rate_theory")),
                tnum(get("baseline_parse_then_ebpsw", "total_ms")), tnum(get(m210, "total_ms")),
                tnum(get(m210, "speedup_vs_paired"), dec=3), tnum(get(m210, "frontend_speedup_vs_paired"), dec=2),
                tpct(get("baseline_parse_then_ebpsw", "frontend_share_of_total"), dec=2),
            ]) + r" \\")
    header = [
        r" & & \multicolumn{3}{c}{変換スキップ率 [\%]} & \multicolumn{2}{c}{実行時間 [ms]} & \multicolumn{2}{c}{高速化 [$\times$]} & 前段の \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r"桁数 & $\approx$bit & 法 30 & 法 210 & 理論 & 基準 & 法 210 & 全体 & 前段 & 割合 [\%] \\",
    ]
    notes = [
        r"基準は全文字列を mpz\_set\_str で変換 $\to$ PP53 $\to$ EBPSW，法 210 は screen\_decimal\_mod210 を通った文字列だけを変換 "
        r"$\to$ PP53 $\to$ EBPSW 層間連携（全体の高速化は基準との時間比）。",
        r"前段は判定法（EBPSW）の手前まで（スクリーニング・変換・PP53）の時間比，前段の割合は基準の全体時間に占める前段の割合。",
        r"理論のスキップ率は乱数列で $1 - 48/210$，桁編集では末尾が 1, 3, 7, 9 の数を書き換えるため "
        r"$(1-f)\cdot 3/7 + f\cdot(6/9 + 3/9\cdot 3/7)$（$f$ は末尾の桁を書き換える候補の割合）。",
    ]
    write_table(out, r"10 進文字列の基数変換前スクリーニング", "tab:decimal_screening", "rrrrrrrrrr", header, body, notes,
                prov, size=r"\footnotesize")


def tab5(cut: pd.DataFrame, out: Path, prov: str) -> None:
    fits, pooled = cutoff_fits(cut)

    def pm(v: float, se: float) -> str:
        if not (math.isfinite(v) and math.isfinite(se)):
            return "--"
        return tint(v) + r" {\scriptsize($\pm$" + tint(se) + ")}"

    has_pool = bool(pooled)
    has_corr = bool(np.isfinite(fits.B_corr.to_numpy(dtype=float)).any())
    body = []
    for _, f in fits.iterrows():
        corr = [tint(f.B_corr) if math.isfinite(f.B_corr) else "--"] if has_corr else []
        cells = [tint(f.k), tint(f.E_D)] + corr + [tint(f.B_opt),
                 pm(f.B_fit, f.B_fit_se) if f.fit_ok else (r"--" if not math.isfinite(f.B_fit)
                                                           else r"\textit{" + pm(f.B_fit, f.B_fit_se) + "}"),
                 tnum(f.D_fit, dec=2) if math.isfinite(f.D_fit) else "--"]
        if has_pool:
            cells += [pm(f.B_pool, f.B_pool_se), tnum(f.E_D / f.B_pool, dec=2), tpct(f.rel_sd)]
        body.append(" & ".join(cells) + r" \\")
    # 見出しと単位を 2 行に分けて列幅を抑える（表 1・2 と同じ形）
    heads = ([(r"$k$", "{[bit]}"), (r"$B^{*} = E/D$", "")]  # 行頭の [ は \\[..] と解釈されるので {} で囲む
             + ([(r"$\dfrac{E}{D + I/S}$", "")] if has_corr else [])
             + [(r"$B_{\mathrm{opt}}$", ""), (r"$B^{*}_{\mathrm{fit}}$", ""), (r"$D_{\mathrm{fit}}$", "[ns]")]
             + ([(r"$B^{*}$（共通 $D$）", ""), (r"$\dfrac{E/D}{B^{*}(\text{共通 }D)}$", ""), ("揺らぎ", r"[\%]")]
                if has_pool else []))
    header = [" & ".join(h for h, _ in heads) + r" \\", " & ".join(u for _, u in heads) + r" \\"]
    D_cal = fits.D_cal.to_numpy(dtype=float)
    notes = ([r"$E/(D + I/S)$ は初期剰余の費用を入れた補正版の理論値。$I$ は探索 1 回の初めに L1 の素数 1 個の初期剰余を求める時間"
              r"（較正で測る），$S(B) = k \ln 2 \prod_{p \le B}(1 - 1/p)$ は探索 1 回あたりに L1 を通り抜ける候補の数の期待値で，"
              r"$B = E/(D + I/S(B))$ の解（\cref{def:bcorr}）を反復で求める。"] if has_corr else []) + [
        r"$B^{*}_{\mathrm{fit}}$ と $D_{\mathrm{fit}}$ はビット長ごとに掃引の時間を $c_{0} + E\cdot(\text{後段呼出}) + D\cdot(\text{チェック数})$ に"
        r"相対誤差の重み付き最小二乗で当てはめた値。括弧内は標準誤差（$B^{*}$ はデルタ法）。標準誤差が 25\% を超えるもの（決まらない）は斜体，"
        r"$D_{\mathrm{fit}} \le 0$ なら --。",
    ]
    if has_pool:
        notes.append(
            r"共通 $D$ は全ビット長の行を $c_{0,k} + E_k\cdot(\text{後段呼出}) + D\cdot(\text{チェック数})$ で同時に当てはめた値で，"
            f"$D$ = {pooled['D']:.3f} $\\pm$ {pooled['D_se']:.3f} ns（較正の $D$ は {D_cal.min():.3f}〜{D_cal.max():.3f} ns）。"
            r"$B^{*}$（共通 $D$）$= E_k / D$。揺らぎは 1 段目の当てはめの相対残差の標準偏差で，2 段目の重み $1/(\sigma_k T)^2$ に使う。")
    write_table(out, r"最適な篩の上界のモデルと当てはめ", "tab:cutoff_model", "r" * ((8 if has_pool else 5) + (1 if has_corr else 0)),
                header, body, notes,
                prov, size=r"\footnotesize", colsep="4pt")


# ===========================================================================
# main
# ===========================================================================


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default="auto", help="CSV のあるディレクトリ（既定 auto：最新の実行）")
    ap.add_argument("--fig-dir", type=Path, default=None, help="図の出力先（既定 <results-dir>/figures）")
    ap.add_argument("--tab-dir", type=Path, default=None, help="表の出力先（既定 <results-dir>/tables）")
    ap.add_argument("--font", default=None, help="日本語フォント名（既定は OS に応じて自動選択）")
    args = ap.parse_args()

    rdir = choose_results_dir(args.results_dir)
    data, meta = load_data(rdir)
    fig_dir = (args.fig_dir or rdir / "figures").resolve()
    tab_dir = (args.tab_dir or rdir / "tables").resolve()
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    font = choose_font(args.font)
    setup_style(font)
    prov = provenance_text(rdir, meta)
    print(f"analyze_and_plot: results={rdir}")
    print(f"  {prov}")
    print(f"  font: {font or 'DejaVu Sans (no Japanese font found; Japanese text will not render)'}")
    if meta and meta.get("status") not in ("completed", None):
        print(f"  warning: the benchmark run status is '{meta.get('status')}'")
    missing = [f for k, f in CSV_FILES.items() if data[k] is None]
    if missing:
        print(f"  warning: missing CSV files: {', '.join(missing)}")

    jobs: list[tuple[str, Path, list[str], Callable[[], None]]] = [
        ("fig1", fig_dir / "fig1_nibble_compression.pdf", ["nibble"],
         lambda: fig1(data["nibble"], fig_dir / "fig1_nibble_compression.pdf", prov)),
        ("fig2", fig_dir / "fig2_u64_pipeline_comparison.pdf", ["u64"],
         lambda: fig2(data["u64"], fig_dir / "fig2_u64_pipeline_comparison.pdf", prov)),
        ("fig3", fig_dir / "fig3_bigint_nextprime_scaling.pdf", ["nextprime"],
         lambda: fig3(data["nextprime"], fig_dir / "fig3_bigint_nextprime_scaling.pdf", prov)),
        ("fig4", fig_dir / "fig4_optimal_cutoff_fit.pdf", ["cutoff"],
         lambda: fig4(data["cutoff"], data["nextprime"], fig_dir / "fig4_optimal_cutoff_fit.pdf", prov)),
        ("fig5", fig_dir / "fig5_crosslayer_breakdown.pdf", ["breakdown"],
         lambda: fig5(data["breakdown"], fig_dir / "fig5_crosslayer_breakdown.pdf", prov)),
        ("fig6", fig_dir / "fig6_decimal_screening_speedup.pdf", ["decimal"],
         lambda: fig6(data["decimal"], fig_dir / "fig6_decimal_screening_speedup.pdf", prov)),
        ("tab1", tab_dir / "tab1_nibble_entropy.tex", ["nibble"],
         lambda: tab1(data["nibble"], tab_dir / "tab1_nibble_entropy.tex", prov)),
        ("tab2", tab_dir / "tab2_u64_summary.tex", ["u64"],
         lambda: tab2(data["u64"], tab_dir / "tab2_u64_summary.tex", prov)),
        ("tab3", tab_dir / "tab3_bigint_comparison.tex", ["nextprime", "cutoff"],
         lambda: tab3(data["nextprime"], data["cutoff"], tab_dir / "tab3_bigint_comparison.tex", prov)),
        ("tab4", tab_dir / "tab4_decimal_screening.tex", ["decimal"],
         lambda: tab4(data["decimal"], tab_dir / "tab4_decimal_screening.tex", prov)),
        ("tab5", tab_dir / "tab5_cutoff_model.tex", ["cutoff"],
         lambda: tab5(data["cutoff"], tab_dir / "tab5_cutoff_model.tex", prov)),
    ]
    failed = []
    if data["u64"] is not None and "D" in set(data["u64"].workload):  # 2^32 直下（D）は計測したときだけ
        jobs.append(("tab2b", tab_dir / "tab2b_u64_summary_2_32.tex", ["u64"],
                     lambda: tab2(data["u64"], tab_dir / "tab2b_u64_summary_2_32.tex", prov, wl="D")))
    for name, path, needs, fn in jobs:
        if any(data[n] is None for n in needs):
            print(f"  [skip] {name}: missing {', '.join(CSV_FILES[n] for n in needs if data[n] is None)}")
            failed.append(name)
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)  # tight_layout などの体裁の警告
                fn()
        except Exception as e:  # 1 つの失敗で他の図表を止めない
            print(f"  [FAIL] {name}: {type(e).__name__}: {e}")
            failed.append(name)
            continue
        print(f"  [ok]   {path}")

    # 主要な数値の要約
    if data["cutoff"] is not None:
        c = data["cutoff"].groupby("k").first()
        a, _, r2 = power_fit(c.index.to_numpy(dtype=float), c.B_star_theory.to_numpy(dtype=float))
        print(f"  B* = E/D grows as k^{a:.2f} (R^2 = {r2:.3f})")
        fits, pooled = cutoff_fits(data["cutoff"])
        for _, f in fits.iterrows():
            line = f"  k={int(f.k):5d}  E/D={f.E_D:11,.0f}"
            if math.isfinite(f.B_corr):
                line += f"  E/(D+I/S)={f.B_corr:11,.0f}"
            line += f"  B_opt={f.B_opt:9,.0f}  B*_fit="
            line += f"{f.B_fit:11,.0f}±{f.B_fit_se:<9,.0f}{'' if f.fit_ok else ' (not determined)'}" if math.isfinite(f.B_fit) \
                else "        n/a (D_fit <= 0)"
            if pooled:
                line += f"  B*(shared D)={f.B_pool:11,.0f}±{f.B_pool_se:,.0f}"
            print(line)
        if pooled:
            print(f"  shared D = {pooled['D']:.3f} ± {pooled['D_se']:.3f} ns")
    print(f"\n{'done' if not failed else 'FAILED: ' + ', '.join(failed)}: figures in {fig_dir}, tables in {tab_dir}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
