#!/usr/bin/env python3
"""Phase 1〜5 の全ベンチマークを再現性高く自動実行する。

手順
  1. 事前条件：build/ にテスト 4 本とベンチマーク 4 本の実行ファイルがあり、Release ビルドであることを確かめる
     （--build を付けると先に CMake で構成・ビルドする）
  2. 正しさのテスト test_u64_correctness・test_bigint_correctness・test_audit_regression（Phase 7 の監査の回帰）・
     test_nibble_generalization（分解型マスクの一般化。法 2310・30030 の全数照合）を実行し、
     1 つでも失敗したらベンチマークを始めずに終了コード 1 で中断する
  3. ベンチマーク 4 本を順に実行し、間に --cooldown 秒（既定 5 秒）待つ（サーマルスロットリングの軽減）
  4. 実行環境と各段の記録を <出力先>/env_metadata.json に書く（実行日時・CPU・OS・コンパイラ・
     GMP・git commit hash・各段のコマンド・所要時間・終了コード・ログの場所）。段ごとに上書き保存するので、
     途中で止まってもそこまでの記録が残る

モード
  --mode full  : 論文掲載用の本番計測。出力先は results/（env_metadata.json は results/env_metadata.json）
  --mode quick : 開発確認用の軽量実行。出力先は results/quick/（本番の CSV を上書きしない）
  出力先は --outdir で変えられる。各段の標準出力・標準エラーは <出力先>/logs/<段>.log に保存する。

  python3 scripts/run_all_benchmarks.py --mode quick
  python3 scripts/run_all_benchmarks.py --mode full --cooldown 10
  python3 scripts/run_all_benchmarks.py --mode full --only bigint,decimal   # 一部だけ再計測（テストは常に実行）
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

TESTS = ["test_u64_correctness", "test_bigint_correctness", "test_audit_regression", "test_nibble_generalization"]
BUILD_LINE = re.compile(r"^build: (\S+) \[(.*)\] (.+)$")  # 各ベンチマークが最初に出力する行
BENCHES = ["bench_nibble_entropy", "bench_u64", "bench_bigint", "bench_decimal_str"]
STEP_NAMES = {"bench_nibble_entropy": "nibble", "bench_u64": "u64", "bench_bigint": "bigint", "bench_decimal_str": "decimal"}

# u64（Phase 3）の規模。full は論文用（A：[11, 10^8]、B：2^64 直下 10^7 個、C：2^64 直下の素数 10^5 個、
# D：2^32 直下 10^7 個）
U64_PARAMS = {
    "quick": {"trials": 1, "nmax": "1e6", "bspan": "2e5", "cprimes": "5000", "dspan": "2e5"},
    "full": {"trials": 3, "nmax": "1e8", "bspan": "1e7", "cprimes": "100000", "dspan": "1e7"},
}


def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def run_capture(cmd: list[str], cwd: Path | None = None, timeout: float = 30) -> str | None:
    """短いコマンドの標準出力（失敗したら None）"""
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip()


# ---------------------------------------------------------------------------
# 実行環境
# ---------------------------------------------------------------------------


def cpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {"logical_cores": os.cpu_count(), "machine": platform.machine()}
    model = None
    if sys.platform == "darwin":
        model = run_capture(["sysctl", "-n", "machdep.cpu.brand_string"])
        phys = run_capture(["sysctl", "-n", "hw.physicalcpu"])
        if phys and phys.isdigit():
            info["physical_cores"] = int(phys)
    else:
        try:
            text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
            m = re.search(r"^model name\s*:\s*(.+)$", text, re.M) or re.search(r"^Hardware\s*:\s*(.+)$", text, re.M)
            if m:
                model = m.group(1).strip()
            ids = set(re.findall(r"^physical id\s*:\s*(\d+)$", text, re.M))
            cores = re.search(r"^cpu cores\s*:\s*(\d+)$", text, re.M)
            if cores:
                info["physical_cores"] = int(cores.group(1)) * max(1, len(ids))
        except OSError:
            pass
        gov = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
        if gov.exists():
            info["scaling_governor"] = gov.read_text().strip()
    info["model"] = model or platform.processor() or "unknown"
    return info


def os_info() -> dict[str, Any]:
    d: dict[str, Any] = {
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "platform": platform.platform(),
    }
    if sys.platform == "darwin":
        d["macos_version"] = platform.mac_ver()[0]
    else:
        try:
            text = Path("/etc/os-release").read_text(encoding="utf-8")
            m = re.search(r'^PRETTY_NAME="?(.*?)"?$', text, re.M)
            if m:
                d["distribution"] = m.group(1)
        except OSError:
            pass
    return d


def cmake_cache(build_dir: Path) -> dict[str, str]:
    cache = build_dir / "CMakeCache.txt"
    out: dict[str, str] = {}
    if not cache.exists():
        return out
    for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"^([A-Za-z0-9_]+):[A-Z]+=(.*)$", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def compiler_info(cache: dict[str, str]) -> dict[str, Any]:
    cxx = cache.get("CMAKE_CXX_COMPILER", "")
    d: dict[str, Any] = {"path": cxx or None}
    if cxx:
        ver = run_capture([cxx, "--version"])
        d["version"] = ver.splitlines()[0] if ver else None
    d["build_type"] = cache.get("CMAKE_BUILD_TYPE") or None
    # CMakeLists.txt はキャッシュの外で CMAKE_CXX_FLAGS_RELEASE を設定するので、実際のフラグは
    # 各ベンチマークが出力する "build: <type> [<flags>] <compiler>" の行から取る（reported_by_benchmarks）
    d["cmake_cache_cxx_flags_release"] = cache.get("CMAKE_CXX_FLAGS_RELEASE") or None
    d["generator"] = cache.get("CMAKE_GENERATOR") or None
    return d


def gmp_version() -> str | None:
    v = run_capture(["pkg-config", "--modversion", "gmp"])
    return v or None


def git_info() -> dict[str, Any]:
    commit = run_capture(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
    if commit is None:
        return {"commit": None, "dirty": None, "note": "not a git repository (or git is unavailable)"}
    status = run_capture(["git", "-C", str(ROOT), "status", "--porcelain"])
    branch = run_capture(["git", "-C", str(ROOT), "rev-parse", "--abbrev-ref", "HEAD"])
    return {"commit": commit, "branch": branch, "dirty": bool(status)}


# ---------------------------------------------------------------------------
# 実行
# ---------------------------------------------------------------------------


class Runner:
    def __init__(self, args: argparse.Namespace, outdir: Path, build_dir: Path) -> None:
        self.args = args
        self.outdir = outdir
        self.build_dir = build_dir
        self.logdir = outdir / "logs"
        self.meta_path = outdir / "env_metadata.json"
        cache = cmake_cache(build_dir)
        self.meta: dict[str, Any] = {
            "schema": 1,
            "mode": args.mode,
            "status": "running",
            "started_at": now_iso(),
            "finished_at": None,
            "duration_s": None,
            "command": [sys.executable, *sys.argv],
            "project_root": str(ROOT),
            "results_dir": str(outdir),
            "build_dir": str(build_dir),
            "cooldown_s": args.cooldown,
            "u64_params": U64_PARAMS[args.mode] | ({"trials": args.u64_trials} if args.u64_trials else {}),
            "cpu": cpu_info(),
            "os": os_info(),
            "compiler": compiler_info(cache),
            "gmp_version": gmp_version(),
            "python": platform.python_version(),
            "git": git_info(),
            "steps": [],
        }
        self.t0 = time.monotonic()

    def save(self) -> None:
        self.outdir.mkdir(parents=True, exist_ok=True)
        tmp = self.meta_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.meta_path)

    def finish(self, status: str) -> None:
        self.meta["status"] = status
        self.meta["finished_at"] = now_iso()
        self.meta["duration_s"] = round(time.monotonic() - self.t0, 1)
        self.save()

    def run_step(self, kind: str, name: str, cmd: list[str], outputs: list[Path]) -> int:
        self.logdir.mkdir(parents=True, exist_ok=True)
        log_path = self.logdir / f"{name}.log"
        step: dict[str, Any] = {
            "kind": kind,
            "name": name,
            "command": cmd,
            "started_at": now_iso(),
            "loadavg_at_start": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
            "log": str(log_path.relative_to(self.outdir)),
            "outputs": [str(p.relative_to(self.outdir)) if p.is_relative_to(self.outdir) else str(p) for p in outputs],
        }
        self.meta["steps"].append(step)
        self.save()
        print(f"\n=== [{kind}] {name}: {' '.join(cmd)}", flush=True)
        t = time.monotonic()
        with log_path.open("w", encoding="utf-8") as log:
            log.write(f"# {' '.join(cmd)}\n# started {step['started_at']}\n")
            log.flush()
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            assert proc.stdout is not None
            for line in proc.stdout:
                log.write(line)
                m = BUILD_LINE.match(line.strip())
                if m and "reported_by_benchmarks" not in self.meta["compiler"]:
                    self.meta["compiler"]["reported_by_benchmarks"] = {
                        "build_type": m.group(1), "flags": m.group(2), "compiler": m.group(3)}
                if not self.args.quiet:
                    sys.stdout.write("    " + line)
                    sys.stdout.flush()
            rc = proc.wait()
        step["finished_at"] = now_iso()
        step["duration_s"] = round(time.monotonic() - t, 1)
        step["returncode"] = rc
        missing = [str(p) for p in outputs if not p.exists()]
        if missing:
            step["missing_outputs"] = missing
        self.save()
        status = "ok" if rc == 0 and not missing else "FAILED"
        print(f"=== [{kind}] {name}: {status} (exit {rc}, {step['duration_s']} s, log {log_path})", flush=True)
        if rc != 0 and self.args.quiet:
            tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
            print("\n".join("    " + s for s in tail))
        return rc if rc != 0 else (1 if missing else 0)


def bench_command(exe: Path, mode: str, outdir: Path, u64_trials: int | None) -> tuple[list[str], list[Path]]:
    quick = mode == "quick"
    name = exe.name
    if name == "bench_nibble_entropy":
        out = outdir / "nibble_entropy.csv"
        return [str(exe), *(["--quick"] if quick else []), f"--csv={out}"], [out]
    if name == "bench_u64":
        p = U64_PARAMS[mode]
        out = outdir / "bench_u64.csv"
        trials = u64_trials or p["trials"]
        return [str(exe), "--workload", "all", "--trials", str(trials), "--nmax", p["nmax"], "--bspan", p["bspan"],
                "--cprimes", p["cprimes"], "--dspan", p["dspan"], "--out", str(out)], [out]
    if name == "bench_bigint":
        outs = [outdir / f for f in ("bigint_nextprime_comparison.csv", "bigint_cutoff_sweep.csv",
                                     "bigint_crosslayer_breakdown.csv")]
        return [str(exe), *(["--quick"] if quick else []), "--outdir", str(outdir)], outs
    if name == "bench_decimal_str":
        out = outdir / "decimal_screening.csv"
        return [str(exe), *(["--quick"] if quick else []), "--out", str(out)], [out]
    raise ValueError(name)


def build(build_dir: Path) -> None:
    print(f"=== build: configuring and building {build_dir} (Release)", flush=True)
    gen = ["-G", "Ninja"] if shutil.which("ninja") else []
    subprocess.run(["cmake", "-S", str(ROOT), "-B", str(build_dir), *gen, "-DCMAKE_BUILD_TYPE=Release"], check=True)
    subprocess.run(["cmake", "--build", str(build_dir), "-j"], check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["quick", "full"], default="quick", help="quick: 開発確認用 / full: 論文用（既定 quick）")
    ap.add_argument("--cooldown", type=float, default=5.0, help="ベンチマーク間の待ち時間 [s]（既定 5）")
    ap.add_argument("--outdir", type=Path, default=None, help="出力先（既定 full: results/、quick: results/quick/）")
    ap.add_argument("--build-dir", type=Path, default=ROOT / "build", help="実行ファイルのあるビルドディレクトリ")
    ap.add_argument("--build", action="store_true", help="先に CMake で Release ビルドする")
    ap.add_argument("--only", default="", help="実行するベンチマーク（nibble,u64,bigint,decimal のカンマ区切り）。テストは常に実行")
    ap.add_argument("--u64-trials", type=int, default=None, help="bench_u64 の試行回数を上書きする")
    ap.add_argument("--quiet", action="store_true", help="各段の出力を表示しない（ログには保存する）")
    args = ap.parse_args()
    if args.cooldown < 0:
        ap.error("--cooldown must be >= 0")

    build_dir = args.build_dir.resolve()
    outdir = (args.outdir or (ROOT / "results" if args.mode == "full" else ROOT / "results" / "quick")).resolve()
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    unknown = only - set(STEP_NAMES.values())
    if unknown:
        ap.error(f"--only: unknown benchmark(s): {', '.join(sorted(unknown))}")

    if args.build:
        build(build_dir)

    # ---- 事前条件：実行ファイル ----
    missing = [n for n in TESTS + BENCHES if not os.access(build_dir / n, os.X_OK)]
    if missing:
        print(f"error: missing executables in {build_dir}: {', '.join(missing)}", file=sys.stderr)
        print("  build them first:  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build",
              file=sys.stderr)
        print("  (or rerun this script with --build)", file=sys.stderr)
        return 2
    bt = cmake_cache(build_dir).get("CMAKE_BUILD_TYPE", "")
    if bt and bt != "Release":
        print(f"warning: {build_dir} is a {bt} build; timings will not be representative (use a Release build)",
              file=sys.stderr)

    runner = Runner(args, outdir, build_dir)
    if only and runner.meta_path.exists():
        # 一部だけ再計測するときは、再計測しないベンチマークの前回の記録を引き継ぐ（その CSV は前回のまま残る）
        try:
            prev = json.loads(runner.meta_path.read_text(encoding="utf-8"))
            keep = [st for st in prev.get("steps", []) + prev.get("steps_carried_over", [])
                    if st.get("kind") == "benchmark" and st.get("name") not in only]
            if keep:
                runner.meta["steps_carried_over"] = keep
                runner.meta["carried_over_from_run_started_at"] = prev.get("started_at")
        except (json.JSONDecodeError, OSError):
            pass
    runner.save()
    print(f"run_all_benchmarks: mode={args.mode} outdir={outdir} cooldown={args.cooldown}s")
    print(f"  cpu: {runner.meta['cpu']['model']} ({runner.meta['cpu']['logical_cores']} logical cores)")
    print(f"  os: {runner.meta['os']['platform']}  compiler: {runner.meta['compiler'].get('version')}")
    print(f"  git: {runner.meta['git'].get('commit') or runner.meta['git'].get('note')}")

    # ---- 事前条件：正しさのテスト（失敗したらベンチマークを始めない）----
    for t in TESTS:
        cmd = [str(build_dir / t), *(["--quick"] if args.mode == "quick" else [])]
        rc = runner.run_step("test", t, cmd, [])
        if rc != 0:
            print(f"\nerror: {t} failed (exit {rc}); benchmarks were not started.", file=sys.stderr)
            runner.finish("aborted_test_failure")
            return 1

    # ---- ベンチマーク ----
    plan = [b for b in BENCHES if not only or STEP_NAMES[b] in only]
    failed: list[str] = []
    for i, b in enumerate(plan):
        if i > 0 and args.cooldown > 0:
            print(f"--- cooldown {args.cooldown:g} s", flush=True)
            time.sleep(args.cooldown)
        cmd, outs = bench_command(build_dir / b, args.mode, outdir, args.u64_trials)
        if runner.run_step("benchmark", STEP_NAMES[b], cmd, outs) != 0:
            failed.append(STEP_NAMES[b])

    runner.finish("completed" if not failed else "completed_with_failures")
    print(f"\n{'all benchmarks completed' if not failed else 'FAILED: ' + ', '.join(failed)}"
          f" ({runner.meta['duration_s']} s); metadata: {runner.meta_path}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
