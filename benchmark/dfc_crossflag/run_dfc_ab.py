#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.
# See the LICENSE file for details.

"""Build and compare the legacy and current DFC kernels on a single A3 or A5 node."""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
FKL = Path("app/zbal/fkl")
ZBAL = Path("app/zbal")
HARNESS = Path("app/zbal/test/python/deepep")
KERNEL = Path("zbal/kernels/libzbal_dfc_kernel.so")
MF_LIB = Path("memfabric_hybrid/lib")
ARMS = ("legacy", "current")
RUN_ORDER = (ARMS, ("current", "legacy"), ARMS)
EXACT_RESULT = re.compile(r"^EXACT backend=zbal-dfc .* rank=(\d+) (PASS|FAIL)(?: |$)", re.MULTILINE)


@dataclass(frozen=True)
class Case:
    name: str
    mode: str
    tokens: int
    hidden: int
    ffn: int
    experts: int
    topk: int
    routing: str
    options: tuple[str, ...] = ()
    balance: bool = True


SMOKE_CASES = (
    Case("int8-decode", "decode", 8, 5120, 2304, 256, 6, "normal", balance=False),
    Case("mx-prefill", "prefill", 256, 5120, 2304, 384, 6, "normal", ("--w1-fp8", "e4m3")),
)
FULL_CASES = SMOKE_CASES + (
    Case("mx-prefill-shared", "prefill", 256, 5120, 2304, 384, 6, "dispersed",
         ("--w1-fp8", "e4m3", "--shared-expert")),
    Case("mx-prefill-many-groups", "prefill", 256, 2048, 2048, 1152, 8, "onesink",
         ("--w1-fp8", "e4m3"), balance=False),
    Case("w4a8-prefill", "prefill", 256, 5120, 2304, 384, 6, "normal", ("--w4a8",)),
    Case("int8-w2-offload", "prefill", 128, 2048, 1536, 128, 8, "normal", ("--w2-offload",)),
)
A3_SMOKE_CASES = (
    SMOKE_CASES[0],
    Case("int8-prefill", "prefill", 256, 5120, 2304, 384, 6, "normal"),
)
A3_FULL_CASES = A3_SMOKE_CASES + (
    Case("int8-prefill-shared", "prefill", 256, 5120, 2304, 384, 6, "dispersed", ("--shared-expert",)),
    Case("int8-prefill-many-groups", "prefill", 256, 2048, 2048, 1152, 8, "onesink", balance=False),
)
SUITES = {
    "A3": {"smoke": A3_SMOKE_CASES, "full": A3_FULL_CASES},
    "A5": {"smoke": SMOKE_CASES, "full": FULL_CASES},
}


def run_logged(command, log, cwd, env, timeout=None):
    print(f"Running {log.stem} ({log})", flush=True)
    with log.open("x", encoding="utf-8") as output:
        print(shlex.join(map(str, command)), file=output, flush=True)
        with subprocess.Popen(command, cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT,
                              start_new_session=True) as process:
            try:
                ret = process.wait(timeout=timeout)
            except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                if isinstance(error, KeyboardInterrupt):
                    raise
                raise RuntimeError(f"{log.stem} timed out after {timeout} s; see {log}") from error
            if ret != 0:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                raise RuntimeError(f"{log.stem} exited with status {ret}; see {log}")


def git_output(*args, cwd=REPO):
    result = subprocess.run(["git", *args], cwd=cwd, check=True, text=True, stdout=subprocess.PIPE)
    return result.stdout.strip()


def create_output(path):
    if path is not None:
        output = path.resolve()
        output.mkdir(parents=True, mode=0o700, exist_ok=False)
        return output
    parent = REPO / "output/dfc_ab"
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="run-", dir=parent))


def write_json(path, data):
    with path.open("x", encoding="utf-8") as output:
        json.dump(data, output, indent=2, allow_nan=False)
        output.write("\n")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as library:
        for block in iter(lambda: library.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_environment():
    if not sys.platform.startswith("linux") or sys.version_info < (3, 10):
        raise RuntimeError("DFC A/B requires Linux and Python 3.10 or newer")
    cann_root = os.environ.get("ASCEND_HOME_PATH")
    if not cann_root or not (Path(cann_root) / "include").is_dir():
        raise RuntimeError("Source the target chip's CANN set_env.sh before running")
    missing = [name for name in ("acl", "numpy", "torch", "torch_npu") if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(f"Missing Python runtime dependencies: {', '.join(missing)}")
    return str(Path(cann_root).resolve())


def kernel_path(package, chip):
    if chip == "A5":
        kernel = package / KERNEL
        if kernel.is_file():
            return kernel
        raise RuntimeError(f"Missing A5 kernel: {kernel}")
    extensions = list((package / "zbal").glob("zbal_a3*.so"))
    if len(extensions) != 1:
        raise RuntimeError(f"Expected one A3 ZBAL extension under {package}, found {len(extensions)}")
    return extensions[0]


def verify_build_mode(build_dir, legacy):
    cache = build_dir / "CMakeCache.txt"
    expected = f"ZBAL_DFC_AB_LEGACY:BOOL={'ON' if legacy else 'OFF'}"
    if expected not in cache.read_text(encoding="utf-8").splitlines():
        raise RuntimeError(f"Expected {expected} in {cache}")


def build_legacy_a5(output, source, env):
    legacy_build = output / "fkl-legacy"
    run_logged(["cmake", "-S", source / FKL, "-B", legacy_build, "-DZBAL_DFC_AB_LEGACY=ON"],
               output / "configure-legacy.log", source, env)
    verify_build_mode(legacy_build, legacy=True)
    run_logged(["cmake", "--build", legacy_build, "--parallel", env.get("MF_BUILD_JOBS") or "16"],
               output / "build-legacy.log", source, env)
    return legacy_build / KERNEL.name


def build_legacy_a3(output, source, env):
    # A3 embeds the DFC image in its extension. Rebuild ZBAL only and keep the
    # MemFabric package from the current arm.
    legacy_env = dict(env, ZBAL_DFC_AB_LEGACY="ON")
    run_logged(["bash", "script/build.sh", "--release", "--chips", "A3"],
               output / "build-legacy.log", source / ZBAL, legacy_env)
    verify_build_mode(source / ZBAL / "build/a3", legacy=True)
    wheels = list((source / ZBAL / "output").glob("memfabric_zbal-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"Expected one legacy ZBAL wheel, found {len(wheels)}")
    stage = output / "zbal-legacy"
    run_logged([sys.executable, "-m", "pip", "install", "--no-deps", "--no-compile",
                "--target", stage, wheels[0]], output / "install-legacy.log", source, legacy_env)
    return kernel_path(stage, "A3")


def build_variants(output, cann_root, chip):
    source = output / "source"
    if any(char.isspace() for char in str(source) + cann_root):
        raise RuntimeError("The repository build wrapper requires source and CANN paths without whitespace")
    build_modules = ("pip", "pybind11", "setuptools", "wheel")
    missing = [name for name in build_modules if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(f"Missing Python build dependencies: {', '.join(missing)}")
    if not (Path(sys.prefix) / "bin/python3").is_file():
        raise RuntimeError(f"The build wrapper requires python3 under {sys.prefix}/bin")
    code_paths = (
        "benchmark/dfc_crossflag/run_dfc_ab.py",
        str(FKL / "CMakeLists.txt"),
        str(ZBAL / "CMakeLists.txt"),
        str(ZBAL / "src/csrc/operators/npu/CMakeLists.txt"),
        str(ZBAL / "src/python/setup.py"),
        str(HARNESS / "cmp_dispatch_ffn_combine.py"),
        str(HARNESS / "parse_trace.py"),
        str(HARNESS / "utils.py"),
        "app/zbal/src/csrc/operators/npu/aicore/ops/dispatch_ffn_combine/zbal_kernel_dfc_core.h",
    )
    if git_output("status", "--porcelain", "--untracked-files=all", "--", *code_paths):
        raise RuntimeError("Commit the DFC A/B implementation before building the detached worktree")
    commit = git_output("rev-parse", "HEAD")
    git_output("worktree", "add", "--detach", str(source), commit)

    env = dict(os.environ, ASCEND_HOME_PATH=cann_root, ASCEND_TOOLKIT_HOME=cann_root, IS_MANYLINUX="FALSE",
               ZBAL_CHIP_TYPES=chip, PYTHON_HOME=sys.prefix, ZBAL_DFC_AB_LEGACY="OFF")
    env["PATH"] = os.pathsep.join((str(Path(sys.prefix) / "bin"), env.get("PATH", "")))
    env.pop("multiple_python", None)
    run_logged(["bash", "script/build_and_pack_run.sh", "--build_zbal", "ON"],
               output / "build-current.log", source, env)
    current_build = source / ZBAL / "build" / ("a3" if chip == "A3" else "fkl")
    verify_build_mode(current_build, legacy=False)
    wheels = list((source / "output/memfabric_hybrid/wheel").glob("memfabric_hybrid-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"Expected one MemFabric wheel under {source}/output, found {len(wheels)}")
    current = output / "current"
    run_logged([sys.executable, "-m", "pip", "install", "--no-deps", "--no-compile",
                "--target", current, wheels[0]], output / "install-current.log", source, env)
    current_kernel = kernel_path(current, chip)
    if not (current / MF_LIB / "libmf_smem.so").is_file():
        raise RuntimeError(f"Built wheel is missing the SMEM library under {current}")

    legacy_binary = build_legacy_a3(output, source, env) if chip == "A3" else build_legacy_a5(output, source, env)
    shutil.copytree(current, output / "legacy", copy_function=os.link, symlinks=True)
    legacy_kernel = output / "legacy" / current_kernel.relative_to(current)
    legacy_kernel.unlink()
    shutil.copy2(legacy_binary, legacy_kernel)

    hashes = {arm: sha256(kernel_path(output / arm, chip)) for arm in ARMS}
    if hashes["legacy"] == hashes["current"]:
        raise RuntimeError("The legacy and current DFC kernel libraries have identical hashes")
    metadata = {"commit": commit, "chip": chip, "cann": cann_root, "python": sys.executable, "kernel_sha256": hashes}
    write_json(output / "build.json", metadata)
    return metadata


def reuse_build(build_dir, cann_root, chip):
    metadata = json.loads((build_dir / "build.json").read_text(encoding="utf-8"))
    if metadata["cann"] != cann_root or metadata["python"] != sys.executable:
        raise RuntimeError(f"Reuse requires the build's original CANN and Python environment ({build_dir})")
    if metadata.get("chip", "A5") != chip:
        raise RuntimeError(f"Build under {build_dir} does not target {chip}")
    if git_output("rev-parse", "HEAD", cwd=build_dir / "source") != metadata["commit"]:
        raise RuntimeError(f"Build worktree commit changed under {build_dir}")
    for arm in ARMS:
        if sha256(kernel_path(build_dir / arm, chip)) != metadata["kernel_sha256"][arm]:
            raise RuntimeError(f"Kernel hash changed for {arm} under {build_dir}")
    return metadata


def next_port(used_ports):
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        if port not in used_ports:
            used_ports.add(port)
            return str(port)


def launch_harness(args, case, package, source, log, used_ports, extra, trace_dir=None):
    env = dict(os.environ)
    kernel = kernel_path(package, args.chip)
    store_port = next_port(used_ports)
    env.update(
        ASCEND_RT_VISIBLE_DEVICES=args.devices,
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=next_port(used_ports),
        RANK="0",
        ZBAL_STORE_PORT=store_port,
        ASCEND_MF_STORE_URL=f"tcp://127.0.0.1:{store_port}",
        ZBAL_DFC_BALANCE="1" if case.balance else "0",
        ZBAL_CMP_EXPECT_FKL=str(kernel),
        ZBAL_CMP_EXPECT_KERNEL=str(kernel),
        ZBAL_CMP_DEBUG="0",
        ZBAL_CMP_HANG_TIMEOUT=str(max(1, args.timeout - 10)),
        ZBAL_CMP_KERNEL_PREFIX="Dfc",
        ZBAL_CMP_PROF_CHUNK="5",
        ZBAL_PROF_ENABLE="1" if trace_dir else "0",
        ZBAL_CMP_SKIP_TEARDOWN="1" if trace_dir else "0",
        MEMFABRIC_HYBRID_LIBRARY_PATH=str(package / MF_LIB),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONHASHSEED="0",
    )
    env.pop("ZBAL_UNIFORM_ROUTING", None)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(package), env.get("PYTHONPATH"))))
    lib_paths = (str(kernel.parent), str(package / MF_LIB), env.get("LD_LIBRARY_PATH"))
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, lib_paths))
    if trace_dir:
        trace_dir.mkdir()
        env["ZBAL_PROF_DIR"] = str(trace_dir)
    command = [
        sys.executable, source / HARNESS / "cmp_dispatch_ffn_combine.py", "--backend", "zbal-dfc",
        "-p", str(args.ranks), "--mode", case.mode, "-t", str(case.tokens), "--hidden", str(case.hidden),
        "--ffn-dim", str(case.ffn), "-e", str(case.experts), "-k", str(case.topk),
        "--perf-routing", case.routing, "-w", str(args.warmups), "-i", str(args.samples),
        *case.options, *extra,
    ]
    run_logged(command, log, log.parent, env, args.timeout)


def check_exact(log, ranks):
    verdicts = EXACT_RESULT.findall(log.read_text(encoding="utf-8", errors="replace"))
    expected = {(str(rank), "PASS") for rank in range(ranks)}
    if len(verdicts) != ranks or set(verdicts) != expected:
        raise RuntimeError(f"Expected an EXACT PASS from each of {ranks} ranks; see {log}")


def read_samples(path, count, ranks):
    rank_samples = json.loads(path.read_text(encoding="utf-8"))["rank_samples_us"]
    if len(rank_samples) != ranks or any(len(series) != count for series in rank_samples):
        raise RuntimeError(f"Expected {count} samples from every one of {ranks} ranks in {path}")
    if any(not math.isfinite(sample) or sample <= 0 for series in rank_samples for sample in series):
        raise RuntimeError(f"Invalid DFC kernel duration in {path}")
    return [max(enumerate(iteration), key=lambda item: item[1]) for iteration in zip(*rank_samples)]


def run_case(args, case, build_dir, output, used_ports, samples_writer):
    case_dir = output / case.name
    case_dir.mkdir()
    source = build_dir / "source"
    for arm in ARMS:
        log = case_dir / f"exact-{arm}.log"
        launch_harness(args, case, build_dir / arm, source, log, used_ports, ["--check-exact"])
        check_exact(log, args.ranks)

    results = []
    for round_num, arm_order in enumerate(RUN_ORDER, start=1):
        round_results = {}
        for arm in arm_order:
            stem = case_dir / f"round-{round_num}-{arm}"
            samples_path = stem.with_suffix(".json")
            launch_harness(args, case, build_dir / arm, source, stem.with_suffix(".log"), used_ports,
                           ["--ab-stats-json", samples_path])
            samples = read_samples(samples_path, args.samples, args.ranks)
            for iteration, (rank, duration) in enumerate(samples, start=1):
                samples_writer.writerow((case.name, round_num, arm, iteration, rank, duration))
            round_results[arm] = [duration for _, duration in samples]
        results.append(round_results)

    if args.trace:
        for arm in ARMS:
            trace_dir = case_dir / f"trace-{arm}"
            launch_harness(args, case, build_dir / arm, source, trace_dir.with_suffix(".log"), used_ports,
                           ["--check-hash"], trace_dir=trace_dir)
            summary = case_dir / f"trace-{arm}-summary.log"
            run_logged([sys.executable, source / HARNESS / "parse_trace.py", "--dfc-first-wait", trace_dir],
                       summary, case_dir, os.environ)
            if "KERNEL_ALL=" not in summary.read_text(encoding="utf-8", errors="replace"):
                raise RuntimeError(f"No DFC kernel trace was produced; see {summary}")
    return results


def summarize(writer, case, round_label, timings):
    legacy = sorted(timings["legacy"])
    current = sorted(timings["current"])
    count = len(legacy)
    p50_idx = math.ceil(0.50 * count) - 1
    p95_idx = math.ceil(0.95 * count) - 1
    p50_gain = (1 - current[p50_idx] / legacy[p50_idx]) * 100
    p95_gain = (1 - current[p95_idx] / legacy[p95_idx]) * 100
    writer.writerow((case, round_label, count, legacy[p50_idx], current[p50_idx],
                     legacy[p95_idx], current[p95_idx], f"{p50_gain:.4f}", f"{p95_gain:.4f}", "ok"))


def run_suite(args, build_dir, output, cases):
    failed = False
    used_ports = set()
    with (output / "samples.csv").open("x", encoding="utf-8", newline="") as samples_file, \
            (output / "summary.csv").open("x", encoding="utf-8", newline="") as summary_file:
        samples_writer = csv.writer(samples_file)
        summary_writer = csv.writer(summary_file)
        samples_writer.writerow(("case", "round", "arm", "iteration", "slowest_rank", "kernel_us"))
        summary_writer.writerow(("case", "round", "samples_per_arm", "legacy_p50_us", "current_p50_us",
                                 "legacy_p95_us", "current_p95_us", "p50_reduction_pct", "p95_reduction_pct",
                                 "status"))
        for case in cases:
            try:
                rounds = run_case(args, case, build_dir, output, used_ports, samples_writer)
            except (ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
                print(f"ERROR: {case.name}: {error}", file=sys.stderr)
                summary_writer.writerow((case.name, "all", "", "", "", "", "", "", "", "failed"))
                failed = True
            else:
                for index, timings in enumerate(rounds, start=1):
                    summarize(summary_writer, case.name, index, timings)
                pooled = {arm: [sample for timings in rounds for sample in timings[arm]] for arm in ARMS}
                summarize(summary_writer, case.name, "all", pooled)
            samples_file.flush()
            summary_file.flush()
    return int(failed)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chip", choices=("A3", "A5"), default="A5", help="target chip type (default: A5)")
    parser.add_argument("--devices", default="0,1,2,3,4,5,6,7", help="eight physical NPU device IDs")
    parser.add_argument("--suite", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--case", action="append",
                        choices=sorted({case.name for suites in SUITES.values() for case in suites["full"]}),
                        help="run only the named case; may be repeated")
    parser.add_argument("--output", type=Path, help="new output directory; defaults to output/dfc_ab/run-*")
    parser.add_argument("--reuse-build", type=Path, help="reuse an earlier run directory containing build.json")
    parser.add_argument("--warmups", type=int, default=3, help="warmups per arm per round (default: 3)")
    parser.add_argument("--samples", type=int, default=10, help="samples per arm per round (default: 10)")
    parser.add_argument("--timeout", type=int, default=1200, help="seconds per benchmark launch (default: 1200)")
    parser.add_argument("--trace", action="store_true", help="also collect untimed ZBAL device traces")
    args = parser.parse_args()
    known_cases = {case.name for case in SUITES[args.chip]["full"]}
    if args.case and not set(args.case).issubset(known_cases):
        parser.error(f"--case for {args.chip} must be one of {', '.join(sorted(known_cases))}")
    ids = args.devices.split(",")
    if (len(ids) != 8 or any(not re.fullmatch(r"0|[1-9][0-9]*", device) for device in ids)
            or len(set(ids)) != len(ids)):
        parser.error("--devices requires eight distinct nonnegative device IDs separated by commas")
    args.ranks = len(ids)
    if args.warmups < 0 or args.samples < 1 or args.timeout < 1:
        parser.error("--warmups must be nonnegative; --samples and --timeout must be positive")
    return args


def main():
    args = parse_args()
    cann_root = check_environment()
    output = create_output(args.output)
    print(f"DFC A/B output: {output}", flush=True)
    cases = SUITES[args.chip][args.suite]
    if args.case:
        cases = tuple(case for case in SUITES[args.chip]["full"] if case.name in args.case)
    build_dir = args.reuse_build.resolve() if args.reuse_build else output
    metadata = (reuse_build(build_dir, cann_root, args.chip) if args.reuse_build
                else build_variants(output, cann_root, args.chip))
    write_json(output / "run.json", {
        **metadata, "chip": args.chip, "build_dir": str(build_dir), "devices": args.devices,
        "warmups": args.warmups, "samples_per_round": args.samples, "round_order": RUN_ORDER,
        "timeout_s": args.timeout, "trace": args.trace, "cases": [vars(case) for case in cases],
    })
    return run_suite(args, build_dir, output, cases)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("ERROR: DFC A/B interrupted", file=sys.stderr)
        sys.exit(130)
    except (ValueError, KeyError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
