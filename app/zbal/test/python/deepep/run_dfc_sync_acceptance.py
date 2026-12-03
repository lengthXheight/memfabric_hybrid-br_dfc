#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# ZBAL is licensed under Mulan PSL v2.
"""Multi-card GMM2 progress correctness and before/after performance acceptance.

Run against the old wheel first, then the new wheel on the same idle cards:
    python3 run_dfc_sync_acceptance.py --chip A5 --suite performance --out before
    python3 run_dfc_sync_acceptance.py --chip A5 --out after --baseline before/results.json
"""

import argparse
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys


def run_case(args, out, name, options, balance=0):
    env = dict(
        os.environ,
        ASCEND_RT_VISIBLE_DEVICES=args.devices,
        ZBAL_DFC_BALANCE=str(balance),
        ZBAL_PROF_ENABLE="0",
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(args.port),
    )
    args.port += 1
    command = [
        sys.executable,
        str(Path(__file__).with_name("cmp_dispatch_ffn_combine.py")),
        "--backend",
        "zbal-dfc",
        "-p",
        str(len(args.devices.split(","))),
        *options,
    ]
    log = out / f"{name}.log"
    print(f"Running {name}: {log}", flush=True)
    with log.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired as exc:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise RuntimeError(f"{name} timed out after {args.timeout} s; see {log}") from exc
    if code != 0:
        raise RuntimeError(f"{name} failed with exit code {code}; see {log}")
    return log.read_text(encoding="utf-8")


def check_exact(text, ranks):
    verdicts = re.findall(r"^EXACT .*?\brank=(\d+) (PASS|FAIL)\b", text, re.MULTILINE)
    if sorted(verdicts) != sorted((str(rank), "PASS") for rank in range(ranks)):
        raise RuntimeError(f"Missing, duplicate or failed EXACT rank verdicts: {verdicts}")


def shape_options(ranks, groups, tokens, *, hidden=512, ffn_dim=None, topk=1):
    dimensions = {
        "--hidden": hidden,
        "--ffn-dim": ffn_dim if ffn_dim is not None else 2 * math.lcm(groups, 64),
        "-e": groups * ranks,
        "-k": topk,
        "-t": tokens,
    }
    return [word for option, value in dimensions.items() for word in (option, str(value))]


def correctness(args, out, flavors):
    ranks = len(args.devices.split(","))
    # Below, at and above the former reverse-ack cadence; sparse cases exercise empty groups/AIC tiles.
    for flavor, flags in flavors.items():
        for groups in (1, 14, 15, 16, 30, 31, 32, 144):
            for tokens in (1, 64):
                name = f"exact-{flavor}-g{groups}-t{tokens}"
                options = shape_options(ranks, groups, tokens) + ["--mode", "prefill", "--check-exact", *flags]
                check_exact(run_case(args, out, name, options), ranks)
        options = shape_options(ranks, 32, 64, topk=4) + ["--mode", "prefill", "--check-exact", *flags]
        check_exact(
            run_case(args, out, f"balanced-{flavor}", [*options, "--perf-routing", "onesink"], balance=1), ranks
        )
        # Shared GMM2 adds a final progress round after all routed groups.
        if flavor != "w4a8":
            check_exact(run_case(args, out, f"shared-{flavor}", [*options, "--shared-expert"]), ranks)
            if args.chip == "A5":
                check_exact(
                    run_case(args, out, f"offload-{flavor}", [*options, "--shared-expert", "--w2-offload"], balance=1),
                    ranks,
                )
        else:
            check_exact(run_case(args, out, "graph-w4a8", [*options, "--check-graph"]), ranks)


def performance(args, out, flavors):
    ranks = len(args.devices.split(","))
    results = {}
    for flavor, flags in flavors.items():
        for mode in ("prefill", "decode"):
            for tokens in (32, 512) if mode == "prefill" else (32,):
                for balance in (0, 1) if mode == "prefill" else (0,):
                    name = f"{flavor}-{mode}-t{tokens}-b{balance}"
                    samples = []
                    for sample in range(args.samples):
                        options = shape_options(ranks, 32, tokens, hidden=args.hidden, ffn_dim=args.ffn_dim, topk=8)
                        options += ["--mode", mode, "--perf-routing", "normal", "-w", "10", "-i", "50", *flags]
                        text = run_case(args, out, f"perf-{name}-{sample}", options, balance)
                        values = re.findall(r"^RESULT .*?\bmax_us=([\d.]+)\b", text, re.MULTILINE)
                        if len(values) != 1 or not math.isfinite(float(values[0])) or float(values[0]) <= 0:
                            raise RuntimeError(f"Missing or invalid performance result for {name}: {values}")
                        samples.append(float(values[0]))
                    results[name] = {"max_us": statistics.median(samples), "samples_us": samples}
    return results


def compare_performance(current, baseline, tolerance):
    if current["config"] != baseline["config"]:
        raise RuntimeError("Baseline config differs; use the same cards, chip, shapes and samples")
    if current["performance"].keys() != baseline["performance"].keys():
        raise RuntimeError("Baseline performance cases differ")
    failures = []
    for name, result in current["performance"].items():
        old = baseline["performance"][name]["max_us"]
        if not math.isfinite(old) or old <= 0:
            raise RuntimeError(f"Invalid baseline latency for {name}: {old}")
        delta = result["max_us"] / old - 1
        print(f"{name}: {old:.1f} -> {result['max_us']:.1f} us ({delta:+.2%})")
        if delta > tolerance:
            failures.append(name)
    if failures:
        raise RuntimeError(f"Latency regression exceeds {tolerance:.1%}: {', '.join(failures)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chip", required=True, choices=("A3", "A5"))
    parser.add_argument("--devices", default="0,1,2,3")
    parser.add_argument("--out", required=True, type=Path, help="new results directory")
    parser.add_argument("--baseline", type=Path, help="results.json from the old wheel on the same cards")
    parser.add_argument("--suite", choices=("all", "correctness", "performance"), default="all")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--hidden", type=int, default=7168)
    parser.add_argument("--ffn-dim", type=int, default=4096)
    parser.add_argument("--port", type=int, default=29503)
    parser.add_argument("--timeout", type=int, default=600, help="seconds per case, including worker cleanup")
    parser.add_argument("--max-regression", type=float, default=0.03, help="allowed latency increase, default 3%%")
    args = parser.parse_args()
    if not re.fullmatch(r"\d+(,\d+)+", args.devices):
        parser.error("--devices must contain at least two comma-separated NPU IDs")
    if len(set(map(int, args.devices.split(",")))) != len(args.devices.split(",")):
        parser.error("--devices must not repeat an NPU ID")
    if min(args.samples, args.hidden, args.ffn_dim, args.timeout) <= 0 or not 1024 <= args.port <= 60000:
        parser.error("samples, shapes and timeout must be positive; port must be in [1024, 60000]")
    if not math.isfinite(args.max_regression) or args.max_regression < 0:
        parser.error("--max-regression must be finite and nonnegative")
    if args.baseline and args.suite == "correctness":
        parser.error("--baseline requires a performance suite")
    if sys.platform != "linux":
        parser.error("Run this acceptance suite on a Linux Ascend host with CANN and the zbal wheel installed")
    baseline = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None
    args.out.mkdir(parents=True, exist_ok=False)
    flavors = {"int8": []}
    if args.chip == "A5":
        flavors.update({"e4m3": ["--w1-fp8", "e4m3"], "e5m2": ["--w1-fp8", "e5m2"], "w4a8": ["--w4a8"]})
    config = {name: getattr(args, name) for name in ("chip", "devices", "hidden", "ffn_dim", "samples")}
    if args.suite != "performance":
        correctness(args, args.out, flavors)
    results = {"config": config, "performance": {}}
    if args.suite != "correctness":
        results["performance"] = performance(args, args.out, flavors)
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    if baseline:
        compare_performance(results, baseline, args.max_regression)
    print(f"Selected suite passed; results: {args.out / 'results.json'}")
    if not baseline and results["performance"]:
        print("Performance recorded only; pass --baseline to check for regressions.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        print(f"DFC sync acceptance failed: {error}", file=sys.stderr)
        sys.exit(1)
