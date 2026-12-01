#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# ZBAL is licensed under Mulan PSL v2.
"""Run on each Ascend host with a ZBAL wheel built from this branch and the desired NPUs visible."""

import argparse
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

from parse_trace import iter_events, parse_trace_dir


DRIVER = Path(__file__).with_name("cmp_dispatch_ffn_combine.py")
PATTERNS = ("uniform", "dispersed", "onesink", "single-source")


def run_case(args, name, balance, arm, pattern, *, exact=False, fp16=False, profile=False):
    out = args.out / name
    out.mkdir()
    env = dict(os.environ, ZBAL_DFC_READY_SCHED=str(int(arm == "ready")), ZBAL_DFC_BALANCE=str(balance),
               ZBAL_DFC_WEIGHT_UDMA=str(int(arm != "legacy-mte")), ZBAL_PROF_ENABLE=str(int(profile)),
               ZBAL_PROF_DIR=str(out.resolve()), MASTER_PORT=str(args.port))
    args.port += 1
    cmd = [sys.executable, str(DRIVER), "--backend", "zbal-dfc", "--mode", "prefill", "-p", str(args.ranks),
           "-t", str(args.tokens), "-e", "64", "-k", "8", "--hidden", "7168", "--ffn-dim", "4096"]
    cmd.extend(["--uniform-routing"] if pattern == "uniform" else ["--perf-routing", pattern])
    if exact:
        cmd.append("--check-exact")
    else:
        cmd.extend(["-w", "1" if profile else "5", "-i", "1" if profile else "20"])
    if fp16:
        cmd.append("--x-fp16")
    print(name, flush=True)
    log = out / "run.log"
    with log.open("w") as stream:
        subprocess.run(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    result = log.read_text()
    if exact:
        passed = re.findall(r"^EXACT .*?rank=(\d+) PASS ", result, re.MULTILINE)
        if sorted(map(int, passed)) != list(range(args.ranks)):
            raise RuntimeError(f"{name}: incomplete exact/counts verdicts; see {log}")
        return None
    if profile:
        return collect_trace(out, arm, pattern, balance)
    match = re.search(r"^RESULT backend=zbal-dfc max_us=([\d.]+)", result, re.MULTILINE)
    if not match:
        raise RuntimeError(f"{name}: missing rank maximum in {log}")
    return float(match[1])


def collect_trace(out, arm, pattern, balance):
    waits = parse_trace_dir(out)["DFC_GMM1_WAIT"]
    if not waits:
        raise RuntimeError(f"{out}: missing DFC_GMM1_WAIT samples")
    tags = set()
    saw_hot = False
    saw_foreign = False
    with (out / "schedule.jsonl").open("w") as stream:
        for event in iter_events(out):
            if event.get("name") != "LINE_NO":
                continue
            values = event.get("args", {})
            tag = values.get("attr_1")
            if tag == 1:
                saw_foreign |= values.get("attr_3", 0) > 0
            if tag in (10, 11, 12):
                tags.add(tag)
                saw_hot |= tag == 10 and values.get("attr_3") == 1
                print(json.dumps(event), file=stream)
    if arm == "ready":
        if tags != {10, 11, 12}:
            raise RuntimeError(f"{out}: missing pull-ready, launch-order or loan records; got {tags}")
        if pattern == "single-source" and not balance and not saw_hot:
            raise RuntimeError(f"{out}: single-source did not cross the hot threshold; increase --tokens")
        if balance and pattern == "onesink" and not saw_foreign:
            raise RuntimeError(f"{out}: balance plan did not migrate any weights")
    return {"wait_samples": len(waits), "gmm1_wait_sum_ticks": sum(waits), "gmm1_wait_max_ticks": max(waits)}


def arms(chip, balance):
    if chip == "A5" and balance:
        return ["legacy", "legacy-mte", "ready"]
    return ["legacy", "ready"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chip", choices=("A3", "A5"), required=True)
    parser.add_argument("--out", type=Path, required=True, help="new results directory")
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=3, help="unprofiled measurements per arm")
    parser.add_argument("--port", type=int, default=29503, help="first local rendezvous port")
    args = parser.parse_args()
    if args.ranks < 2 or 64 % args.ranks or args.tokens <= 0 or args.repeats <= 0:
        parser.error("ranks must divide 64 and be >=2; tokens and repeats must be positive")
    args.out.mkdir(parents=True)
    for fp16 in (False, True):
        for balance in (0, 1):
            for pattern in ("onesink", "single-source"):
                for arm in arms(args.chip, balance):
                    name = f"exact-{'fp16' if fp16 else 'bf16'}-b{balance}-{pattern}-{arm}"
                    run_case(args, name, balance, arm, pattern, exact=True, fp16=fp16)

    results = {}
    for balance in (0, 1):
        for pattern in PATTERNS:
            key = f"b{balance}-{pattern}"
            cases = arms(args.chip, balance)
            samples = {arm: [] for arm in cases}
            for repeat in range(args.repeats):
                for arm in cases if repeat % 2 == 0 else reversed(cases):
                    samples[arm].append(run_case(args, f"{key}-{arm}-{repeat}", balance, arm, pattern))
            results[key] = {}
            for arm in cases:
                trace = run_case(args, f"{key}-{arm}-trace", balance, arm, pattern, profile=True)
                results[key][arm] = dict(max_us=samples[arm], median_max_us=median(samples[arm]), **trace)
            (args.out / "performance.json").write_text(json.dumps(results, indent=2))
    hotspot = results["b0-single-source"]
    old, new = (hotspot[arm]["median_max_us"] for arm in ("legacy", "ready"))
    print(f"Single-source slowest-rank kernel latency: legacy={old:g} us, ready={new:g} us")
    if new >= old:
        raise SystemExit("Performance acceptance failed: single-source median maximum latency did not decrease.")


if __name__ == "__main__":
    main()
