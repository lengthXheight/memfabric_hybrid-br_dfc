#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# ZBAL is licensed under Mulan PSL v2.
"""Two-card exact regressions for balanced Prefill with many migrated experts."""

import argparse
import os
from pathlib import Path
import re
import signal
import subprocess
import sys


def run_case(args, name, options, balance=1):
    env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=args.devices, ZBAL_DFC_BALANCE=str(balance),
               ZBAL_PROF_ENABLE="0", MASTER_ADDR="127.0.0.1", MASTER_PORT=str(args.port))
    env.pop("RANK", None)
    env.pop("WORLD_SIZE", None)
    args.port += 1
    command = [sys.executable, str(Path(__file__).with_name("cmp_dispatch_ffn_combine.py")),
               "--backend", "zbal-dfc", "--mode", "prefill", "--check-exact", "-p", "2",
               "--perf-routing", "onesink", *options]
    log = args.out / f"{name}.log"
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
    verdicts = re.findall(r"EXACT backend=\S+[^\r\n]*?\brank=(\d+) (PASS|FAIL)\b",
                          log.read_text(encoding="utf-8"))
    if code != 0 or sorted(verdicts) != [("0", "PASS"), ("1", "PASS")]:
        raise RuntimeError(f"{name} failed: exit={code}, verdicts={verdicts}; see {log}")


def shape(experts, tokens=64, hidden=512, ffn=128, topk=4):
    return ["-e", str(experts), "-t", str(tokens), "--hidden", str(hidden),
            "--ffn-dim", str(ffn), "-k", str(topk)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--out", required=True, type=Path, help="new log directory")
    parser.add_argument("--port", type=int, default=29751)
    parser.add_argument("--timeout", type=int, default=180, help="seconds per case")
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Run on a Linux Ascend host with CANN and the zbal wheel installed")
    if not re.fullmatch(r"\d+,\d+", args.devices) or len(set(map(int, args.devices.split(",")))) != 2:
        parser.error("--devices must contain exactly two different NPU IDs")
    if args.timeout <= 0 or not 1024 <= args.port <= 60000:
        parser.error("timeout must be positive and port must be in [1024, 60000]")
    args.out.mkdir(parents=True, exist_ok=False)
    # Two-rank migration scratch has eight aligned words; 32/64 experts straddle that old capacity.
    run_case(args, "below-scratch-capacity", shape(16))
    run_case(args, "at-scratch-capacity", shape(32))
    run_case(args, "above-scratch-capacity", shape(64))
    run_case(args, "large-shape", shape(288, tokens=512, hidden=2048, ffn=1536, topk=8))
    run_case(args, "mixed-values", [*shape(64), "--exact-family", "mixed"])
    run_case(args, "balance-disabled-control", shape(64), balance=0)
    print(f"All six Prefill precision regression cases passed; logs: {args.out}")


if __name__ == "__main__":
    main()
