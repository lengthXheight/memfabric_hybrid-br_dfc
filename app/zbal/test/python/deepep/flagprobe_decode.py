#!/usr/bin/env python3
"""Decode dfc flag/count forensics from ZBAL_PROF trace_view JSON dumps.

The kernel writes probe events as "lineno" records whose LineNo tag lives in
9001..9099 (see dispatch_ffn_combine_kernel.hpp - search "Forensics"). They ride
the ZBAL_PROF ring and land in trace_view_<rank>_<group>_<date>.json files that
NpuCommunicatorBase::DumpProfilingTrace writes at teardown.

Usage:
    python3 flagprobe_decode.py <dir-or-json> [<dir-or-json> ...]

Interpretation matrix for the count bug (expert_token_nums corruption):
  9005/9006 bad        - the accepted authoritative row itself is bad (flag path)
  9005 good, 9008 UB!=GM - the cumsum MTE2 load delivered a stale UB
  9008 good, 9009 bad  - prefix Add chain or the MTE3 table write
  9009 good, out[1] bad - late CopyGMToGM path, or the DCCI-masked stale-L2
                         variant (probe run that stops reproducing points there)
  9003 != 9001         - a core read a stale pub flag -> early release
"""

import glob
import json
import os
import sys

TAGS = {
    9001: ("PUB_SET", ("cur", "new")),
    9002: ("ZEROED", ("experts", "doneSlots")),
    9003: ("FLAG_READ", ("val",)),
    9005: ("ROW_ACCEPT", ("src", "rowSum", "w0", "w1", "w2", "wLast")),
    9006: ("ROW_TAIL", ("src", "w-40", "w-39", "w-38", "w-37", "w-36")),
    9008: ("CUMSUM_UB", ("dst", "ub0", "ub1", "ub2", "gm0")),
    9009: ("CUMSUM_GM", ("w0", "w1", "w2", "w3", "w4", "w5")),
    9010: ("PUB_DONE", ("start", "end", "flag")),
    9011: ("CDONE_WRITE", ("flag", "slot")),
    9013: ("LATE_L2", ("w0", "w1", "w2", "w3")),
    9014: ("LATE_DCCI", ("w0", "w1", "w2", "w3")),
}


def load_events(path):
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    events = []
    for ev in raw:
        args = ev.get("args") or {}
        tag = args.get("LineNo")
        # The dump parser names these events "LINE_NO" (g_profName[1]); match
        # on the tag range only so the name string cannot filter everything out.
        if isinstance(tag, (int, float)) and 9001 <= int(tag) <= 9099:
            attrs = [args.get(f"attr_{i}") for i in range(1, 7)]
            events.append((ev.get("ts", 0), str(ev.get("tid", "?")), int(tag), attrs))
    events.sort(key=lambda e: e[0])
    return events


def fmt_attrs(tag, attrs):
    _, names = TAGS[tag]
    parts = []
    for i, name in enumerate(names):
        val = attrs[i] if i < len(attrs) else None
        parts.append(f"{name}={val}")
    return " ".join(parts)


def decode(path):
    events = load_events(path)
    if not events:
        print(f"== {os.path.basename(path)}: no probe events ==")
        return
    rank = os.path.basename(path).split("_")[2] if len(os.path.basename(path).split("_")) > 2 else "?"
    print(f"== {os.path.basename(path)} (rank {rank}) - {len(events)} probe events ==")

    by_ts = {}
    for ts, tid, tag, attrs in events:
        by_ts.setdefault(ts, []).append((tid, tag, attrs))

    # Compact digest first: the flag timeline per rank.
    pub_sets = [(ts, a) for ts, tid, tag, a in events if tag == 9001]
    if pub_sets:
        seq = " -> ".join(f"{a[0]}=>{a[1]}" for _, a in pub_sets)
        print(f"PUB_SET timeline: {seq}")
    flag_reads = {}
    for ts, tid, tag, a in events:
        if tag == 9003:
            flag_reads.setdefault(a[0], 0)
            flag_reads[a[0]] += 1
    print(f"FLAG_READ values: {dict(sorted(flag_reads.items(), key=lambda kv: kv[0]))}"
          f"{'  <<< SPLIT VIEW' if len(flag_reads) > 1 else ''}")

    # Row acceptance + cumsum triangulation, keyed by lane.
    rows = {}
    for ts, tid, tag, attrs in events:
        rows.setdefault(tid, []).append((ts, tag, attrs))
    for tid in sorted(rows, key=lambda t: int("".join(filter(str.isdigit, t.split(".")[0])) or 0)):
        lines = rows[tid]
        print(f"-- lane {tid} --")
        for ts, tag, attrs in lines:
            name = TAGS[tag][0]
            note = ""
            if tag == 9008 and attrs[1] is not None and attrs[4] is not None:
                note = "  <<< UB!=GM" if int(attrs[1]) != int(attrs[4]) else ""
            if tag in (9005, 9006) and attrs[2] is not None:
                note = f"  attempts={attrs[1]}"
            print(f"  ts={ts:>10} {name:<12} {fmt_attrs(tag, attrs)}{note}")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    paths = []
    for arg in sys.argv[1:]:
        if os.path.isdir(arg):
            paths += sorted(glob.glob(os.path.join(arg, "trace_view_*.json")))
        else:
            paths.append(arg)
    if not paths:
        print("no trace_view_*.json found")
        return 1
    for path in paths:
        try:
            decode(path)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"== {path}: decode failed: {exc} ==")
    return 0


if __name__ == "__main__":
    sys.exit(main())
