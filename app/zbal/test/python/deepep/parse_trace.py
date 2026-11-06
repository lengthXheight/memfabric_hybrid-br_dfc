#!/usr/bin/env python3
"""
Parse ZBAL_PROF trace JSON files and extract per-phase timing summary.

The trace ts values come from AscendC::GetSystemCycle() whose unit varies by
NPU model.  This script auto-calibrates: it measures KERNEL_ALL in raw ticks,
then uses --ref-time (wall-clock kernel avg_t from the perf test) to convert
to microseconds.  Percentages are exact regardless of the tick unit.

Usage:
  python parse_trace.py --ref-time 650 prof_traces_A
  python parse_trace.py --ref-time 650 --ref-time 850 --ref-time 260 \
      prof_traces_A prof_traces_B prof_traces_C
"""
import argparse, json, sys, os
from collections import defaultdict

PHASES = [
    "DFC_KERNEL_ALL",
    "DFC_INIT_ROUTING",
    "DFC_PUBLISH_META",
    "DFC_CROSS_RANK_SYNC",
    "DFC_DISPATCH",
    "DFC_SWIGLU",
    "DFC_COMBINE",
    "DFC_COMBINE_DONE",
    # AIC-side lanes: they overlap the AIV stages above, so they are reported
    # separately and never folded into the AIV subtotals.
    "DFC_GMM1_WAIT",
    "DFC_GMM1_RUN",
    "DFC_GMM2_RUN",
]


def parse_trace_dir(trace_dir):
    """Parse all rank trace files, return per-phase raw-tick durations."""
    events_by_phase = defaultdict(list)

    for fname in sorted(os.listdir(trace_dir)):
        if not fname.endswith(".json"):
            continue
        fpath = os.path.join(trace_dir, fname)
        with open(fpath) as f:
            lines = f.readlines()

        pending = {}  # (pid, tid, name) -> begin_ts
        for line in lines:
            line = line.strip()
            if not line or line in ("[", "]", ","):
                continue
            if line.endswith(","):
                line = line[:-1]
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            name = ev.get("name", "")
            if name not in PHASES:
                continue
            key = (ev.get("pid", ""), ev.get("tid", ""), name)
            ph = ev.get("ph", "")
            ts = ev["ts"]

            if ph == "B":
                pending[key] = ts
            elif ph == "E":
                if key in pending:
                    events_by_phase[name].append(ts - pending[key])
                    del pending[key]

    return events_by_phase


def print_stats(name, ticks, total_ticks, tick_to_us):
    if not ticks:
        print(f"  {name:<25s}  (no data)")
        return None
    avg_ticks = sum(ticks) / len(ticks)
    pct = avg_ticks / total_ticks * 100 if total_ticks else 0
    avg_us = avg_ticks * tick_to_us
    if tick_to_us:
        print(f"  {name:<25s}  avg={avg_us:8.2f} us  ({pct:5.1f}%)  "
              f"raw={avg_ticks:.0f} ticks  n={len(ticks)}")
    else:
        print(f"  {name:<25s}  {pct:5.1f}%  raw={avg_ticks:.0f} ticks  n={len(ticks)}")
    return avg_us if tick_to_us else avg_ticks


def main():
    parser = argparse.ArgumentParser(
        description="Parse ZBAL_PROF trace JSON files")
    parser.add_argument("dirs", nargs="+", help="Trace directories")
    parser.add_argument("--ref-time", type=float, action="append", default=[],
                        dest="ref_times",
                        help="Wall-clock kernel avg_t (us), one per dir; repeat for multiple")
    args = parser.parse_args()

    if len(args.ref_times) > 0 and len(args.ref_times) != len(args.dirs):
        print(f"ERROR: got {len(args.dirs)} dirs but {len(args.ref_times)} --ref-time values",
              file=sys.stderr)
        print("Pass one --ref-time per dir, or omit all for tick-only output.",
              file=sys.stderr)
        sys.exit(1)

    for i, trace_dir in enumerate(args.dirs):
        events = parse_trace_dir(trace_dir)
        total_ticks_list = events.get("DFC_KERNEL_ALL", [])
        if not total_ticks_list:
            print(f"\n{trace_dir}: no DFC_KERNEL_ALL events found")
            continue

        total_ticks = sum(total_ticks_list) / len(total_ticks_list)
        tick_to_us = 0.0
        if args.ref_times:
            tick_to_us = args.ref_times[i] / total_ticks if total_ticks > 0 else 0.0

        print(f"\n{'='*70}")
        print(f"  {os.path.basename(trace_dir)}")
        if tick_to_us:
            print(f"  Calibrated: KERNEL_ALL={total_ticks:.0f} ticks = {args.ref_times[i]:.1f} us"
                  f"  →  {tick_to_us:.6f} us/tick")
        else:
            print(f"  KERNEL_ALL={total_ticks:.0f} ticks  (use --ref-time to calibrate to us)")
        print(f"{'='*70}")

        phase_vals = {}
        for phase in PHASES:
            val = print_stats(phase, events.get(phase, []), total_ticks, tick_to_us)
            if val is not None:
                phase_vals[phase] = val

        if phase_vals:
            if tick_to_us:
                calc = phase_vals.get("DFC_INIT_ROUTING", 0) + \
                       phase_vals.get("DFC_SWIGLU", 0)
                sync = phase_vals.get("DFC_PUBLISH_META", 0) + \
                       phase_vals.get("DFC_CROSS_RANK_SYNC", 0) + \
                       phase_vals.get("DFC_COMBINE_DONE", 0)
                data = phase_vals.get("DFC_DISPATCH", 0) + \
                       phase_vals.get("DFC_COMBINE", 0)
                gmm = phase_vals.get("DFC_GMM1_RUN", 0) + \
                      phase_vals.get("DFC_GMM2_RUN", 0)
                total_ref = args.ref_times[i]
                other = total_ref - calc - sync - data

                print(f"  {'─'*65}")
                print(f"  {'Computation (routing+swiglu):':<30s} {calc:8.2f} us  ({calc/total_ref*100:5.1f}%)")
                print(f"  {'Sync overhead (pub+sync+done):':<30s} {sync:8.2f} us  ({sync/total_ref*100:5.1f}%)")
                print(f"  {'Data movement (dispatch+combine):':<30s} {data:8.2f} us  ({data/total_ref*100:5.1f}%)")
                print(f"  {'Other / gap:':<30s} {other:8.2f} us  ({other/total_ref*100:5.1f}%)")
                print(f"  {'TOTAL (from --ref-time):':<30s} {total_ref:8.2f} us")
                if gmm:
                    print(f"  {'AIC GMM1+GMM2 (overlaps above):':<30s} {gmm:8.2f} us  "
                          f"({gmm/total_ref*100:5.1f}%)  "
                          f"wait={phase_vals.get('DFC_GMM1_WAIT', 0):.2f} us")


if __name__ == "__main__":
    main()
