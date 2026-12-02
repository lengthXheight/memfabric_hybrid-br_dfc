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
    "DFC_INIT_SORT",
    "DFC_INIT_COUNT",
    "DFC_INIT_EXPAND",
    "DFC_INIT_GATHER",
    "DFC_PUBLISH_META",
    "DFC_CROSS_RANK_SYNC",
    "DFC_DISPATCH",
    "DFC_DISPATCH_WORK",
    "DFC_PULL_REMOTE_TOKEN",
    "DFC_LOAD_REMOTE_WEIGHT",
    "DFC_DISPATCH_SYNC",
    "DFC_DISPATCH_ACK",
    "DFC_DISPATCH_DRAIN",
    "DFC_DISPATCH_BARRIER",
    "DFC_SWIGLU",
    "DFC_SWIGLU_WAIT",
    "DFC_SWIGLU_WORK",
    "DFC_COMBINE",
    "DFC_COMBINE_WAIT",
    "DFC_COMBINE_WORK",
    "DFC_COMBINE_DRAIN",
    "DFC_COMBINE_DONE",
    # AIC-side lanes: they overlap the AIV stages above, so they are reported
    # separately and never folded into the AIV subtotals.
    "DFC_GMM1_WAIT",
    "DFC_GMM1_RUN",
    "DFC_GMM1_WORK",
    "DFC_GMM2_WAIT",
    "DFC_GMM2_HALF_WAIT",
    "DFC_GMM2_RUN",
    "DFC_GMM2_WORK",
]


def iter_events(trace_dir):
    """Yield every trace event of every rank file, skipping JSON framing lines."""
    for fname in sorted(os.listdir(trace_dir)):
        if not fname.endswith(".json"):
            continue
        fpath = os.path.join(trace_dir, fname)
        with open(fpath) as f:
            for line in f:
                line = line.strip()
                if not line or line in ("[", "]", ","):
                    continue
                if line.endswith(","):
                    line = line[:-1]
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def parse_trace_dir(trace_dir):
    """Parse all rank trace files, return per-phase raw-tick durations."""
    events_by_phase = defaultdict(list)

    pending = {}  # (pid, tid, name) -> begin_ts
    for ev in iter_events(trace_dir):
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


def print_dfc_first_wait(trace_dir):
    """Report kernel-entry to first dispatch-wait completion on each AIC lane."""
    starts = {}
    ticks = []
    for event in iter_events(trace_dir):
        lane = event.get("tid", "")
        if not lane.startswith("aic "):
            continue
        key = (event.get("pid", ""), lane)
        name, phase = event.get("name"), event.get("ph")
        if name == "DFC_KERNEL_ALL":
            if phase == "B":
                starts[key] = event["ts"]
            elif phase == "E":
                starts.pop(key, None)
        elif name == "DFC_GMM1_WAIT" and phase == "E" and key in starts:
            ticks.append(event["ts"] - starts.pop(key))
    if ticks:
        print(f"  DFC_GMM1_FIRST_WAIT_END  raw={sum(ticks) / len(ticks):.0f} ticks  n={len(ticks)}")


def print_skew(trace_dir, tick_to_us):
    """Earliest begin per (lane kind, phase), offset from the earliest KERNEL_ALL.

    The ring starts every lane at its first record, so the first KERNEL_ALL of each lane is that
    lane's entry into the first recorded launch: the offsets are the intra-launch start skew
    between the vector lanes and the cube lanes.
    """
    first = {}
    for ev in iter_events(trace_dir):
        if ev.get("ph") != "B":
            continue
        name = ev.get("name", "")
        if name not in PHASES:
            continue
        tid = ev.get("tid", "")
        kind = "AIC" if tid.startswith("aic") else "AIV"
        key = (kind, name)
        ts = ev["ts"]
        if key not in first or ts < first[key][0]:
            first[key] = (ts, tid)

    kernels = [v[0] for (k, n), v in first.items() if n == "DFC_KERNEL_ALL"]
    if not kernels:
        return
    t0 = min(kernels)
    print(f"  {'lane phase':<26s} {'start(us)':>10s}  earliest lane")
    for kind in ("AIV", "AIC"):
        for name in PHASES:
            v = first.get((kind, name))
            if v is None:
                continue
            print(f"  {kind + ' ' + name:<26s} {(v[0] - t0) * tick_to_us:10.2f}  {v[1]}")


def print_values(trace_dir, tick_to_us):
    """Per-rank LINE_NO values plus each lane's marker rate.

    Args are (lineNo, tag, values...): the LANE dump stores its line number as the first attribute.
    Tag 1 = plan shape (listLen, foreign, maxOutputSize), 2 = foreign weight copies and 3 = foreign
    token pulls, both as (count, sum cycles, worst cycles, bytes). Cycle sums are raw
    GetSystemCycle deltas, so they convert with tick_to_us / ZBAL_CYCLE_UNIT (1000).
    """
    per_rank = defaultdict(lambda: defaultdict(list))  # pid -> tag -> value tuples of each launch
    begins = defaultdict(int)                          # (pid, tid) -> phase begin count
    kernel = defaultdict(int)                          # (pid, tid) -> KERNEL_ALL begin count
    for ev in iter_events(trace_dir):
        name = ev.get("name", "")
        pid = ev.get("pid", "")
        if name == "LINE_NO":
            args = ev.get("args")
            if args and len(args) >= 2:
                vals = tuple(args.values())
                per_rank[pid][vals[1]].append(vals[2:])
            continue
        if ev.get("ph") != "B" or name not in PHASES:
            continue
        lane = (pid, ev.get("tid", ""))
        begins[lane] += 1
        if name == "DFC_KERNEL_ALL":
            kernel[lane] += 1

    if not per_rank:
        print("  LINE_NO  (no values recorded)")
        return

    def to_us(cycles):
        return cycles * tick_to_us / 1000.0

    def med(values):
        ordered = sorted(values)
        return ordered[len(ordered) // 2] if ordered else 0

    for pid in sorted(per_rank):
        print(f"  {pid}:")
        for tag in sorted(per_rank[pid]):
            rows = per_rank[pid][tag]
            if tag == 1 and rows and len(rows[0]) >= 3:
                list_len, foreign, max_out = rows[0][0], rows[0][1], rows[0][2]
                print(f"    plan   listLen={list_len} foreign={foreign} maxOut={max_out}"
                      f"  (x{len(rows)} launches)")
            elif tag in (2, 3) and rows and len(rows[0]) >= 4:
                what = "weight" if tag == 2 else "token "
                cnt = med([r[0] for r in rows])
                total = med([r[1] for r in rows])
                worst = max(r[2] for r in rows)
                nbytes = rows[0][3]
                avg = to_us(total) / cnt if cnt else 0.0
                print(f"    {what} cnt={cnt} total={to_us(total):9.1f}us worst={to_us(worst):8.1f}us"
                      f" avg={avg:7.1f}us bytes={nbytes / 2**20:7.1f}MiB  (x{len(rows)} launches)")
            elif tag == 4 and rows and len(rows[0]) >= 4:
                pub = med([r[0] for r in rows])
                sync = med([r[1] for r in rows])
                drain = med([r[2] for r in rows])
                peer = med([r[3] for r in rows])
                print(f"    front  publish={to_us(pub):8.1f}us sync={to_us(sync):8.1f}us"
                      f" drain={to_us(drain):8.1f}us peerWait={to_us(peer):8.1f}us  (x{len(rows)} launches)")
            elif tag == 5 and rows and len(rows[0]) >= 3:
                barrier = med([r[0] for r in rows])
                cumsum = med([r[1] for r in rows])
                plan = med([r[2] for r in rows])
                print(f"    serial barrier={to_us(barrier):8.1f}us cumsum={to_us(cumsum):8.1f}us"
                      f" plan={to_us(plan):8.1f}us  (x{len(rows)} launches)")
            else:
                print(f"    tag={tag} rows={rows[:3]}  (x{len(rows)})")

    # Marker rate: per-lane record count over the launches that lane recorded, taken from the AIV
    # lane with the most records (the busiest one, which is what bounds the record budget).
    best = {}
    for (pid, tid), n in begins.items():
        if not tid.startswith("aiv"):
            continue
        launches = kernel.get((pid, tid), 0)
        if launches and (pid not in best or n > best[pid][1]):
            best[pid] = (tid, n, launches)
    for pid in sorted(best):
        tid, n, launches = best[pid]
        print(f"    markers {pid}/{tid}: begins={n} launches={launches} -> {n / launches:.1f} per lane-launch")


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
    parser.add_argument("--skew", action="store_true",
                        help="Also print each lane kind's first start offset from the earliest KERNEL_ALL")
    parser.add_argument("--values", action="store_true",
                        help="Also print the LINE_NO value channel (ZBAL_PROF_DUMP_LANE args)")
    parser.add_argument("--dfc-first-wait", action="store_true",
                        help="Report the first dispatch-wait completion relative to AIC kernel entry")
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

        if args.skew:
            print(f"  {'─'*65}")
            print_skew(trace_dir, tick_to_us)
        if args.values:
            print(f"  {'─'*65}")
            print_values(trace_dir, tick_to_us)
        if args.dfc_first_wait:
            print_dfc_first_wait(trace_dir)


if __name__ == "__main__":
    main()
