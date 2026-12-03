# DFC GMM2 to Combine synchronization

All DFC routes publish GMM2 completion through the existing per-AIC workspace
progress slots. This includes prefill, decode, INT8, MX FP8, W4A8, shared experts
and W2 offload. GMM2 to Combine no longer uses its hardware flag bank or reverse
acknowledgments. Dispatch retains its existing relay and hardware bank, including
its ID mapping; other pipeline boundaries retain their existing synchronization.

Each AIC drains FIX before publishing `group + 1` in its own 64-byte slot. Every
AIC publishes every group, including groups where it owns no output tile. Shared
GMM2 publishes one additional round after the routed groups. Workspace slots are
cleared before the dispatch-start release on every launch.

Each Combine lane waits until every AIC slot reaches the requested round. Reads
invalidate the flag cache line. Within a scan, only the current lagging slot is
polled; slots already observed at or above the target need no further reads for
that wait. The minimum observed progress is cached per lane, so a producer lead
can cover several subsequent groups without another scan. No extra workspace or
per-core consumer array is allocated.

The producer does not wait for acknowledgment, removing the GMM2 reverse-credit
dependency on delayed Combine or W4A8 weight preparation. This does not replace
the SwiGLU chunk gates that protect aliased workspace, W4A8 weight lifetime waits,
W2 arrival waits, or cross-rank completion. FIX drains and existing output cache
bypass settings must remain in place. Overlapping calls sharing one Buffer are
outside this change's scope.

## Acceptance on an Ascend host

Source CANN and install each wheel in turn. Use the same idle cards, software
stack, clock settings and environment for both runs. The runner requires Linux
and at least two cards. It creates a new output directory and records individual
case logs. A timeout terminates the case's process group and fails the suite.

From the repository root, first record the old wheel's performance:

```bash
python3 app/zbal/test/python/deepep/run_dfc_sync_acceptance.py \
    --chip A5 --devices 0,1,2,3 --suite performance --out /tmp/dfc-sync-before
```

After installing the new wheel, run correctness and performance acceptance:

```bash
python3 app/zbal/test/python/deepep/run_dfc_sync_acceptance.py \
    --chip A5 --devices 0,1,2,3 --out /tmp/dfc-sync-after \
    --baseline /tmp/dfc-sync-before/results.json
```

Use `--chip A3` for INT8-only coverage. Correctness cases cover 1, 14, 15, 16, 30,
31, 32 and 144 groups per rank (including more than the former nine-stripe,
15-round acknowledgment cycle), sparse and populated routing, balance, shared
experts, and A5 W2 offload and W4A8 graph replay. Every rank must report an exact output
and token-count pass. Exact cases use small shapes to bound memory consumption;
performance shapes default to hidden 7168 and FFN 4096 and can be overridden.

Performance cases cover prefill with balance on/off at 32 and 512 tokens, plus
32-token decode, for every supported quantization flavor. The result is the
median of three independent measurements, each with 10 warmups and 50 measured
launches, using the harness's cross-rank `max_us` metric. Every case must stay
within the configured regression tolerance (default 3%, `--max-regression 0` for
no measured increase). A failed case is not hidden by averaging across shapes.
Without `--baseline`, the runner only records timings and does not certify
performance. GM polling may cost more for short workloads than a hardware wait;
performance acceptance must be completed on the target hardware before release.
