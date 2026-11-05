#!/usr/bin/env python3
"""Restore a missing per-SoC binary index in an installed deep_ep package.

Every hwcomputing op resolves through
``<site>/vendors/hwcomputing/op_impl/ai_core/tbe/kernel/config/<soc>/binary_info_config.json``.
Some deep_ep builds ship the A5 (ascend950) kernels but not that index, and then
the first hwcomputing op dies with:

    EZ1009 ... Failed to execute operator DispatchLayout_0. Reason:
    1.SoC version ascend950 verification failed. This SoC is not configured
      through the AddConfig API of the OpDef class.
    2.The binary_info_config.json file ... fails to be loaded ...

The index is a pure packaging artifact, so it can be taken from another wheel
built for the same SoC. This script verifies that every ``binPath``/``jsonPath``
the candidate index lists exists in the installed tree before writing it, which
rejects a wheel from a different commit instead of mis-indexing the package.

Usage:
    python3 deepep_soc_index_fix.py --wheel <deep_ep-*.whl> [--soc ascend950] [-n]
"""

import argparse
import json
import os
import sys
import zipfile

INDEX_SUFFIX = "op_impl/ai_core/tbe/kernel/config/{soc}/binary_info_config.json"
KERNEL_SUFFIX = "op_impl/ai_core/tbe/kernel"


def installed_kernel_root(soc):
    import deep_ep

    return os.path.join(os.path.dirname(deep_ep.__file__), "vendors", "hwcomputing", KERNEL_SUFFIX)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wheel", required=True, help="deep_ep wheel that ships the missing index")
    parser.add_argument("--soc", default="ascend950", help="SoC directory name, default ascend950")
    parser.add_argument("-n", "--dry-run", action="store_true", help="verify only, do not write")
    args = parser.parse_args()

    member = INDEX_SUFFIX.format(soc=args.soc)
    with zipfile.ZipFile(args.wheel) as zf:
        names = [n for n in zf.namelist() if n.endswith(member)]
        if not names:
            print(f"FAIL no '{member}' inside {args.wheel}", flush=True)
            return 1
        data = zf.read(names[0])
    index = json.loads(data)
    print(f"INDEX {names[0]} ops={len(index)} bytes={len(data)}", flush=True)

    root = installed_kernel_root(args.soc)
    missing = []
    for op, entry in index.items():
        for binary in entry.get("binaryList", []):
            for key in ("binPath", "jsonPath"):
                path = os.path.join(root, binary.get(key, ""))
                if not os.path.exists(path):
                    missing.append(path)
    if missing:
        print(f"FAIL installed tree does not match this index, missing={len(missing)}", flush=True)
        for path in missing[:5]:
            print(f"MISS {path}", flush=True)
        print("Refusing to write: pick a wheel built from the installed commit.", flush=True)
        return 1
    print(f"OK all {sum(len(e.get('binaryList', [])) for e in index.values())} binaries present under {root}",
          flush=True)

    dst = os.path.join(root, "config", args.soc, "binary_info_config.json")
    if args.dry_run:
        print(f"DRY_RUN would write {dst}", flush=True)
        return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "wb") as fh:
        fh.write(data)
    print(f"WROTE {dst} bytes={os.path.getsize(dst)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
