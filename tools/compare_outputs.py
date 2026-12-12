#!/usr/bin/env python3
import argparse
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--dtype", default=None,
                    help="interpret files as this numpy dtype for diagnostics (e.g. float32)")
    ap.add_argument("--atol", type=float, default=None,
                    help="also report whether outputs match within this absolute tolerance")
    args = ap.parse_args()

    a = np.fromfile(args.a, dtype=np.uint8)
    b = np.fromfile(args.b, dtype=np.uint8)

    if a.size != b.size:
        print(f"DIFFERENT: sizes differ ({a.size} vs {b.size} bytes)")
        sys.exit(1)

    diff = np.nonzero(a != b)[0]
    if diff.size == 0:
        print(f"IDENTICAL: {a.size} bytes bit-for-bit equal")
        sys.exit(0)

    print(f"DIFFERENT: {diff.size} of {a.size} bytes differ; first at byte offset {diff[0]}")
    if args.dtype:
        dt = np.dtype(args.dtype)
        n = a.size // dt.itemsize
        x = np.frombuffer(a[: n * dt.itemsize].tobytes(), dtype=dt)
        y = np.frombuffer(b[: n * dt.itemsize].tobytes(), dtype=dt)
        nd = np.nonzero(x.view(np.uint8).reshape(n, -1) != y.view(np.uint8).reshape(n, -1))[0]
        nd = np.unique(nd)
        print(f"  {nd.size} of {n} {args.dtype} elements differ; first at element {nd[0]}")
        if np.issubdtype(dt, np.floating):
            err = np.abs(x.astype(np.float64) - y.astype(np.float64))
            print(f"  max abs diff = {np.nanmax(err):.3e}")
            if args.atol is not None:
                print(f"  within atol={args.atol}: {bool(np.all(err <= args.atol))}")
    sys.exit(1)


if __name__ == "__main__":
    main()
