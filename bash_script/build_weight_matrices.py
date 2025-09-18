#!/usr/bin/env python3
# build_weight_matrices.py
# Usage examples:
#   python3 build_weight_matrices.py --size 7
#   python3 build_weight_matrices.py --size 8 --mode range
#   python3 build_weight_matrices.py --wvalues before_delete_WValues.csv \
#           --wrow before_delete_WRowIdxCOO.csv --wcol before_delete_WColIdx.csv
#
# Outputs: adjacency_<N>x<N>.csv , adjacency_<N>x<N>.png

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

def load_vec_float(path: Path) -> np.ndarray:
    vals = []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        for r in reader:
            if not r:
                continue
            try:
                vals.append(float(r[0]))
            except ValueError:
                continue
    return np.array(vals, dtype=np.float32)

def load_vec_int(path: Path) -> np.ndarray:
    vals = []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        for r in reader:
            if not r:
                continue
            try:
                vals.append(int(float(r[0])))
            except ValueError:
                continue
    return np.array(vals, dtype=np.int64)

def main():
    ap = argparse.ArgumentParser(description="Build a dense adjacency matrix from RayBNN COO weights.")
    ap.add_argument("--wvalues", default="before_delete_WValues.csv", help="CSV of W values (one per row).")
    ap.add_argument("--wrow",    default="before_delete_WRowIdxCOO.csv", help="CSV of COO row indices.")
    ap.add_argument("--wcol",    default="before_delete_WColIdx.csv",    help="CSV of COO col indices.")
    ap.add_argument("--size", type=int, default=7, help="Dense matrix size NxN to export.")
    ap.add_argument("--mode", choices=["compact", "range"], default="compact",
                    help="compact=remap first N unique indices used; range=use 0..N-1 directly.")
    args = ap.parse_args()

    p_val = Path(args.wvalues)
    p_row = Path(args.wrow)
    p_col = Path(args.wcol)

    if not (p_val.exists() and p_row.exists() and p_col.exists()):
        print("[error] missing one or more input CSV files.")
        print(f"  WValues: {p_val.exists()}  WRowIdxCOO: {p_row.exists()}  WColIdx: {p_col.exists()}")
        return

    W = load_vec_float(p_val)
    R = load_vec_int(p_row)
    C = load_vec_int(p_col)

    if not (len(W) == len(R) == len(C)):
        print(f"[error] length mismatch: len(W)={len(W)}, len(R)={len(R)}, len(C)={len(C)}")
        return

    N = int(args.size)
    A = np.zeros((N, N), dtype=np.float32)

    if args.mode == "compact":
        # Pick the first N unique indices appearing in (R ∪ C), preserve order of appearance
        seen = []
        for idx in list(R) + list(C):
            if idx not in seen:
                seen.append(idx)
            if len(seen) >= N:
                break
        if len(seen) < N:
            print(f"[warn] found only {len(seen)} unique indices in COO; matrix will be partially filled.")
            # pad with sequential indices (harmless)
            nxt = 0
            while len(seen) < N:
                if nxt not in seen:
                    seen.append(nxt)
                nxt += 1
        remap = {old: new for new, old in enumerate(seen)}
        for w, r, c in zip(W, R, C):
            if r in remap and c in remap:
                A[remap[r], remap[c]] += w  # sum duplicates if any
    else:
        # range: use 0..N-1 directly, ignore entries outside
        for w, r, c in zip(W, R, C):
            if 0 <= r < N and 0 <= c < N:
                A[r, c] += w

    out_csv = Path(f"adjacency_{N}x{N}.csv")
    np.savetxt(out_csv, A, delimiter=",", fmt="%.6f")
    print(f"[ok] wrote {out_csv}")

    # quick heatmap
    plt.figure()
    plt.imshow(A, aspect="equal")
    plt.title(f"Adjacency {N}x{N} ({args.mode})")
    plt.colorbar()
    plt.tight_layout()
    out_png = Path(f"adjacency_{N}x{N}.png")
    plt.savefig(out_png, dpi=160)
    print(f"[ok] wrote {out_png}")

if __name__ == "__main__":
    main()
