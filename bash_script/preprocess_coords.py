#!/usr/bin/env python3
# preprocess_coords.py
# Usage examples:
#   python3 preprocess_coords.py input.csv
#   python3 preprocess_coords.py input.csv --z-mode zero
#   python3 preprocess_coords.py input.csv --z-mode random --seed 42
#   python3 preprocess_coords.py input.csv --z-mode from-file --z-file z_values.txt
#
# Output: ./neuron_xyz_clean.csv  (columns: X,Y,Z)

import argparse
import csv
import random
import sys
from pathlib import Path

def main():
    ap = argparse.ArgumentParser(description="Drop last two columns, keep first two as X,Y, and add Z.")
    ap.add_argument("src", help="Input CSV produced from Excel")
    ap.add_argument("--z-mode", choices=["zero", "random", "from-file"], default="zero",
                    help="How to create Z column (default: zero).")
    ap.add_argument("--z-file", help="Text/CSV with one Z value per row (used only with --z-mode from-file).")
    ap.add_argument("--seed", type=int, default=None, help="Seed for --z-mode random.")
    args = ap.parse_args()

    src = Path(args.src)
    if not src.exists():
        print(f"[error] file not found: {src}", file=sys.stderr)
        sys.exit(1)

    rows = []
    with src.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        for r in reader:
            # skip empty lines
            if not r or all(c.strip()=="" for c in r):
                continue
            rows.append(r)

    if not rows:
        print("[error] empty CSV.", file=sys.stderr)
        sys.exit(1)

    # Convert to numbers where possible; we only need first two columns finally.
    cleaned_xy = []
    for r in rows:
        # keep first two columns as X, Y
        if len(r) < 2:
            continue
        try:
            x = float(r[0])
            y = float(r[1])
        except ValueError:
            # skip header or non-numeric rows
            continue
        cleaned_xy.append((x, y))

    if not cleaned_xy:
        print("[error] no numeric X,Y rows found.", file=sys.stderr)
        sys.exit(1)

    # Build Z
    if args.z_mode == "zero":
        Z = [0.0] * len(cleaned_xy)
    elif args.z_mode == "random":
        if args.seed is not None:
            random.seed(args.seed)
        Z = [random.uniform(-1.0, 1.0) for _ in cleaned_xy]
    else:
        # from-file
        if not args.z_file:
            print("[error] --z-file is required for --z-mode from-file", file=sys.stderr)
            sys.exit(1)
        zpath = Path(args.z_file)
        if not zpath.exists():
            print(f"[error] z-file not found: {zpath}", file=sys.stderr)
            sys.exit(1)
        z_vals = []
        with zpath.open("r", newline="", encoding="utf-8-sig") as fz:
            reader = csv.reader(fz)
            for r in reader:
                if not r:
                    continue
                try:
                    z_vals.append(float(r[0]))
                except ValueError:
                    continue
        if len(z_vals) < len(cleaned_xy):
            print(f"[warn] Z file has fewer rows ({len(z_vals)}) than XY ({len(cleaned_xy)}). Repeating last Z.")
            last = z_vals[-1] if z_vals else 0.0
            while len(z_vals) < len(cleaned_xy):
                z_vals.append(last)
        Z = z_vals[:len(cleaned_xy)]

    out_path = Path("neuron_xyz_clean.csv")
    with out_path.open("w", newline="", encoding="utf-8") as fo:
        w = csv.writer(fo)
        # no header (raybnn expects raw numbers)
        for (x, y), z in zip(cleaned_xy, Z):
            w.writerow([x, y, z])

    print(f"[ok] wrote {out_path} with {len(cleaned_xy)} rows (X,Y,Z).")

if __name__ == "__main__":
    main()
