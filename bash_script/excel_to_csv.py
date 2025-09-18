#!/usr/bin/env python3
# excel_to_csv.py
#
# Usage:
#   python3 excel_to_csv.py --input points.xlsx --output /path/to/out.csv
#   # optional: specify sheet by name or index
#   python3 excel_to_csv.py --input points.xlsx --output out.csv --sheet "Sheet1"
#   python3 excel_to_csv.py --input points.xlsx --output out.csv --sheet-index 0
#
# Notes:
# - Charts/shapes in Excel are not loaded by pandas, so the CSV will only contain tabular cells.
# - If you pass a CSV as --input, this script just re-saves/normalizes it.

import argparse
import os
import sys
import pandas as pd

def parse_args():
    ap = argparse.ArgumentParser(description="Convert Excel (.xlsx/.xls) to CSV")
    ap.add_argument("--input",  "-i", required=True, help="Source Excel/CSV file path")
    ap.add_argument("--output", "-o", required=True, help="Output CSV file path")
    ap.add_argument("--sheet",        default=None, help="Excel sheet name (optional)")
    ap.add_argument("--sheet-index",  type=int, default=None, help="Excel sheet index (0-based, optional)")
    ap.add_argument("--encoding",     default="utf-8", help="Output CSV encoding (default: utf-8)")
    ap.add_argument("--sep",          default=",", help="CSV separator (default: ,)")
    ap.add_argument("--na",           default="", help="NA placeholder in CSV (default: empty)")
    ap.add_argument("--keep-header",  action="store_true", help="Keep header row (default: keep).")
    return ap.parse_args()

def main():
    args = parse_args()
    in_path  = args.input
    out_path = args.output

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    ext = os.path.splitext(in_path)[1].lower()

    try:
        if ext in [".xlsx", ".xls"]:
            # Choose sheet
            sheet = None
            if args.sheet is not None and args.sheet_index is not None:
                print("[warn] Both --sheet and --sheet-index provided; using --sheet.", file=sys.stderr)
                sheet = args.sheet
            elif args.sheet is not None:
                sheet = args.sheet
            elif args.sheet_index is not None:
                sheet = args.sheet_index
            else:
                sheet = 0  # default first sheet

            # Read excel
            df = pd.read_excel(in_path, sheet_name=sheet, engine="openpyxl")
        elif ext == ".csv":
            # Already CSV: normalize via pandas
            df = pd.read_csv(in_path)
        else:
            print(f"[error] Unsupported input extension: {ext}. Use .xlsx, .xls, or .csv", file=sys.stderr)
            sys.exit(2)

        # Write CSV
        df.to_csv(out_path, index=False, sep=args.sep, na_rep=args.na, encoding=args.encoding)
        print(f"[ok] Wrote CSV -> {out_path}")

    except Exception as e:
        print(f"[error] Failed: {e}", file=sys.stderr)
        sys.exit(3)

if __name__ == "__main__":
    main()
