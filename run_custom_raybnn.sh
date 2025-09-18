#!/bin/bash
set -euo pipefail
pip install scikit-learn matplotlib pandas openpyxl
apt update
apt install wget git curl git-lfs


#############################
# Set up Parameters
#############################
SRC_FILE="${1:-}"
if [[ -z "$SRC_FILE" ]]; then
  echo "Usage: $0 <input.xlsx|csv>"
  exit 1
fi

WORKDIR="${WORKDIR:-.}"                 # RayBNN path
DROP_LAST="${DROP_LAST:-2}"             # remove last 2 columns
Z_MODE="${Z_MODE:-random}"              # random | zero | cmd:/path/to/gen
OUT_CSV="${OUT_CSV:-clean_neuron_xyz_random.csv}"
MATRIX_N="${MATRIX_N:-7}"               # matrix size: 7x7

STEP1_CSV="${WORKDIR}/_step1.csv"       # Excel->CSV
STEP2_CSV="${WORKDIR}/_step2_xy.csv"    # keep on x,y
STEP3_CSV="${WORKDIR}/_step3_xyz.csv"   # add z coord for CSV
DENSE_OUT="${WORKDIR}/dense_matrix.csv" # matrix by weights

#############################
# Tranform Excel to CSV
#############################
echo "==[1/5] Excel -> CSV =="
python3 excel_to_csv.py \
  --input  "$SRC_FILE" \
  --output "$STEP1_CSV"

#############################
# Preprocess data
#############################
echo "==[2/5] Preprocess (keep X,Y; drop trailing rows) =="
python3 preprocess_xy.py \
  --input     "$STEP1_CSV" \
  --output    "$STEP2_CSV" \
  --drop-last "$DROP_LAST"

echo "==[3/5] Add Z column =="
python3 add_z.py \
  --input  "$STEP2_CSV" \
  --output "$STEP3_CSV" \
  --mode   "$Z_MODE"

#############################
# Train RayBNN model
#############################
echo "==[4/5] Prepare dataset and run RayBNN =="
cp -f "$STEP3_CSV" "$OUT_CSV"
export RAYBNN_NEURON_CSV="$OUT_CSV"
echo "RAYBNN_NEURON_CSV=$RAYBNN_NEURON_CSV"
RUSTFLAGS="-Awarnings" cargo run --example figure3b

#############################
# Build matrix by weights
#############################
echo "==[5/5] COO -> Dense matrix (optionally crop to ${MATRIX_N}x${MATRIX_N}) =="
python3 coo_to_dense.py \
  --row    "before_delete_WRowIdxCOO.csv" \
  --col    "before_delete_WColIdx.csv" \
  --val    "before_delete_WValues.csv" \
  --output "$DENSE_OUT" \
  --n      "$MATRIX_N"

echo "[OK] Done."
echo " - Final dataset CSV: $OUT_CSV"
echo " - Dense matrix CSV:  $DENSE_OUT"