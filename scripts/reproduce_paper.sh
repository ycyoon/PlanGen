#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
  PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
else
  PYTHON_BIN="${PYTHON_BIN:-python}"
fi
export PYTHONPATH="${PYTHONPATH:-}:$ROOT_DIR"
SEED=71
ONLY=all
MODE=reference
HARD_BUNDLE=""
HARD_SUMMARY=""
RETRAIN_SUMMARY=""
RETRAIN_TOL_SCALE="1.0"
OUT_DIR="runs/reference_check"
REPORT_PATH=""
CONFIRM_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --only) ONLY="$2"; shift 2 ;;
    --hard-bundle) HARD_BUNDLE="$2"; shift 2 ;;
    --hard-summary) HARD_SUMMARY="$2"; shift 2 ;;
    --retrain-summary) RETRAIN_SUMMARY="$2"; shift 2 ;;
    --retrain-tol-scale) RETRAIN_TOL_SCALE="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --report-path) REPORT_PATH="$2"; shift 2 ;;
    --) shift; CONFIRM_ARGS+=("$@"); break ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
mkdir -p "$OUT_DIR"
if [[ "$MODE" == "confirm" ]]; then
  if [[ -z "$REPORT_PATH" ]]; then
    REPORT_PATH="$OUT_DIR/report.md"
  fi
  echo "NOTE: this runs the vendored hard confirm harness; pass harness-specific args after --."
  "$PYTHON_BIN" "$ROOT_DIR/scripts/run_hard_confirm_vendored.py" --out-dir "$OUT_DIR" --report-path "$REPORT_PATH" "${CONFIRM_ARGS[@]}"
  exit $?
fi
echo "NOTE: this checks released reference numbers; use scripts/train_harder_level.py for actual Torch training."
ARGS=(--mode "$MODE" --seed "$SEED" --only "$ONLY" --out-dir "$OUT_DIR")
if [[ -n "$HARD_BUNDLE" ]]; then
  ARGS+=(--hard-bundle "$HARD_BUNDLE")
fi
if [[ -n "$HARD_SUMMARY" ]]; then
  ARGS+=(--hard-summary "$HARD_SUMMARY")
fi
if [[ -n "$RETRAIN_SUMMARY" ]]; then
  ARGS+=(--retrain-summary "$RETRAIN_SUMMARY")
fi
if [[ -n "$RETRAIN_TOL_SCALE" ]]; then
  ARGS+=(--retrain-tol-scale "$RETRAIN_TOL_SCALE")
fi
"$PYTHON_BIN" "$ROOT_DIR/scripts/reproduce_paper.py" "${ARGS[@]}"
