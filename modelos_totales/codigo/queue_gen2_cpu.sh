#!/usr/bin/env bash
PY="D:/NOTAS/PUCP-lab/.venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8
run(){ echo "=== $(date +%H:%M) $*"; "$PY" gbdt.py "$@" 2>&1 | grep -E "^\[|Error|error" ; }
run --id G01_lgbm_px384 --notes "base"
run --id G02_lgbm_px384_tau30 --tau 30 --notes "recency 30d"
echo "=== done $(date +%H:%M)"
