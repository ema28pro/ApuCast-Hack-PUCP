#!/usr/bin/env bash
PY="D:/NOTAS/PUCP-lab/.venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8
run(){ echo "=== $(date +%H:%M) $*"; "$PY" cnn.py "$@" 2>&1 | grep -E "^\[|Error|error" ; }
run --id C07_unet_base_O1O2 --cuts O1,O2 --notes "C01 config on cuts O1,O2 (team protocol comparison)"
run --id C08_unet_ctx --ctx --notes "global raw-GFS context encoder (FiLM)"
run --id C09_unet_ctx_tau30 --ctx --tau 30 --notes "ctx + recency 30d"
echo "=== done $(date +%H:%M)"
