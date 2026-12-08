#!/usr/bin/env bash
# gen7: two more ensemble members (C01 base and C08 ctx configs) + O1/O2 of the ctx config
PY="D:/NOTAS/PUCP-lab/.venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8
run(){ echo "=== $(date +%H:%M) $*"; "$PY" cnn.py "$@" 2>&1 | grep -E "^\[|Error|error" ; }
while ! grep -q "=== done" "D:/NOTAS/PUCP-lab/gen6_gpu.log" 2>/dev/null; do sleep 20; done
run --id F04_unet_base --cuts none --final --epochs 14 --seeds 0,1 --notes "final: C01 config, 2 seeds"
run --id F05_unet_ctx --cuts none --final --epochs 14 --ctx --seeds 0,1 --notes "final: C08 config, 2 seeds"
run --id C17_unet_ctx_O1O2 --cuts O1,O2 --ctx --notes "C08 config on O1,O2"
echo "=== done $(date +%H:%M)"
