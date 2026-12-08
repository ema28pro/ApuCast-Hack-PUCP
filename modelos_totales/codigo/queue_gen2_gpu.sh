#!/usr/bin/env bash
PY="D:/NOTAS/PUCP-lab/.venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8
run(){ echo "=== $(date +%H:%M) $*"; "$PY" cnn.py "$@" 2>&1 | grep -E "^\[|Error|error" ; }
run --id C01_unet_w48_win6 --notes "base"
run --id C02_unet_w48_win6_tau30 --tau 30 --notes "recency 30d"
run --id C03_unet_w48_win6_tau15 --tau 15 --notes "recency 15d"
run --id C04_unet_w64_win6 --width 64 --notes "wider"
run --id C05_unet_w48_win12 --window=-12,-6,-3,-1,0,1,3,6,12 --notes "wider time window"
run --id C06_unet_w48_win6_reg --drop 0.1 --wd 1e-3 --notes "dropout+wd"
echo "=== done $(date +%H:%M)"
