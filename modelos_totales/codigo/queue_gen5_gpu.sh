#!/usr/bin/env bash
# gen5: regularized config (best O3 single, C06) with a 14-epoch OneCycle schedule, then final fits with weights
PY="D:/NOTAS/PUCP-lab/.venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8
run(){ echo "=== $(date +%H:%M) $*"; "$PY" cnn.py "$@" 2>&1 | grep -E "^\[|Error|error" ; }
REG="--drop 0.1 --wd 1e-3 --epochs 14"
W12="--window=-12,-6,-3,-1,0,1,3,6,12"
# O3 validation of the exact configs used in the final ensemble (gives OOF for weights/estimates)
run --id C10_unet_reg_ep14 $REG --notes "C06 config, 14-epoch schedule"
run --id C12_unet_ctx_reg_ep14 $REG --ctx --notes "ctx + reg, 14 ep"
run --id C13_unet_win12_reg_ep14 $REG $W12 --notes "window 12 + reg, 14 ep"
# final fits on all train -> test predictions + weights (.pt per seed)
run --id F01_unet_reg --cuts none --final $REG --seeds 0,1,2 --notes "final: C10 config, 3 seeds"
run --id F02_unet_ctx_reg --cuts none --final $REG --ctx --seeds 0,1 --notes "final: C12 config, 2 seeds"
run --id F03_unet_win12_reg --cuts none --final $REG $W12 --seeds 0,1 --notes "final: C13 config, 2 seeds"
echo "=== done $(date +%H:%M)"
