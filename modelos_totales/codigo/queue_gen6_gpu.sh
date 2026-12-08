#!/usr/bin/env bash
# gen6: O1/O2 validation of the final-ensemble configs -> 3-cut backtest (team protocol, maps to public +0.040)
PY="D:/NOTAS/PUCP-lab/.venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8
run(){ echo "=== $(date +%H:%M) $*"; "$PY" cnn.py "$@" 2>&1 | grep -E "^\[|Error|error" ; }
while ! grep -q "=== done" "D:/NOTAS/PUCP-lab/gen5_gpu.log"; do sleep 20; done
REG="--drop 0.1 --wd 1e-3 --epochs 14"
W12="--window=-12,-6,-3,-1,0,1,3,6,12"
run --id C14_unet_reg_ep14_O1O2 --cuts O1,O2 $REG --notes "C10 config on O1,O2"
run --id C15_unet_ctx_reg_ep14_O1O2 --cuts O1,O2 $REG --ctx --notes "C12 config on O1,O2"
run --id C16_unet_win12_reg_ep14_O1O2 --cuts O1,O2 $REG $W12 --notes "C13 config on O1,O2"
echo "=== done $(date +%H:%M)"
