#!/usr/bin/env bash
PY="D:/NOTAS/PUCP-lab/.venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8
run(){ echo "=== $(date +%H:%M) $*"; "$PY" cnn.py "$@" 2>&1 | grep -E "^\[|Error|error" ; }
# wait for gen2 queue to free the GPU
while ! grep -q "=== done" "D:/NOTAS/PUCP-lab/gen2_gpu.log"; do sleep 20; done
# short schedule check (OneCycle anneals within 14 epochs) + seed diversity
run --id C10_unet_ep14_s0 --epochs 14 --seeds 0 --notes "short schedule 14 ep"
run --id C11_unet_ep14_s1 --epochs 14 --seeds 1 --notes "short schedule 14 ep, seed 1"
# final fits on all train -> test predictions (members of the ensemble)
run --id F01_unet_base_s0 --cuts none --final --epochs 14 --seeds 0 --notes "final fit all train"
run --id F02_unet_base_s1 --cuts none --final --epochs 14 --seeds 1 --notes "final fit all train"
run --id F03_unet_tau30_s0 --cuts none --final --epochs 14 --seeds 0 --tau 30 --notes "final fit all train, recency 30d"
run --id F04_unet_w64_s0 --cuts none --final --epochs 14 --seeds 0 --width 64 --notes "final fit all train, wider"
run --id F05_unet_win12_s0 --cuts none --final --epochs 14 --seeds 0 --window=-12,-6,-3,-1,0,1,3,6,12 --notes "final fit all train, window 12"
echo "=== done $(date +%H:%M)"
