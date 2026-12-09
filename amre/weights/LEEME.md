# Pesos (PyTorch, solo el modelo EMA final de cada semilla)
Cada `seedK.pt` guarda `{ema, config, norm, id, code_version}`; `norm` trae la normalizacion usada. 14 redes (256 MB en total).
Los modelos de kernel no tienen pesos: se ajustan al vuelo con `train.npz` (ver `scripts/amre_train.py`).
Se cargan con `torch.load(ruta, weights_only=False)` (archivos propios, no de terceros).
