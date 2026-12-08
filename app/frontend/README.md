# ApuCast Frontend — React + Vite + MapLibre GL JS

Interfaz web minimalista de **ApuCast** (*Clima exacto para el campo*), diseñada para agricultores y usuarios rurales en la Cordillera Blanca (Áncash, Perú).

## URLs en producción

- **Frontend (Vercel):** https://apucast.vercel.app
- **Backend API (Render):** https://apucast-api.onrender.com
- **Backend Modelo (Render):** https://apucast-model.onrender.com

En producción, [vercel.json](vercel.json) redirige todas las llamadas de `/api/*` hacia `https://apucast-api.onrender.com/*` (same-origin, sin variables de entorno obligatorias).

## Desarrollo local

```bash
cd app/frontend
npm install
npm run dev
```

Si quieres apuntar el proxy local `/api` al backend en Render en lugar de `http://127.0.0.1:8000`:

```bash
# PowerShell
$env:VITE_API_PROXY_TARGET="https://apucast-api.onrender.com"
npm run dev
```

## Verificación y build

```bash
npx tsc --noEmit
npx vitest run
npm run build
```
