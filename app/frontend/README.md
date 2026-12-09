# ApuCast Frontend — React + Vite + MapLibre GL JS

Interfaz web minimalista de **ApuCast** (*Clima exacto para el campo*), diseñada para agricultores y comunidades rurales en la Cordillera Blanca (Áncash, Perú).

## URLs en producción

- **Frontend (Vercel):** https://apucast.vercel.app
- **Backend API (Render):** https://apucast-api.onrender.com
- **Backend Modelo (Render):** https://apucast-model.onrender.com

En producción, [vercel.json](vercel.json) redirige todas las llamadas de `/api/*` hacia `https://apucast-api.onrender.com/*` (same-origin, sin variables de entorno obligatorias).

## Funcionalidades clave

- **Mapa 2D/3D con 5 capas:** *Temp. + Viento* (por defecto), *Temperatura*, *Viento*, *Humedad* y *Riesgo agrícola*, con botón **`ⓘ`** explicando cómo se calcula cada capa y sus umbrales (SENAMHI, Beaufort, Hutton, NWS).
- **Panel compacto y minimizable:** tarjeta inferior derecha en PC y hoja compacta (~25% de alto) en móvil, con tira horaria de 4 tarjetas visibles + scroll suave y apertura automática al tocar cualquier zona del mapa.
- **Comparativa 3 km vs. 27 km (`ⓘ`):** gráfica SVG interactiva de 24 h comparando ApuCast 3 km contra GFS 27 km con `Δ °C` en vivo.
- **Boletín bilingüe Español + Quechua Ancashino:** lectura en voz alta (Web Speech API) y generación instantánea de tarjeta **PNG (`1080×1180`) + texto bilingüe** compartible en un toque a WhatsApp.
- **Cobertura en todo el Perú:** geolocalización con confirmación previa y respaldo automático con **Open-Meteo** fuera de Áncash.

## Desarrollo local

```bash
cd app/frontend
npm install
npm run dev
```

Abre `http://localhost:5173`. Si quieres apuntar el proxy local `/api` al backend desplegado en Render en lugar de `http://127.0.0.1:8000`:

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
