import type { AlertItemDTO, PointForecastDTO } from "../types/api";

export type BulletinLang = "es" | "qu";

export interface QuechuaAlertText {
  title: string;
  action: string;
  spokenText: string;
}

/**
 * Traduce la alerta meteorológica al Quechua Ancashino (variedad Callejón de Huaylas)
 * con vocabulario agrícola real: qasa (helada), sinchi wayra (viento fuerte),
 * rancha qishay (tizón tardío), puyu (neblina), tsapay (proteger), -tsu (negación ancashina).
 */
export function translateAlertToQuechua(
  alert: AlertItemDTO,
  locationName: string,
  tempC: number,
  windKmh: number,
  rhPct: number,
): QuechuaAlertText {
  const t = Math.round(tempC);
  const w = Math.round(windKmh);
  const rh = Math.round(rhPct);

  if (alert.type === "frost") {
    if (alert.level === "extreme" || alert.level === "high") {
      return {
        title: "Qasa shamuykan — Allapa alalaq",
        action:
          "Papa muruykita tsapay, yakuta qarpay o qushnita ruray tuta. Uywakunatapis qutuy.",
        spokenText: `Chakrakunapaq willakuy ${locationName} markapi. Qasa shamuykan, allapa alalaq, ${t} grados. Papa muruykita tsapay, yakuta qarpay o qushnita ruray tuta.`,
      };
    }
    return {
      title: "Alalaq tuta — Qasa kanman",
      action:
        "Tuta allapa chirinqa. Papa muruykita qaway, qasa mana rupananpaq tsapay.",
      spokenText: `Willakuy ${locationName} markapi. Alalaq tuta kanqa, ${t} grados. Papa muruykita qaway, qasa mana rupananpaq tsapay.`,
    };
  }

  if (alert.type === "wind") {
    return {
      title: "Sinchi wayra shamuykan",
      action:
        "Ama hampita chaqchuytsu, wayram apanqa. Qata ruraykunata allilla watay.",
      spokenText: `Willakuy ${locationName} markapi. Sinchi wayra shamuykan, ${w} kilometro hora. Ama hampita chaqchuytsu, wayram apanqa.`,
    };
  }

  if (alert.type === "fog") {
    const mentionsRancha =
      alert.title.toLowerCase().includes("rancha") ||
      alert.action.toLowerCase().includes("rancha") ||
      alert.detail.toLowerCase().includes("rancha");
    if (mentionsRancha) {
      return {
        title: "Allapa uqu — Rancha qishay kanman",
        action:
          "Puyuwan allapa uqu kan. Papaykita rikapay rancha qishay mana yaykunanpaq.",
        spokenText: `Willakuy ${locationName} markapi. Allapa uqu kan, ${rh} porciento. Papaykita rikapay rancha qishay mana yaykunanpaq.`,
      };
    }
    return {
      title: "Sinchi puyu — Nani rikarinchu",
      action:
        "Allapa puyu kan, nani mana alli rikarinchu. Allilla ayway chakraman.",
      spokenText: `Willakuy ${locationName} markapi. Sinchi puyu kan, nani mana alli rikarinchu. Allilla ayway.`,
    };
  }

  if (alert.type === "safe") {
    return {
      title: "Alli punchaw — Chakrapaq allim",
      action:
        "Mana qasa ni sinchi wayra kantsu. Allim chakrata ruranapaq hinaspa hampinapaq.",
      spokenText: `Alli punchaw ${locationName} markapi. ${t} grados, wayra ${w} kilometro hora. Mana qasa ni sinchi wayra kantsu, allim chakrata ruranapaq.`,
    };
  }

  return {
    title: "Chakrakunapaq willakuy",
    action: "Chakraykita rikapay hinaspa uywakunata tsapay.",
    spokenText: `Willakuy ${locationName} markapi. ${t} grados, wayra ${w} kilometro hora. Chakraykita rikapay.`,
  };
}

export function buildSpanishSpokenText(
  alert: AlertItemDTO,
  locationName: string,
  tempC: number,
  windKmh: number,
  rhPct: number,
): string {
  const t = Math.round(tempC);
  const w = Math.round(windKmh);
  const rh = Math.round(rhPct);
  return `Boletín ApuCast para ${locationName}. Temperatura actual ${t} grados, viento ${w} kilómetros por hora, humedad ${rh} por ciento. ${alert.title}. ${alert.action}`;
}

export function buildWhatsAppText(point: PointForecastDTO, hourIndex: number): string {
  const h = point.hourly[hourIndex] ?? point.hourly[0];
  const mainAlert = point.alerts[0];
  const timeLabel = hourIndex === 0 ? "Ahora" : h.timestamp_lima;
  const t = Math.round(h.temp_c);
  const feels = Math.round(h.feels_like_c);
  const w = Math.round(h.wind_kmh);
  const rh = Math.round(h.rh_pct);

  const lines: string[] = [
    `🏔️ *ApuCast · Boletín del Campo (3 km)*`,
    `📍 *${point.nearest_landmark}* · ${timeLabel} (Hora Perú)`,
    `🌡️ Temp: *${t}°C* (Sens. ${feels}°C) · 💨 Viento: *${w} km/h* · 💧 Hum: *${rh}%*`,
  ];

  if (mainAlert) {
    const qu = translateAlertToQuechua(mainAlert, point.nearest_landmark, h.temp_c, h.wind_kmh, h.rh_pct);
    lines.push(
      ``,
      `🇵🇪 *Español:* ${mainAlert.title}`,
      `${mainAlert.action}`,
      ``,
      `🌾 *Quechua Ancashino:* ${qu.title}`,
      `${qu.action}`,
    );
  }

  lines.push(``, `🔗 Ver mapa en vivo: https://apucast.vercel.app`);
  return lines.join("\n");
}

/**
 * Reproduce el boletín en voz alta usando Web Speech API (cero costo, funciona offline).
 */
export function speakBulletin(
  text: string,
  lang: BulletinLang,
  onStateChange?: (speaking: boolean) => void,
): boolean {
  if (typeof window === "undefined" || !("speechSynthesis" in window)) {
    return false;
  }

  window.speechSynthesis.cancel();
  const utter = new SpeechSynthesisUtterance(text);
  utter.lang = "es-PE";
  utter.rate = lang === "qu" ? 0.88 : 0.96;
  utter.pitch = 1.0;

  const voices = window.speechSynthesis.getVoices();
  const preferred =
    voices.find((v) => v.lang.toLowerCase() === "es-pe") ??
    voices.find((v) => v.lang.toLowerCase().startsWith("es-419")) ??
    voices.find((v) => v.lang.toLowerCase().startsWith("es"));
  if (preferred) {
    utter.voice = preferred;
  }

  utter.onstart = () => onStateChange?.(true);
  utter.onend = () => onStateChange?.(false);
  utter.onerror = () => onStateChange?.(false);

  window.speechSynthesis.speak(utter);
  return true;
}

export function stopSpeaking(): void {
  if (typeof window !== "undefined" && "speechSynthesis" in window) {
    window.speechSynthesis.cancel();
  }
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

function wrapText(
  ctx: CanvasRenderingContext2D,
  text: string,
  maxWidth: number,
  maxLines: number,
): string[] {
  const words = text.split(/\s+/);
  const lines: string[] = [];
  let current = "";

  for (const word of words) {
    const test = current ? `${current} ${word}` : word;
    if (ctx.measureText(test).width <= maxWidth) {
      current = test;
    } else {
      if (current) lines.push(current);
      current = word;
      if (lines.length === maxLines - 1) break;
    }
  }
  if (current && lines.length < maxLines) {
    lines.push(current);
  }
  return lines;
}

function alertColors(level: AlertItemDTO["level"]): { bg: string; border: string; accent: string } {
  if (level === "extreme") return { bg: "rgba(244, 63, 94, 0.16)", border: "rgba(244, 63, 94, 0.55)", accent: "#fda4af" };
  if (level === "high") return { bg: "rgba(249, 115, 22, 0.16)", border: "rgba(249, 115, 22, 0.55)", accent: "#fdba74" };
  if (level === "moderate") return { bg: "rgba(245, 158, 11, 0.16)", border: "rgba(245, 158, 11, 0.50)", accent: "#fcd34d" };
  return { bg: "rgba(16, 185, 129, 0.16)", border: "rgba(16, 185, 129, 0.50)", accent: "#6ee7b7" };
}

/**
 * Genera una imagen PNG (1080×1180) del Boletín del Campo bilingüe (ES + Quechua Ancashino)
 * lista para compartir junto con el texto en WhatsApp.
 */
export async function generateBulletinImage(
  point: PointForecastDTO,
  hourIndex: number,
): Promise<File | null> {
  const W = 1080;
  const H = 1180;
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;

  const h = point.hourly[hourIndex] ?? point.hourly[0];
  const mainAlert = point.alerts[0] ?? null;
  const timeLabel = hourIndex === 0 ? "Ahora (Hora Perú)" : `${h.timestamp_lima} (Hora Perú)`;

  // Fondo degradado andino nocturno
  const bg = ctx.createLinearGradient(0, 0, W, H);
  bg.addColorStop(0, "#020617");
  bg.addColorStop(0.55, "#0b1730");
  bg.addColorStop(1, "#020617");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, W, H);

  // Halo sutil cyan arriba a la derecha
  const glow = ctx.createRadialGradient(W - 140, 120, 20, W - 140, 120, 420);
  glow.addColorStop(0, "rgba(34, 211, 238, 0.22)");
  glow.addColorStop(1, "rgba(34, 211, 238, 0)");
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, W, H);

  // Header marca ApuCast + icono montaña sólida
  ctx.fillStyle = "#22d3ee";
  ctx.beginPath();
  ctx.moveTo(64, 114);
  ctx.lineTo(86, 66);
  ctx.lineTo(100, 90);
  ctx.lineTo(116, 74);
  ctx.lineTo(132, 114);
  ctx.closePath();
  ctx.fill();

  ctx.fillStyle = "#ffffff";
  ctx.font = "700 40px system-ui, -apple-system, Segoe UI, sans-serif";
  ctx.fillText("ApuCast", 154, 96);
  ctx.fillStyle = "#94a3b8";
  ctx.font = "500 22px system-ui, -apple-system, Segoe UI, sans-serif";
  ctx.fillText("Clima exacto para el campo · 3 km", 154, 126);

  // Badge hora a la derecha
  ctx.textAlign = "right";
  ctx.fillStyle = "#cbd5e1";
  ctx.font = "600 24px system-ui, -apple-system, Segoe UI, sans-serif";
  ctx.fillText(timeLabel, W - 64, 102);
  ctx.textAlign = "left";

  // Tarjeta principal: Lugar + Temperatura grande
  drawRoundedRect(ctx, 56, 168, W - 112, 230, 32);
  ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
  ctx.fill();
  ctx.strokeStyle = "rgba(51, 65, 85, 0.85)";
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.fillStyle = "#38bdf8";
  ctx.font = "600 24px system-ui, -apple-system, Segoe UI, sans-serif";
  ctx.fillText("CORDILLERA BLANCA · PRECISIÓN 3 KM", 92, 220);

  ctx.fillStyle = "#ffffff";
  ctx.font = "800 54px system-ui, -apple-system, Segoe UI, sans-serif";
  ctx.fillText(point.nearest_landmark, 92, 286);

  ctx.fillStyle = "#cbd5e1";
  ctx.font = "500 26px system-ui, -apple-system, Segoe UI, sans-serif";
  ctx.fillText(
    `Sensación ${Math.round(h.feels_like_c)}°C  ·  Viento ${Math.round(h.wind_kmh)} km/h  ·  Humedad ${Math.round(h.rh_pct)}%`,
    92,
    346,
  );

  // Temperatura gigante derecha
  ctx.textAlign = "right";
  ctx.fillStyle = "#ffffff";
  ctx.font = "800 120px system-ui, -apple-system, Segoe UI, sans-serif";
  ctx.fillText(`${Math.round(h.temp_c)}°`, W - 92, 314);
  ctx.textAlign = "left";

  // Caja de alerta bilingüe (ES + Quechua Ancashino)
  let nextY = 432;
  if (mainAlert) {
    const palette = alertColors(mainAlert.level);
    const qu = translateAlertToQuechua(mainAlert, point.nearest_landmark, h.temp_c, h.wind_kmh, h.rh_pct);

    drawRoundedRect(ctx, 56, nextY, W - 112, 396, 32);
    ctx.fillStyle = palette.bg;
    ctx.fill();
    ctx.strokeStyle = palette.border;
    ctx.lineWidth = 2.5;
    ctx.stroke();

    // Español
    ctx.fillStyle = palette.accent;
    ctx.font = "700 24px system-ui, -apple-system, Segoe UI, sans-serif";
    ctx.fillText("ESPAÑOL · ALERTA PARA EL CAMPO", 92, nextY + 50);

    ctx.fillStyle = "#ffffff";
    ctx.font = "700 32px system-ui, -apple-system, Segoe UI, sans-serif";
    ctx.fillText(mainAlert.title, 92, nextY + 96);

    ctx.fillStyle = "#e2e8f0";
    ctx.font = "400 26px system-ui, -apple-system, Segoe UI, sans-serif";
    const esLines = wrapText(ctx, mainAlert.action, W - 190, 2);
    esLines.forEach((line, idx) => {
      ctx.fillText(line, 92, nextY + 138 + idx * 36);
    });

    // Línea divisoria sutil
    ctx.strokeStyle = "rgba(148, 163, 184, 0.28)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(92, nextY + 216);
    ctx.lineTo(W - 92, nextY + 216);
    ctx.stroke();

    // Quechua Ancashino
    ctx.fillStyle = "#67e8f9";
    ctx.font = "700 24px system-ui, -apple-system, Segoe UI, sans-serif";
    ctx.fillText("QUECHUA ANCASHINO · CHAKRAKUNAPAQ WILLAKUY", 92, nextY + 258);

    ctx.fillStyle = "#ffffff";
    ctx.font = "700 32px system-ui, -apple-system, Segoe UI, sans-serif";
    ctx.fillText(qu.title, 92, nextY + 302);

    ctx.fillStyle = "#e2e8f0";
    ctx.font = "400 26px system-ui, -apple-system, Segoe UI, sans-serif";
    const quLines = wrapText(ctx, qu.action, W - 190, 2);
    quLines.forEach((line, idx) => {
      ctx.fillText(line, 92, nextY + 342 + idx * 36);
    });

    nextY += 428;
  }

  // Próximas 4 horas (tira visual compacta)
  ctx.fillStyle = "#94a3b8";
  ctx.font = "600 24px system-ui, -apple-system, Segoe UI, sans-serif";
  ctx.fillText("PRÓXIMAS HORAS", 64, nextY + 20);

  const upcoming = point.hourly.slice(hourIndex, hourIndex + 4);
  const cardGap = 20;
  const cardW = (W - 112 - cardGap * 3) / 4;
  const cardY = nextY + 42;
  const cardH = 180;

  upcoming.forEach((item, i) => {
    const cx = 56 + i * (cardW + cardGap);
    drawRoundedRect(ctx, cx, cardY, cardW, cardH, 24);
    ctx.fillStyle = i === 0 ? "rgba(6, 182, 212, 0.22)" : "rgba(15, 23, 42, 0.85)";
    ctx.fill();
    ctx.strokeStyle = i === 0 ? "rgba(34, 211, 238, 0.8)" : "rgba(51, 65, 85, 0.8)";
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.textAlign = "center";
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "600 24px system-ui, -apple-system, Segoe UI, sans-serif";
    ctx.fillText(item.hour_index === 0 ? "Ahora" : item.timestamp_lima, cx + cardW / 2, cardY + 46);

    ctx.fillStyle = "#ffffff";
    ctx.font = "800 50px system-ui, -apple-system, Segoe UI, sans-serif";
    ctx.fillText(`${Math.round(item.temp_c)}°`, cx + cardW / 2, cardY + 112);

    ctx.fillStyle = "#94a3b8";
    ctx.font = "500 22px system-ui, -apple-system, Segoe UI, sans-serif";
    ctx.fillText(`${Math.round(item.wind_kmh)} km/h`, cx + cardW / 2, cardY + 154);
  });
  ctx.textAlign = "left";

  // Footer
  ctx.fillStyle = "#64748b";
  ctx.font = "500 22px system-ui, -apple-system, Segoe UI, sans-serif";
  ctx.fillText("Pronóstico 3 km · IA-PUCP 2026 (Equipo ShadowBytes)", 64, H - 42);
  ctx.textAlign = "right";
  ctx.fillStyle = "#22d3ee";
  ctx.font = "700 24px system-ui, -apple-system, Segoe UI, sans-serif";
  ctx.fillText("apucast.vercel.app", W - 64, H - 42);
  ctx.textAlign = "left";

  return new Promise((resolve) => {
    canvas.toBlob((blob) => {
      if (!blob) {
        resolve(null);
        return;
      }
      const slug = point.nearest_landmark
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, "-")
        .replace(/^-|-$/g, "");
      const file = new File([blob], `apucast-boletin-${slug || "clima"}.png`, {
        type: "image/png",
      });
      resolve(file);
    }, "image/png");
  });
}

export type ShareOutcome = "native_shared" | "whatsapp_and_download" | "cancelled";

/**
 * Comparte imagen PNG + texto bilingüe (ES + Quechua Ancashino) juntos hacia WhatsApp:
 * - En móvil (Android/iOS): usa Web Share API con `files: [png]` + `text` (se envían juntos).
 * - En escritorio: descarga el PNG del boletín y abre WhatsApp Web (`wa.me`) con el texto listo.
 */
export async function shareBulletinToWhatsApp(
  point: PointForecastDTO,
  hourIndex: number,
): Promise<ShareOutcome> {
  const text = buildWhatsAppText(point, hourIndex);
  const imageFile = await generateBulletinImage(point, hourIndex);

  if (
    imageFile &&
    typeof navigator !== "undefined" &&
    typeof navigator.share === "function" &&
    typeof navigator.canShare === "function" &&
    navigator.canShare({ files: [imageFile] })
  ) {
    try {
      await navigator.share({
        title: `Boletín ApuCast · ${point.nearest_landmark}`,
        text,
        files: [imageFile],
      });
      return "native_shared";
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return "cancelled";
      }
      // Si el navegador rechaza el share con archivo, cae al fallback de descarga + wa.me
    }
  }

  if (imageFile) {
    const url = URL.createObjectURL(imageFile);
    const a = document.createElement("a");
    a.href = url;
    a.download = imageFile.name;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  }

  const waUrl = `https://wa.me/?text=${encodeURIComponent(text)}`;
  window.open(waUrl, "_blank", "noopener,noreferrer");
  return "whatsapp_and_download";
}
