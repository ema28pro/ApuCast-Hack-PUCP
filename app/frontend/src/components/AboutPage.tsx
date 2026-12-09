import { ArrowLeft, ExternalLink } from "lucide-react";

export interface AboutPageProps {
  onBack: () => void;
}

export default function AboutPage({ onBack }: AboutPageProps) {
  return (
    <div className="min-h-screen w-full overflow-y-auto bg-slate-950 text-slate-200 selection:bg-cyan-500/30">
      <main className="mx-auto max-w-2xl px-6 py-10 sm:py-14">
        <a
          href="/"
          onClick={(e) => {
            e.preventDefault();
            onBack();
          }}
          className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-400 transition-colors hover:text-cyan-300"
        >
          <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
          Volver al mapa
        </a>

        <header className="mt-8 flex items-center gap-4">
          <img
            src="/favicon.png"
            alt="ApuCast"
            className="h-12 w-12 shrink-0 object-contain"
          />
          <div>
            <h1 className="text-2xl font-bold tracking-tight text-white">ApuCast</h1>
            <p className="mt-0.5 text-sm text-slate-400">
              Clima de alta resolución para la Cordillera Blanca · Hackathon IA PUCP 2026
            </p>
          </div>
        </header>

        <section className="mt-8 border-t border-slate-800/90 pt-6">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Qué hace
          </h2>
          <p className="mt-2.5 text-sm leading-relaxed text-slate-300">
            ApuCast convierte el pronóstico meteorológico global (GFS, ~27 km) en estimaciones
            locales de 3 km sobre el Callejón de Huaylas y la Cordillera Blanca, incorporando el
            relieve real de los Andes. Traduce temperatura, humedad y viento en avisos claros para
            agricultores en Español y Quechua Ancashino, con lectura en voz alta y boletines listos
            para compartir por WhatsApp.
          </p>
        </section>

        <section className="mt-7 border-t border-slate-800/90 pt-6">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Cómo funciona
          </h2>
          <dl className="mt-3 space-y-3 text-sm">
            <div>
              <dt className="font-medium text-white">1. Pronóstico global en vivo</dt>
              <dd className="mt-0.5 text-slate-400">
                Cada 6 horas se descarga el pronóstico GFS de las próximas 48 horas vía Open-Meteo.
              </dd>
            </div>
            <div>
              <dt className="font-medium text-white">2. Downscaling con IA (3 km)</dt>
              <dd className="mt-0.5 text-slate-400">
                Un modelo neuronal entrenado con simulaciones WRF (AIRE-ANDINO, PUCP) y ejecutado
                en ONNX Runtime INT8 refina la grilla global a 70×35 celdas sobre el relieve local.
              </dd>
            </div>
            <div>
              <dt className="font-medium text-white">3. Alertas agrícolas</dt>
              <dd className="mt-0.5 text-slate-400">
                Evaluadas con criterios de SENAMHI (heladas), Escala Beaufort OMM (viento),
                NWS-NOAA (sensación térmica) y Criterio Hutton (riesgo de rancha en papa).
              </dd>
            </div>
          </dl>
        </section>

        <section className="mt-7 border-t border-slate-800/90 pt-6">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Uso responsable
          </h2>
          <p className="mt-2.5 text-sm leading-relaxed text-slate-400">
            ApuCast es un prototipo académico de apoyo a la planificación agrícola y de campo. Sus
            salidas son estimaciones automáticas y no reemplazan las alertas oficiales de SENAMHI
            ni la observación directa en la parcela.
          </p>
        </section>

        <footer className="mt-8 border-t border-slate-800/90 pt-6 text-xs text-slate-400">
          <p className="font-medium text-slate-300">Equipo ShadowBytes</p>
          <p className="mt-1">
            Emanuel López Franco · Manuel Vilcazan Mendoza · Arthur · Daniel
          </p>
          <p className="mt-3">
            <a
              href="https://github.com/ema28pro/ApuCast-Hack-PUCP"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 text-cyan-400 hover:text-cyan-300 hover:underline"
            >
              Repositorio en GitHub
              <ExternalLink className="h-3 w-3" aria-hidden="true" />
            </a>
          </p>
        </footer>
      </main>
    </div>
  );
}
