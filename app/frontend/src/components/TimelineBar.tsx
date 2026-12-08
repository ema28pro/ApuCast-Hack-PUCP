import { useEffect, useRef, useState } from "react";
import { Pause, Play } from "lucide-react";
import type { LayerKey } from "../types/api";
import { LAYER_SCALES, legendGradient } from "../utils/colorScales";

export interface TimelineBarProps {
  timestamps: string[];
  hourIndex: number;
  onHourChange: (i: number) => void;
  layer: LayerKey;
  minVal: number;
  maxVal: number;
  unit: string;
  className?: string;
}

const PLAY_INTERVAL_MS = 600;

export default function TimelineBar({
  timestamps,
  hourIndex,
  onHourChange,
  layer,
  minVal,
  maxVal,
  unit,
  className = "",
}: TimelineBarProps) {
  const [playing, setPlaying] = useState(false);
  const count = timestamps.length;
  const isPlaying = playing && count > 0;

  const hourRef = useRef(hourIndex);
  const onChangeRef = useRef(onHourChange);

  useEffect(() => {
    hourRef.current = hourIndex;
    onChangeRef.current = onHourChange;
  }, [hourIndex, onHourChange]);

  useEffect(() => {
    if (!isPlaying) return;
    const id = window.setInterval(() => {
      onChangeRef.current((hourRef.current + 1) % count);
    }, PLAY_INTERVAL_MS);
    return () => window.clearInterval(id);
  }, [isPlaying, count]);

  const togglePlay = () => {
    if (isPlaying) {
      setPlaying(false);
      return;
    }
    if (count === 0) return;
    if (hourIndex >= count - 1) onHourChange(0);
    setPlaying(true);
  };

  const legend = legendGradient(LAYER_SCALES[layer], [minVal, maxVal]);

  return (
    <div
      className={`absolute timeline-anchor left-1/2 z-30 w-[min(720px,calc(100vw-1rem))] -translate-x-1/2 ${className}`}
    >
      <div className="panel rounded-2xl px-4 py-3">
        <div className="flex items-center justify-between gap-3">
          <button
            type="button"
            onClick={togglePlay}
            disabled={count === 0}
            aria-label={isPlaying ? "Pausar" : "Reproducir pronóstico"}
            title={isPlaying ? "Pausar" : "Reproducir pronóstico"}
            className="grid h-9 w-9 shrink-0 place-items-center rounded-full border border-cyan-500/40 bg-cyan-500/15 text-cyan-300 transition-colors hover:bg-cyan-500/25 disabled:cursor-not-allowed disabled:opacity-40"
          >
            {isPlaying ? (
              <Pause className="h-4 w-4" aria-hidden="true" />
            ) : (
              <Play className="h-4 w-4" aria-hidden="true" />
            )}
          </button>

          <div className="min-w-0 flex-1 text-center">
            <span className="font-medium tabular-nums">
              {timestamps[hourIndex] ?? "—"}
            </span>
            <span className="text-slate-500 text-xs"> (Perú)</span>
          </div>

          <span className="shrink-0 text-slate-400 text-xs tabular-nums">
            {`H ${hourIndex} / ${count - 1}`}
          </span>
        </div>

        <input
          type="range"
          min={0}
          max={count - 1}
          value={hourIndex}
          onChange={(e) => onHourChange(Number(e.target.value))}
          className="timeline-slider mt-2 w-full accent-cyan-400 h-1.5 cursor-pointer"
          aria-label="Hora del pronóstico"
          aria-valuetext={timestamps[hourIndex] ?? `Hora ${hourIndex}`}
        />

        <div className="mt-2 flex items-center gap-2 text-[10px] text-slate-400">
          <span className="tabular-nums">{minVal.toFixed(1)}</span>
          <div
            className="h-2 flex-1 rounded-full"
            style={{ background: legend }}
            aria-hidden="true"
          />
          <span className="tabular-nums">
            {maxVal.toFixed(1)}
            <span className="text-slate-500"> {unit}</span>
          </span>
        </div>
      </div>
    </div>
  );
}
