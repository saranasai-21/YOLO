import React, { useState } from "react";
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { Timeline } from "../types/api";

const BLOCK = 15;

/** Vehicles over time on a fixed one-hour axis. Each 15-minute box can be opened on its own. */
export const TrafficTimeline: React.FC<{ timeline?: Timeline; isLive: boolean; from: string; to: string }> = ({ timeline, isLive, from, to }) => {
  const [picked, setPicked] = useState<number | null>(null);
  const done = timeline?.done_minutes ?? 0;
  const blocks = Math.max(4, Math.ceil(done / BLOCK - 0.05));
  const perMinute = new Map((timeline?.minutes ?? []).map(([m, f, r]) => [m, [f, r]]));
  const block = picked !== null && picked < blocks ? picked : null;

  const sum = (start: number, len: number) => {
    let f = 0, r = 0;
    for (let m = start; m < start + len; m++) { const v = perMinute.get(m); if (v) { f += v[0]; r += v[1]; } }
    return { f, r };
  };
  const clock = (m: number) => {
    if (!timeline?.start_iso) return `${m} min`;
    const d = new Date(new Date(timeline.start_iso).getTime() + m * 60000);
    return `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
  };
  const range = (a: number, b: number) => (timeline?.start_iso ? `${clock(a)} – ${clock(b)}` : `${a} – ${b} min`);

  // One point a minute; minutes not reached yet stay empty, so the line grows along a fixed hour
  const first = block === null ? 0 : block * BLOCK;
  const length = block === null ? blocks * BLOCK : BLOCK;
  const points = Array.from({ length }, (_, i) => {
    const m = first + i;
    const { f, r } = sum(m, 1);
    const reached = m < done;
    return { m, forward: reached ? f : null, reverse: reached ? r : null };
  });
  const last = points[points.length - 1];
  if (last.forward !== null) points.push({ ...last, m: first + length }); // the last minute runs to the edge
  const ticks = Array.from({ length: block === null ? blocks * 3 + 1 : 6 }, (_, i) => first + i * (block === null ? 5 : 3));
  const all = sum(0, blocks * BLOCK);
  const box = (active: boolean) =>
    `rounded-lg border px-2.5 py-2 text-left text-xs transition-colors ${active ? "border-accent bg-accent/20" : "border-line bg-shell hover:border-accent/60"}`;

  return (
    <div className="space-y-3">
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
        <button type="button" aria-pressed={block === null} onClick={() => setPicked(null)} className={box(block === null)}>
          <div className="font-medium text-slate-200">{blocks === 4 ? "Full hour" : "Full video"}</div>
          <div className="mt-0.5 text-base font-bold tabular-nums text-white">{all.f + all.r}</div>
        </button>
        {Array.from({ length: blocks }, (_, i) => {
          const { f, r } = sum(i * BLOCK, BLOCK);
          const reached = done > i * BLOCK;
          const running = isLive && reached && done < (i + 1) * BLOCK;
          return (
            <button key={i} type="button" aria-pressed={block === i} onClick={() => setPicked(i)} className={box(block === i)}>
              <div className="flex items-center gap-1.5 font-medium text-slate-200">
                {range(i * BLOCK, (i + 1) * BLOCK)}
                {running && <span title="Being counted now" className="h-1.5 w-1.5 animate-pulse rounded-full bg-emerald-400" />}
              </div>
              <div className="mt-0.5 text-base font-bold tabular-nums text-white">{reached ? f + r : "–"}</div>
            </button>
          );
        })}
      </div>

      <div className="h-56 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={points} margin={{ top: 8, right: 20, left: -12, bottom: 0 }}>
            <defs>
              <linearGradient id="tl-forward" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#7c5cff" stopOpacity={0.45} />
                <stop offset="100%" stopColor="#7c5cff" stopOpacity={0.03} />
              </linearGradient>
              <linearGradient id="tl-reverse" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#22d3ee" stopOpacity={0.4} />
                <stop offset="100%" stopColor="#22d3ee" stopOpacity={0.03} />
              </linearGradient>
            </defs>
            <CartesianGrid stroke="#1f2940" strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="m" type="number" domain={[first, first + length]} ticks={ticks} tickFormatter={clock} tick={{ fill: "#94a3b8", fontSize: 11 }} />
            <YAxis allowDecimals={false} domain={[0, (max: number) => Math.max(4, max)]} tick={{ fill: "#94a3b8", fontSize: 11 }} />
            <Tooltip
              labelFormatter={(m) => { const at = Math.min(Number(m), first + length - 1); return range(at, at + 1); }}
              contentStyle={{ background: "#0f1422", border: "1px solid #1f2940", borderRadius: 8, fontSize: 12 }}
            />
            <Area type="monotone" dataKey="forward" name={`${from} → ${to}`} stroke="#7c5cff" strokeWidth={2} fill="url(#tl-forward)" isAnimationActive={false} />
            <Area type="monotone" dataKey="reverse" name={`${to} → ${from}`} stroke="#22d3ee" strokeWidth={2} fill="url(#tl-reverse)" isAnimationActive={false} />
          </AreaChart>
        </ResponsiveContainer>
      </div>
      <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-300">
        <span><span className="mr-1.5 inline-block h-2.5 w-2.5 rounded-sm bg-accent" />{from} → {to}: {sum(first, length).f}</span>
        <span><span className="mr-1.5 inline-block h-2.5 w-2.5 rounded-sm bg-cyanx" />{to} → {from}: {sum(first, length).r}</span>
        <span className="text-slate-400">Vehicles per minute</span>
      </div>
    </div>
  );
};
