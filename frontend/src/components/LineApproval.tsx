import React, { useEffect, useRef, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { Check, PenLine, RotateCcw } from "lucide-react";
import { api } from "../api/client";
import type { LineSetup, LineXY, XY } from "../types/api";
import { CancelConfirmButton } from "./common/ui";

const MAX_LINES = 3;
const colour = (i: number, n: number) => (i === Math.floor(n / 2) ? "#ef4444" : "#fbbf24");

type Drag = { kind: "end"; line: number; end: 0 | 1 } | { kind: "line"; line: number; from: XY; orig: LineXY } | { kind: "corner"; i: number };

/** The step between upload and counting: shows the road and lines that were found, and waits for the user's OK. */
export const LineApproval: React.FC<{ jobId: string; setup: LineSetup; onDone: () => void; wholeDay?: boolean }> = ({ jobId, setup, onDone, wholeDay = false }) => {
  const w = setup.width!, h = setup.height!;
  const [lines, setLines] = useState<LineXY[]>(setup.lines!);
  const [zone, setZone] = useState<XY[]>(setup.road_zone!);
  const [drawing, setDrawing] = useState(false);
  const [firstPoint, setFirstPoint] = useState<XY | null>(null);
  const [error, setError] = useState("");
  const svg = useRef<SVGSVGElement>(null);
  const drag = useRef<Drag | null>(null);
  const edited = useRef(false);

  // Tell the server about every change: it keeps the newest lines and restarts the one-minute wait
  useEffect(() => {
    if (!edited.current) return;
    const t = setTimeout(() => {
      api.saveLineSetup(jobId, { lines, road_zone: zone }).catch(() => undefined);
    }, 250);
    return () => clearTimeout(t);
  }, [jobId, lines, zone, firstPoint, drawing]);

  const approve = useMutation({
    mutationFn: () => api.saveLineSetup(jobId, { lines, road_zone: zone, approve: true }),
    onSuccess: onDone,
    onError: (e: Error) => {
      let msg = e.message;
      try { msg = JSON.parse(e.message).detail; } catch { /* plain text */ }
      setError(String(msg));
    },
  });
  const cancel = useMutation({ mutationFn: () => api.cancelJob(jobId), onSuccess: onDone });

  const at = (e: React.PointerEvent): XY => {
    const r = svg.current!.getBoundingClientRect();
    const clamp = (v: number, max: number) => Math.round(Math.min(Math.max(v, 0), max - 1) * 10) / 10;
    return [clamp(((e.clientX - r.left) / r.width) * w, w), clamp(((e.clientY - r.top) / r.height) * h, h)];
  };
  const begin = (d: Drag) => (e: React.PointerEvent) => {
    if (drawing) return;
    e.stopPropagation();
    svg.current!.setPointerCapture(e.pointerId);
    drag.current = d;
  };
  const move = (e: React.PointerEvent) => {
    const d = drag.current;
    if (!d) return;
    const p = at(e);
    edited.current = true;
    setError("");
    if (d.kind === "corner") setZone((z) => z.map((c, i) => (i === d.i ? p : c)));
    else if (d.kind === "end") setLines((ls) => ls.map((l, i) => (i === d.line ? (d.end === 0 ? [p, l[1]] : [l[0], p]) : l)));
    else {
      const xs = d.orig.map((q) => q[0]), ys = d.orig.map((q) => q[1]);
      const dx = Math.min(Math.max(p[0] - d.from[0], -Math.min(...xs)), w - 1 - Math.max(...xs));
      const dy = Math.min(Math.max(p[1] - d.from[1], -Math.min(...ys)), h - 1 - Math.max(...ys));
      setLines((ls) => ls.map((l, i) => (i === d.line ? (d.orig.map((q) => [q[0] + dx, q[1] + dy]) as LineXY) : l)));
    }
  };
  const press = (e: React.PointerEvent) => {
    if (!drawing) return;
    const p = at(e);
    edited.current = true;
    setError("");
    if (!firstPoint) { setFirstPoint(p); return; }
    if (Math.hypot(p[0] - firstPoint[0], p[1] - firstPoint[1]) < 40) { setError("That line is too short. Click the other side of the road."); return; }
    const next = [...lines, [firstPoint, p] as LineXY];
    setLines(next);
    setFirstPoint(null);
    if (next.length >= MAX_LINES) setDrawing(false);
  };
  const reset = () => {
    edited.current = true;
    setLines(setup.lines!); setZone(setup.road_zone!); setDrawing(false); setFirstPoint(null); setError("");
  };

  const r = Math.max(w, h) / 75;
  const btn = "inline-flex items-center gap-1.5 rounded-lg border border-line bg-shell px-3 py-2 font-medium text-slate-200 hover:border-accent disabled:opacity-40";

  return (
      <section aria-label="Check the road and counting lines" className="flex w-full flex-col gap-4 rounded-xl border border-accent/50 bg-panel p-4 md:flex-row">
        <div className="flex min-w-0 flex-1 items-center justify-center">
          <svg
            ref={svg}
            viewBox={`0 0 ${w} ${h}`}
            className={`max-h-[70vh] w-full touch-none select-none rounded-lg bg-black ${drawing ? "cursor-crosshair" : ""}`}
            style={{ aspectRatio: `${w} / ${h}`, width: `min(100%, calc(70vh * ${w / h}))` }}
            onPointerDown={press}
            onPointerMove={move}
            onPointerUp={() => { drag.current = null; }}
            onPointerCancel={() => { drag.current = null; }}
          >
            <image href={`${api.base}/jobs/${jobId}/line-setup/picture`} width={w} height={h} />
            <polygon points={zone.map((p) => p.join(",")).join(" ")} fill="#22d3ee" fillOpacity={0.12} stroke="#22d3ee" strokeWidth={r / 4} />
            {!drawing && zone.map((p, i) => (
              <circle key={i} data-corner={i} cx={p[0]} cy={p[1]} r={r * 0.8} fill="#22d3ee" stroke="#000" strokeWidth={r / 8} className="cursor-move" onPointerDown={begin({ kind: "corner", i })} />
            ))}
            {lines.map((l, i) => (
              <g key={i}>
                <line x1={l[0][0]} y1={l[0][1]} x2={l[1][0]} y2={l[1][1]} stroke={colour(i, lines.length)} strokeWidth={r / 3} />
                <line
                  x1={l[0][0]} y1={l[0][1]} x2={l[1][0]} y2={l[1][1]} stroke="transparent" strokeWidth={r * 2} className={drawing ? "" : "cursor-move"}
                  onPointerDown={(e) => begin({ kind: "line", line: i, from: at(e), orig: l })(e)}
                />
                {([0, 1] as const).map((end) => (
                  <circle key={end} data-line-end={`${i}-${end}`} cx={l[end][0]} cy={l[end][1]} r={r} fill={colour(i, lines.length)} stroke="#fff" strokeWidth={r / 5} className={drawing ? "" : "cursor-move"} onPointerDown={begin({ kind: "end", line: i, end })} />
                ))}
              </g>
            ))}
            {firstPoint && <circle cx={firstPoint[0]} cy={firstPoint[1]} r={r} fill="#fff" />}
          </svg>
        </div>

        <div className="flex shrink-0 flex-col gap-3 text-xs md:w-72">
          <div>
            <h2 className="text-base font-semibold text-white">Check the road and lines</h2>
            <p className="mt-1 text-slate-300">A vehicle is counted once, when it passes the red line. The lines should go across the whole road.{wholeDay && " These lines are used for all videos of this day."}</p>
          </div>
          <ul className="space-y-1.5 text-slate-300">
            <li><span className="mr-2 inline-block h-2.5 w-2.5 rounded-full bg-red-500" />Red: counts the vehicles. Drag the line or its ends</li>
            <li><span className="mr-2 inline-block h-2.5 w-2.5 rounded-full bg-amber-400" />Yellow: helps to check U-turns</li>
            <li><span className="mr-2 inline-block h-2.5 w-2.5 rounded-full bg-cyan-400" />Road area: drag the corners</li>
          </ul>

          {drawing ? (
            <div className="rounded-lg border border-accent/50 bg-accent/10 p-2.5 text-slate-100">
              Line {lines.length + 1} of up to {MAX_LINES}: {firstPoint ? "now click the other side of the road." : "click one side of the road."}
              {lines.length > 0 && !firstPoint && (
                <button onClick={() => setDrawing(false)} className="mt-2 block font-medium text-cyanx hover:underline">Finish drawing</button>
              )}
            </div>
          ) : (
            <button className={btn} onClick={() => { edited.current = true; setLines([]); setFirstPoint(null); setDrawing(true); setError(""); }}>
              <PenLine className="h-3.5 w-3.5" /> Draw my own lines
            </button>
          )}
          <button className={btn} onClick={reset}><RotateCcw className="h-3.5 w-3.5" /> Back to detected lines</button>

          {error && <div role="alert" className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-2.5 text-rose-200">{error}</div>}

          <div className="mt-auto space-y-2">
            <button
              disabled={approve.isPending || lines.length === 0 || Boolean(firstPoint)}
              onClick={() => approve.mutate()}
              className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-emerald-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-emerald-500 disabled:opacity-40"
            >
              <Check className="h-4 w-4" /> Start counting
            </button>
            <div className="text-center text-slate-400">
              Starts by itself in <span className="font-semibold tabular-nums text-white">{setup.seconds_left}s</span> if you change nothing
            </div>
            <div className="flex justify-center">{wholeDay ? (
              <button className="text-slate-300 underline hover:text-white" disabled={cancel.isPending} onClick={() => cancel.mutate()}>Not now, pause this day</button>
            ) : <CancelConfirmButton label="Cancel this video" disabled={cancel.isPending} onConfirm={() => cancel.mutate()} />}</div>
          </div>
        </div>
      </section>
  );
};
