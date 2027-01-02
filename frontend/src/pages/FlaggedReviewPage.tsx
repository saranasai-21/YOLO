import React, { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  ArrowLeftRight, CheckCircle2, Clock, Maximize2, RotateCcw,
  Truck, X, XCircle,
} from "lucide-react";
import { api } from "../api/client";
import type { JobRecord, VehicleEventItem } from "../types/api";
import { Card, EmptyState, StatusPill } from "../components/common/ui";

interface Props {
  jobId?: string;
  job?: JobRecord;
  mode: "review" | "uturns" | "axles";
}

type Filter = "all" | "uturns" | "axles" | "every";

const TITLES = {
  review: "Review Required — Check the Pictures",
  uturns: "U-Turns Flagged — Check the Pictures",
  axles: "Axles to Check",
};

const AXLE_CHOICES: Array<[string, string]> = [
  ["2 axles", "2-Axle Truck"], ["3 axles", "3-Axle Truck"], ["4–6 axles", "4-6 Axle Truck"], ["7+ axles", "7+ Axle Truck"],
  ["LCV", "LCV*"], ["Pickup / Tata Ace", "Tata Ace / Pickup"], ["Auto", "3 Wheelers"],
];

function fmtElapsed(sec: number): string {
  const s = Math.max(0, Math.round(sec || 0));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

export const FlaggedReviewPage: React.FC<Props> = ({ jobId, job, mode }) => {
  const qc = useQueryClient();
  const [filter, setFilter] = useState<Filter>(mode === "review" ? "all" : mode);
  const [page, setPage] = useState(1);
  const [lightbox, setLightbox] = useState<VehicleEventItem | null>(null);
  const [statusMsg, setStatusMsg] = useState("");
  const [chosen, setChosen] = useState<Record<number, string>>({});
  const { data: types = [] } = useQuery({ queryKey: ["vehicle-types"], queryFn: api.vehicleTypes, staleTime: Infinity });

  const effectiveFilter: Filter = mode === "review" ? filter : mode;

  const { data, isLoading } = useQuery({
    queryKey: ["flagged-events", jobId, effectiveFilter, page],
    enabled: Boolean(jobId),
    queryFn: () =>
      api.events({
        job_id: jobId,
        review_state: effectiveFilter === "all" ? "REVIEW_REQUIRED" : undefined,
        uturn_only: effectiveFilter === "uturns",
        unverified_axle_only: effectiveFilter === "axles",
        page,
        page_size: 24,
      }),
  });

  const reviewMut = useMutation({
    mutationFn: ({ id, payload }: { id: number; payload: Record<string, unknown> }) =>
      api.submitReview(id, payload),
    onSuccess: (_res, vars) => {
      if (vars.payload.review_state === "REJECTED") setStatusMsg("");
      else setStatusMsg(`Saved${vars.payload.vehicle_category ? ` as ${String(vars.payload.vehicle_category)}` : ""}. The Excel download includes it.`);
      qc.invalidateQueries({ queryKey: ["flagged-events"] });
      qc.invalidateQueries({ queryKey: ["overview"] });
      qc.invalidateQueries({ queryKey: ["reconcile"] });
    },
    onError: (e: Error) => setStatusMsg(`Update failed: ${e.message}`),
  });

  const save = (ev: VehicleEventItem, type: string) =>
    reviewMut.mutate({ id: ev.id, payload: { reviewer: "operator", review_state: "CONFIRMED", vehicle_category: type, reason: "Chosen from the picture" } });

  const dirText = (dir: string) => {
    const f = job?.direction_from || "Origin";
    const t = job?.direction_to || "Destination";
    return dir === "reverse" ? `${t} → ${f}` : `${f} → ${t}`;
  };

  if (!jobId) {
    return (
      <EmptyState
        title="No processed run selected"
        detail="Upload and process a video from Overview (or select a completed run from the top bar) to reverify flagged vehicles."
      />
    );
  }

  return (
    <div className="space-y-4">
      <Card
        title={TITLES[mode]}
        subtitle={`${data?.total ?? 0} vehicle(s). ${mode === "axles" ? "The app could not see the wheels clearly. Open the picture, then choose the axles." : "Click a picture to make it bigger."}`}
        right={
          mode === "review" ? (
            <div className="flex flex-wrap gap-1.5 text-xs">
              {([
                ["all", "All Review Required"],
                ["uturns", "U-Turns Only"],
                ["axles", "Unverified Axles"],
                ["every", "All Vehicles"],
              ] as const).map(([k, lbl]) => (
                <button
                  key={k}
                  onClick={() => { setFilter(k); setPage(1); }}
                  className={`rounded-lg border px-2.5 py-1 font-medium ${
                    filter === k ? "border-accent bg-accent/20 text-white" : "border-line bg-shell text-slate-400 hover:text-slate-100"
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>
          ) : (
            <StatusPill value={`${data?.total ?? 0} ${mode === "axles" ? "TO CHECK" : "U-TURNS"}`} />
          )
        }
      >
        {statusMsg && (
          <div className="mb-3 rounded-lg border border-cyanx/30 bg-cyanx/10 px-3 py-2 text-xs text-cyan-200">
            {statusMsg}
          </div>
        )}

        {isLoading ? (
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-3">
            {Array.from({ length: 6 }).map((_, i) => (
              <div key={i} className="h-64 animate-pulse rounded-xl bg-elev" />
            ))}
          </div>
        ) : !data || data.items.length === 0 ? (
          <EmptyState
            title="No flagged vehicles in this view"
            detail="All items matching this filter are clear or have been verified."
          />
        ) : (
          <>
            <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2 xl:grid-cols-3">
              {data.items.map((ev) => (
                <div
                  key={ev.id}
                  className="overflow-hidden rounded-xl border border-line bg-shell/70 transition-colors hover:border-accent/50"
                >
                  {/* Evidence Snapshot */}
                  <div className="relative h-44 bg-black">
                    {ev.has_snapshot ? (
                      <img
                        src={`${api.base}/events/${ev.id}/snapshot`}
                        alt={`Track #${ev.track_id}`}
                        onClick={() => setLightbox(ev)}
                        className="h-full w-full cursor-zoom-in object-contain"
                      />
                    ) : (
                      <div className="flex h-full items-center justify-center text-xs text-slate-500">
                        <Truck className="mr-1.5 h-4 w-4" /> Snapshot unavailable
                      </div>
                    )}
                    <div className="absolute left-2 top-2 flex gap-1.5">
                      <span className="rounded bg-black/75 px-1.5 py-0.5 font-mono text-[10px] text-cyanx">
                        #{ev.track_id}
                      </span>
                      {ev.is_uturn && (
                        <span className="inline-flex items-center gap-0.5 rounded bg-rose-600/90 px-1.5 py-0.5 text-[10px] font-medium text-white">
                          <RotateCcw className="h-2.5 w-2.5" /> U-Turn
                        </span>
                      )}
                    </div>
                    {ev.has_snapshot && (
                      <button
                        onClick={() => setLightbox(ev)}
                        title="Enlarge frame"
                        className="absolute bottom-2 right-2 rounded-md border border-white/20 bg-black/70 p-1 text-white hover:border-cyanx"
                      >
                        <Maximize2 className="h-3.5 w-3.5" />
                      </button>
                    )}
                  </div>

                  {/* Details & Timeline */}
                  <div className="space-y-2 p-3 text-xs">
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <div className="font-semibold text-white">{ev.vehicle_category}</div>
                        <div className="mt-0.5 text-[11px] text-slate-400">{dirText(ev.direction)}</div>
                      </div>
                      <StatusPill value={ev.review_state} />
                    </div>

                    <div className="rounded-lg border border-line bg-panel px-2.5 py-1.5 font-mono text-[10px] text-slate-300">
                      <div className="flex items-center justify-between gap-2">
                        <span className="inline-flex items-center gap-1 text-cyanx">
                          <Clock className="h-3 w-3" /> {ev.crossed_timestamp_iso ? ev.crossed_timestamp_iso.slice(0, 19).replace("T", " ") : "Time unverified"}
                        </span>
                        <span>+{fmtElapsed(ev.elapsed_sec)}</span>
                      </div>
                      <div className="mt-0.5 flex items-center justify-between text-slate-400">
                        <span>Frame #{ev.crossed_frame.toLocaleString()}</span>
                        <span>Axle: {ev.axle_count ?? ev.axle_status}</span>
                      </div>
                    </div>

                    {ev.uturn_note && (
                      <div className="truncate text-[10px] text-amber-300" title={ev.uturn_note}>
                        {ev.uturn_note}
                      </div>
                    )}

                    {ev.axle_status === "Unverified" && (
                      <div>
                        <div className="text-[11px] text-slate-400">What is it? One click saves it.</div>
                        <div className="mt-1 flex flex-wrap gap-1">
                          {AXLE_CHOICES.map(([label, type]) => (
                            <button key={type} onClick={() => save(ev, type)} className="rounded-md border border-line bg-elev px-2 py-1 text-[11px] font-medium text-slate-100 hover:border-cyanx">
                              {label}
                            </button>
                          ))}
                        </div>
                      </div>
                    )}

                    <label className="block text-[11px] text-slate-400">
                      Vehicle type
                      <select
                        value={chosen[ev.id] ?? ev.vehicle_category}
                        onChange={(e) => setChosen((c) => ({ ...c, [ev.id]: e.target.value }))}
                        className="mt-1 w-full rounded-md border border-line bg-shell px-2 py-1.5 text-xs text-slate-100 focus:border-accent focus:outline-none"
                      >
                        {!types.includes(ev.vehicle_category) && <option value={ev.vehicle_category}>{ev.vehicle_category} (choose type)</option>}
                        {types.map((t) => <option key={t} value={t}>{t}</option>)}
                      </select>
                    </label>

                    {/* Quick Reverify Actions */}
                    <div className="flex items-center gap-1.5 pt-1">
                      <button
                        onClick={() => reviewMut.mutate({ id: ev.id, payload: { reviewer: "operator", review_state: "CONFIRMED", ...(chosen[ev.id] && chosen[ev.id] !== ev.vehicle_category ? { vehicle_category: chosen[ev.id] } : {}), reason: "Reverified from snapshot" } })}
                        className="inline-flex flex-1 items-center justify-center gap-1 rounded-md bg-emerald-600 px-2 py-1 text-[11px] font-medium text-white hover:bg-emerald-500"
                      >
                        <CheckCircle2 className="h-3 w-3" /> Confirm
                      </button>
                      <button
                        onClick={() => reviewMut.mutate({ id: ev.id, payload: { reviewer: "operator", direction: ev.direction === "forward" ? "reverse" : "forward", review_state: ev.review_state, reason: "Direction swapped during review" } })}
                        className="inline-flex items-center justify-center gap-1 rounded-md border border-line bg-elev px-2 py-1 text-[11px] text-slate-200 hover:border-accent/50"
                        title="Swap travel direction"
                      >
                        <ArrowLeftRight className="h-3 w-3" /> Swap
                      </button>
                      <button
                        onClick={() => reviewMut.mutate({ id: ev.id, payload: { reviewer: "operator", review_state: "REJECTED", reason: "Rejected during manual review" } })}
                        className="inline-flex items-center justify-center gap-1 rounded-md bg-rose-600/85 px-2 py-1 text-[11px] font-medium text-white hover:bg-rose-500"
                      >
                        <XCircle className="h-3 w-3" /> Reject
                      </button>
                    </div>
                  </div>
                </div>
              ))}
            </div>

            <div className="mt-4 flex items-center justify-between text-xs text-slate-400">
              <span>
                Page {data.page} of {Math.max(1, Math.ceil(data.total / data.page_size))} ({data.total} total)
              </span>
              <div className="flex gap-2">
                <button disabled={page <= 1} onClick={() => setPage((p) => p - 1)} className="rounded border border-line bg-elev px-3 py-1 disabled:opacity-40">
                  Prev
                </button>
                <button disabled={page * data.page_size >= data.total} onClick={() => setPage((p) => p + 1)} className="rounded border border-line bg-elev px-3 py-1 disabled:opacity-40">
                  Next
                </button>
              </div>
            </div>
          </>
        )}
      </Card>

      {/* Enlarge Lightbox Modal */}
      {lightbox && (
        <div
          className="fixed inset-0 z-[100] flex items-center justify-center bg-black/85 p-4 backdrop-blur-sm"
          onClick={() => setLightbox(null)}
        >
          <div
            className="w-full max-w-3xl overflow-hidden rounded-xl border border-line bg-panel shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-line px-4 py-3">
              <div className="text-xs">
                <span className="font-mono text-cyanx">Track #{lightbox.track_id}</span>
                <span className="mx-2 text-slate-500">•</span>
                <span className="font-semibold text-white">{lightbox.vehicle_category}</span>
                <span className="mx-2 text-slate-500">•</span>
                <span className="text-slate-300">{dirText(lightbox.direction)}</span>
              </div>
              <button onClick={() => setLightbox(null)} className="rounded p-1 text-slate-400 hover:bg-elev hover:text-white">
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="bg-black p-2">
              <img
                src={`${api.base}/events/${lightbox.id}/snapshot`}
                alt={`Track #${lightbox.track_id}`}
                className={`${lightbox.side_pictures ? "max-h-[45vh]" : "max-h-[70vh]"} w-full object-contain`}
              />
              {Boolean(lightbox.side_pictures) && (
                <div className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-4">
                  {Array.from({ length: lightbox.side_pictures! }, (_, i) => (
                    <a key={i} href={`${api.base}/events/${lightbox.id}/pictures/${i}`} target="_blank" rel="noreferrer" title="Open full size">
                      <img src={`${api.base}/events/${lightbox.id}/pictures/${i}`} alt={`Same vehicle, picture ${i + 1}`} className="h-32 w-full object-contain" />
                    </a>
                  ))}
                </div>
              )}
            </div>
            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-line px-4 py-2.5 text-xs text-slate-300">
              <span className="font-mono">
                {lightbox.crossed_timestamp_iso.slice(0, 19).replace("T", " ")} • Elapsed +{fmtElapsed(lightbox.elapsed_sec)} • Frame #{lightbox.crossed_frame}
              </span>
              <span>Axle: {lightbox.axle_count ?? lightbox.axle_status} {lightbox.uturn_note ? `• ${lightbox.uturn_note}` : ""}</span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
