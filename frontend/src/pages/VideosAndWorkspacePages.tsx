import React, { useState } from "react";
import { createPortal } from "react-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  ArrowLeftRight, ChevronDown, Download, FileSpreadsheet, Film,
  Maximize2, ShieldCheck, X,
} from "lucide-react";
import { api } from "../api/client";
import type { JobRecord, VideoItem } from "../types/api";
import { CancelConfirmButton, Card, EmptyState, StatusPill, ThreeBlockCounts } from "../components/common/ui";

const CompletedRunDropdown: React.FC<{ job: JobRecord; videoName?: string }> = ({ job, videoName }) => {
  const qc = useQueryClient();
  const [open, setOpen] = useState(false);
  const [msg, setMsg] = useState("");
  const [enlargeOpen, setEnlargeOpen] = useState(false);

  const { data: rec, isLoading } = useQuery({
    queryKey: ["reconcile", job.id],
    queryFn: () => api.reconcile(job.id),
    enabled: open,
  });

  const swapMut = useMutation({
    mutationFn: () => api.swapDirections(job.id),
    onSuccess: (r: any) => {
      setMsg(`Swapped directions → ${r.direction_from} → ${r.direction_to} & ${r.direction_to} → ${r.direction_from}`);
      qc.invalidateQueries({ queryKey: ["reconcile", job.id] });
      qc.invalidateQueries({ queryKey: ["jobs"] });
      qc.invalidateQueries({ queryKey: ["overview"] });
    },
  });

  const deleteMut = useMutation({
    mutationFn: () => api.deleteJob(job.id),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["jobs"] });
      qc.invalidateQueries({ queryKey: ["overview"] });
      qc.invalidateQueries({ queryKey: ["flagged-events"] });
    },
    onError: (e: Error) => setMsg(`Delete failed: ${e.message}`),
  });

  const hasThumbs = Boolean(job.has_thumb_original || job.has_thumb_detected);

  return (
    <div className="overflow-hidden rounded-xl border border-line bg-panel transition-colors hover:border-accent/40">
      <div className="flex w-full items-center justify-between gap-3 px-4 py-3">
        <div className="flex min-w-0 items-center gap-3">
          {/* Dual Thumbnails: Original + Detected Road/Lines (click to enlarge!) */}
          {hasThumbs ? (
            <button
              type="button"
              onClick={() => setEnlargeOpen(true)}
              title="Click to enlarge Original & Detected frames"
              className="group relative flex shrink-0 items-center gap-1 rounded-lg border border-line bg-black p-0.5 hover:border-cyanx"
            >
              {job.has_thumb_original && (
                <img
                  src={`${api.base}/jobs/${job.id}/thumbnail/original`}
                  alt="Original frame"
                  className="h-12 w-16 rounded-l object-cover"
                />
              )}
              {job.has_thumb_detected && (
                <img
                  src={`${api.base}/jobs/${job.id}/thumbnail/detected`}
                  alt="Detected road and lines"
                  className="h-12 w-16 rounded-r object-cover"
                />
              )}
              <span className="absolute bottom-1 right-1 rounded bg-black/75 p-0.5 text-white opacity-80 group-hover:opacity-100">
                <Maximize2 className="h-2.5 w-2.5" />
              </span>
            </button>
          ) : (
            <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-lg bg-accent/15 text-accent">
              <Film className="h-4 w-4" />
            </div>
          )}

          {/* Clickable Header to Expand/Collapse Report */}
          <button
            type="button"
            onClick={() => setOpen((o) => !o)}
            className="min-w-0 flex-1 text-left"
          >
            <div className="flex flex-wrap items-center gap-2">
              <span className="truncate text-sm font-semibold text-white">{videoName || job.id}</span>
              <span className="rounded bg-elev px-1.5 py-0.5 font-mono text-[10px] text-cyanx">{job.id}</span>
            </div>
            <div className="mt-0.5 flex flex-wrap gap-2.5 text-xs text-slate-400">
              <span className="text-slate-300">
                {job.direction_from} → {job.direction_to} &amp; {job.direction_to} → {job.direction_from}
              </span>
              <span>• {job.total_events.toLocaleString()} vehicles</span>
              {job.finished_at && <span>• Finished {job.finished_at.slice(0, 16).replace("T", " ")}</span>}
              <span>• {job.time_verified ? job.time_source : "Time unverified"}</span>
            </div>
          </button>
        </div>

        <CancelConfirmButton
          icon="delete"
          label={deleteMut.isPending ? "Deleting..." : "Delete"}
          disabled={deleteMut.isPending}
          title="Delete this report?"
          detail={`${videoName || job.id}: ${job.total_events.toLocaleString()} vehicles, their pictures, your reviews and the hourly Excel file will be removed. This cannot be undone.`}
          keepLabel="Keep it"
          yesLabel="Yes, delete"
          onConfirm={() => deleteMut.mutate()}
        />
        <button
          type="button"
          onClick={() => setOpen((o) => !o)}
          className="flex shrink-0 items-center gap-2.5"
        >
          <StatusPill value={job.status} />
          <ChevronDown className={`h-4 w-4 text-slate-400 transition-transform ${open ? "rotate-180 text-white" : ""}`} />
        </button>
      </div>

      {open && (
        <div className="border-t border-line bg-shell/60 px-4 py-4 text-xs">
          {isLoading ? (
            <div className="h-20 animate-pulse rounded-lg bg-elev" />
          ) : rec ? (
            <div className="space-y-3">
              <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                <div className="rounded-lg border border-line bg-panel p-2.5">
                  <div className="text-slate-400">Total Vehicles</div>
                  <div className="mt-0.5 text-lg font-bold text-white">{String(rec.canonical_event_total)}</div>
                </div>
                <div className="rounded-lg border border-line bg-panel p-2.5">
                  <div className="text-slate-400">Forward / Reverse</div>
                  <div className="mt-0.5 text-lg font-bold text-cyanx">{String(rec.forward_total)} / {String(rec.reverse_total)}</div>
                </div>
                <div className="rounded-lg border border-line bg-panel p-2.5">
                  <div className="text-slate-400">Speed / Device</div>
                  <div className="mt-0.5 text-sm font-semibold text-slate-200">{job.processing_fps.toFixed(1)} fps • {job.device || "cpu"}</div>
                </div>
                <div className="rounded-lg border border-line bg-panel p-2.5">
                  <div className="text-slate-400">Integrity</div>
                  <div className="mt-0.5 flex items-center gap-1 text-sm font-semibold text-emerald-400">
                    <ShieldCheck className="h-4 w-4" /> {rec.reconciled ? "Reconciled" : "Check"}
                  </div>
                </div>
              </div>

              <div className="flex flex-wrap gap-2">
                <a
                  href={`${api.base}/reports/${job.id}/excel`}
                  className={`inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-500 ${rec.excel_exists ? "" : "pointer-events-none opacity-40"}`}
                >
                  <FileSpreadsheet className="h-3.5 w-3.5" /> Download Hourly Excel
                </a>
                <a
                  href={`${api.base}/reports/${job.id}/csv`}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-accent px-3 py-1.5 font-medium text-white hover:bg-accent/90"
                >
                  <Download className="h-3.5 w-3.5" /> Download CSV
                </a>
                <button
                  onClick={() => swapMut.mutate()}
                  disabled={swapMut.isPending}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-line bg-elev px-3 py-1.5 font-medium text-slate-100 hover:border-accent/50"
                >
                  <ArrowLeftRight className="h-3.5 w-3.5" /> Swap Forward / Reverse
                </button>
              </div>
              {msg && <div className="rounded-lg border border-cyanx/30 bg-cyanx/10 px-3 py-2 text-cyan-200">{msg}</div>}

              <ThreeBlockCounts
                fromLabel={String(rec.direction_from || job.direction_from)}
                toLabel={String(rec.direction_to || job.direction_to)}
                forwardTotal={Number(rec.forward_total || 0)}
                reverseTotal={Number(rec.reverse_total || 0)}
                combinedTotal={Number(rec.canonical_event_total || 0)}
                byForward={(rec.by_category_forward || {}) as Record<string, number>}
                byReverse={(rec.by_category_reverse || {}) as Record<string, number>}
                byTotal={(rec.by_category || {}) as Record<string, number>}
              />
            </div>
          ) : (
            <EmptyState title="Report unavailable" detail="Could not load reconciliation summary for this run." />
          )}
        </div>
      )}

      {/* Side-by-Side Enlarge Lightbox Modal */}
      {enlargeOpen && createPortal(
        <div
          className="fixed inset-0 z-[100] flex items-center justify-center bg-black/85 p-4 backdrop-blur-sm"
          onClick={() => setEnlargeOpen(false)}
        >
          <div
            className="w-full max-w-6xl overflow-hidden rounded-xl border border-line bg-panel shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-line px-4 py-3">
              <div className="text-xs">
                <span className="font-semibold text-white">{videoName || job.id}</span>
                <span className="mx-2 text-slate-500">•</span>
                <span className="text-cyanx">{job.direction_from} → {job.direction_to} &amp; {job.direction_to} → {job.direction_from}</span>
              </div>
              <button onClick={() => setEnlargeOpen(false)} className="rounded p-1 text-slate-400 hover:bg-elev hover:text-white">
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="grid grid-cols-1 gap-3 bg-shell p-3 md:grid-cols-2">
              {job.has_thumb_original && (
                <div className="space-y-1.5">
                  <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-300">Original Video Frame (CCTV OSD)</div>
                  <img
                    src={`${api.base}/jobs/${job.id}/thumbnail/original`}
                    alt="Original CCTV frame"
                    className="max-h-[70vh] w-full rounded-lg border border-line bg-black object-contain"
                  />
                </div>
              )}
              {job.has_thumb_detected && (
                <div className="space-y-1.5">
                  <div className="text-[11px] font-semibold uppercase tracking-wide text-cyanx">Detected Road Zone &amp; Counting Lines</div>
                  <img
                    src={`${api.base}/jobs/${job.id}/thumbnail/detected`}
                    alt="Detected road and counting lines"
                    className="max-h-[70vh] w-full rounded-lg border border-line bg-black object-contain"
                  />
                </div>
              )}
            </div>
          </div>
        </div>,
        document.body,
      )}
    </div>
  );
};

export const VideoLibraryPage: React.FC = () => {
  const { data: jobs = [], isLoading } = useQuery({ queryKey: ["jobs"], queryFn: api.jobs, refetchInterval: 5000 });
  const { data: videos = [] } = useQuery({ queryKey: ["videos"], queryFn: api.videos });
  const videoNameMap = new Map<number, string>(videos.map((v: VideoItem) => [v.id, v.filename]));

  const completedJobs = jobs.filter((j) => j.status.includes("COMPLETE") || (j.status !== "RUNNING" && j.total_events > 0));

  return (
    <div className="space-y-4">
      <Card
        title="Completed Video Reports Library"
        subtitle="Click thumbnails to enlarge Original & Detected frames. Click any row to expand its 3-block output report. Videos are NOT retained."
        right={<StatusPill value={`${completedJobs.length} COMPLETED`} />}
      >
        {isLoading ? (
          <div className="h-40 animate-pulse rounded-lg bg-elev" />
        ) : completedJobs.length === 0 ? (
          <EmptyState
            title="No completed runs yet"
            detail="Upload and process a video from Overview. Once complete, its report appears here as a dropdown."
          />
        ) : (
          <div className="space-y-2.5">
            {completedJobs.map((job) => (
              <CompletedRunDropdown
                key={job.id}
                job={job}
                videoName={job.video_id ? videoNameMap.get(job.video_id) : undefined}
              />
            ))}
          </div>
        )}
      </Card>
    </div>
  );
};
