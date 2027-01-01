import React from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowLeft, Download, FileSpreadsheet, Radio, Upload } from "lucide-react";
import { api } from "../api/client";
import { CancelConfirmButton, EmptyState, StatusPill } from "../components/common/ui";

interface Props {
  jobId?: string;
  onBack: () => void;
}

const CompactBlock: React.FC<{
  title: string;
  total: number;
  counts: Record<string, number>;
  borderCls: string;
  totalCls: string;
}> = ({ title, total, counts, borderCls, totalCls }) => {
  const entries = Object.entries(counts || {}).slice(0, 6);
  return (
    <div className={`flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden rounded-lg border ${borderCls} bg-shell/50`}>
      <div className="flex shrink-0 items-center justify-between gap-2 border-b border-line px-2.5 py-1.5">
        <span className="truncate text-[11px] font-semibold text-white">{title}</span>
        <span className={`shrink-0 text-xs font-bold tabular-nums ${totalCls}`}>{total.toLocaleString()}</span>
      </div>
      <div className="grid min-w-0 grid-cols-2 gap-x-2.5 gap-y-0.5 overflow-hidden px-2.5 py-1.5 text-[10px]">
        {entries.length === 0 ? (
          <span className="col-span-2 text-slate-500">0 vehicles</span>
        ) : (
          entries.map(([cat, cnt]) => (
            <div key={cat} className="flex min-w-0 items-center justify-between gap-1">
              <span className="truncate text-slate-300">{cat}</span>
              <span className="shrink-0 font-medium tabular-nums text-white">{cnt}</span>
            </div>
          ))
        )}
      </div>
    </div>
  );
};

export const LiveProcessingPage: React.FC<Props> = ({ jobId, onBack }) => {
  const qc = useQueryClient();

  const { data: live } = useQuery({
    queryKey: ["live-counts", jobId],
    queryFn: () => (jobId ? api.liveCounts(jobId) : Promise.resolve(null)),
    enabled: Boolean(jobId),
    refetchInterval: (q) => {
      const st = String((q.state.data as any)?.status || "RUNNING");
      return st === "RUNNING" ? 1500 : false;
    },
  });

  const cancelMut = useMutation({
    mutationFn: () => api.cancelJob(jobId!),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["jobs"] });
      qc.invalidateQueries({ queryKey: ["live-counts", jobId] });
    },
  });

  if (!jobId) {
    return (
      <div className="flex h-full flex-col items-center justify-center">
        <div className="w-full max-w-md space-y-3 text-center">
          <EmptyState
            title="No video is currently processing"
            detail="Upload a CCTV recording from Overview to watch live detection and counts here."
          />
          <button
            onClick={onBack}
            className="inline-flex items-center gap-2 rounded-lg bg-accent px-4 py-2 text-xs font-medium text-white hover:bg-accent/90"
          >
            <Upload className="h-3.5 w-3.5" /> Go to Upload in Overview
          </button>
        </div>
      </div>
    );
  }

  const status = String(live?.status || "RUNNING");
  const isRunning = status === "RUNNING";
  const pct = Number(live?.progress_pct || 0);
  const fromLbl = String(live?.direction_from || "Origin");
  const toLbl = String(live?.direction_to || "Destination");
  const total = Number(live?.total || 0);
  const fwdTotal = Number(live?.forward_total || 0);
  const revTotal = Number(live?.reverse_total || 0);
  const uturns = Number(live?.uturns || 0);

  return (
    <div className="flex h-full min-h-0 min-w-0 flex-col gap-2 overflow-hidden">
      {/* Compact Header Row */}
      <div className="flex shrink-0 items-center justify-between gap-2 overflow-hidden">
        <button
          onClick={onBack}
          className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-line bg-panel px-2.5 py-1 text-xs font-medium text-slate-200 hover:border-accent/50"
        >
          <ArrowLeft className="h-3.5 w-3.5" /> Overview
        </button>

        <div className="flex min-w-0 items-center gap-2">
          {isRunning && (
            <span className="inline-flex shrink-0 items-center gap-1 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[10px] font-medium text-emerald-300">
              <Radio className="h-3 w-3 animate-pulse" /> LIVE
            </span>
          )}
          <span className="truncate font-mono text-xs text-cyanx">{jobId}</span>
          <span className="shrink-0 text-xs font-bold tabular-nums text-white">{pct.toFixed(1)}%</span>
          <StatusPill value={status} />
          {isRunning && (
            <CancelConfirmButton
              label="Cancel"
              compact
              disabled={cancelMut.isPending}
              onConfirm={() => cancelMut.mutate()}
            />
          )}
        </div>
      </div>

      {/* Zero-Scroll Desktop-Fit Split Stage */}
      <div className="grid min-h-0 min-w-0 flex-1 grid-cols-1 gap-2.5 overflow-hidden lg:grid-cols-12">
        {/* Enlarged Live Video */}
        <div className="flex min-h-0 min-w-0 flex-col overflow-hidden rounded-xl border border-line bg-panel p-2 lg:col-span-8">
          <div className="relative flex min-h-0 flex-1 items-center justify-center overflow-hidden rounded-lg border border-line bg-black">
            {isRunning ? (
              <img
                src={`${api.base}/jobs/${jobId}/preview-stream`}
                alt="Enlarged live processing stream"
                className="max-h-full max-w-full object-contain"
              />
            ) : (
              <div className="space-y-2.5 p-6 text-center text-xs text-slate-300">
                <div className="text-base font-semibold text-white">Processing {status}</div>
                <div className="text-slate-400">Live video stream ended. Final counts remain shown on the right.</div>
                <div className="flex flex-wrap justify-center gap-2 pt-1">
                  <a href={`${api.base}/reports/${jobId}/excel`} className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-500">
                    <FileSpreadsheet className="h-3.5 w-3.5" /> Hourly Excel
                  </a>
                  <a href={`${api.base}/reports/${jobId}/csv`} className="inline-flex items-center gap-1.5 rounded-lg bg-accent px-3 py-1.5 font-medium text-white hover:bg-accent/90">
                    <Download className="h-3.5 w-3.5" /> CSV
                  </a>
                </div>
              </div>
            )}
          </div>

          <div className="mt-2 shrink-0 space-y-1">
            <div className="h-1.5 overflow-hidden rounded-full bg-elev">
              <div
                className="h-full rounded-full bg-gradient-to-r from-accent to-cyanx transition-all"
                style={{ width: `${Math.min(100, Math.max(isRunning ? 2 : 0, pct))}%` }}
              />
            </div>
            <div className="flex items-center justify-between gap-2 text-[10px] text-slate-400">
              <span className="truncate">{String(live?.message || "Starting...")}</span>
              <span className="shrink-0 font-mono">Frame {Number(live?.current_frame || 0).toLocaleString()}</span>
            </div>
          </div>
        </div>

        {/* Right Live Counts Panel — fits 100% inside viewport with zero X or Y overflow */}
        <div className="flex min-h-0 min-w-0 flex-col gap-2 overflow-hidden rounded-xl border border-line bg-panel p-2 lg:col-span-4">
          <div className="grid shrink-0 grid-cols-2 gap-2">
            <div className="rounded-lg border border-accent/40 bg-accent/10 px-2 py-1.5 text-center">
              <div className="text-[10px] font-medium uppercase tracking-wide text-slate-300">Total</div>
              <div className="text-xl font-bold leading-tight tabular-nums text-white">{total.toLocaleString()}</div>
            </div>
            <div className="rounded-lg border border-line bg-shell/70 px-2 py-1.5 text-center">
              <div className="text-[10px] font-medium uppercase tracking-wide text-slate-400">U-Turns</div>
              <div className="text-xl font-bold leading-tight tabular-nums text-cyanx">{uturns.toLocaleString()}</div>
            </div>
          </div>

          <CompactBlock
            title={`${fromLbl} → ${toLbl}`}
            total={fwdTotal}
            counts={(live?.by_forward || {}) as Record<string, number>}
            borderCls="border-accent/40"
            totalCls="text-accent"
          />
          <CompactBlock
            title={`${toLbl} → ${fromLbl}`}
            total={revTotal}
            counts={(live?.by_reverse || {}) as Record<string, number>}
            borderCls="border-cyanx/40"
            totalCls="text-cyanx"
          />
          <CompactBlock
            title="Total (Both)"
            total={total}
            counts={(live?.by_total || {}) as Record<string, number>}
            borderCls="border-emerald-500/40"
            totalCls="text-emerald-400"
          />
        </div>
      </div>
    </div>
  );
};
