import React, { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  ArrowLeftRight, Download, FileSpreadsheet, FileText, ShieldCheck,
} from "lucide-react";
import { api } from "../api/client";
import { Card, EmptyState, StatusPill, ThreeBlockCounts } from "../components/common/ui";

export const ReportsPage: React.FC<{ jobId?: string }> = ({ jobId }) => {
  const qc = useQueryClient();
  const { data: rec, isLoading } = useQuery({
    queryKey: ["reconcile", jobId],
    queryFn: () => (jobId ? api.reconcile(jobId) : Promise.resolve(null)),
    enabled: Boolean(jobId),
  });
  const [actionMsg, setActionMsg] = useState("");

  const swapMut = useMutation({
    mutationFn: () => api.swapDirections(jobId!),
    onSuccess: (r: any) => {
      setActionMsg(`Swapped directions → ${r.direction_from} → ${r.direction_to} (no reprocessing required).`);
      qc.invalidateQueries({ queryKey: ["reconcile"] });
      qc.invalidateQueries({ queryKey: ["overview"] });
    },
  });

  const appendMut = useMutation({
    mutationFn: () => api.appendDaily(jobId!),
    onSuccess: (r: any) => setActionMsg(`Daily Data.xlsx updated: ${JSON.stringify(r)}`),
    onError: (e: Error) => setActionMsg(`Daily append failed: ${e.message}`),
  });

  if (!jobId) {
    return <EmptyState title="No job selected" detail="Choose a run from the top bar to reconcile and export reports." />;
  }

  return (
    <div className="space-y-4">
      <Card
        title="Hourly & Daily Excel / CSV Reporting"
        subtitle="Preserves official Hourly Data.xlsx (21 bilingual categories) & Daily Data.xlsx (Forward/Reverse blocks)"
        right={<StatusPill value={rec?.reconciled ? "RECONCILED" : "CHECK"} />}
      >
        {isLoading ? (
          <div className="h-24 animate-pulse rounded-lg bg-elev" />
        ) : rec ? (
          <div className="space-y-4 text-xs">
            <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
              <div className="rounded-lg border border-line bg-shell/70 p-3">
                <div className="text-slate-400">Canonical Total</div>
                <div className="mt-1 text-xl font-bold text-white">{String(rec.canonical_event_total)}</div>
              </div>
              <div className="rounded-lg border border-line bg-shell/70 p-3">
                <div className="text-slate-400">Forward / Reverse</div>
                <div className="mt-1 text-xl font-bold text-cyanx">{String(rec.forward_total)} / {String(rec.reverse_total)}</div>
              </div>
              <div className="rounded-lg border border-line bg-shell/70 p-3">
                <div className="text-slate-400">Rejected Excluded</div>
                <div className="mt-1 text-xl font-bold text-slate-300">{String(rec.rejected_total)}</div>
              </div>
              <div className="rounded-lg border border-line bg-shell/70 p-3">
                <div className="text-slate-400">Integrity Check</div>
                <div className="mt-1 flex items-center gap-1.5 text-sm font-semibold text-emerald-400">
                  <ShieldCheck className="h-4 w-4" /> {rec.reconciled ? "Matched 100%" : "Mismatch"}
                </div>
              </div>
            </div>

            <div className="flex flex-wrap gap-2">
              <a
                href={`${api.base}/reports/${jobId}/excel`}
                className={`inline-flex items-center gap-2 rounded-lg bg-emerald-600 px-3.5 py-2 font-medium text-white hover:bg-emerald-500 ${rec.excel_exists ? "" : "pointer-events-none opacity-40"}`}
              >
                <FileSpreadsheet className="h-4 w-4" /> Download Hourly Excel
              </a>
              <a
                href={`${api.base}/reports/${jobId}/csv`}
                className="inline-flex items-center gap-2 rounded-lg bg-accent px-3.5 py-2 font-medium text-white hover:bg-accent/90"
              >
                <Download className="h-4 w-4" /> Download Canonical CSV
              </a>
              <button
                onClick={() => appendMut.mutate()}
                disabled={appendMut.isPending}
                className="inline-flex items-center gap-2 rounded-lg border border-line bg-elev px-3.5 py-2 font-medium text-slate-100 hover:border-cyanx/50"
              >
                <FileText className="h-4 w-4" /> Append to Daily Data.xlsx
              </button>
              <button
                onClick={() => swapMut.mutate()}
                disabled={swapMut.isPending}
                className="inline-flex items-center gap-2 rounded-lg border border-line bg-elev px-3.5 py-2 font-medium text-slate-100 hover:border-accent/50"
              >
                <ArrowLeftRight className="h-4 w-4" /> Swap Forward / Reverse
              </button>
            </div>
            {actionMsg && <div className="rounded-lg border border-cyanx/30 bg-cyanx/10 px-3 py-2 text-cyan-200">{actionMsg}</div>}

            <ThreeBlockCounts
              fromLabel={String(rec.direction_from || "Origin")}
              toLabel={String(rec.direction_to || "Destination")}
              forwardTotal={Number(rec.forward_total || 0)}
              reverseTotal={Number(rec.reverse_total || 0)}
              combinedTotal={Number(rec.canonical_event_total || 0)}
              byForward={(rec.by_category_forward || {}) as Record<string, number>}
              byReverse={(rec.by_category_reverse || {}) as Record<string, number>}
              byTotal={(rec.by_category || {}) as Record<string, number>}
            />
          </div>
        ) : null}
      </Card>
    </div>
  );
};
