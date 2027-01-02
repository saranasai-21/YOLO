import React, { useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Activity, AlertTriangle, ArrowLeftRight, CheckCircle2, Download,
  FileSpreadsheet, HelpCircle, Layers, Maximize2, Play, RotateCcw,
  ShieldAlert, Timer, Truck, Upload, Video,
} from "lucide-react";
import {
  Bar, BarChart, CartesianGrid, Cell, Pie, PieChart,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { api } from "../api/client";
import { LineApproval } from "../components/LineApproval";
import { TrafficTimeline } from "../components/TrafficTimeline";
import type { JobRecord, OverviewResponse, Timeline } from "../types/api";
import { CancelConfirmButton, Card, EmptyState, KpiCard, StatusPill, ThreeBlockCounts } from "../components/common/ui";

const COLORS = ["#7c5cff", "#22d3ee", "#10b981", "#f59e0b", "#ec4899", "#6366f1", "#14b8a6", "#f97316"];

type VisMode = "auto" | "normal" | "night" | "foggy";

interface LiveCounts {
  total: number; forward_total: number; reverse_total: number; uturns: number;
  direction_from: string; direction_to: string; by_total: Record<string, number>; timeline?: Timeline; processing_seconds?: number;
}

const duration = (sec?: number) => {
  if (!sec) return "–";
  const s = Math.round(sec), h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  return h ? `${h}h ${m}m` : m ? `${m}m ${s % 60}s` : `${s}s`;
};

interface Props {
  data?: OverviewResponse;
  loading: boolean;
  showOutput: boolean;
  onNavigate: (page: string) => void;
  onJobStarted: (id: string) => void;
  onOpenLive: (id: string) => void;
}

export const OverviewPage: React.FC<Props> = ({ data, loading, showOutput, onNavigate, onJobStarted, onOpenLive }) => {
  const qc = useQueryClient();
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [visMode, setVisMode] = useState<VisMode>("auto");
  const [dirFrom, setDirFrom] = useState("");
  const [dirTo, setDirTo] = useState("");
  const [manualStart, setManualStart] = useState("");
  const [uploadStatus, setUploadStatus] = useState("");
  const [reportMsg, setReportMsg] = useState("");
  const prevRunningRef = useRef<string | null>(null);

  const { data: jobs = [] } = useQuery({
    queryKey: ["jobs"],
    queryFn: api.jobs,
    refetchInterval: 2500,
  });

  const runningJob: JobRecord | undefined = jobs.find((j) => j.status === "RUNNING");

  // Auto-refresh Overview outputs the moment a running job finishes
  useEffect(() => {
    const curId = runningJob?.id || null;
    if (prevRunningRef.current && !curId) {
      qc.invalidateQueries({ queryKey: ["overview"] });
      qc.invalidateQueries({ queryKey: ["reconcile"] });
      onJobStarted(prevRunningRef.current);
      setUploadStatus("Processing complete — output report updated below. Uploaded video copy is not retained to save disk space.");
    }
    prevRunningRef.current = curId;
  }, [runningJob?.id, qc, onJobStarted]);

  const startUploadAndProcess = useMutation({
    mutationFn: async () => {
      if (!selectedFile) throw new Error("Choose a recorded CCTV video file first.");
      setUploadStatus(`Uploading ${selectedFile.name}...`);
      const up = await api.uploadVideo(selectedFile);
      setUploadStatus(`Starting processing for ${up.filename}...`);
      const fd = new FormData();
      fd.append("video_id", String(up.id));
      fd.append("visibility_mode", visMode);
      fd.append("ask_lines", "true");
      fd.append("direction_from", dirFrom.trim());
      fd.append("direction_to", dirTo.trim());
      if (manualStart.trim()) fd.append("manual_start_dt", manualStart.trim());
      return api.createJob(fd);
    },
    onSuccess: (res) => {
      setSelectedFile(null);
      setUploadStatus(`Running job ${res.id} — live progress shown below.`);
      qc.invalidateQueries({ queryKey: ["jobs"] });
      onJobStarted(res.id);
    },
    onError: (e: Error) => setUploadStatus(`Error: ${e.message}`),
  });

  const cancelMut = useMutation({
    mutationFn: (id: string) => api.cancelJob(id),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["jobs"] }),
  });

  // Between upload and counting: the road is found, then the user checks it
  const { data: setup } = useQuery({
    queryKey: ["line-setup", runningJob?.id],
    queryFn: () => api.lineSetup(runningJob!.id),
    enabled: Boolean(runningJob),
    refetchInterval: (q) => (q.state.data?.stage === "counting" ? false : 1000),
  });
  const preparing = Boolean(runningJob) && setup?.stage !== "counting";

  const activeJob = data?.active_job;
  // While a video is processing nothing is saved yet, so the cards read the live counts instead
  const isLive = Boolean(runningJob && activeJob?.id === runningJob.id);
  const { data: liveRaw } = useQuery({
    queryKey: ["live-counts-overview", runningJob?.id],
    queryFn: () => api.liveCounts(runningJob!.id),
    enabled: isLive,
    refetchInterval: 1500,
  });
  const live = isLive && liveRaw ? (liveRaw as unknown as LiveCounts) : undefined;
  const { data: rec } = useQuery({
    queryKey: ["reconcile", activeJob?.id],
    queryFn: () => api.reconcile(activeJob!.id),
    enabled: Boolean(activeJob?.id) && (showOutput || Boolean(runningJob)),
  });
  const swapMut = useMutation({
    mutationFn: () => api.swapDirections(activeJob!.id),
    onSuccess: (r: any) => {
      setReportMsg(`Swapped directions → ${r.direction_from} → ${r.direction_to}`);
      qc.invalidateQueries({ queryKey: ["overview"] });
      qc.invalidateQueries({ queryKey: ["jobs"] });
    },
  });

  const renderUploadPanel = () => (
    <Card
      title="Upload & Process CCTV Video"
      subtitle="Upload a recording here to process automatically and display the output report right below. Videos are NOT permanently stored after processing."
      right={runningJob ? <StatusPill value={`${runningJob.progress_pct.toFixed(1)}% RUNNING`} /> : <StatusPill value="READY" />}
    >
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-12">
        <div className="lg:col-span-5">
          <label className="flex h-full min-h-[96px] cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed border-accent/50 bg-shell/70 px-4 py-3 text-center text-xs transition-colors hover:border-accent hover:bg-elev/50">
            <Upload className="mb-1.5 h-5 w-5 text-accent" />
            {selectedFile ? (
              <span className="font-medium text-white">{selectedFile.name} ({(selectedFile.size / (1024 * 1024)).toFixed(1)} MB)</span>
            ) : (
              <>
                <span className="font-medium text-slate-200">Click to choose CCTV video (.dav, .mp4, .avi, .mkv)</span>
                <span className="mt-0.5 text-[11px] text-slate-500">Only reports & event counts are kept — no video storage bloat</span>
              </>
            )}
            <input
              type="file"
              accept=".dav,.mp4,.avi,.mkv,.mov"
              className="hidden"
              onChange={(e) => {
                setSelectedFile(e.target.files?.[0] || null);
                setUploadStatus("");
              }}
            />
          </label>
        </div>

        <div className="grid grid-cols-2 gap-2.5 text-xs lg:col-span-7 sm:grid-cols-4">
          <div>
            <label className="mb-1 block text-slate-400">From (opt.)</label>
            <input placeholder="Auto from video" value={dirFrom} onChange={(e) => setDirFrom(e.target.value)} className="w-full rounded-lg border border-line bg-shell px-2.5 py-2 text-slate-100" />
          </div>
          <div>
            <label className="mb-1 block text-slate-400">To (opt.)</label>
            <input placeholder="Auto from video" value={dirTo} onChange={(e) => setDirTo(e.target.value)} className="w-full rounded-lg border border-line bg-shell px-2.5 py-2 text-slate-100" />
          </div>
          <div>
            <label className="mb-1 block text-slate-400">Visibility</label>
            <select value={visMode} onChange={(e) => setVisMode(e.target.value as VisMode)} className="w-full rounded-lg border border-line bg-shell px-2.5 py-2 text-slate-100">
              <option value="auto">Automatic</option>
              <option value="normal">Day</option>
              <option value="night">Night</option>
              <option value="foggy">Foggy</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-slate-400">Start Time (opt.)</label>
            <input placeholder="Auto OCR" value={manualStart} onChange={(e) => setManualStart(e.target.value)} className="w-full rounded-lg border border-line bg-shell px-2.5 py-2 font-mono text-slate-100" />
          </div>
          <div className="col-span-2 flex flex-wrap items-center gap-2 sm:col-span-4">
            <button
              disabled={!selectedFile || startUploadAndProcess.isPending || Boolean(runningJob)}
              onClick={() => startUploadAndProcess.mutate()}
              className="inline-flex items-center gap-2 rounded-lg bg-emerald-600 px-4 py-2 font-medium text-white hover:bg-emerald-500 disabled:opacity-40"
            >
              <Play className="h-3.5 w-3.5" />
              {startUploadAndProcess.isPending ? "Starting..." : "Upload & Start Processing"}
            </button>
            {runningJob && (
              <CancelConfirmButton
                label="Cancel Job"
                disabled={cancelMut.isPending}
                onConfirm={() => cancelMut.mutate(runningJob.id)}
              />
            )}
            {uploadStatus && <span className="text-[11px] text-cyan-200">{uploadStatus}</span>}
          </div>
        </div>
      </div>

      {/* Step 1: find the road. Step 2: the user checks it. Then counting starts. */}
      {runningJob && preparing && (
        <div className="mt-4">
          {setup?.stage === "waiting" && setup.lines ? (
            <LineApproval key={runningJob.id} jobId={runningJob.id} setup={setup} onDone={() => { qc.invalidateQueries({ queryKey: ["line-setup"] }); qc.invalidateQueries({ queryKey: ["jobs"] }); }} />
          ) : (
            <div role="status" className="flex items-center gap-3 rounded-lg border border-line bg-shell/80 p-4 text-sm text-slate-200">
              <span className="h-4 w-4 shrink-0 animate-spin rounded-full border-2 border-accent border-t-transparent" />
              <span>Looking for the road and where to put the counting lines. You can check them here before counting starts.</span>
            </div>
          )}
        </div>
      )}

      {/* Live Processing Progress & Preview */}
      {runningJob && !preparing && (
        <div className="mt-4 grid grid-cols-1 gap-3 rounded-lg border border-cyanx/30 bg-shell/80 p-3 md:grid-cols-12">
          <div className="space-y-2 md:col-span-7">
            <div className="flex items-center justify-between text-xs">
              <span className="font-mono font-semibold text-cyanx">{runningJob.id}</span>
              <span className="tabular-nums font-bold text-white">{runningJob.progress_pct.toFixed(1)}%</span>
            </div>
            <div className="h-2.5 overflow-hidden rounded-full bg-elev">
              <div className="h-full rounded-full bg-gradient-to-r from-accent to-cyanx transition-all" style={{ width: `${Math.min(100, Math.max(2, runningJob.progress_pct))}%` }} />
            </div>
            <div className="text-xs text-slate-300">{runningJob.message}</div>
          </div>
          <div className="relative overflow-hidden rounded border border-line bg-black md:col-span-5">
            <img
              src={`${api.base}/jobs/${runningJob.id}/preview-stream`}
              alt="Live processing preview"
              className="h-32 w-full object-contain"
              onError={(e) => { (e.target as HTMLImageElement).style.opacity = "0.2"; }}
            />
            <button
              onClick={() => onOpenLive(runningJob.id)}
              title="Enlarge live video & live counts"
              className="absolute bottom-2 right-2 inline-flex items-center gap-1 rounded-md border border-white/20 bg-black/75 px-2.5 py-1 text-[11px] font-medium text-white backdrop-blur transition-colors hover:border-cyanx hover:bg-accent/80"
            >
              <Maximize2 className="h-3 w-3" /> Enlarge
            </button>
          </div>
        </div>
      )}
    </Card>
  );

  const canShowOutput = showOutput || Boolean(runningJob);

  if (preparing) return <div className="space-y-4">{renderUploadPanel()}</div>;

  if (!canShowOutput) {
    return (
      <div className="space-y-4">
        {renderUploadPanel()}
        <div className="rounded-xl border border-dashed border-line bg-panel/60 p-6 text-center text-xs text-slate-400">
          Output reports, KPI cards, and charts appear here once you upload a video and start processing.{" "}
          <button onClick={() => onNavigate("videos")} className="font-medium text-cyanx hover:underline">
            View previous completed runs in Video Library →
          </button>
        </div>
      </div>
    );
  }

  if (loading) {
    return (
      <div className="space-y-4">
        {renderUploadPanel()}
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
          {Array.from({ length: 4 }).map((_, i) => (
            <div key={i} className="h-28 animate-pulse rounded-xl border border-line bg-panel" />
          ))}
        </div>
      </div>
    );
  }

  if (!data || !activeJob) {
    return (
      <div className="space-y-4">
        {renderUploadPanel()}
        <EmptyState
          title="No completed output report yet"
          detail="Upload a recorded CCTV video above — as soon as processing finishes, the full report appears right here."
        />
      </div>
    );
  }

  const { axle_distribution, warnings } = data;
  const kpis = live
    ? { ...data.kpis, total_vehicles: live.total, forward: live.forward_total, reverse: live.reverse_total, uturns: live.uturns }
    : data.kpis;
  const category_distribution = live
    ? Object.entries(live.by_total ?? {}).map(([name, value]) => ({ name, value }))
    : data.category_distribution;
  const dirFromName = live?.direction_from ?? activeJob.direction_from;
  const dirToName = live?.direction_to ?? activeJob.direction_to;
  const direction_distribution = live
    ? [
        { name: `${dirFromName} → ${dirToName}`, value: live.forward_total },
        { name: `${dirToName} → ${dirFromName}`, value: live.reverse_total },
      ]
    : data.direction_distribution;
  const AFTER = "Ready when the video finishes";
  const topCats = category_distribution.slice(0, 7);
  const otherSum = category_distribution.slice(7).reduce((s, x) => s + x.value, 0);
  const pieData = otherSum > 0 ? [...topCats, { name: "Other classes", value: otherSum }] : topCats;
  const totalCat = pieData.reduce((s, x) => s + x.value, 0) || 1;
  const uturnPct = kpis.total_vehicles > 0 ? ((kpis.uturns / kpis.total_vehicles) * 100).toFixed(1) : "0.0";

  return (
    <div className="space-y-5">
      {renderUploadPanel()}

      {/* Top KPI Row */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-3 xl:grid-cols-7">
        <KpiCard label="Total Vehicles" value={kpis.total_vehicles.toLocaleString()} sub={`${isLive ? "Live • " : ""}${dirFromName} → ${dirToName} & ${dirToName} → ${dirFromName}`} icon={<Activity className="h-4 w-4" />} color="text-accent" />
        <KpiCard label="Confirmed" value={isLive ? "–" : kpis.confirmed.toLocaleString()} sub={isLive ? AFTER : `${((kpis.confirmed / Math.max(kpis.total_vehicles, 1)) * 100).toFixed(1)}% of events`} icon={<CheckCircle2 className="h-4 w-4" />} color="text-emerald-400" />
        <button onClick={() => onNavigate("review")} className="h-full text-left focus:outline-none [&>*]:h-full">
          <KpiCard label="Review Required" value={isLive ? "–" : kpis.review_required.toLocaleString()} sub={isLive ? AFTER : "Click to reverify frames →"} icon={<AlertTriangle className="h-4 w-4" />} color="text-amber-400" />
        </button>
        <KpiCard label="Unknown / Rejected" value={isLive ? "–" : `${kpis.unknown} / ${kpis.rejected}`} sub={isLive ? AFTER : "Strict uncertainty policy"} icon={<HelpCircle className="h-4 w-4" />} color="text-slate-300" />
        <KpiCard label="Axle Verified" value={isLive ? "–" : kpis.axle_verified.toLocaleString()} sub={isLive ? AFTER : `${kpis.axle_unverified} unverified trucks`} icon={<Truck className="h-4 w-4" />} color="text-cyanx" />
        <button onClick={() => onNavigate("uturns")} className="h-full text-left focus:outline-none [&>*]:h-full">
          <KpiCard label="U-Turns Flagged" value={kpis.uturns.toLocaleString()} sub={isLive ? `${uturnPct}% • Live` : `${uturnPct}% • Click to inspect →`} icon={<RotateCcw className="h-4 w-4" />} color={Number(uturnPct) > 10 ? "text-rose-400" : "text-indigo-400"} />
        </button>
        <KpiCard label="Processing Time" value={duration(live ? live.processing_seconds : isLive ? undefined : activeJob.processing_seconds)} sub={isLive ? "Running now" : "Time taken to process this video"} icon={<Timer className="h-4 w-4" />} color="text-emerald-400" />
      </div>

      {/* Main Analytics Row */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <Card className="xl:col-span-8" title="Traffic Over the Hour" subtitle="Select a box to see those 15 minutes on their own" right={<StatusPill value={activeJob.status} />}>
          <TrafficTimeline key={activeJob.id} timeline={live?.timeline ?? (isLive ? undefined : data.timeline)} isLive={isLive} from={dirFromName} to={dirToName} />
        </Card>

        <Card
          className="xl:col-span-4"
          title="Vehicle Category Distribution"
          subtitle="Canonical deduplicated events"
          right={<button onClick={() => onNavigate("reports")} className="text-xs text-cyanx hover:underline">Full report →</button>}
        >
          <div className="flex flex-col items-center gap-3">
            <div className="h-44 w-44 shrink-0">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie data={pieData} dataKey="value" nameKey="name" innerRadius={46} outerRadius={74} paddingAngle={2} stroke="none">
                    {pieData.map((_, i) => <Cell key={i} fill={COLORS[i % COLORS.length]} />)}
                  </Pie>
                  <Tooltip contentStyle={{ background: "#0f1422", border: "1px solid #1f2940", borderRadius: 8, fontSize: 12 }} />
                </PieChart>
              </ResponsiveContainer>
            </div>
            <div className="w-full space-y-1.5 text-xs">
              {pieData.map((c, i) => (
                <div key={c.name} className="flex items-center justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-2">
                    <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: COLORS[i % COLORS.length] }} />
                    <span className="truncate text-slate-300">{c.name}</span>
                  </div>
                  <div className="shrink-0 tabular-nums text-slate-100">
                    {c.value} <span className="text-slate-500">({((c.value / totalCat) * 100).toFixed(1)}%)</span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </Card>
      </div>

      {/* Bottom Row */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <Card className="xl:col-span-4" title="Traffic Volume by Direction" subtitle="Provisional until verified in calibration">
          <div className="space-y-4 pt-1">
            {direction_distribution.map((d, i) => {
              const pct = kpis.total_vehicles > 0 ? (d.value / kpis.total_vehicles) * 100 : 0;
              return (
                <div key={d.name}>
                  <div className="mb-1 flex items-center justify-between text-xs">
                    <span className="flex items-center gap-1.5 text-slate-300"><ArrowLeftRight className="h-3.5 w-3.5 text-slate-400" /> {d.name}</span>
                    <span className="font-semibold tabular-nums text-white">{d.value.toLocaleString()} ({pct.toFixed(1)}%)</span>
                  </div>
                  <div className="h-2.5 overflow-hidden rounded-full bg-elev">
                    <div className="h-full rounded-full transition-all" style={{ width: `${pct}%`, background: i === 0 ? "#7c5cff" : "#22d3ee" }} />
                  </div>
                </div>
              );
            })}
          </div>
        </Card>

        <Card className="xl:col-span-4" title="Axle Position Readings" subtitle="One-side positions (dual tyre = 1 axle)">
          {axle_distribution.length === 0 ? (
            <EmptyState title={isLive ? "Video is being processed" : "No commercial axle readings"} detail={isLive ? "Axle readings are ready when the video finishes." : "No truck/LCV axle observations recorded in this run."} />
          ) : (
            <div className="h-44 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={axle_distribution} margin={{ top: 6, right: 8, left: -16, bottom: 0 }}>
                  <CartesianGrid stroke="#1f2940" strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="name" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                  <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} />
                  <Tooltip contentStyle={{ background: "#0f1422", border: "1px solid #1f2940", borderRadius: 8, fontSize: 12 }} />
                  <Bar dataKey="value" name="Vehicles" fill="#22d3ee" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </Card>

        <Card className="xl:col-span-4" title="Recent Completed Runs" right={<button onClick={() => onNavigate("videos")} className="text-xs text-cyanx hover:underline">Video Library →</button>}>
          <div className="space-y-2">
            {data.available_jobs.slice(0, 3).map((j) => (
              <div key={j.id} className="flex items-center justify-between rounded-lg border border-line bg-shell/60 px-3 py-2 text-xs">
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5 font-mono text-slate-200"><Video className="h-3.5 w-3.5 text-accent" /> {j.id}</div>
                  <div className="mt-0.5 truncate text-slate-400">{j.total_events.toLocaleString()} events • {j.processing_fps.toFixed(1)} fps</div>
                </div>
                <StatusPill value={j.status} />
              </div>
            ))}
            {warnings.length > 0 ? (
              warnings.slice(0, 1).map((w) => (
                <div key={w.id} className="flex items-start gap-2 rounded-lg border border-amber-500/25 bg-amber-500/5 px-3 py-2 text-xs text-amber-200">
                  <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                  <span className="line-clamp-2"><b>{w.stage}:</b> {w.message}</span>
                </div>
              ))
            ) : (
              <div className="flex items-center gap-2 rounded-lg border border-line bg-shell/50 px-3 py-2 text-xs text-slate-400">
                <Layers className="h-3.5 w-3.5 text-emerald-400" />
                <span>Reports & counts persisted in SQLite WAL (videos not retained).</span>
              </div>
            )}
          </div>
        </Card>
      </div>

      {/* Direct Output Report Export Bar & 3-Block Counts (moved last) */}
      <Card
        title={`Output Report — ${activeJob.id}`}
        subtitle={`${activeJob.direction_from} → ${activeJob.direction_to} & ${activeJob.direction_to} → ${activeJob.direction_from} • ${activeJob.time_verified ? activeJob.time_source : "Time unverified"} • ${activeJob.processing_fps.toFixed(1)} fps`}
        right={<StatusPill value={activeJob.status} />}
      >
        <div className="space-y-4">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <a
              href={`${api.base}/reports/${activeJob.id}/excel`}
              className={`inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-500 ${activeJob.excel_report_available ? "" : "pointer-events-none opacity-40"}`}
            >
              <FileSpreadsheet className="h-3.5 w-3.5" /> Download Hourly Excel
            </a>
            <a
              href={`${api.base}/reports/${activeJob.id}/csv`}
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
            {reportMsg && <span className="ml-2 text-cyan-200">{reportMsg}</span>}
          </div>

          {rec && (
            <ThreeBlockCounts
              fromLabel={String(rec.direction_from || activeJob.direction_from)}
              toLabel={String(rec.direction_to || activeJob.direction_to)}
              forwardTotal={Number(rec.forward_total || 0)}
              reverseTotal={Number(rec.reverse_total || 0)}
              combinedTotal={Number(rec.canonical_event_total || 0)}
              byForward={(rec.by_category_forward || {}) as Record<string, number>}
              byReverse={(rec.by_category_reverse || {}) as Record<string, number>}
              byTotal={(rec.by_category || {}) as Record<string, number>}
            />
          )}
        </div>
      </Card>
    </div>
  );
};
