import React, { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle, ArrowLeftRight, Cpu, Database, HardDrive, Layers,
  ShieldCheck,
} from "lucide-react";
import { api } from "../api/client";
import { CancelConfirmButton, Card, EmptyState, StatusPill } from "../components/common/ui";

export const DatasetsPage: React.FC = () => {
  const { data: datasets = [], isLoading } = useQuery({ queryKey: ["datasets"], queryFn: api.datasets });
  if (isLoading) return <div className="h-40 animate-pulse rounded-xl bg-panel" />;
  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
      {datasets.map((d) => (
        <Card key={d.id} title={d.name} subtitle={d.task_type} right={<StatusPill value={d.license_status} />}>
          <div className="space-y-3 text-xs">
            <div className="grid grid-cols-2 gap-2 rounded-lg border border-line bg-shell/70 p-3">
              <div><span className="text-slate-500">Images</span><div className="text-lg font-bold text-white">{d.image_count.toLocaleString()}</div></div>
              <div><span className="text-slate-500">Annotations</span><div className="text-lg font-bold text-cyanx">{d.annotation_count.toLocaleString()}</div></div>
            </div>
            <div className="break-all rounded border border-line bg-elev/40 px-2.5 py-1.5 font-mono text-[11px] text-slate-400">
              {d.source_path}
            </div>
            {d.stats_json && (
              <pre className="max-h-52 overflow-auto rounded-lg border border-line bg-shell p-3 font-mono text-[11px] text-slate-300">
                {JSON.stringify(d.stats_json, null, 2)}
              </pre>
            )}
          </div>
        </Card>
      ))}
    </div>
  );
};

export const ModelsPage: React.FC = () => {
  const qc = useQueryClient();
  const { data: models = [], isLoading } = useQuery({ queryKey: ["models"], queryFn: api.models });
  const [msg, setMsg] = useState("");
  const promoteMut = useMutation({
    mutationFn: (id: number) => api.promoteModel(id),
    onSuccess: (r: any) => {
      setMsg(`Manually promoted ${r.name} to ACTIVE.`);
      qc.invalidateQueries({ queryKey: ["models"] });
    },
    onError: (e: Error) => setMsg(`Promotion blocked: ${e.message}`),
  });

  if (isLoading) return <div className="h-48 animate-pulse rounded-xl bg-panel" />;
  return (
    <Card
      title="Model Registry"
      subtitle="Candidate models never replace ACTIVE production weights automatically."
    >
      {msg && <div className="mb-3 rounded-lg border border-cyanx/30 bg-cyanx/10 px-3 py-2 text-xs text-cyan-200">{msg}</div>}
      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead className="border-b border-line text-[11px] uppercase text-slate-400">
            <tr>
              <th className="py-2 pr-3">Model</th>
              <th className="py-2 pr-3">Role / Arch</th>
              <th className="py-2 pr-3">License</th>
              <th className="py-2 pr-3">SHA-256</th>
              <th className="py-2 pr-3">Status</th>
              <th className="py-2 pr-3">On Disk</th>
              <th className="py-2 text-right">Action</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line/60">
            {models.map((m) => (
              <tr key={m.id} className="hover:bg-elev/40">
                <td className="py-2.5 pr-3">
                  <div className="font-medium text-slate-100">{m.name}</div>
                  <div className="text-[11px] text-slate-400">{m.notes}</div>
                </td>
                <td className="py-2.5 pr-3 text-slate-300">
                  <div>{m.role}</div>
                  <div className="text-[11px] text-slate-500">{m.architecture}</div>
                </td>
                <td className="py-2.5 pr-3 text-slate-300">{m.license}</td>
                <td className="py-2.5 pr-3 font-mono text-[11px] text-slate-400">{m.sha256 ? m.sha256.slice(0, 12) : "—"}</td>
                <td className="py-2.5 pr-3"><StatusPill value={m.status} /></td>
                <td className="py-2.5 pr-3">{m.checkpoint_exists ? <span className="text-emerald-400">Verified</span> : <span className="text-amber-400">Pending</span>}</td>
                <td className="py-2.5 text-right">
                  {m.status !== "ACTIVE" && m.checkpoint_exists && (
                    <button
                      onClick={() => {
                        if (window.confirm(`Promote "${m.name}" to ACTIVE for role ${m.role}?`)) promoteMut.mutate(m.id);
                      }}
                      className="rounded border border-accent/40 bg-accent/15 px-2.5 py-1 text-accent hover:bg-accent/25"
                    >
                      Promote
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
};

export const JobsPage: React.FC<{ onSelectJob: (id: string) => void }> = ({ onSelectJob }) => {
  const qc = useQueryClient();
  const { data: jobs = [] } = useQuery({ queryKey: ["jobs"], queryFn: api.jobs, refetchInterval: 3000 });
  const cancelMut = useMutation({ mutationFn: api.cancelJob, onSuccess: () => qc.invalidateQueries({ queryKey: ["jobs"] }) });
  const swapMut = useMutation({ mutationFn: api.swapDirections, onSuccess: () => { qc.invalidateQueries({ queryKey: ["jobs"] }); qc.invalidateQueries({ queryKey: ["overview"] }); } });

  return (
    <Card title="Processing Jobs History" subtitle="Persistent background video runs with atomic checkpoints">
      {jobs.length === 0 ? (
        <EmptyState title="No jobs yet" detail="Launch a job from Video Processing Workspace." />
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-line text-[11px] uppercase text-slate-400">
              <tr>
                <th className="py-2 pr-3">Job ID</th>
                <th className="py-2 pr-3">Status</th>
                <th className="py-2 pr-3">Events</th>
                <th className="py-2 pr-3">Directions</th>
                <th className="py-2 pr-3">Speed / Device</th>
                <th className="py-2 pr-3">Time Status</th>
                <th className="py-2 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line/60">
              {jobs.map((j) => (
                <tr key={j.id} className="hover:bg-elev/40">
                  <td className="py-2.5 pr-3">
                    <button onClick={() => onSelectJob(j.id)} className="font-mono text-cyanx hover:underline">{j.id}</button>
                  </td>
                  <td className="py-2.5 pr-3"><StatusPill value={j.status} /></td>
                  <td className="py-2.5 pr-3 tabular-nums font-medium text-white">{j.total_events.toLocaleString()}</td>
                  <td className="py-2.5 pr-3 text-slate-300">{j.direction_from} → {j.direction_to}</td>
                  <td className="py-2.5 pr-3 text-slate-400">{j.processing_fps.toFixed(1)} fps • {j.device || "cpu"}</td>
                  <td className="py-2.5 pr-3"><StatusPill value={j.time_verified ? "OK" : "UNVERIFIED"} /></td>
                  <td className="py-2.5 text-right">
                    <div className="inline-flex gap-1.5">
                      <button onClick={() => swapMut.mutate(j.id)} className="inline-flex items-center gap-1 rounded border border-line bg-elev px-2 py-1 hover:border-accent/50"><ArrowLeftRight className="h-3 w-3" /> Swap</button>
                      {j.status === "RUNNING" && (
                        <CancelConfirmButton
                          label="Cancel"
                          compact
                          disabled={cancelMut.isPending}
                          onConfirm={() => cancelMut.mutate(j.id)}
                        />
                      )}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  );
};

export const SystemHealthPage: React.FC = () => {
  const { data: sys, isLoading } = useQuery({ queryKey: ["system"], queryFn: api.system, refetchInterval: 5000 });
  if (isLoading || !sys) return <div className="h-48 animate-pulse rounded-xl bg-panel" />;
  const pf = sys.rfdetr_large_preflight;
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-4">
        <Card title="CPU & API" right={<StatusPill value={sys.api_status} />}>
          <div className="flex items-center gap-3">
            <Cpu className="h-6 w-6 text-accent" />
            <div>
              <div className="text-2xl font-bold text-white">{sys.cpu_percent.toFixed(0)}%</div>
              <div className="text-xs text-slate-400">Running jobs: {sys.jobs_running} / {sys.jobs_total}</div>
            </div>
          </div>
        </Card>
        <Card title="System RAM">
          <div className="flex items-center gap-3">
            <Layers className="h-6 w-6 text-cyanx" />
            <div>
              <div className="text-2xl font-bold text-white">{sys.ram_used_gb} / {sys.ram_total_gb} GB</div>
              <div className="text-xs text-slate-400">{sys.ram_free_gb} GB available</div>
            </div>
          </div>
        </Card>
        <Card title="Storage (C:)">
          <div className="flex items-center gap-3">
            <HardDrive className="h-6 w-6 text-emerald-400" />
            <div>
              <div className="text-2xl font-bold text-white">{sys.disk_free_gb} GB free</div>
              <div className="text-xs text-slate-400">of {sys.disk_total_gb} GB total</div>
            </div>
          </div>
        </Card>
        <Card title="Database" right={<StatusPill value="OK" />}>
          <div className="flex items-center gap-3">
            <Database className="h-6 w-6 text-indigo-400" />
            <div>
              <div className="text-sm font-semibold text-white">{sys.database_status}</div>
              <div className="text-xs text-slate-400">{sys.gpu.available ? `${sys.gpu.name} (${sys.gpu.vram_total_gb} GB)` : "CPU only"}</div>
            </div>
          </div>
        </Card>
      </div>

      <Card
        title="RF-DETR Large Local Hardware Preflight"
        subtitle="Model architecture and resolution are never silently downsized"
        right={<StatusPill value={pf.fits_local_gpu_comfortably ? "OK" : "REVIEW_REQUIRED"} />}
      >
        <div className={`flex items-start gap-3 rounded-lg border p-3.5 text-xs ${pf.fits_local_gpu_comfortably ? "border-emerald-500/30 bg-emerald-500/5 text-emerald-200" : "border-amber-500/30 bg-amber-500/5 text-amber-100"}`}>
          {pf.fits_local_gpu_comfortably ? <ShieldCheck className="mt-0.5 h-5 w-5 shrink-0" /> : <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-400" />}
          <div className="space-y-1">
            <div className="font-semibold">
              {pf.architecture} • Status: {pf.status} • Local VRAM: {pf.vram_gb} GB (Recommended: {pf.recommended_vram_gb} GB+)
            </div>
            <div className="text-slate-300">{pf.recommendation}</div>
          </div>
        </div>
      </Card>
    </div>
  );
};

export const SettingsPage: React.FC = () => {
  const { data } = useQuery({ queryKey: ["settings"], queryFn: api.settings });
  return (
    <Card title="Active Configuration (config.yaml)" subtitle="Thresholds, paths, interval alignment, and commercial classifier settings">
      {!data ? (
        <div className="h-48 animate-pulse rounded-lg bg-elev" />
      ) : (
        <pre className="max-h-[540px] overflow-auto rounded-lg border border-line bg-shell p-4 font-mono text-xs text-slate-300">
          {JSON.stringify(data, null, 2)}
        </pre>
      )}
    </Card>
  );
};
