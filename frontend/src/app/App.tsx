import React, { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  AlertTriangle, Box, Cpu, Database,
  FileSpreadsheet, Film, LayoutDashboard, ListVideo, Menu, Moon,
  RefreshCw, RotateCcw, Settings, Sun, Truck, Video, X,
} from "lucide-react";
import { api } from "../api/client";
import { OverviewPage } from "../pages/OverviewPage";
import { LiveProcessingPage } from "../pages/LiveProcessingPage";
import { FlaggedReviewPage } from "../pages/FlaggedReviewPage";
import { VideoLibraryPage } from "../pages/VideosAndWorkspacePages";
import { ReportsPage } from "../pages/ReviewAndReportsPages";
import { DatasetsPage, JobsPage, ModelsPage, SettingsPage, SystemHealthPage } from "../pages/OpsAndSystemPages";

const NAV_ITEMS = [
  { id: "overview", label: "Overview", icon: LayoutDashboard, group: "Core" },
  { id: "live", label: "Video Processing", icon: Film, group: "Core" },
  { id: "videos", label: "Video Library", icon: ListVideo, group: "Core" },
  { id: "review", label: "Review Required", icon: AlertTriangle, group: "Verification" },
  { id: "uturns", label: "U-Turns Flagged", icon: RotateCcw, group: "Verification" },
  { id: "reports", label: "Hourly & Daily Reports", icon: FileSpreadsheet, group: "Reporting" },
  { id: "datasets", label: "Dataset Management", icon: Database, group: "MLOps" },
  { id: "models", label: "Model Registry", icon: Box, group: "MLOps" },
  { id: "jobs", label: "Processing Jobs", icon: Video, group: "MLOps" },
  { id: "health", label: "System Health", icon: Cpu, group: "System" },
  { id: "settings", label: "Settings", icon: Settings, group: "System" },
];

export default function App() {
  const [page, setPage] = useState("overview");
  const [selectedJobId, setSelectedJobId] = useState<string | undefined>(undefined);
  const [overviewHasActiveSessionRun, setOverviewHasActiveSessionRun] = useState(false);
  const [liveJobId, setLiveJobId] = useState<string | null>(null);
  const [lightMode, setLightMode] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(false);

  const overviewQ = useQuery({
    queryKey: ["overview", selectedJobId],
    queryFn: () => api.overview(selectedJobId),
  });

  const activeJobId = selectedJobId || overviewQ.data?.active_job?.id;
  const currentMeta = NAV_ITEMS.find((n) => n.id === page) || NAV_ITEMS[0];

  const handleNav = (id: string) => {
    setPage(id);
    setDrawerOpen(false);
  };

  return (
    <div className={`${page === "live" ? "h-screen overflow-hidden" : "min-h-screen"} bg-shell text-slate-100 ${lightMode ? "light-theme" : ""}`}>
      {/* Mobile Sidebar Backdrop */}
      {drawerOpen && (
        <div className="fixed inset-0 z-40 bg-black/60 lg:hidden" onClick={() => setDrawerOpen(false)} />
      )}

      {/* Persistent Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-50 flex w-60 flex-col border-r border-line bg-panel transition-transform lg:translate-x-0 ${
          drawerOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="flex h-14 items-center justify-between border-b border-line px-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-accent/20 text-accent">
              <Truck className="h-4 w-4" />
            </div>
            <div>
              <div className="text-sm font-bold leading-tight text-white">ATCC Control</div>
              <div className="text-[10px] tracking-wide text-slate-400">Recorded CCTV Platform</div>
            </div>
          </div>
          <button className="text-slate-400 lg:hidden" onClick={() => setDrawerOpen(false)}><X className="h-4 w-4" /></button>
        </div>

        <nav className="flex-1 space-y-4 overflow-y-auto px-2.5 py-3">
          {["Core", "Verification", "Reporting", "MLOps", "System"].map((grp) => (
            <div key={grp}>
              <div className="px-2.5 pb-1 text-[10px] font-semibold uppercase tracking-wider text-slate-500">{grp}</div>
              <div className="space-y-0.5">
                {NAV_ITEMS.filter((i) => i.group === grp).map((item) => {
                  const Icon = item.icon;
                  const active = page === item.id;
                  return (
                    <button
                      key={item.id}
                      onClick={() => handleNav(item.id)}
                      className={`flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-xs font-medium transition-colors ${
                        active ? "bg-accent/20 text-white" : "text-slate-400 hover:bg-elev hover:text-slate-100"
                      }`}
                    >
                      <Icon className={`h-4 w-4 shrink-0 ${active ? "text-accent" : "text-slate-500"}`} />
                      <span className="truncate">{item.label}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          ))}
        </nav>

        <div className="border-t border-line p-3 text-[11px]">
          <div className="rounded-lg border border-line bg-shell/80 p-2.5">
            <div className="flex items-center gap-2 font-medium text-emerald-300">
              <span className="h-2 w-2 rounded-full bg-emerald-400" />
              SQLite WAL Connected
            </div>
            <div className="mt-1 text-slate-500">Mode: Recorded CCTV Only</div>
          </div>
        </div>
      </aside>

      {/* Main Content Shell */}
      <div className={`flex flex-col lg:pl-60 ${page === "live" ? "h-screen overflow-hidden" : "min-h-screen"}`}>
        <header className="sticky top-0 z-30 flex h-14 shrink-0 items-center justify-between gap-3 border-b border-line bg-shell/90 px-4 backdrop-blur">
          <div className="flex items-center gap-3">
            <button onClick={() => setDrawerOpen(true)} className="rounded-lg border border-line p-1.5 text-slate-300 lg:hidden">
              <Menu className="h-4 w-4" />
            </button>
            <div>
              <h1 className="text-sm font-semibold text-white">
                {page === "live" ? "Live Video Processing" : currentMeta.label}
              </h1>
            </div>
          </div>

          <div className="flex items-center gap-2 text-xs">
            {overviewQ.data && overviewQ.data.available_jobs.length > 0 && (
              <select
                value={activeJobId || ""}
                onChange={(e) => {
                  setSelectedJobId(e.target.value);
                  setOverviewHasActiveSessionRun(true);
                }}
                className="max-w-[200px] rounded-lg border border-line bg-panel px-2.5 py-1.5 font-mono text-xs text-slate-200 focus:border-accent focus:outline-none"
              >
                {overviewQ.data.available_jobs.map((j) => (
                  <option key={j.id} value={j.id}>
                    {j.id} ({j.total_events})
                  </option>
                ))}
              </select>
            )}
            <button
              onClick={() => overviewQ.refetch()}
              title="Refresh active run"
              className="rounded-lg border border-line bg-panel p-1.5 text-slate-300 hover:border-accent/50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${overviewQ.isFetching ? "animate-spin" : ""}`} />
            </button>
            <button
              onClick={() => setLightMode((m) => !m)}
              title="Toggle light/dark theme"
              className="rounded-lg border border-line bg-panel p-1.5 text-slate-300 hover:border-accent/50"
            >
              {lightMode ? <Moon className="h-3.5 w-3.5" /> : <Sun className="h-3.5 w-3.5" />}
            </button>
          </div>
        </header>

        <main className={`min-h-0 min-w-0 flex-1 ${page === "live" ? "overflow-hidden p-2.5" : "p-4 md:p-5"}`}>
          {overviewQ.isError && page === "overview" && (
            <div className="mb-4 rounded-lg border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-200">
              API Error: {(overviewQ.error as Error).message}
            </div>
          )}
          {page === "overview" && (
            <OverviewPage
              data={overviewQ.data}
              loading={overviewQ.isLoading}
              showOutput={overviewHasActiveSessionRun}
              onNavigate={handleNav}
              onJobStarted={(id) => {
                setSelectedJobId(id);
                setOverviewHasActiveSessionRun(true);
                overviewQ.refetch();
              }}
              onOpenLive={(id) => {
                setLiveJobId(id);
                setSelectedJobId(id);
                setPage("live");
              }}
            />
          )}
          {page === "live" && (
            <LiveProcessingPage
              jobId={liveJobId || overviewQ.data?.available_jobs.find((j) => j.status === "RUNNING")?.id || activeJobId}
              onBack={() => setPage("overview")}
            />
          )}
          {page === "videos" && <VideoLibraryPage />}
          {page === "review" && (
            <FlaggedReviewPage
              jobId={activeJobId}
              job={overviewQ.data?.active_job || undefined}
              mode="review"
            />
          )}
          {page === "uturns" && (
            <FlaggedReviewPage
              jobId={activeJobId}
              job={overviewQ.data?.active_job || undefined}
              mode="uturns"
            />
          )}
          {page === "reports" && <ReportsPage jobId={activeJobId} />}
          {page === "datasets" && <DatasetsPage />}
          {page === "models" && <ModelsPage />}
          {page === "jobs" && (
            <JobsPage
              onSelectJob={(id) => {
                setSelectedJobId(id);
                setOverviewHasActiveSessionRun(true);
                setPage("overview");
              }}
            />
          )}
          {page === "health" && <SystemHealthPage />}
          {page === "settings" && <SettingsPage />}
        </main>
      </div>
    </div>
  );
}
