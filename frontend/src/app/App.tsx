import React, { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle, Box, CalendarDays, ChevronDown, Cpu, Database,
  FileSpreadsheet, Film, LayoutDashboard, ListVideo, Menu, Moon,
  RefreshCw, RotateCcw, Settings, Sun, Truck, Video, X,
} from "lucide-react";
import { api } from "../api/client";
import { CancelConfirmButton } from "../components/common/ui";
import { ErrorLine } from "../components/common/survey";
import { SurveyPage } from "../pages/SurveyPage";
import { OverviewPage } from "../pages/OverviewPage";
import { LiveProcessingPage } from "../pages/LiveProcessingPage";
import { FlaggedReviewPage } from "../pages/FlaggedReviewPage";
import { VideoLibraryPage } from "../pages/VideosAndWorkspacePages";
import { ReportsPage } from "../pages/ReviewAndReportsPages";
import { DatasetsPage, JobsPage, ModelsPage, SettingsPage, SystemHealthPage } from "../pages/OpsAndSystemPages";

const NAV_ITEMS = [
  { id: "survey", label: "Survey days", icon: CalendarDays, group: "Main" },
  { id: "overview", label: "Single video", icon: LayoutDashboard, group: "More" },
  { id: "live", label: "Live view", icon: Film, group: "More" },
  { id: "review", label: "Review (single video)", icon: AlertTriangle, group: "More" },
  { id: "axles", label: "Axles (single video)", icon: Truck, group: "More" },
  { id: "uturns", label: "U-turns (single video)", icon: RotateCcw, group: "More" },
  { id: "reports", label: "Excel (single video)", icon: FileSpreadsheet, group: "More" },
  { id: "videos", label: "Video list", icon: ListVideo, group: "More" },
  { id: "jobs", label: "Processing list", icon: Video, group: "More" },
  { id: "datasets", label: "Datasets", icon: Database, group: "More" },
  { id: "models", label: "Models", icon: Box, group: "More" },
  { id: "health", label: "Computer health", icon: Cpu, group: "More" },
  { id: "settings", label: "Settings", icon: Settings, group: "More" },
];

export default function App() {
  const [page, setPage] = useState("survey");
  const [selectedJobId, setSelectedJobId] = useState<string | undefined>(undefined);
  const [overviewHasActiveSessionRun, setOverviewHasActiveSessionRun] = useState(false);
  const [liveJobId, setLiveJobId] = useState<string | null>(null);
  const [lightMode, setLightMode] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [moreOpen, setMoreOpen] = useState(false);

  const qc = useQueryClient();
  const [surveyHome, setSurveyHome] = useState(0);  // a click on a survey name always opens its list of days
  const [chosenSurvey, setSurveyId] = useState<number | null>(() => Number(localStorage.getItem("survey")) || null);
  const surveys = useQuery({ queryKey: ["surveys"], queryFn: api.surveys }).data ?? [];
  const surveyId = surveys.some((s) => s.id === chosenSurvey) ? chosenSurvey : surveys[0]?.id ?? null;
  useEffect(() => { if (surveyId) localStorage.setItem("survey", String(surveyId)); }, [surveyId]);
  const removeSurvey = useMutation({
    mutationFn: (id: number) => api.deleteSurvey(id),
    onSettled: () => { qc.invalidateQueries({ queryKey: ["surveys"] }); qc.invalidateQueries({ queryKey: ["survey"] }); },
  });

  const overviewQ = useQuery({
    queryKey: ["overview", selectedJobId],
    queryFn: () => api.overview(selectedJobId),
    enabled: page !== "survey",
  });

  const selectedGone = Boolean(selectedJobId && overviewQ.data && overviewQ.data.active_job?.id !== selectedJobId && !overviewQ.data.available_jobs.some((j) => j.id === selectedJobId));
  const activeJobId = (selectedGone ? undefined : selectedJobId) || overviewQ.data?.active_job?.id;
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
              <div className="text-[11px] text-slate-400">Vehicle count from CCTV</div>
            </div>
          </div>
          <button className="text-slate-400 lg:hidden" onClick={() => setDrawerOpen(false)}><X className="h-4 w-4" /></button>
        </div>

        <nav className="flex-1 space-y-4 overflow-y-auto px-2.5 py-3">
          {["Main", "More"].map((grp) => (
            <div key={grp}>
              {grp === "More" && (
                <button onClick={() => setMoreOpen((o) => !o)} aria-expanded={moreOpen} className="flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-xs text-slate-400 hover:text-slate-100">
                  Other tools <ChevronDown className={`h-3.5 w-3.5 transition-transform ${moreOpen ? "rotate-180" : ""}`} />
                </button>
              )}
              <div className={`space-y-0.5 ${grp === "More" && !moreOpen ? "hidden" : ""}`}>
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
              {grp === "Main" && surveys.length > 0 && (
                <ul className="ml-4 mt-1 space-y-0.5 border-l border-line pl-2" aria-label="Your surveys">
                  {surveys.map((s) => {
                    const open = page === "survey" && s.id === surveyId;
                    return (
                      <li key={s.id} className={`flex items-center rounded-lg ${open ? "bg-elev" : "hover:bg-elev"}`}>
                        <button
                          onClick={() => { sessionStorage.removeItem("day"); setSurveyHome((n) => n + 1); setSurveyId(s.id); handleNav("survey"); }} title={s.name} aria-current={open ? "page" : undefined}
                          className={`min-w-0 flex-1 truncate px-2.5 py-1.5 text-left text-xs ${open ? "font-medium text-white" : "text-slate-300"}`}
                        >
                          {s.name}
                        </button>
                        <CancelConfirmButton
                          iconOnly icon="delete" label={`Delete ${s.name}`} title={`Delete ${s.name}?`} keepLabel="Keep it" yesLabel="Yes, delete" disabled={removeSurvey.isPending}
                          detail="All days, counts and checked pictures of this survey are deleted. Your video files stay where they are." onConfirm={() => removeSurvey.mutate(s.id)}
                        />
                      </li>
                    );
                  })}
                </ul>
              )}
              {grp === "Main" && <ErrorLine error={removeSurvey.error} />}
            </div>
          ))}
        </nav>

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
                {currentMeta.label}
              </h1>
            </div>
          </div>

          <div className="flex items-center gap-2 text-xs">
            {page !== "survey" && overviewQ.data && overviewQ.data.available_jobs.length > 0 && (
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
            {page !== "survey" && <button
              onClick={() => overviewQ.refetch()}
              title="Refresh active run"
              className="rounded-lg border border-line bg-panel p-1.5 text-slate-300 hover:border-accent/50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${overviewQ.isFetching ? "animate-spin" : ""}`} />
            </button>}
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
          {page === "survey" && <SurveyPage key={surveyHome} surveyId={surveyId} onSurvey={setSurveyId} />}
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
              key="review"
            />
          )}
          {page === "axles" && (
            <FlaggedReviewPage
              key="axles"
              jobId={activeJobId}
              job={overviewQ.data?.active_job || undefined}
              mode="axles"
            />
          )}
          {page === "uturns" && (
            <FlaggedReviewPage
              jobId={activeJobId}
              job={overviewQ.data?.active_job || undefined}
              mode="uturns"
              key="uturns"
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
