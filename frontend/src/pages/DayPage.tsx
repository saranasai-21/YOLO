import React, { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, ArrowLeft, Check, CheckCircle2, Clock, Pause, Play } from "lucide-react";
import { api } from "../api/client";
import { CancelConfirmButton } from "../components/common/ui";
import { dateText, ErrorLine, ExcelButton, hourText, primary, ProgressBar, quiet, timeLeft } from "../components/common/survey";
import { DayReview } from "../components/DayReview";
import { LineApproval } from "../components/LineApproval";
import type { Survey, SurveyDayFull, SurveyVideo } from "../types/api";

const STATUS: Record<SurveyVideo["status"], [string, string]> = {
  WAITING: ["Waiting", "text-slate-400"],
  RUNNING: ["Counting now", "text-cyanx"],
  DONE: ["Counted", "text-emerald-300"],
  FAILED: ["Could not be read", "text-rose-300"],
  SKIPPED: ["Left out", "text-slate-500"],
};

/** Where the day stands: folder, count, pictures, Excel */
const Steps: React.FC<{ day: SurveyDayFull }> = ({ day }) => {
  const at = { READY: 1, RUNNING: 1, PAUSING: 1, PAUSED: 1, REVIEW: 2, DONE: day.videos_failed ? 3 : 4 }[day.status];
  return (
    <ol className="flex flex-wrap gap-x-6 gap-y-2 text-sm">
      {["Folder chosen", "Videos counted", "Pictures checked", "Excel files ready"].map((t, i) => (
        <li key={t} aria-current={i === at ? "step" : undefined} className={`flex items-center gap-2 ${i < at ? "text-emerald-300" : i === at ? "font-medium text-white" : "text-slate-500"}`}>
          {i < at ? <CheckCircle2 className="h-4 w-4" /> : <span className={`flex h-5 w-5 items-center justify-center rounded-full border text-[11px] ${i === at ? "border-accent bg-accent/25" : "border-line"}`}>{i + 1}</span>}
          {t}
        </li>
      ))}
    </ol>
  );
};

const LiveBox: React.FC<{ jobId: string; survey: Survey }> = ({ jobId, survey }) => {
  const { data } = useQuery({ queryKey: ["live-counts", jobId], queryFn: () => api.liveCounts(jobId), refetchInterval: 1500 });
  const live = data as { total?: number; forward_total?: number; reverse_total?: number; direction_from?: string; direction_to?: string; by_total?: Record<string, number> } | undefined;
  const a = survey.direction_from || live?.direction_from || "Forward", b = survey.direction_to || live?.direction_to || "Reverse";
  return (
    <div className="mt-4 grid gap-4 md:grid-cols-[minmax(0,1fr)_16rem]">
      <img src={`${api.base}/jobs/${jobId}/preview-stream`} alt="The video that is being counted now" className="max-h-[52vh] min-h-[12rem] w-full rounded-lg bg-black object-contain" />
      <div className="text-sm">
        <div className="text-slate-300">In this video so far</div>
        <div className="text-3xl font-semibold tabular-nums text-white">{(live?.total ?? 0).toLocaleString()}</div>
        <dl className="mt-3 space-y-1.5">
          <div className="flex justify-between gap-3"><dt className="text-slate-300">{a} to {b}</dt><dd className="tabular-nums text-white">{live?.forward_total ?? 0}</dd></div>
          <div className="flex justify-between gap-3"><dt className="text-slate-300">{b} to {a}</dt><dd className="tabular-nums text-white">{live?.reverse_total ?? 0}</dd></div>
        </dl>
        <dl className="mt-3 space-y-1 border-t border-line pt-3">
          {Object.entries(live?.by_total ?? {}).slice(0, 8).map(([k, n]) => (
            <div key={k} className="flex justify-between gap-3"><dt className="text-slate-400">{k}</dt><dd className="tabular-nums text-slate-200">{n}</dd></div>
          ))}
        </dl>
      </div>
    </div>
  );
};

const VideoRow: React.FC<{ v: SurveyVideo; busy: boolean; onEdit: (id: number, body: { action: string; start_iso?: string; following?: boolean }) => void }> = ({ v, busy, onEdit }) => {
  const [open, setOpen] = useState(false);
  const [time, setTime] = useState(v.start_iso?.slice(0, 16) ?? "");
  const [following, setFollowing] = useState(!v.start_iso);
  const [label, tone] = STATUS[v.status];
  const link = "text-xs text-slate-400 underline hover:text-slate-200 disabled:opacity-40";
  return (
    <>
      <tr className={`border-t border-line ${v.status === "SKIPPED" ? "opacity-60" : ""}`}>
        <td className="whitespace-nowrap py-2 pl-4 pr-3 tabular-nums text-white">
          {v.start_iso ? hourText(v.start_iso, v.end_iso) : <span className="text-amber-300">{v.status === "WAITING" ? "Read from the picture" : "Time not known"}</span>}
          {v.breaks.map(([from, to]) => <div key={from} className="text-xs text-amber-300">No recording {from.slice(11, 16)} to {to.slice(11, 16)}</div>)}
        </td>
        <td className="max-w-[18rem] truncate px-3 py-2 text-slate-300" title={v.filename}>{v.filename}</td>
        <td className={`px-3 py-2 ${tone}`}>
          {label}{v.status === "RUNNING" && ` ${Math.round(v.progress_pct)}%`}
          {v.message && v.message !== "Paused" && <div className="text-xs text-slate-400">{v.message}</div>}
          {v.status === "WAITING" && v.message === "Paused" && <div className="text-xs text-slate-400">Goes on where it stopped</div>}
        </td>
        <td className="px-3 py-2 text-right tabular-nums text-slate-200">{v.status === "DONE" ? v.forward.toLocaleString() : ""}</td>
        <td className="px-3 py-2 text-right tabular-nums text-slate-200">{v.status === "DONE" ? v.reverse.toLocaleString() : ""}</td>
        <td className="px-3 py-2 text-right font-medium tabular-nums text-white">{v.status === "DONE" ? v.total.toLocaleString() : ""}</td>
        <td className="whitespace-nowrap py-2 pl-3 pr-4 text-right">
          <span className="inline-flex gap-3">
            {(v.status === "FAILED" || (v.status === "DONE" && v.message)) && <button className={link} disabled={busy} onClick={() => onEdit(v.id, { action: "retry" })}>Try again</button>}
            {v.status !== "RUNNING" && v.status !== "SKIPPED" && <button className={link} onClick={() => setOpen(!open)}>Change time</button>}
            {v.status === "SKIPPED"
              ? <button className={link} disabled={busy} onClick={() => onEdit(v.id, { action: "use" })}>Use it again</button>
              : v.status !== "RUNNING" && <button className={link} disabled={busy} onClick={() => onEdit(v.id, { action: "skip" })}>Leave out</button>}
          </span>
        </td>
      </tr>
      {open && (
        <tr>
          <td colSpan={7} className="px-4 pb-3">
            <form className="flex flex-wrap items-center gap-3 rounded-lg bg-shell p-3 text-sm text-slate-200" onSubmit={(e) => { e.preventDefault(); onEdit(v.id, { action: "time", start_iso: time, following }); setOpen(false); }}>
              <label>This video starts at <input type="datetime-local" required value={time} onChange={(e) => setTime(e.target.value)} className="ml-2 rounded-lg border border-line bg-panel px-2 py-1.5 text-slate-100" /></label>
              <label className="flex items-center gap-2"><input type="checkbox" checked={following} onChange={(e) => setFollowing(e.target.checked)} /> The videos after it without a time follow hour by hour</label>
              <button type="submit" className={quiet}>Save time</button>
            </form>
          </td>
        </tr>
      )}
    </>
  );
};

export const DayPage: React.FC<{ dayId: number; survey: Survey; remarks?: string[]; onBack: () => void }> = ({ dayId, survey, remarks = [], onBack }) => {
  const qc = useQueryClient();
  const dayQ = useQuery({
    queryKey: ["day", dayId], queryFn: () => api.day(dayId),
    refetchInterval: (q) => (["RUNNING", "PAUSING"].includes(q.state.data?.status ?? "") ? 1500 : false),
  });
  const day = dayQ.data;
  const lines = useQuery({
    queryKey: ["line-setup", day?.running_job], queryFn: () => api.lineSetup(day!.running_job!),
    enabled: Boolean(day?.running_job && day.needs_lines), refetchInterval: 1000,
  });
  const keep = (d: SurveyDayFull) => { qc.setQueryData(["day", dayId], d); qc.invalidateQueries({ queryKey: ["survey"] }); };
  const start = useMutation({ mutationFn: () => api.startDay(dayId), onSuccess: keep });
  const pause = useMutation({ mutationFn: () => api.pauseDay(dayId), onSuccess: keep });
  const weather = useMutation({ mutationFn: (w: string) => api.setWeather(dayId, w), onSuccess: keep });
  const edit = useMutation({ mutationFn: ({ id, body }: { id: number; body: Parameters<typeof api.editDayVideo>[1] }) => api.editDayVideo(id, body), onSuccess: (d) => { keep(d); qc.invalidateQueries({ queryKey: ["day-reviews", dayId] }); } });
  const remove = useMutation({ mutationFn: () => api.deleteDay(dayId), onSuccess: onBack });

  if (dayQ.isError) return <ErrorLine error={dayQ.error} />;
  if (!day) return <div className="h-40 animate-pulse rounded-xl bg-elev" />;

  const now = day.videos.find((v) => v.status === "RUNNING");
  const counting = day.status === "RUNNING" || day.status === "PAUSING";
  const left = day.videos.filter((v) => v.status === "WAITING").length;
  const noTime = day.videos.filter((v) => !v.start_iso && v.status === "WAITING").length;
  const finished = day.status === "REVIEW" || day.status === "DONE";

  return (
    <div className="mx-auto max-w-6xl space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <button onClick={onBack} className={quiet}><ArrowLeft className="h-4 w-4" /> All days</button>
          <div>
            <h2 className="text-lg font-semibold text-white">Day {day.day_no}{day.date && <span className="ml-2 font-normal text-slate-300">{dateText(day.date)}</span>}</h2>
            <div className="max-w-xl truncate text-xs text-slate-400" title={day.folder}>{day.folder}</div>
          </div>
        </div>
        <Steps day={day} />
      </div>

      {[...day.problems, ...remarks].map((p) => (
        <div key={p} role="alert" className="flex gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-sm text-amber-200"><AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" /> {p}</div>
      ))}
      <ErrorLine error={start.error || pause.error || edit.error || remove.error || weather.error} />

      {day.running_job && day.needs_lines && lines.data?.waiting && (
        <LineApproval key={day.running_job} jobId={day.running_job} setup={lines.data} wholeDay onDone={() => { dayQ.refetch(); lines.refetch(); }} />
      )}

      {!finished && !day.needs_lines && (
        <section className="rounded-xl border border-line bg-panel p-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <div className="text-base font-medium text-white">
                {day.status === "READY" && `${left} videos found. They are counted one after the other.`}
                {day.status === "PAUSED" && "Paused. Nothing is lost."}
                {day.status === "PAUSING" && "Pausing..."}
                {day.status === "RUNNING" && (now ? `Counting ${now.start_iso ? hourText(now.start_iso) : now.filename}` : day.waiting_for_day ? `Waiting. It starts by itself when Day ${day.waiting_for_day} is finished.` : "Getting the next video ready...")}
              </div>
              <div className="mt-0.5 text-sm text-slate-300">
                {day.status === "READY" && `The road and the counting lines are shown once, at the first video, so that you can check them. You can leave this page while it counts.${noTime ? ` ${noTime} videos have no time in their name. Their time is read from the picture.` : ""}`}
                {(counting || day.status === "PAUSED") && `${day.videos_done} of ${day.videos_total} videos done${day.eta_seconds ? `, about ${timeLeft(day.eta_seconds)} left` : ""}`}
              </div>
            </div>
            {counting
              ? <button onClick={() => pause.mutate()} disabled={pause.isPending || day.status === "PAUSING"} className={quiet}><Pause className="h-4 w-4" /> Pause</button>
              : <button onClick={() => start.mutate()} disabled={start.isPending} className={primary}><Play className="h-4 w-4" /> {day.status === "PAUSED" ? "Go on counting" : "Start counting"}</button>}
          </div>
          {day.status !== "READY" && <ProgressBar pct={day.progress_pct} className="mt-4" />}
          {day.status === "RUNNING" && day.running_job && <LiveBox jobId={day.running_job} survey={survey} />}
        </section>
      )}

      {finished && <DayReview day={day} survey={survey} onChanged={() => dayQ.refetch()} />}

      {day.videos_done > 0 && (
        <section className="flex flex-wrap items-center gap-x-5 gap-y-3 rounded-xl border border-line bg-panel p-4">
          <ExcelButton path={`/days/${day.id}/hourly.xlsx`}>Hourly Data of Day {day.day_no}</ExcelButton>
          <ExcelButton path={`/surveys/${survey.id}/daily.xlsx`}>Daily Data</ExcelButton>
          <span className="text-sm text-slate-300">
            {day.status === "DONE" && day.videos_failed > 0 ? <span className="text-amber-200">All other hours are ready. {day.videos_failed} video(s) are missing.</span>
              : day.status === "DONE" ? <span className="inline-flex items-center gap-1.5 text-emerald-300"><Check className="h-4 w-4" /> Day {day.day_no} is finished.</span>
              : finished ? "You can download now. Your corrections are added when you download again." : "These hold the hours that are finished so far."}
          </span>
        </section>
      )}

      <section className="overflow-hidden rounded-xl border border-line bg-panel">
        <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3">
          <h3 className="text-sm font-semibold text-white">Videos of this day</h3>
          <label className="flex items-center gap-2 text-sm text-slate-300">
            Weather on the sheet
            <select value={day.weather} onChange={(e) => weather.mutate(e.target.value)} className="rounded-lg border border-line bg-shell px-2 py-1.5 text-slate-100 focus:border-accent focus:outline-none">
              <option value="">not filled in</option>
              {["Fine", "Cloudy", "Rainy", "Foggy"].map((w) => <option key={w}>{w}</option>)}
            </select>
          </label>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-slate-400">
              <tr>
                <th className="py-2 pl-4 pr-3 font-medium"><Clock className="mr-1 inline h-3.5 w-3.5" />Hour</th><th className="px-3 py-2 font-medium">File</th><th className="px-3 py-2 font-medium">State</th>
                <th className="px-3 py-2 text-right font-medium">Forward</th><th className="px-3 py-2 text-right font-medium">Reverse</th><th className="px-3 py-2 text-right font-medium">Vehicles</th><th />
              </tr>
            </thead>
            <tbody>{day.videos.map((v) => <VideoRow key={v.id} v={v} busy={edit.isPending} onEdit={(id, body) => edit.mutate({ id, body })} />)}</tbody>
            {day.vehicles > 0 && (
              <tfoot>
                <tr className="border-t border-line font-semibold text-white">
                  <td className="py-2.5 pl-4" colSpan={3}>Whole day</td>
                  <td className="px-3 text-right tabular-nums">{day.forward.toLocaleString()}</td><td className="px-3 text-right tabular-nums">{day.reverse.toLocaleString()}</td><td className="px-3 text-right tabular-nums">{day.vehicles.toLocaleString()}</td><td />
                </tr>
              </tfoot>
            )}
          </table>
        </div>
      </section>

      {!counting && (
        <CancelConfirmButton
          compact icon="delete" label={`Delete Day ${day.day_no}`} title={`Delete Day ${day.day_no}?`} keepLabel="Keep it" yesLabel="Yes, delete" disabled={remove.isPending}
          detail="The counts and checked pictures of this day are deleted, so you can choose the folder again. Your video files stay where they are." onConfirm={() => remove.mutate()}
        />
      )}
    </div>
  );
};
