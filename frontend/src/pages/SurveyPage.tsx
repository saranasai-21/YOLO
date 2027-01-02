import React, { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowLeftRight, CheckCircle2, FolderOpen, Image as ImageIcon, Pencil, Plus } from "lucide-react";
import { api } from "../api/client";
import type { Survey, SurveyDay } from "../types/api";
import { DayPage } from "./DayPage";
import { dateText, ErrorLine, ExcelButton, primary, ProgressBar, quiet, timeLeft } from "../components/common/survey";

const STEPS = [
  ["Choose the folder", "One folder holds all videos of one day."],
  ["Wait for the count", "The videos are counted one after the other."],
  ["Check a few pictures", "Only after the whole day, and only a few."],
  ["Download the Excel files", "Hourly Data and Daily Data are filled in."],
];

const box = "mt-1 w-full rounded-lg border border-line bg-shell px-3 py-2 text-sm text-slate-100 placeholder:text-slate-500 focus:border-accent focus:outline-none";

/** The only thing needed to begin: a name */
const NewSurvey: React.FC<{ first: boolean; busy: boolean; onSave: (name: string) => void; onCancel: () => void }> = ({ first, busy, onSave, onCancel }) => {
  const [name, setName] = useState("");
  return (
    <form onSubmit={(e) => { e.preventDefault(); if (name.trim()) onSave(name.trim()); }} className="rounded-xl border border-line bg-panel p-5">
      <label className="block text-base font-medium text-white">
        Name of the survey
        <input autoFocus value={name} maxLength={160} placeholder="For example: Poovathur" onChange={(e) => setName(e.target.value)} className={box} />
      </label>
      <div className="mt-4 flex gap-2">
        <button type="submit" disabled={busy || !name.trim()} className={primary}>Create survey</button>
        {!first && <button type="button" onClick={onCancel} className={quiet}>Cancel</button>}
      </div>
    </form>
  );
};

/** Asked after the survey is made: between which two places the road goes. Also used to change the name later. */
const Places: React.FC<{ survey: Survey; withName?: boolean; busy: boolean; onSave: (v: Partial<Survey>) => void; onSkip: () => void }> = ({ survey, withName, busy, onSave, onSkip }) => {
  const [name, setName] = useState(survey.name);
  const [from, setFrom] = useState(survey.direction_from);
  const [to, setTo] = useState(survey.direction_to);
  const places = { direction_from: from.trim(), direction_to: to.trim() };
  return (
    <form onSubmit={(e) => { e.preventDefault(); onSave(withName ? { name: name.trim(), ...places } : places); }} className="rounded-xl border border-accent/50 bg-panel p-5">
      {!withName && <h3 className="text-base font-medium text-white">Between which two places does this road go?</h3>}
      <div className={`grid gap-3 ${withName ? "sm:grid-cols-3" : "mt-3 sm:grid-cols-2"}`}>
        {withName && <label className="block text-sm text-slate-300">Name of the survey<input required value={name} maxLength={160} onChange={(e) => setName(e.target.value)} className={box} /></label>}
        <label className="block text-sm text-slate-300">Origin<input autoFocus={!withName} required={!withName} value={from} maxLength={120} placeholder="For example: Chakkarakkal" onChange={(e) => setFrom(e.target.value)} className={box} /></label>
        <label className="block text-sm text-slate-300">Destination<input required={!withName} value={to} maxLength={120} placeholder="For example: Anjar" onChange={(e) => setTo(e.target.value)} className={box} /></label>
      </div>
      <div className="mt-4 flex flex-wrap items-center gap-3">
        <button type="submit" disabled={busy} className={primary}>Save</button>
        <button type="button" onClick={onSkip} className={quiet}>{withName ? "Cancel" : "Skip, read it from the video"}</button>
      </div>
    </form>
  );
};

const DayRow: React.FC<{ survey: Survey; dayNo: number; day?: SurveyDay; onOpen: (id: number, remarks?: string[]) => void; onChanged: () => void }> = ({ survey, dayNo, day, onOpen, onChanged }) => {
  const [path, setPath] = useState("");
  const [typing, setTyping] = useState(false);
  const add = useMutation({
    mutationFn: async (typed?: string) => {
      const folder = typed ?? (await api.pickFolder()).folder;
      return folder ? api.addDay(survey.id, dayNo, folder) : null;
    },
    onSuccess: (d) => { if (d) { onChanged(); onOpen(d.id, d.remarks); } },
  });

  if (!day) {
    return (
      <li className="rounded-xl border border-dashed border-line px-4 py-3">
        <div className="flex flex-wrap items-center gap-3">
          <span className="w-16 text-base font-semibold text-slate-300">Day {dayNo}</span>
          <button onClick={() => add.mutate(undefined)} disabled={add.isPending} className={quiet}>
            <FolderOpen className="h-4 w-4" /> {add.isPending ? "Waiting for the folder..." : `Choose the Day ${dayNo} folder`}
          </button>
          {!typing && <button onClick={() => setTyping(true)} className="text-xs text-slate-400 underline hover:text-slate-200">or paste the folder path</button>}
        </div>
        {typing && (
          <form className="mt-3 flex flex-wrap gap-2" onSubmit={(e) => { e.preventDefault(); if (path.trim()) add.mutate(path); }}>
            <input
              autoFocus value={path} onChange={(e) => setPath(e.target.value)} placeholder="D:\CCTV\Day 1" aria-label={`Folder path of day ${dayNo}`}
              className="min-w-0 flex-1 rounded-lg border border-line bg-shell px-3 py-2 text-sm text-slate-100 placeholder:text-slate-500 focus:border-accent focus:outline-none"
            />
            <button type="submit" disabled={!path.trim() || add.isPending} className={quiet}>Use this folder</button>
          </form>
        )}
        <ErrorLine error={add.error} />
      </li>
    );
  }

  const counting = day.status === "RUNNING" || day.status === "PAUSING";
  const [text, tone, action] = (() => {
    switch (day.status) {
      case "READY": return [`${day.videos_total} videos, ready to start`, "text-slate-300", "Open"];
      case "RUNNING": return day.needs_lines
        ? ["Please check the counting lines", "text-amber-300", "Check the lines"]
        : day.waiting_for_day ? [`Waiting. It starts when Day ${day.waiting_for_day} is finished`, "text-slate-300", "Open"]
        : [`Counting, ${day.videos_done} of ${day.videos_total} videos done${day.eta_seconds ? `, about ${timeLeft(day.eta_seconds)} left` : ""}`, "text-cyanx", "Open"];
      case "PAUSING": return ["Pausing...", "text-slate-300", "Open"];
      case "PAUSED": return [`Paused, ${day.videos_done} of ${day.videos_total} videos done`, "text-amber-300", "Go on"];
      case "REVIEW": return [`Counted. ${day.review.left} pictures to check`, "text-amber-300", "Check pictures"];
      default: return ["Finished", "text-emerald-300", "Open"];
    }
  })();

  return (
    <li className="rounded-xl border border-line bg-panel px-4 py-3">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <span className="w-16 text-base font-semibold text-white">Day {dayNo}</span>
        <span className="w-28 text-sm text-slate-300">{day.date ? dateText(day.date) : "Date not known"}</span>
        <span className={`flex min-w-[14rem] flex-1 items-center gap-1.5 text-sm ${tone}`}>
          {day.status === "DONE" && <CheckCircle2 className="h-4 w-4" />}
          {day.status === "REVIEW" && <ImageIcon className="h-4 w-4" />}
          {text}
        </span>
        {day.videos_failed > 0 && <span className="text-sm text-rose-300">{day.videos_failed} could not be read</span>}
        {day.vehicles > 0 && <span className="text-sm tabular-nums text-slate-200">{day.vehicles.toLocaleString()} vehicles</span>}
        <button onClick={() => onOpen(day.id)} className={action === "Open" ? quiet : primary}>{action}</button>
      </div>
      {counting && <ProgressBar pct={day.progress_pct} className="mt-3" />}
    </li>
  );
};

/** The start page: one survey, its days, and the Excel files of the whole survey */
export const SurveyPage: React.FC<{ surveyId: number | null; onSurvey: (id: number | null) => void }> = ({ surveyId, onSurvey }) => {
  const qc = useQueryClient();
  const [skipped, setSkipped] = useState<number | null>(() => Number(localStorage.getItem("places-skipped")) || null);
  const [dayId, setDayId] = useState<number | null>(() => Number(sessionStorage.getItem("day")) || null);
  const [remarks, setRemarks] = useState<{ day: number; text: string[] } | null>(null);  // files that were left out of a folder
  const [form, setForm] = useState<"none" | "new" | "edit">("none");

  const list = useQuery({ queryKey: ["surveys"], queryFn: api.surveys });
  const known = list.data?.some((s) => s.id === surveyId);
  const id = known ? surveyId : list.data?.[0]?.id ?? null;
  const surveyQ = useQuery({
    queryKey: ["survey", id], queryFn: () => api.survey(id!), enabled: id !== null,
    refetchInterval: (q) => (q.state.data?.days.some((d) => d.status === "RUNNING" || d.status === "PAUSING") ? 3000 : 15000),
  });
  const survey = surveyQ.data;

  useEffect(() => { setForm("none"); }, [surveyId]);
  useEffect(() => { if (dayId) sessionStorage.setItem("day", String(dayId)); else sessionStorage.removeItem("day"); }, [dayId]);

  const refresh = () => { qc.invalidateQueries({ queryKey: ["surveys"] }); qc.invalidateQueries({ queryKey: ["survey"] }); };
  const create = useMutation({ mutationFn: api.createSurvey, onSuccess: (s) => { qc.setQueryData(["survey", s.id], s); setDayId(null); onSurvey(s.id); setForm("none"); refresh(); } });
  const edit = useMutation({ mutationFn: (v: Partial<Survey>) => api.editSurvey(id!, v), onSuccess: () => { setForm("none"); refresh(); } });

  if (list.isError) return <ErrorLine error={list.error} />;
  if (!list.data) return <div className="h-40 animate-pulse rounded-xl bg-elev" />;

  if (dayId && survey?.days.some((d) => d.id === dayId)) {
    return <DayPage dayId={dayId} survey={survey} remarks={remarks?.day === dayId ? remarks.text : undefined} onBack={() => { setDayId(null); refresh(); }} />;
  }

  if (!list.data.length || form === "new") {
    return (
      <div className="mx-auto max-w-xl space-y-5">
        <h2 className="text-lg font-semibold text-white">{list.data.length ? "New survey" : "Start your first survey"}</h2>
        <NewSurvey first={!list.data.length} busy={create.isPending} onSave={(name) => create.mutate({ name })} onCancel={() => setForm("none")} />
        <ErrorLine error={create.error} />
      </div>
    );
  }
  if (!survey) return surveyQ.isError ? <ErrorLine error={surveyQ.error} /> : <div className="h-40 animate-pulse rounded-xl bg-elev" />;

  const byNo = new Map(survey.days.map((d) => [d.day_no, d]));
  const counted = survey.days.some((d) => d.videos_done > 0);
  const askPlaces = !survey.direction_from && !survey.direction_to && !counted && skipped !== survey.id;
  const direction = survey.direction_from && survey.direction_to ? `${survey.direction_from} to ${survey.direction_to}` : "Direction is read from the first video";

  return (
    <div className="mx-auto max-w-5xl space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <h2 className="text-lg font-semibold text-white">{survey.name}</h2>
          <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-sm text-slate-300">
            <span>Forward: {direction}</span>
            {survey.direction_from && survey.direction_to && (
              <button
                onClick={() => edit.mutate({ direction_from: survey.direction_to, direction_to: survey.direction_from })}
                className="inline-flex items-center gap-1 text-xs text-slate-400 underline hover:text-slate-200"
                title="Use this when the two direction names are the wrong way round"
              >
                <ArrowLeftRight className="h-3 w-3" /> Swap names
              </button>
            )}
          </div>
        </div>
        <div className="flex flex-wrap gap-2">
          <button className={quiet} onClick={() => setForm(form === "edit" ? "none" : "edit")}><Pencil className="h-3.5 w-3.5" /> Edit</button>
          <button className={quiet} onClick={() => setForm("new")}><Plus className="h-4 w-4" /> New survey</button>
        </div>
      </div>

      {form === "edit"
        ? <Places key={`edit-${survey.id}`} survey={survey} withName busy={edit.isPending} onSave={(v) => edit.mutate(v)} onSkip={() => setForm("none")} />
        : askPlaces && <Places key={`ask-${survey.id}`} survey={survey} busy={edit.isPending} onSave={(v) => edit.mutate(v)} onSkip={() => { setSkipped(survey.id); localStorage.setItem("places-skipped", String(survey.id)); }} />}
      <ErrorLine error={edit.error} />

      {!survey.days.length && (
        <ol className="grid gap-3 rounded-xl border border-line bg-panel p-4 sm:grid-cols-2 lg:grid-cols-4">
          {STEPS.map(([title, text], i) => (
            <li key={title} className="flex gap-3">
              <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-accent/25 text-sm font-semibold text-white">{i + 1}</span>
              <div><div className="text-sm font-medium text-white">{title}</div><div className="text-xs text-slate-300">{text}</div></div>
            </li>
          ))}
        </ol>
      )}

      <ul className="space-y-2.5">
        {Array.from({ length: survey.days_planned }, (_, i) => i + 1).map((n) => (
          <DayRow key={`${survey.id}-${n}`} survey={survey} dayNo={n} day={byNo.get(n)} onOpen={(d, text) => { setDayId(d); if (text) setRemarks({ day: d, text }); }} onChanged={refresh} />
        ))}
      </ul>

      <section className="rounded-xl border border-line bg-panel p-4">
        <h3 className="text-sm font-semibold text-white">Excel files of this survey</h3>
        <div className="mt-3 flex flex-wrap gap-3">
          {([["daily", "Daily Data", "one sheet per day"], ["hourly", "Hourly Data, all days", "one sheet per hour"]] as const).map(([kind, name, text]) => (
            <ExcelButton
              key={kind} path={`/surveys/${survey.id}/${kind}.xlsx`} disabled={!counted}
              className={`inline-flex items-center gap-2.5 rounded-lg border px-4 py-2.5 text-left text-sm ${counted ? "border-emerald-600 bg-emerald-600/15 text-white hover:bg-emerald-600/30 disabled:opacity-60" : "cursor-not-allowed border-line text-slate-500"}`}
            >
              <span><span className="font-medium">{name}</span><span className="block text-xs opacity-80">{text}</span></span>
            </ExcelButton>
          ))}
        </div>
        <p className="mt-2 text-xs text-slate-400">{counted ? "You can download them at any time. They always hold the newest counts and your corrections." : "They appear when the first video is counted."}</p>
      </section>
    </div>
  );
};
