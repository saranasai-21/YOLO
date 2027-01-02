import React from "react";
import { useMutation } from "@tanstack/react-query";
import { FileSpreadsheet } from "lucide-react";
import { api } from "../../api/client";

export const primary =
  "inline-flex items-center justify-center gap-2 rounded-lg bg-emerald-600 px-4 py-2 text-sm font-semibold text-white hover:bg-emerald-500 disabled:opacity-40";
export const quiet =
  "inline-flex items-center justify-center gap-2 rounded-lg border border-line bg-elev px-3.5 py-2 text-sm font-medium text-slate-100 hover:border-accent disabled:opacity-40";

/** "2026-04-21" -> "21-04-2026", the way it is written on the sheets */
export const dateText = (iso: string) => iso.slice(0, 10).split("-").reverse().join("-");

/** "08:00 to 09:00" for a video that starts at this time */
export const hourText = (iso: string, end?: string | null) => {
  if (end) {
    const near = new Date(new Date(end).getTime() + 30_000);
    return `${iso.slice(11, 16)} to ${String(near.getHours()).padStart(2, "0")}:${String(near.getMinutes()).padStart(2, "0")}`;
  }
  const t = new Date(iso);
  const start = iso.slice(11, 16);
  if (start.slice(3) !== "00") return `from ${start}`;
  return `${start} to ${String((t.getHours() + 1) % 24).padStart(2, "0")}:00`;
};

export const timeLeft = (sec: number) => {
  const m = Math.max(1, Math.round(sec / 60));
  return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${m % 60} min`;
};

export const ProgressBar: React.FC<{ pct: number; className?: string }> = ({ pct, className = "" }) => (
  <div role="progressbar" aria-valuenow={Math.round(pct)} aria-valuemin={0} aria-valuemax={100} className={`h-2 overflow-hidden rounded-full bg-elev ${className}`}>
    <div className="h-full rounded-full bg-cyanx transition-[width] duration-700" style={{ width: `${Math.min(100, Math.max(pct, 1))}%` }} />
  </div>
);

export const ErrorLine: React.FC<{ error: unknown }> = ({ error }) =>
  error ? <div role="alert" className="mt-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-sm text-rose-200">{(error as Error).message}</div> : null;

/** Downloads one Excel file; if that is not possible the reason is shown under the button */
export const ExcelButton: React.FC<{ path: string; disabled?: boolean; className?: string; children: React.ReactNode }> = ({ path, disabled, className = primary, children }) => {
  const get = useMutation({ mutationFn: () => api.download(path) });
  return (
    <div>
      <button onClick={() => get.mutate()} disabled={disabled || get.isPending} className={className}><FileSpreadsheet className="h-4 w-4 shrink-0" /> {children}</button>
      <ErrorLine error={get.error} />
    </div>
  );
};
