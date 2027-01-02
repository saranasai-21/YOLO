import React, { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { Square, Trash2, X } from "lucide-react";

export const CancelConfirmButton: React.FC<{
  onConfirm: () => void;
  disabled?: boolean;
  label?: string;
  compact?: boolean;
  title?: string;
  detail?: string;
  keepLabel?: string;
  yesLabel?: string;
  icon?: "stop" | "delete";
  /** Only the bin, for narrow places such as the side panel */
  iconOnly?: boolean;
}> = ({
  onConfirm, disabled = false, label = "Cancel", compact = false, title = "Cancel Processing?",
  detail = "Are you sure you want to stop this video job? It will stop immediately and be scheduled for same-day cleanup.",
  keepLabel = "Keep Running", yesLabel = "Yes, Cancel Now", icon = "stop", iconOnly = false,
}) => {
  const [open, setOpen] = useState(false);
  const Icon = icon === "delete" ? Trash2 : Square;

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open]);

  const pad = compact ? "px-2 py-1 text-[11px]" : "px-3 py-1.5 text-xs";

  return (
    <>
      <button
        type="button"
        disabled={disabled}
        onClick={() => setOpen(true)}
        aria-label={iconOnly ? label : undefined}
        title={iconOnly ? label : undefined}
        className={iconOnly
          ? "shrink-0 rounded-md p-1.5 text-slate-400 transition-colors hover:bg-rose-600 hover:text-white disabled:opacity-40"
          : `inline-flex items-center gap-1.5 rounded-lg bg-rose-600 font-medium text-white transition-colors hover:bg-rose-500 disabled:opacity-40 ${pad}`}
      >
        <Icon className={iconOnly ? "h-3.5 w-3.5" : "h-3 w-3"} /> {!iconOnly && label}
      </button>

      {open && createPortal(
        <div
          role="dialog"
          aria-label={title}
          className="fixed inset-0 z-[100] flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm"
          onClick={() => setOpen(false)}
        >
          <div
            className="w-full max-w-sm rounded-xl border border-line bg-panel p-5 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between gap-3">
              <div>
                <h3 className="text-sm font-semibold text-white">{title}</h3>
                <p className="mt-1 text-xs leading-relaxed text-slate-400">
                  {detail}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setOpen(false)}
                className="rounded-md p-1 text-slate-400 hover:bg-elev hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="mt-5 flex items-center justify-end gap-2">
              <button
                type="button"
                onClick={() => setOpen(false)}
                className="rounded-lg border border-line bg-elev px-3.5 py-2 text-xs font-medium text-slate-200 hover:border-accent/50"
              >
                {keepLabel}
              </button>
              <button
                type="button"
                disabled={disabled}
                onClick={() => {
                  setOpen(false);
                  onConfirm();
                }}
                className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-rose-500 disabled:opacity-40"
              >
                <Icon className="h-3 w-3" /> {yesLabel}
              </button>
            </div>
          </div>
        </div>,
        document.body,
      )}
    </>
  );
};

export const Card: React.FC<{ title?: string; subtitle?: string; right?: React.ReactNode; className?: string; children: React.ReactNode }> = ({
  title, subtitle, right, className = "", children,
}) => (
  <div className={`rounded-xl border border-line bg-panel p-4 ${className}`}>
    {(title || right) && (
      <div className="mb-3 flex items-start justify-between gap-3">
        <div>
          {title && <h3 className="text-sm font-semibold text-slate-100">{title}</h3>}
          {subtitle && <p className="mt-0.5 text-xs text-slate-400">{subtitle}</p>}
        </div>
        {right}
      </div>
    )}
    {children}
  </div>
);

export const StatusPill: React.FC<{ value: string }> = ({ value }) => {
  const v = value.toUpperCase();
  const cls =
    v.includes("CONFIRM") || v === "ACTIVE" || v === "COMPLETE" || v === "HEALTHY" || v === "OK" || v === "VALIDATED"
      ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
      : v.includes("REVIEW") || v.includes("PARTIAL") || v === "CANDIDATE" || v === "UNVERIFIED" || v === "RUNNING"
        ? "border-amber-500/30 bg-amber-500/10 text-amber-300"
        : v.includes("REJECT") || v.includes("FAIL") || v.includes("ERROR")
          ? "border-rose-500/30 bg-rose-500/10 text-rose-300"
          : "border-slate-600/40 bg-slate-700/20 text-slate-300";
  return <span className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[11px] font-medium ${cls}`}>{value}</span>;
};

export const EmptyState: React.FC<{ title: string; detail: string }> = ({ title, detail }) => (
  <div className="rounded-lg border border-dashed border-line bg-shell/60 p-8 text-center">
    <div className="text-sm font-medium text-slate-200">{title}</div>
    <div className="mt-1 text-xs text-slate-400">{detail}</div>
  </div>
);

export const KpiCard: React.FC<{ label: string; value: string | number; sub?: string; icon: React.ReactNode; color?: string }> = ({
  label, value, sub, icon, color = "text-accent",
}) => (
  <div className="rounded-xl border border-line bg-panel p-4 transition-colors hover:border-accent/40">
    <div className="flex items-center justify-between">
      <span className="text-xs font-medium text-slate-400">{label}</span>
      <span className={`rounded-lg bg-elev p-1.5 ${color}`}>{icon}</span>
    </div>
    <div className="mt-2 text-2xl font-bold tracking-tight text-white">{value}</div>
    {sub && <div className="mt-1 text-[11px] text-slate-400">{sub}</div>}
  </div>
);

export const ThreeBlockCounts: React.FC<{
  fromLabel: string;
  toLabel: string;
  forwardTotal: number;
  reverseTotal: number;
  combinedTotal: number;
  byForward: Record<string, number>;
  byReverse: Record<string, number>;
  byTotal: Record<string, number>;
}> = ({ fromLabel, toLabel, forwardTotal, reverseTotal, combinedTotal, byForward, byReverse, byTotal }) => {
  const categories = Object.keys(byTotal);
  const blocks = [
    { key: "fwd", title: `${fromLabel} → ${toLabel}`, subtitle: "Origin to Destination", total: forwardTotal, counts: byForward, accent: "border-accent/40 bg-accent/5 text-accent" },
    { key: "rev", title: `${toLabel} → ${fromLabel}`, subtitle: "Destination to Origin", total: reverseTotal, counts: byReverse, accent: "border-cyanx/40 bg-cyanx/5 text-cyanx" },
    { key: "tot", title: "Total (Both Directions)", subtitle: `${fromLabel} ↔ ${toLabel} combined`, total: combinedTotal, counts: byTotal, accent: "border-emerald-500/40 bg-emerald-500/5 text-emerald-400" },
  ];

  return (
    <div className="space-y-3">
      {blocks.map((b) => (
        <div key={b.key} className={`overflow-hidden rounded-lg border ${b.accent.split(" ")[0]} bg-panel`}>
          <div className={`flex items-center justify-between border-b border-line px-3 py-2 ${b.accent.split(" ")[1]}`}>
            <div>
              <div className="text-xs font-semibold text-white">{b.title}</div>
              <div className="text-[10px] text-slate-400">{b.subtitle}</div>
            </div>
            <div className={`text-sm font-bold tabular-nums ${b.accent.split(" ")[2]}`}>
              {b.total.toLocaleString()} vehicles
            </div>
          </div>
          {categories.length === 0 ? (
            <div className="px-3 py-2 text-[11px] text-slate-500">0 vehicles recorded.</div>
          ) : (
            <table className="w-full text-left text-xs">
              <tbody className="divide-y divide-line/50">
                {categories.map((cat) => (
                  <tr key={cat}>
                    <td className="px-3 py-1 text-slate-200">{cat}</td>
                    <td className="px-3 py-1 text-right tabular-nums font-medium text-white">
                      {(b.counts?.[cat] ?? 0).toLocaleString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      ))}
    </div>
  );
};
