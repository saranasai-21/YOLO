import React, { useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowLeftRight, Check, ChevronLeft, ChevronRight, X } from "lucide-react";
import { api } from "../api/client";
import type { DayReviewItem, DayReviews, Survey, SurveyDayFull } from "../types/api";
import { CancelConfirmButton } from "./common/ui";
import { ErrorLine, primary, quiet } from "./common/survey";

const QUICK: Record<DayReviewItem["why"], Array<[string, string]>> = {
  axles: [["2 axles", "2-Axle Truck"], ["3 axles", "3-Axle Truck"], ["4 to 6 axles", "4-6 Axle Truck"], ["7 or more", "7+ Axle Truck"], ["LCV", "LCV*"], ["Tata Ace / Pickup", "Tata Ace / Pickup"]],
  type: [["Car / Jeep / Van", "Car, Jeep & Van"], ["2 Wheeler", "2 Wheelers"], ["3 Wheeler", "3 Wheelers"], ["Tata Ace / Pickup", "Tata Ace / Pickup"], ["LCV", "LCV*"], ["Bus", "Bus"], ["Minibus", "Minibus"]],
  uturn: [],
};
const nice = (c: string) => (c === "Lorry" ? "Lorry, axles not seen" : c.replace("*", "").replace(" (Pl. Specify)", ""));

/** The few pictures of a whole day that a person should look at: one big picture at a time */
export const DayReview: React.FC<{ day: SurveyDayFull; survey: Survey; onChanged: () => void }> = ({ day, survey, onChanged }) => {
  const qc = useQueryClient();
  const key = ["day-reviews", day.id];
  const { data, error } = useQuery({ queryKey: key, queryFn: () => api.dayReviews(day.id) });
  const { data: types = [] } = useQuery({ queryKey: ["vehicle-types"], queryFn: api.vehicleTypes, staleTime: Infinity });
  const [at, setAt] = useState<number | null>(null);

  const items = data?.items ?? [];
  const firstOpen = items.findIndex((x) => !x.checked);
  const index = Math.min(at ?? Math.max(firstOpen, 0), Math.max(items.length - 1, 0));
  const item = items[index];

  const save = useMutation({
    mutationFn: ({ id, body }: { id: number; body: Record<string, unknown>; stay?: boolean }) => api.submitReview(id, { reviewer: "operator", reason: "Checked from the picture", ...body }),
    onSuccess: (ev, { id, stay }) => {
      qc.setQueryData<DayReviews>(key, (old) => old && {
        ...old, items: old.items.map((x) => (x.id === id ? { ...x, ...ev, side_pictures: x.side_pictures, checked: ev.review_state !== "REVIEW_REQUIRED" } : x)),
      });
      if (!stay) {
        const next = items.findIndex((x, i) => i > index && !x.checked);
        const any = items.findIndex((x) => x.id !== id && !x.checked);
        setAt(next >= 0 ? next : any >= 0 ? any : index);
      }
      onChanged();
    },
  });
  const rest = useMutation({ mutationFn: () => api.acceptRest(day.id), onSuccess: () => { qc.invalidateQueries({ queryKey: key }); onChanged(); } });
  const more = useMutation({ mutationFn: () => api.moreReviews(day.id), onSuccess: (d) => { qc.setQueryData(key, d); setAt(null); onChanged(); } });

  // A double click must not answer the next picture, which nobody has looked at yet
  const shownAt = useRef(0);
  useEffect(() => { shownAt.current = Date.now(); }, [item?.id]);
  const answer = (body: Record<string, unknown>) => { if (item && !save.isPending && Date.now() - shownAt.current > 500) save.mutate({ id: item.id, body }); };
  const canConfirm = Boolean(item) && item.review_state !== "REJECTED" && !(item.why === "axles" && item.vehicle_category === "Lorry");
  const ok = () => { if (canConfirm) answer({ review_state: "CONFIRMED" }); };
  useEffect(() => {
    const press = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest("input,select,textarea,button,a") || e.repeat) return;
      if (e.key === "ArrowLeft") setAt(Math.max(0, index - 1));
      else if (e.key === "ArrowRight") setAt(Math.min(items.length - 1, index + 1));
      else if (e.key === "Enter") ok();
    };
    window.addEventListener("keydown", press);
    return () => window.removeEventListener("keydown", press);
  });

  if (error) return <ErrorLine error={error} />;
  if (!data) return <div className="h-64 animate-pulse rounded-xl bg-elev" />;

  const left = items.filter((x) => !x.checked).length;
  const a = survey.direction_from || "Origin", b = survey.direction_to || "Destination";
  const way = (d: string) => (d === "reverse" ? `${b} to ${a}` : `${a} to ${b}`);
  const moreButton = data.can_show_more && (
    <button onClick={() => more.mutate()} disabled={more.isPending} className="text-sm text-slate-300 underline hover:text-white">Show 20 more pictures</button>
  );
  const kept = day.auto_accepted > 0 && (
    <p className="text-sm text-slate-300">
      {day.auto_accepted.toLocaleString()} more vehicles were also not fully clear. They stay as the app counted them, so that you do not have to check too many pictures.
    </p>
  );

  if (!items.length) {
    return <section className="space-y-2 rounded-xl border border-line bg-panel p-4"><div className="text-base font-medium text-white">There are no pictures to check for this day.</div>{kept}{moreButton}</section>;
  }

  const rejected = item.review_state === "REJECTED";
  const question = item.why === "axles" ? "How many axles does this vehicle have?" : item.why === "uturn" ? "Did this vehicle turn round, and is its direction right?" : "Is this the right vehicle type?";
  const choose = (type: string) => answer({ review_state: "CONFIRMED", vehicle_category: type });

  return (
    <section className="rounded-xl border border-line bg-panel p-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-base font-semibold text-white">{left ? `Check these pictures: ${left} left` : "All pictures are checked"}</h3>
          {kept}
        </div>
        <div className="flex flex-wrap items-center gap-4">
          {moreButton}
          {left > 0 && (
            <CancelConfirmButton
              compact label="Keep the rest as it is" title={`Keep the other ${left} pictures as they are?`} keepLabel="Go on checking" yesLabel="Yes, keep them" disabled={rest.isPending}
              detail="The vehicles you have not checked stay as the app counted them, and the day is finished." onConfirm={() => rest.mutate()}
            />
          )}
        </div>
      </div>

      <div className="mt-4 grid gap-5 lg:grid-cols-[minmax(0,1fr)_20rem]">
        <div>
          <div className="relative">
            <img key={item.id} src={`${api.base}/events/${item.id}/snapshot`} alt={`Vehicle ${index + 1}, counted as ${nice(item.app_category)}`} className="h-[46vh] min-h-[14rem] w-full rounded-lg bg-black object-contain" />
            <button aria-label="Picture before" disabled={index === 0} onClick={() => setAt(index - 1)} className="absolute left-2 top-1/2 -translate-y-1/2 rounded-full bg-black/70 p-2 text-white disabled:opacity-30"><ChevronLeft className="h-5 w-5" /></button>
            <button aria-label="Next picture" disabled={index >= items.length - 1} onClick={() => setAt(index + 1)} className="absolute right-2 top-1/2 -translate-y-1/2 rounded-full bg-black/70 p-2 text-white disabled:opacity-30"><ChevronRight className="h-5 w-5" /></button>
          </div>
          {Boolean(item.side_pictures) && (
            <div className="mt-2 grid grid-cols-4 gap-2">
              {Array.from({ length: item.side_pictures! }, (_, n) => (
                <a key={n} href={`${api.base}/events/${item.id}/pictures/${n}`} target="_blank" rel="noreferrer">
                  <img src={`${api.base}/events/${item.id}/pictures/${n}`} alt={`The same vehicle, view ${n + 1}`} className="h-24 w-full rounded-md bg-black object-contain" />
                </a>
              ))}
            </div>
          )}
        </div>

        <div className="flex flex-col gap-3 text-sm">
          <div className="text-slate-300">Picture {index + 1} of {items.length}{item.time && `, at ${item.time.slice(11, 19)}`}</div>
          <div className="text-base font-medium text-white">{question}</div>
          <div className="rounded-lg bg-shell px-3 py-2 text-slate-200">
            {rejected ? <span className="text-rose-300">Not counted</span> : nice(item.vehicle_category)}
            <div className="text-slate-400">{way(item.direction)}</div>
            {item.checked && <div className="mt-1 inline-flex items-center gap-1 text-emerald-300"><Check className="h-4 w-4" /> Checked</div>}
          </div>

          {canConfirm && (
            <button onClick={ok} disabled={save.isPending} className={primary}><Check className="h-4 w-4" /> Yes, this is right</button>
          )}
          {QUICK[item.why].length > 0 && (
            <div className="grid grid-cols-2 gap-2">
              {QUICK[item.why].map(([label, type]) => (
                <button key={type} onClick={() => choose(type)} disabled={save.isPending} className={`${quiet} ${item.vehicle_category === type && item.checked ? "border-emerald-500" : ""}`}>{label}</button>
              ))}
            </div>
          )}
          {item.why === "uturn" && (
            <button onClick={() => save.mutate({ id: item.id, stay: true, body: { review_state: item.review_state, direction: item.direction === "forward" ? "reverse" : "forward" } })} disabled={save.isPending} className={quiet}>
              <ArrowLeftRight className="h-4 w-4" /> Other direction
            </button>
          )}
          <select aria-label="Another vehicle type" value="" onChange={(e) => e.target.value && choose(e.target.value)} className="rounded-lg border border-line bg-shell px-3 py-2 text-slate-100 focus:border-accent focus:outline-none">
            <option value="">Another type...</option>
            {types.filter((t) => !t.startsWith("Toll Exempted")).map((t) => <option key={t} value={t}>{nice(t)}</option>)}
          </select>
          <button onClick={() => answer({ review_state: "REJECTED" })} disabled={save.isPending} className="inline-flex items-center justify-center gap-2 rounded-lg border border-rose-500/60 px-3.5 py-2 font-medium text-rose-200 hover:bg-rose-500/15">
            <X className="h-4 w-4" /> Not a vehicle
          </button>
          {item.why === "axles" && !item.checked && <p className="text-slate-400">Cannot see it? Go to the next picture. It is then counted in column 19, Others.</p>}
          <ErrorLine error={save.error || rest.error || more.error} />
        </div>
      </div>

      <div className="mt-4 flex gap-1.5 overflow-x-auto pb-1" aria-label="All pictures">
        {items.map((x, i) => (
          <button key={x.id} onClick={() => setAt(i)} aria-label={`Picture ${i + 1}${x.checked ? ", checked" : ""}`} className={`relative h-14 w-14 shrink-0 overflow-hidden rounded-md border-2 ${i === index ? "border-white" : x.checked ? "border-emerald-600" : "border-line"}`}>
            <img loading="lazy" src={`${api.base}/events/${x.id}/snapshot`} alt="" className={`h-full w-full object-cover ${x.checked ? "opacity-50" : ""}`} />
            {x.checked && <Check className="absolute bottom-0 right-0 h-4 w-4 rounded-tl bg-emerald-600 text-white" />}
          </button>
        ))}
      </div>
    </section>
  );
};
