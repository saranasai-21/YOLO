import type {
  CameraItem, DatasetItem, DayReviews, Survey, SurveyDayFull, EventPage, JobRecord, LineSetup, LineXY, ModelItem,
  OverviewResponse, SystemHealth, VehicleEventItem, VideoItem, XY,
} from "../types/api";

const BASE = "/api/cctv-traffic/v1";

async function ask(path: string, init?: RequestInit): Promise<Response> {
  const res = await fetch(`${BASE}${path}`, init);
  if (!res.ok) {
    const body = await res.text();
    let msg = body;
    try { msg = JSON.parse(body).detail ?? body; } catch { /* plain text */ }
    throw new Error(typeof msg === "string" && msg ? msg : body || `HTTP ${res.status}`);
  }
  return res;
}

const req = async <T,>(path: string, init?: RequestInit): Promise<T> => (await ask(path, init)).json() as Promise<T>;

/** Saves a file from the server. An error stays on the page as text instead of replacing it. */
async function download(path: string): Promise<void> {
  const res = await ask(path);
  const name = /filename\*=UTF-8''([^;]+)/.exec(res.headers.get("Content-Disposition") ?? "")?.[1];
  const url = URL.createObjectURL(await res.blob());
  const a = document.createElement("a");
  a.href = url;
  a.download = name ? decodeURIComponent(name) : "report.xlsx";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}

const send = (method: string, body?: unknown): RequestInit =>
  body === undefined ? { method } : { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };

export const api = {
  base: BASE,
  download,
  surveys: () => req<Array<{ id: number; name: string }>>("/surveys"),
  survey: (id: number) => req<Survey>(`/surveys/${id}`),
  createSurvey: (body: Partial<Survey>) => req<Survey>("/surveys", send("POST", body)),
  editSurvey: (id: number, body: Partial<Survey>) => req<Survey>(`/surveys/${id}`, send("PATCH", body)),
  deleteSurvey: (id: number) => req(`/surveys/${id}`, send("DELETE")),
  pickFolder: () => req<{ folder: string | null }>("/pick-folder", send("POST")),
  addDay: (surveyId: number, dayNo: number, folder: string) =>
    req<SurveyDayFull & { remarks: string[] }>(`/surveys/${surveyId}/days`, send("POST", { day_no: dayNo, folder })),
  day: (id: number) => req<SurveyDayFull>(`/days/${id}`),
  setWeather: (id: number, weather: string) => req<SurveyDayFull>(`/days/${id}`, send("PATCH", { weather })),
  startDay: (id: number) => req<SurveyDayFull>(`/days/${id}/start`, send("POST")),
  pauseDay: (id: number) => req<SurveyDayFull>(`/days/${id}/pause`, send("POST")),
  deleteDay: (id: number) => req(`/days/${id}`, send("DELETE")),
  editDayVideo: (id: number, body: { action: string; start_iso?: string; following?: boolean }) => req<SurveyDayFull>(`/day-videos/${id}`, send("PATCH", body)),
  dayReviews: (id: number) => req<DayReviews>(`/days/${id}/reviews`),
  acceptRest: (id: number) => req<SurveyDayFull>(`/days/${id}/accept-rest`, send("POST")),
  moreReviews: (id: number) => req<DayReviews>(`/days/${id}/more-reviews`, send("POST")),
  overview: (jobId?: string) => req<OverviewResponse>(`/overview${jobId ? `?job_id=${encodeURIComponent(jobId)}` : ""}`),
  videos: () => req<VideoItem[]>("/videos"),
  uploadVideo: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return req<{ id: number; filename: string; size_mb: number }>("/videos/upload", { method: "POST", body: fd });
  },
  cameras: () => req<CameraItem[]>("/cameras"),
  updateCamera: (id: number, payload: Partial<CameraItem>) =>
    req(`/cameras/${id}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) }),
  jobs: () => req<JobRecord[]>("/jobs"),
  createJob: (fd: FormData) => req<{ id: string; status: string }>("/jobs", { method: "POST", body: fd }),
  cancelJob: (id: string) => req(`/jobs/${id}/cancel`, { method: "POST" }),
  deleteJob: (id: string) => req(`/jobs/${id}`, { method: "DELETE" }),
  lineSetup: (id: string) => req<LineSetup>(`/jobs/${id}/line-setup`),
  saveLineSetup: (id: string, payload: { lines: LineXY[]; road_zone: XY[]; approve?: boolean }) =>
    req<LineSetup>(`/jobs/${id}/line-setup`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) }),
  liveCounts: (id: string) => req<Record<string, unknown>>(`/jobs/${id}/live-counts`),
  swapDirections: (id: string) => req(`/jobs/${id}/swap-directions`, { method: "POST" }),
  events: (params: Record<string, string | number | boolean | undefined>) => {
    const sp = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "" && v !== false) sp.set(k, String(v));
    });
    return req<EventPage>(`/events?${sp.toString()}`);
  },
  submitReview: (eventId: number, payload: Record<string, unknown>) =>
    req<VehicleEventItem>(`/reviews/${eventId}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) }),
  vehicleTypes: () => req<string[]>("/vehicle-types"),
  reviewAudit: () => req<Array<Record<string, unknown>>>("/reviews/audit"),
  reconcile: (jobId: string) => req<Record<string, unknown>>(`/reports/${jobId}/reconcile`),
  datasets: () => req<DatasetItem[]>("/datasets"),
  models: () => req<ModelItem[]>("/models"),
  promoteModel: (id: number) => req(`/models/${id}/promote`, { method: "POST" }),
  system: () => req<SystemHealth>("/system"),
  settings: () => req<Record<string, unknown>>("/settings"),
};
