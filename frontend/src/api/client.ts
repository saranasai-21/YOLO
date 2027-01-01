import type {
  CameraItem, DatasetItem, EventPage, JobRecord, ModelItem,
  OverviewResponse, SystemHealth, VehicleEventItem, VideoItem,
} from "../types/api";

const BASE = "/api/cctv-traffic/v1";

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, init);
  if (!res.ok) {
    const body = await res.text();
    throw new Error(body || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  base: BASE,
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
  reviewAudit: () => req<Array<Record<string, unknown>>>("/reviews/audit"),
  reconcile: (jobId: string) => req<Record<string, unknown>>(`/reports/${jobId}/reconcile`),
  appendDaily: (jobId: string) => req<Record<string, unknown>>(`/reports/${jobId}/append-daily`, { method: "POST" }),
  datasets: () => req<DatasetItem[]>("/datasets"),
  models: () => req<ModelItem[]>("/models"),
  promoteModel: (id: number) => req(`/models/${id}/promote`, { method: "POST" }),
  system: () => req<SystemHealth>("/system"),
  settings: () => req<Record<string, unknown>>("/settings"),
};
