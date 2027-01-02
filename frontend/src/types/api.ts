export interface JobRecord {
  id: string;
  video_id: number | null;
  camera_id: number | null;
  status: string;
  visibility_mode: string;
  progress_pct: number;
  message: string;
  device: string;
  processed_frames: number;
  processing_seconds: number;
  processing_fps: number;
  time_verified: boolean;
  time_source: string;
  direction_from: string;
  direction_to: string;
  direction_swapped: boolean;
  excel_report_available: boolean;
  annotated_video_available: boolean;
  has_thumb_original?: boolean;
  has_thumb_detected?: boolean;
  skipped_ranges: Array<Record<string, unknown>>;
  error_message: string | null;
  total_events: number;
  started_at: string | null;
  finished_at: string | null;
}

export interface OverviewResponse {
  active_job: JobRecord | null;
  available_jobs: JobRecord[];
  kpis: {
    total_vehicles: number;
    confirmed: number;
    review_required: number;
    unknown: number;
    rejected: number;
    forward: number;
    reverse: number;
    uturns: number;
    axle_verified: number;
    axle_unverified: number;
  };
  category_distribution: Array<{ name: string; value: number }>;
  axle_distribution: Array<{ name: string; value: number }>;
  direction_distribution: Array<{ name: string; value: number }>;
  timeline?: Timeline;
  interval_trends: Array<{ interval: string; forward: number; reverse: number; total: number }>;
  warnings: Array<{ id: number; job_id: string | null; stage: string; severity: string; message: string }>;
  cameras_count: number;
  videos_count: number;
  datasets_count: number;
}

export interface VideoItem {
  id: number;
  camera_id: number | null;
  filename: string;
  size_mb: number;
  duration_sec: number;
  fps: number;
  total_frames: number;
  resolution: string;
  recorded_start_iso: string | null;
  ocr_verified: boolean;
  exists_on_disk: boolean;
  sha256_head: string | null;
}

export interface CameraItem {
  id: number;
  site_id: number;
  code: string;
  name: string;
  resolution: string;
  fps: number;
  viewing_angle: string;
  mounting_position: string;
  anamorphic_factor: number;
  direction_from: string;
  direction_to: string;
  direction_verified: boolean;
  calibration_version: number;
  road_zone_json: number[][] | null;
  counting_lines_json: number[][][] | null;
  ocr_roi_json: number[] | null;
}

export interface VehicleEventItem {
  id: number;
  job_id: string;
  video_idx: number;
  video_name: string;
  track_id: number;
  raw_class: string;
  vehicle_category: string;
  axle_count: number | null;
  axle_status: string;
  axle_source: string;
  direction: string;
  is_uturn: boolean;
  uturn_note: string;
  toll_exempt_status: string;
  review_state: string;
  confidence: number;
  crossed_frame: number;
  elapsed_sec: number;
  crossed_timestamp_iso: string;
  interval_key: string;
  has_snapshot: boolean;
  evidence_detail: string;
  /** Extra pictures of a lorry at other places on the road */
  side_pictures?: number;
}

export interface EventPage {
  total: number;
  page: number;
  page_size: number;
  items: VehicleEventItem[];
}

export interface ModelItem {
  id: number;
  name: string;
  architecture: string;
  role: string;
  version: string;
  sha256: string;
  dataset_name: string;
  status: string;
  license: string;
  metrics_json: Record<string, unknown> | null;
  notes: string;
  checkpoint_exists: boolean;
}

export interface DatasetItem {
  id: number;
  name: string;
  source_path: string;
  task_type: string;
  image_count: number;
  annotation_count: number;
  license_status: string;
  stats_json: Record<string, unknown> | null;
}

export interface SystemHealth {
  api_status: string;
  database_status: string;
  cpu_percent: number;
  ram_total_gb: number;
  ram_used_gb: number;
  ram_free_gb: number;
  disk_total_gb: number;
  disk_free_gb: number;
  gpu: {
    available: boolean;
    name?: string;
    vram_total_gb?: number;
    vram_allocated_gb?: number;
    vram_reserved_gb?: number;
  };
  rfdetr_large_preflight: {
    architecture: string;
    package_installed: boolean;
    vram_gb: number;
    recommended_vram_gb: number;
    fits_local_gpu_comfortably: boolean;
    status: string;
    recommendation: string;
  };
  jobs_running: number;
  jobs_total: number;
}

export type XY = [number, number];
export type LineXY = [XY, XY];

export interface LineSetup {
  waiting: boolean;
  stage?: "finding" | "waiting" | "counting";
  seconds_left?: number;
  timeout_seconds?: number;
  width?: number;
  height?: number;
  lines?: LineXY[];
  road_zone?: XY[];
}

export interface Timeline {
  /** Clock time at the start of the video, or null when it could not be read */
  start_iso: string | null;
  /** How far the video has been counted, in minutes */
  done_minutes: number;
  /** [minute of the video, forward, reverse] */
  minutes: Array<[number, number, number]>;
}

export type DayStatus = "READY" | "RUNNING" | "PAUSING" | "PAUSED" | "REVIEW" | "DONE";

export interface SurveyDay {
  id: number;
  survey_id: number;
  day_no: number;
  folder: string;
  weather: string;
  status: DayStatus;
  date: string | null;
  videos_total: number;
  videos_done: number;
  videos_failed: number;
  progress_pct: number;
  vehicles: number;
  forward: number;
  reverse: number;
  review: { total: number; left: number };
  running_job: string | null;
  needs_lines: boolean;
  eta_seconds: number | null;
  /** Another day is being counted first */
  waiting_for_day: number | null;
}

export interface SurveyVideo {
  id: number;
  filename: string;
  size_mb: number;
  start_iso: string | null;
  end_iso: string | null;
  /** Times without a recording inside this file, for example a power break */
  breaks: Array<[string, string]>;
  time_source: "" | "name" | "clock" | "user";
  duration_sec: number;
  status: "WAITING" | "RUNNING" | "DONE" | "FAILED" | "SKIPPED";
  message: string;
  job_id: string | null;
  progress_pct: number;
  total: number;
  forward: number;
  reverse: number;
}

export interface SurveyDayFull extends SurveyDay {
  /** Doubtful vehicles that are kept as the app counted them, without asking */
  auto_accepted: number;
  problems: string[];
  videos: SurveyVideo[];
}

export interface Survey {
  id: number;
  name: string;
  project_name: string;
  location: string;
  chainage: string;
  direction_from: string;
  direction_to: string;
  days_planned: number;
  days: SurveyDay[];
}

export interface DayReviewItem extends VehicleEventItem {
  why: "axles" | "uturn" | "type";
  app_category: string;
  time: string | null;
  checked: boolean;
}

export interface DayReviews {
  items: DayReviewItem[];
  left: number;
  can_show_more: boolean;
}
