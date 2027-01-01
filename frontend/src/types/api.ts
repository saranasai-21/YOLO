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
